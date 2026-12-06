#include <gtest/gtest.h>
#include <cmath>
#include <type_traits>
#include <cuda_runtime.h>
#include <cuda/neural/transformer/attention.h>
#include <cuda/memory/buffer.h>
#include <cuda/memory/buffer-inl.h>

#include "cuda_alloc_injection.h"

#include <stdexcept>
#include <vector>

namespace cuda::neural::transformer::test {

    class MultiHeadAttentionTest : public ::testing::Test {
    protected:
        void SetUp() override {
            cudaGetDevice(&device_);
            cudaStreamCreate(&stream_);
        }

        void TearDown() override { cudaStreamDestroy(stream_); }

        int device_ = 0;
        cudaStream_t stream_ = nullptr;
    };

    TEST_F(MultiHeadAttentionTest, BasicConstruction) {
        MultiHeadAttentionConfig config;
        config.num_heads = 8;
        config.head_dim = 64;
        config.dropout_rate = 0.1f;
        config.use_causal_mask = false;

        MultiHeadAttention attn(config);
        EXPECT_EQ(attn.get_num_heads(), 8);
        EXPECT_EQ(attn.get_head_dim(), 64);
    }

    TEST_F(MultiHeadAttentionTest, SetDropout) {
        MultiHeadAttentionConfig config;
        config.num_heads = 4;
        config.head_dim = 32;

        MultiHeadAttention attn(config);
        attn.set_dropout(0.5f);
        EXPECT_EQ(attn.get_dropout(), 0.5f);
    }

    // The single-GPU MultiHeadAttention is a superseded non-functional shell
    // (v2.26 moved to TensorParallelMultiHeadAttention) that used to silently scale
    // uninitialized scratch and return without computing attention or writing
    // output — a garbage-producing no-op. It must fail
    // fast instead, so a caller never reads untouched/garbage output.
    TEST_F(MultiHeadAttentionTest, ForwardFailsFast_NotSilentNoop) {
        MultiHeadAttentionConfig config;
        config.num_heads = 2;
        config.head_dim = 32;

        MultiHeadAttention attn(config);

        int batch_size = 2;
        int seq_len = 4;
        int hidden_dim = 64;

        cuda::memory::Buffer<float> input(batch_size * seq_len * hidden_dim);
        cuda::memory::Buffer<float> output(batch_size * seq_len * hidden_dim);
        input.fill(0.1f);
        output.fill(0.0f);

        EXPECT_THROW(attn.forward_self_attention(input.data(), output.data(), batch_size, seq_len, hidden_dim, stream_), std::exception)
            << "unimplemented single-GPU attention must fail fast, not return as "
               "if it computed something";
        cudaStreamSynchronize(stream_);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);

        // The fail-fast must hold regardless of the scale_outputs knob.
        MultiHeadAttentionConfig c1;
        c1.scale_outputs = true;
        MultiHeadAttentionConfig c2;
        c2.scale_outputs = false;
        MultiHeadAttention attn1(c1), attn2(c2);
        EXPECT_THROW(attn1.forward_self_attention(input.data(), output.data(), batch_size, seq_len, hidden_dim, stream_), std::exception);
        EXPECT_THROW(attn2.forward_self_attention(input.data(), output.data(), batch_size, seq_len, hidden_dim, stream_), std::exception);
    }

    class PositionalEncodingTest : public ::testing::Test {
    protected:
        void SetUp() override {
            cudaGetDevice(&device_);
            cudaStreamCreate(&stream_);
            // This fixture asserts cudaGetLastError()==cudaSuccess after its own
            // async work (e.g. GetEncoding). Drain any stale sticky error left by an
            // earlier test so the assertion only reflects THIS test's operations.
            (void)cudaGetLastError();
        }

        void TearDown() override { cudaStreamDestroy(stream_); }

        int device_ = 0;
        cudaStream_t stream_ = nullptr;
    };

    TEST_F(PositionalEncodingTest, SinusoidalEncoding) {
        PositionalEncodingConfig config;
        config.type = PositionalEncodingType::Sinusoidal;
        config.max_seq_len = 128;
        config.embed_dim = 64;

        PositionalEncoding pos_enc(config);
        EXPECT_EQ(pos_enc.get_type(), PositionalEncodingType::Sinusoidal);
    }

    TEST_F(PositionalEncodingTest, LearnedEncoding) {
        PositionalEncodingConfig config;
        config.type = PositionalEncodingType::Learned;
        config.max_seq_len = 128;
        config.embed_dim = 64;

        PositionalEncoding pos_enc(config);
        EXPECT_EQ(pos_enc.get_type(), PositionalEncodingType::Learned);
    }

    TEST_F(PositionalEncodingTest, SetDropout) {
        PositionalEncodingConfig config;
        config.type = PositionalEncodingType::Sinusoidal;

        PositionalEncoding pos_enc(config);
        // The default comes from the config; the setter must replace it.
        EXPECT_FLOAT_EQ(pos_enc.get_dropout(), 0.0f);

        pos_enc.set_dropout(0.2f);
        EXPECT_FLOAT_EQ(pos_enc.get_dropout(), 0.2f) << "the setter must be observable through the getter; the previous version of "
                                                        "this case called the setter and asserted nothing";
    }

    TEST_F(PositionalEncodingTest, GetEncoding) {
        PositionalEncodingConfig config;
        config.type = PositionalEncodingType::Sinusoidal;
        config.max_seq_len = 16;
        config.embed_dim = 32;

        PositionalEncoding pos_enc(config);

        // get_encoding copies device-to-device into `output`, so it must be a GPU buffer.
        cuda::memory::Buffer<float> encoding(16 * 32);
        pos_enc.get_encoding(encoding.data(), 16, stream_);

        cudaStreamSynchronize(stream_);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    // forward() sized its launch from
    //
    //     const int total = batch_size * seq_len * config_.embed_dim;
    //
    // and validated only that each of the three was positive. The product was never bounded, so it
    // wrapped, and what follows depends on where the wrapped value lands. With the default
    // embed_dim of 512:
    //
    //     batch 2048 x seq 2048 = 2.1e9   -> total = -2147483648, grid negative -> rejected
    //     batch 8192 x seq 1024 = 4.29e9  -> total = 0, grid 0                   -> rejected
    //     batch 100000 x seq 100 = 5.12e9 -> total = 825032704, grid 3222784    -> LAUNCHES
    //
    // The first two surface as "invalid configuration argument" from the launch line, naming no
    // argument. The third is why this case exists: 825032704 is still positive, so the launch
    // succeeds, add_positional_kernel bounds every thread by the same wrapped total, and the tail of
    // the caller's output is silently never written.
    TEST_F(PositionalEncodingTest, ForwardRejectsAnElementCountThatOverflowsInt) {
        PositionalEncodingConfig config;
        config.type = PositionalEncodingType::Sinusoidal;
        config.max_seq_len = 8;
        config.embed_dim = 512;

        PositionalEncoding pos_enc(config);

        // The guard has to fire before anything is touched, so null buffers are the right thing to
        // pass: a dereference would crash the case rather than fail an assertion.
        // 100000 * 100 * 512 wraps to the POSITIVE 825032704 -- the silently-partial case.
        EXPECT_THROW(pos_enc.forward(nullptr, nullptr, 100000, 100, stream_), std::invalid_argument)
            << "a product that wraps to a positive value must not launch a pass that writes part of the output";
        // And the two that wrap to a non-positive extent.
        EXPECT_THROW(pos_enc.forward(nullptr, nullptr, 2048, 2048, stream_), std::invalid_argument);
        EXPECT_THROW(pos_enc.forward(nullptr, nullptr, 8192, 1024, stream_), std::invalid_argument);
        (void)cudaGetLastError();

        // A product that fits still runs, so the guard has not simply disabled forward().
        const int batch = 2;
        const int seq = 8;
        cuda::memory::Buffer<float> input(batch * seq * config.embed_dim);
        cuda::memory::Buffer<float> output(batch * seq * config.embed_dim);
        input.fill(0.5f);
        output.fill(0.0f);
        EXPECT_NO_THROW(pos_enc.forward(input.data(), output.data(), batch, seq, stream_));
        cudaStreamSynchronize(stream_);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    TEST_F(PositionalEncodingTest, Forward) {
        PositionalEncodingConfig config;
        config.type = PositionalEncodingType::Sinusoidal;
        config.max_seq_len = 8;
        config.embed_dim = 16;

        PositionalEncoding pos_enc(config);

        int batch_size = 2;
        int seq_len = 8;
        const int embed_dim = 16;

        // forward() must ADD the per-position encoding to every batch row (it used
        // to overwrite the first row's embeddings with the raw encoding and leave
        // later rows unencoded). Compute the reference from the encoding buffer.
        cuda::memory::Buffer<float> input(batch_size * seq_len * embed_dim);
        cuda::memory::Buffer<float> output(batch_size * seq_len * embed_dim);
        input.fill(0.5f);
        output.fill(0.0f);

        cuda::memory::Buffer<float> h_enc(seq_len * embed_dim);
        pos_enc.get_encoding(h_enc.data(), seq_len, stream_);
        cudaStreamSynchronize(stream_);
        std::vector<float> encoding(seq_len * embed_dim);
        h_enc.copy_to(encoding.data(), seq_len * embed_dim);

        pos_enc.forward(input.data(), output.data(), batch_size, seq_len, stream_);
        cudaStreamSynchronize(stream_);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);

        std::vector<float> h_out(batch_size * seq_len * embed_dim);
        output.copy_to(h_out.data(), h_out.size());
        for (int b = 0; b < batch_size; ++b) {
            for (int p = 0; p < seq_len; ++p) {
                for (int d = 0; d < embed_dim; ++d) {
                    // Every batch row gets input + the same per-position encoding.
                    EXPECT_NEAR(h_out[static_cast<size_t>(b * seq_len + p) * embed_dim + d], 0.5f + encoding[static_cast<size_t>(p) * embed_dim + d], 1e-4f)
                        << "output must equal input + positional encoding at batch " << b << " pos " << p << " dim " << d << " (row " << b << " was previously left unencoded)";
                }
            }
        }
    }

    TEST_F(PositionalEncodingTest, ForwardIdentityWhenNoInputRequired) {
        // Forward over a range that must not resize the encoding below seq_len and
        // must not crash; the add-semantics above already pins the numerics.
        PositionalEncodingConfig config;
        config.type = PositionalEncodingType::Sinusoidal;
        config.max_seq_len = 16;
        config.embed_dim = 8;

        PositionalEncoding pos_enc(config);
        cuda::memory::Buffer<float> input(2 * 4 * 8);
        cuda::memory::Buffer<float> output(2 * 4 * 8);
        input.fill(1.0f);
        output.fill(0.0f);
        pos_enc.forward(input.data(), output.data(), 2, 4, stream_);
        cudaStreamSynchronize(stream_);
        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    }

    // MultiHeadAttention owns three cudaMalloc'd float buffers and cudaFree()s them in its destructor.
    // It used to declare none of the special members, so the compiler generated copy and move: a copy
    // shared all three pointers and whichever object was destroyed second freed memory already gone.
    // std::is_copy_constructible_v<MultiHeadAttention> reported true before this change.
    TEST(MultiHeadAttentionOwnershipTest, CopyAndMoveAreDeleted) {
        EXPECT_FALSE(std::is_copy_constructible_v<cuda::neural::transformer::MultiHeadAttention>) << "a copy would share the three device buffers with the original";
        EXPECT_FALSE(std::is_copy_assignable_v<cuda::neural::transformer::MultiHeadAttention>);
        EXPECT_FALSE(std::is_move_constructible_v<cuda::neural::transformer::MultiHeadAttention>);
    }

    // PositionalEncoding owns d_encoding_buffer_ (cudaMalloc'd) and cudaFree()s it in its destructor.
    // Like MultiHeadAttention it declared no copy or move control, so a copy shared the pointer and the
    // second destructor freed it again.
    TEST(PositionalEncodingOwnershipTest, CopyAndMoveAreDeleted) {
        EXPECT_FALSE(std::is_copy_constructible_v<cuda::neural::transformer::PositionalEncoding>);
        EXPECT_FALSE(std::is_copy_assignable_v<cuda::neural::transformer::PositionalEncoding>);
        EXPECT_FALSE(std::is_move_constructible_v<cuda::neural::transformer::PositionalEncoding>);
    }

    // compute_sinusoidal_encoding frees d_encoding_buffer_ and reallocates. It used to free without
    // nulling the member, then allocate into that same member: a failed cudaMalloc left the member
    // holding a freed address, and the destructor freed it again.
    //
    // The path is reachable through the public API -- both forward() and get_encoding() recompute when
    // asked for a longer sequence than max_seq_len -- so the release-and-replace cycle is exercised here
    // rather than only through private code. A double free on this path is what ASan reports; the
    // assertion here is that the cycle completes and the object is still usable afterwards.
    TEST_F(PositionalEncodingTest, GrowingTheSequenceLengthReplacesTheBuffer) {
        PositionalEncoding encoding(PositionalEncodingConfig {.type = PositionalEncodingType::Sinusoidal, .max_seq_len = 8, .embed_dim = 16, .dropout_rate = 0.0f});

        // get_encoding copies device-to-device, so the destination has to be a device buffer.
        cuda::memory::Buffer<float> out(static_cast<size_t>(64) * 16);

        encoding.get_encoding(out.data(), 16, stream_);
        encoding.get_encoding(out.data(), 32, stream_);
        encoding.get_encoding(out.data(), 64, stream_);
        encoding.get_encoding(out.data(), 16, stream_);  // back below max_seq_len: no recompute

        ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess) << "the release-and-replace cycle must leave a usable buffer";

        // Read one value back: the replaced buffer must hold real encoding data, not garbage.
        std::vector<float> host(static_cast<size_t>(16) * 16);
        ASSERT_EQ(cudaMemcpy(host.data(), out.data(), host.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        for (float v : host) {
            EXPECT_TRUE(std::isfinite(v));
        }
    }

    // compute_sinusoidal_encoding frees the previous buffer and reallocates without clearing the member in
    // between; when the allocation failed, the member kept a freed address and the destructor freed it
    // again. Reaching that needs cudaMalloc to fail on a specific call, which no public API can request --
    // this is what tests/cuda_alloc_injection.h is for.
    TEST_F(PositionalEncodingTest, AFailedReallocationLeavesTheEncodingUsable) {
        PositionalEncoding encoding(PositionalEncodingConfig {.type = PositionalEncodingType::Sinusoidal, .max_seq_len = 8, .embed_dim = 16, .dropout_rate = 0.0f});

        cuda::memory::Buffer<float> out(static_cast<size_t>(64) * 16);

        // Make the next device allocation fail, then ask for a longer sequence so the object tries to
        // grow its buffer. The growth path frees the old buffer first.
        cuda_test::fail_allocation_after(0);
        EXPECT_THROW(encoding.get_encoding(out.data(), 64, stream_), std::exception) << "the reallocation must report the failure rather than hand back a stale buffer";
        cuda_test::stop_failing_allocations();

        // Destroying the object now must not double-free the buffer that was released on the failed path.
        // ASan runs report it directly if it does.
        SUCCEED();
    }

}  // namespace cuda::neural::transformer::test
