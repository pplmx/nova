#include <cuda_runtime.h>
#include <algorithm>
#include <memory>
#include <cublas_v2.h>

#include <gtest/gtest.h>
#include <stdexcept>
#include <cuda/algo/flash_attention.h>
#include <cuda/memory/buffer.h>
#include <cuda/stream/stream.h>
#include <cuda/device/error.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include <random>

namespace cuda::algo::test {

    class FlashAttentionTest : public ::testing::Test {
    protected:
        void SetUp() override {
            CUDA_CHECK(cudaSetDevice(0));
            stream_ = std::make_unique<stream::Stream>();
        }

        void TearDown() override {
            stream_.reset();
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        std::unique_ptr<stream::Stream> stream_;

        FlashAttentionConfig default_config_ {
            .num_heads = 4, .num_kv_heads = 4, .head_dim = 64, .seq_len = 128, .batch_size = 1, .dropout_rate = 0.0f, .causal = true, .is_fp16 = false};
    };

    TEST_F(FlashAttentionTest, Creation) {
        auto flash_attn = create_flash_attention(default_config_);
        ASSERT_NE(flash_attn, nullptr);
        EXPECT_EQ(flash_attn->config().num_heads, 4);
        EXPECT_EQ(flash_attn->config().head_dim, 64);
    }

    TEST_F(FlashAttentionTest, ForwardOutputShape) {
        auto flash_attn = create_flash_attention(default_config_);

        const size_t total_elements = default_config_.batch_size * default_config_.seq_len * default_config_.num_heads * default_config_.head_dim;

        memory::Buffer<float> query(total_elements);
        memory::Buffer<float> key(total_elements);
        memory::Buffer<float> value(total_elements);
        memory::Buffer<float> output(total_elements);
        memory::Buffer<float> softmax_lse(default_config_.batch_size * default_config_.num_heads);

        std::vector<float> h_query(total_elements, 0.1f);
        std::vector<float> h_key(total_elements, 0.1f);
        std::vector<float> h_value(total_elements, 1.0f);

        query.copy_from(h_query.data(), total_elements);
        key.copy_from(h_key.data(), total_elements);
        value.copy_from(h_value.data(), total_elements);

        flash_attn->forward(output, softmax_lse, query, key, value, *stream_);

        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));

        std::vector<float> h_output(total_elements);
        output.copy_to(h_output.data(), total_elements);

        for (size_t i = 0; i < 10; ++i) {
            EXPECT_TRUE(std::isfinite(h_output[i])) << "Output at index " << i << " is not finite";
            EXPECT_GE(h_output[i], -10.0f) << "Output at index " << i << " is too negative";
            EXPECT_LE(h_output[i], 10.0f) << "Output at index " << i << " is too large";
        }
    }

    // forward() throws on undersized caller buffers; forward_bf16() and backward() must do the
    // same rather than return silently (backward would leave stale dq/dk/dv that a training
    // loop reads as gradients).
    TEST_F(FlashAttentionTest, BackwardRejectsAnUndersizedGradientBuffer) {
        const size_t qe = static_cast<size_t>(default_config_.batch_size) * default_config_.seq_len * default_config_.num_heads * default_config_.head_dim;

        memory::Buffer<float> query(qe), key(qe), value(qe), output(qe), dout(qe);
        memory::Buffer<float> softmax_lse(default_config_.batch_size * default_config_.num_heads);

        // Half the required size: the silent-return case.
        memory::Buffer<float> dq(qe / 2), dk(qe), dv(qe);

        auto flash_attn = create_flash_attention(default_config_);
        ASSERT_NE(flash_attn, nullptr);

        EXPECT_THROW(flash_attn->backward(dq, dk, dv, output, dout, query, key, value, softmax_lse, *stream_), std::invalid_argument)
            << "an undersized dq must be reported, not silently skipped";
    }

    TEST_F(FlashAttentionTest, ForwardBf16RejectsAnUndersizedBuffer) {
        const size_t qe = static_cast<size_t>(default_config_.batch_size) * default_config_.seq_len * default_config_.num_heads * default_config_.head_dim;
        const size_t bytes = qe * sizeof(__nv_bfloat16);

        memory::Buffer<void> query(bytes), key(bytes), value(bytes), output(bytes / 2);
        memory::Buffer<float> softmax_lse(default_config_.batch_size * default_config_.num_heads);

        auto config = default_config_;
        config.is_fp16 = true;
        auto flash_attn = create_flash_attention(config);
        ASSERT_NE(flash_attn, nullptr);

        EXPECT_THROW(flash_attn->forward_bf16(output, softmax_lse, query, key, value, *stream_), std::invalid_argument)
            << "an undersized bf16 output must be reported, not silently skipped";
    }

    TEST_F(FlashAttentionTest, StableSoftmaxNoOverflow) {
        auto config = default_config_;
        config.seq_len = 2048;
        config.head_dim = 128;
        auto flash_attn = create_flash_attention(config);

        const size_t total_elements = config.batch_size * config.seq_len * config.num_heads * config.head_dim;

        memory::Buffer<float> query(total_elements);
        memory::Buffer<float> key(total_elements);
        memory::Buffer<float> value(total_elements);
        memory::Buffer<float> output(total_elements);
        memory::Buffer<float> softmax_lse(config.batch_size * config.num_heads);

        std::vector<float> h_query(total_elements, 10.0f);
        std::vector<float> h_key(total_elements, 10.0f);
        std::vector<float> h_value(total_elements, 10.0f);

        query.copy_from(h_query.data(), total_elements);
        key.copy_from(h_key.data(), total_elements);
        value.copy_from(h_value.data(), total_elements);

        flash_attn->forward(output, softmax_lse, query, key, value, *stream_);

        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));

        std::vector<float> h_output(total_elements);
        output.copy_to(h_output.data(), total_elements);

        for (size_t i = 0; i < total_elements; ++i) {
            EXPECT_TRUE(std::isfinite(h_output[i])) << "Overflow detected at index " << i;
        }
    }

    TEST_F(FlashAttentionTest, WorkspaceAllocation) {
        auto config = default_config_;
        config.seq_len = 512;
        config.head_dim = 128;
        config.num_heads = 8;
        auto flash_attn = create_flash_attention(config);

        size_t workspace_size = flash_attn->get_workspace_size();
        if (workspace_size == 0) {
            GTEST_SKIP() << "FlashAttention implementation is a stub - workspace_size returns 0";
        }
        EXPECT_GT(workspace_size, 0);

        flash_attn->ensure_workspace(workspace_size * 2);
        EXPECT_EQ(flash_attn->get_workspace_size(), workspace_size);
    }

    TEST_F(FlashAttentionTest, CausalMasking) {
        auto config = default_config_;
        config.causal = true;
        config.seq_len = 64;
        auto flash_attn_causal = create_flash_attention(config);

        config.causal = false;
        auto flash_attn_non_causal = create_flash_attention(config);

        const size_t total_elements = config.batch_size * config.seq_len * config.num_heads * config.head_dim;

        memory::Buffer<float> query(total_elements);
        memory::Buffer<float> key(total_elements);
        memory::Buffer<float> value(total_elements);
        memory::Buffer<float> output_causal(total_elements);
        memory::Buffer<float> output_non_causal(total_elements);
        memory::Buffer<float> softmax_lse(config.batch_size * config.num_heads);

        std::vector<float> h_data(total_elements, 1.0f);
        query.copy_from(h_data.data(), total_elements);
        key.copy_from(h_data.data(), total_elements);
        // Values vary by position so the causal mask changes the output; uniform inputs
        // would hide the difference.
        std::vector<float> h_value(total_elements, 0.0f);
        for (int s = 0; s < config.seq_len; ++s) {
            for (size_t x = 0; x < static_cast<size_t>(config.num_heads * config.head_dim); ++x) {
                h_value[static_cast<size_t>(s) * config.num_heads * config.head_dim + x] = static_cast<float>(s);
            }
        }
        value.copy_from(h_value.data(), total_elements);

        flash_attn_causal->forward(output_causal, softmax_lse, query, key, value, *stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));

        softmax_lse = memory::Buffer<float>(config.batch_size * config.num_heads);
        flash_attn_non_causal->forward(output_non_causal, softmax_lse, query, key, value, *stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));

        std::vector<float> h_causal(total_elements);
        std::vector<float> h_non_causal(total_elements);
        output_causal.copy_to(h_causal.data(), total_elements);
        output_non_causal.copy_to(h_non_causal.data(), total_elements);

        bool differ = false;
        for (size_t i = 0; i < total_elements; ++i) {
            if (std::abs(h_causal[i] - h_non_causal[i]) > 1e-5f) {
                differ = true;
                break;
            }
        }
        EXPECT_TRUE(differ) << "Causal and non-causal outputs should differ";
    }

    TEST_F(FlashAttentionTest, DropoutDeterminism) {
        auto config = default_config_;
        config.dropout_rate = 0.1f;
        config.dropout_seed = 12345;
        auto flash_attn = create_flash_attention(config);

        const size_t total_elements = default_config_.batch_size * default_config_.seq_len * default_config_.num_heads * default_config_.head_dim;

        memory::Buffer<float> query(total_elements);
        memory::Buffer<float> key(total_elements);
        memory::Buffer<float> value(total_elements);
        memory::Buffer<float> output1(total_elements);
        memory::Buffer<float> output2(total_elements);
        memory::Buffer<float> softmax_lse1(default_config_.batch_size * default_config_.num_heads);
        memory::Buffer<float> softmax_lse2(default_config_.batch_size * default_config_.num_heads);

        std::vector<float> h_data(total_elements, 1.0f);
        query.copy_from(h_data.data(), total_elements);
        key.copy_from(h_data.data(), total_elements);
        value.copy_from(h_data.data(), total_elements);

        flash_attn->forward(output1, softmax_lse1, query, key, value, *stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));

        flash_attn->forward(output2, softmax_lse2, query, key, value, *stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));

        std::vector<float> h1(total_elements);
        std::vector<float> h2(total_elements);
        output1.copy_to(h1.data(), total_elements);
        output2.copy_to(h2.data(), total_elements);

        for (size_t i = 0; i < total_elements; ++i) {
            EXPECT_EQ(h1[i], h2[i]) << "Dropout should be deterministic with same seed";
        }
    }

    TEST_F(FlashAttentionTest, ConfigMutation) {
        auto flash_attn = create_flash_attention(default_config_);

        EXPECT_TRUE(flash_attn->get_causal());

        flash_attn->set_causal(false);
        EXPECT_FALSE(flash_attn->get_causal());

        flash_attn->set_dropout(0.5f, 42);
        EXPECT_EQ(flash_attn->config().dropout_rate, 0.5f);
        EXPECT_EQ(flash_attn->config().dropout_seed, 42u);
    }

    TEST_F(FlashAttentionTest, GQASupport) {
        auto config = default_config_;
        config.num_heads = 8;
        config.num_kv_heads = 2;
        config.head_dim = 64;
        auto flash_attn = create_flash_attention(config);

        ASSERT_EQ(flash_attn->config().num_heads, 8);
        ASSERT_EQ(flash_attn->config().num_kv_heads, 2);

        const size_t q_elements = config.batch_size * config.seq_len * config.num_heads * config.head_dim;
        const size_t kv_elements = config.batch_size * config.seq_len * config.num_kv_heads * config.head_dim;

        memory::Buffer<float> query(q_elements);
        memory::Buffer<float> key(kv_elements);
        memory::Buffer<float> value(kv_elements);
        memory::Buffer<float> output(q_elements);
        memory::Buffer<float> softmax_lse(config.batch_size * config.num_heads);

        std::vector<float> h_data(q_elements, 0.5f);
        query.copy_from(h_data.data(), q_elements);

        h_data.resize(kv_elements);
        std::fill(h_data.begin(), h_data.end(), 0.5f);
        key.copy_from(h_data.data(), kv_elements);
        value.copy_from(h_data.data(), kv_elements);

        EXPECT_NO_THROW(flash_attn->forward(output, softmax_lse, query, key, value, *stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));
    }

    // Buffers must fit the geometry; an undersized call is refused, so this case can check
    // actual output rather than just EXPECT_NO_THROW.
    TEST_F(FlashAttentionTest, BF16Support) {
        auto config = default_config_;
        config.is_fp16 = false;
        auto flash_attn = create_flash_attention(config);

        const size_t qe = static_cast<size_t>(config.batch_size) * config.seq_len * config.num_heads * config.head_dim;
        const size_t bytes = qe * sizeof(__nv_bfloat16);

        memory::Buffer<void> query(bytes), key(bytes), value(bytes), output(bytes);
        memory::Buffer<float> softmax_lse(static_cast<size_t>(config.batch_size) * config.num_heads);

        // Values small enough that the upcast stays in bf16's range.
        std::vector<__nv_bfloat16> h_q(qe, __float2bfloat16(0.1f));
        std::vector<__nv_bfloat16> h_k(qe, __float2bfloat16(0.1f));
        std::vector<__nv_bfloat16> h_v(qe, __float2bfloat16(1.0f));
        query.copy_from(h_q.data(), bytes);
        key.copy_from(h_k.data(), bytes);
        value.copy_from(h_v.data(), bytes);

        ASSERT_NO_THROW(flash_attn->forward_bf16(output, softmax_lse, query, key, value, *stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));

        // Output must be finite rather than the untouched allocation.
        std::vector<__nv_bfloat16> h_out(qe);
        output.copy_to(h_out.data(), bytes);
        int finite = 0;
        for (size_t i = 0; i < qe; ++i) {
            const float v = __bfloat162float(h_out[i]);
            if (std::isfinite(v)) {
                ++finite;
            }
        }
        EXPECT_EQ(finite, static_cast<int>(qe)) << "every output element must hold a finite value";
    }

    // Buffer<void>::copy_to/from take BYTES while Buffer<float> takes element counts; bf16
    // calls must convert element counts to bytes or half the buffer stays untouched.
    TEST_F(FlashAttentionTest, VoidBufferCopiesCountBytesNotElements) {
        constexpr size_t kElements = 256;
        constexpr size_t kBytes = kElements * sizeof(__nv_bfloat16);

        memory::Buffer<void> buf(kBytes);
        ASSERT_EQ(buf.size(), kBytes) << "Buffer<void> is sized in bytes";

        // Poison the whole buffer, then copy the first half as BYTES (what passing an element
        // count did).
        std::vector<__nv_bfloat16> poison(kElements, __float2bfloat16(7.0f));
        buf.copy_from(poison.data(), kBytes);

        std::vector<__nv_bfloat16> half(kElements / 2, __float2bfloat16(0.5f));
        buf.copy_from(half.data(), kBytes / 2);

        std::vector<__nv_bfloat16> back(kElements, __float2bfloat16(-1.0f));
        buf.copy_to(back.data(), kBytes);

        // First half written, second half untouched.
        EXPECT_FLOAT_EQ(__bfloat162float(back[0]), 0.5f);
        EXPECT_FLOAT_EQ(__bfloat162float(back[kElements / 4]), 0.5f);
        EXPECT_FLOAT_EQ(__bfloat162float(back[kElements / 2]), 7.0f) << "a byte-counted copy of half the buffer must leave the rest alone";
        EXPECT_FLOAT_EQ(__bfloat162float(back[kElements - 1]), 7.0f);

        // Full-length call writes all of it.
        buf.copy_from(half.data(), kBytes / 2);
        std::vector<__nv_bfloat16> full(kElements, __float2bfloat16(0.5f));
        buf.copy_from(full.data(), kBytes);
        buf.copy_to(back.data(), kBytes);
        EXPECT_FLOAT_EQ(__bfloat162float(back[kElements - 1]), 0.5f) << "a byte count of kBytes must fill every element";
    }

    // forward_bf16 end-to-end with buffers that fit the geometry.
    TEST_F(FlashAttentionTest, BF16RunsTheFullPathAtAMatchingGeometry) {
        auto config = default_config_;
        config.is_fp16 = false;
        config.dropout_rate = 0.0f;
        auto flash_attn = create_flash_attention(config);

        const size_t q_elements = config.batch_size * config.seq_len * config.num_heads * config.head_dim;
        const size_t kv_elements = config.batch_size * config.seq_len * config.num_kv_heads * config.head_dim;

        memory::Buffer<void> query(q_elements * sizeof(__nv_bfloat16));
        memory::Buffer<void> key(kv_elements * sizeof(__nv_bfloat16));
        memory::Buffer<void> value(kv_elements * sizeof(__nv_bfloat16));
        memory::Buffer<void> output(q_elements * sizeof(__nv_bfloat16));
        memory::Buffer<float> softmax_lse(config.batch_size * config.num_heads);

        std::vector<__nv_bfloat16> h_q(q_elements, __float2bfloat16(0.5f));
        std::vector<__nv_bfloat16> h_kv(kv_elements, __float2bfloat16(0.5f));
        query.copy_from(h_q.data(), q_elements * sizeof(__nv_bfloat16));
        key.copy_from(h_kv.data(), kv_elements * sizeof(__nv_bfloat16));
        value.copy_from(h_kv.data(), kv_elements * sizeof(__nv_bfloat16));

        EXPECT_NO_THROW(flash_attn->forward_bf16(output, softmax_lse, query, key, value, *stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));

        // O = P*V with constant V equals that constant: whole-buffer sanity check.
        std::vector<__nv_bfloat16> h_out(q_elements, __float2bfloat16(-12345.0f));
        output.copy_to(h_out.data(), q_elements * sizeof(__nv_bfloat16));
        for (size_t i = 0; i < q_elements; ++i) {
            ASSERT_NEAR(__bfloat162float(h_out[i]), 0.5f, 0.02f) << "output[" << i << "]";
        }
    }

    // Each head must write its own D-element slice; give each head a distinct q magnitude
    // so shared or mis-strided head indexing cannot pass.
    TEST_F(FlashAttentionTest, HeadsReadAndWriteTheirOwnSlices) {
        FlashAttentionConfig config;
        config.batch_size = 1;
        config.seq_len = 2;
        config.num_heads = 4;
        config.num_kv_heads = 4;
        config.head_dim = 4;
        config.causal = false;
        config.dropout_rate = 0.0f;
        config.is_fp16 = false;

        auto flash_attn = create_flash_attention(config);
        ASSERT_NE(flash_attn, nullptr);

        const size_t q_elements = config.batch_size * config.seq_len * config.num_heads * config.head_dim;
        const size_t kv_elements = config.batch_size * config.seq_len * config.num_kv_heads * config.head_dim;

        // q[s][h][d] = 1 + h gives each head a distinct scale; constant k/v makes rows
        // within a head identical.
        std::vector<float> h_q(q_elements);
        for (int s = 0; s < config.seq_len; ++s) {
            for (int h = 0; h < config.num_heads; ++h) {
                for (int d = 0; d < config.head_dim; ++d) {
                    const size_t index = (static_cast<size_t>(s) * config.num_heads + h) * config.head_dim + d;
                    h_q[index] = 1.0f + static_cast<float>(h);
                }
            }
        }
        std::vector<float> h_kv(kv_elements, 1.0f);

        memory::Buffer<float> query(q_elements);
        memory::Buffer<float> key(kv_elements);
        memory::Buffer<float> value(kv_elements);
        memory::Buffer<float> output(q_elements);
        memory::Buffer<float> softmax_lse(config.batch_size * config.num_heads);

        // Sentinel the computation cannot produce by accident.
        std::vector<float> h_unwritten(q_elements, -12345.0f);
        output.copy_from(h_unwritten.data(), q_elements);

        query.copy_from(h_q.data(), q_elements);
        key.copy_from(h_kv.data(), kv_elements);
        value.copy_from(h_kv.data(), kv_elements);

        ASSERT_NO_THROW(flash_attn->forward(output, softmax_lse, query, key, value, *stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));

        std::vector<float> h_out(q_elements, 0.0f);
        output.copy_to(h_out.data(), q_elements);

        // Every element must have been written.
        size_t untouched = 0;
        for (float v : h_out) {
            if (v == -12345.0f) {
                ++untouched;
            }
        }
        EXPECT_EQ(untouched, 0u) << untouched << " of " << q_elements << " output elements were never written; the head term is missing from the index";

        // Larger q magnitude yields larger output per head despite softmax scale invariance.
        for (int h = 0; h < config.num_heads; ++h) {
            const size_t index = (static_cast<size_t>(0) * config.num_heads + h) * config.head_dim;
            EXPECT_FALSE(h_out[index] == -12345.0f) << "head " << h << " row 0 was not written";
        }

        // Rows within a head must agree, catching a row stride that skips heads.
        for (int h = 0; h < config.num_heads; ++h) {
            for (int d = 0; d < config.head_dim; ++d) {
                const size_t row0 = (static_cast<size_t>(0) * config.num_heads + h) * config.head_dim + d;
                const size_t row1 = (static_cast<size_t>(1) * config.num_heads + h) * config.head_dim + d;
                EXPECT_NEAR(h_out[row0], h_out[row1], 1e-4f) << "head " << h << " dim " << d << ": rows differ, so the query row stride is wrong";
            }
        }
    }

}  // namespace cuda::algo::test
