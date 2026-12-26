#include <gtest/gtest.h>
#include <cuda/distributed/sequence_parallel.h>
#include <cuda/stream/stream.h>
#include <cuda/device/error.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace cuda::distributed::test {

    class SequenceParallelEdgeTest : public ::testing::Test {
    protected:
        void SetUp() override {
            CUDA_CHECK(cudaSetDevice(0));
            stream_ = std::make_unique<stream::Stream>();
        }

        // Single-GPU suite: no cudaDeviceReset() in TearDown — it would destroy the shared
        // NcclContext's communicators and leave later multi-GPU suites with stale handles.
        // stream_.reset() is the cleanup.
        void TearDown() override { stream_.reset(); }

        std::unique_ptr<stream::Stream> stream_;
    };

    TEST_F(SequenceParallelEdgeTest, SingleGPUConfigValidation) {
        SequenceParallelConfig config {.num_model_parallel_gpus = 1, .sequence_parallel_size = 1, .reduce_scatter_output = true, .rank = 0, .world_size = 1, .comm = nullptr};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        EXPECT_TRUE(config.num_model_parallel_gpus >= 1);
        EXPECT_TRUE(config.sequence_parallel_size >= 1);
        EXPECT_EQ(config.rank, 0);
        EXPECT_EQ(config.world_size, 1);
    }

    TEST_F(SequenceParallelEdgeTest, MultiGPUConfigValidation) {
        SequenceParallelConfig config {.num_model_parallel_gpus = 4, .sequence_parallel_size = 4, .reduce_scatter_output = true, .rank = 3, .world_size = 4, .comm = nullptr};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        EXPECT_EQ(config.rank, 3);
        EXPECT_EQ(config.world_size, 4);
        EXPECT_GE(config.num_model_parallel_gpus, 1);
        EXPECT_GE(config.sequence_parallel_size, 1);
    }

    TEST_F(SequenceParallelEdgeTest, GatherKVWithEmptyBuffers) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .comm = nullptr};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        memory::Buffer<float> local_k(0);
        memory::Buffer<float> local_v(0);
        memory::Buffer<float> gathered_k(0);
        memory::Buffer<float> gathered_v(0);

        EXPECT_NO_THROW(sp_attn->gather_kv(gathered_k, gathered_v, local_k, local_v, *stream_));
    }

    TEST_F(SequenceParallelEdgeTest, GatherKVWithLargeBuffers) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .comm = nullptr};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        const size_t large_size = 1024 * 1024;
        memory::Buffer<float> local_k(large_size);
        memory::Buffer<float> local_v(large_size);
        memory::Buffer<float> gathered_k(large_size);
        memory::Buffer<float> gathered_v(large_size);

        std::vector<float> data(large_size, 1.0f);
        local_k.copy_from(data.data(), large_size);
        local_v.copy_from(data.data(), large_size);

        EXPECT_NO_THROW(sp_attn->gather_kv(gathered_k, gathered_v, local_k, local_v, *stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));
    }

    TEST_F(SequenceParallelEdgeTest, ScatterOutputWithEmptyBuffer) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .comm = nullptr};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        memory::Buffer<float> local_output(0);
        memory::Buffer<float> full_output(0);

        EXPECT_NO_THROW(sp_attn->scatter_output(local_output, full_output, *stream_));
    }

    TEST_F(SequenceParallelEdgeTest, ScatterOutputWithReduceScatterDisabled) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .reduce_scatter_output = false, .comm = nullptr};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        const size_t size = 256;
        memory::Buffer<float> local_output(size);
        memory::Buffer<float> full_output(size);

        std::vector<float> data(size, 3.0f);
        full_output.copy_from(data.data(), size);

        EXPECT_NO_THROW(sp_attn->scatter_output(local_output, full_output, *stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));
    }

    TEST_F(SequenceParallelEdgeTest, AllReduceWithEmptyBuffer) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .comm = nullptr};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        memory::Buffer<float> data(0);

        EXPECT_NO_THROW(sp_attn->all_reduce_sequence(data, *stream_));
    }

    TEST_F(SequenceParallelEdgeTest, AllReduceWithLargeBuffer) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .comm = nullptr};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        const size_t size = 1024 * 1024;
        memory::Buffer<float> data(size);

        std::vector<float> init_data(size, 5.0f);
        data.copy_from(init_data.data(), size);

        EXPECT_NO_THROW(sp_attn->all_reduce_sequence(data, *stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));
    }

    TEST_F(SequenceParallelEdgeTest, RingAttentionSingleGPU) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .rank = 0, .world_size = 1, .hidden_dim = 8};

        auto ring_attn = std::make_unique<RingSequenceParallelism>(config);

        memory::Buffer<float> query(128);
        memory::Buffer<float> key(128);
        memory::Buffer<float> value(128);
        memory::Buffer<float> output(128);

        EXPECT_NO_THROW(ring_attn->ring_attention(query, key, value, output, *stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));
    }

    TEST_F(SequenceParallelEdgeTest, RingAttentionWithLargerBuffers) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .rank = 0, .world_size = 1, .hidden_dim = 8};

        auto ring_attn = std::make_unique<RingSequenceParallelism>(config);

        const size_t size = 1024;
        memory::Buffer<float> query(size);
        memory::Buffer<float> key(size);
        memory::Buffer<float> value(size);
        memory::Buffer<float> output(size);

        std::vector<float> data(size, 2.0f);
        query.copy_from(data.data(), size);
        key.copy_from(data.data(), size);
        value.copy_from(data.data(), size);

        EXPECT_NO_THROW(ring_attn->ring_attention(query, key, value, output, *stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));

        std::vector<float> result(size);
        output.copy_to(result.data(), size);
        for (size_t i = 0; i < size; ++i) {
            EXPECT_NEAR(result[i], 2.0f, 1e-4f) << "attention output at index " << i;
        }
    }

    TEST_F(SequenceParallelEdgeTest, RingAttentionSingleGpuMatchesLocalAttention) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .rank = 0, .world_size = 1, .hidden_dim = 2};

        auto ring_attn = std::make_unique<RingSequenceParallelism>(config);

        const std::vector<float> host_q {1.0f, 0.0f, 1.0f, 0.0f};
        const std::vector<float> host_k {1.0f, 0.0f, 0.0f, 1.0f};
        const std::vector<float> host_v {10.0f, 0.0f, 0.0f, 20.0f};
        memory::Buffer<float> query(host_q.size());
        memory::Buffer<float> key(host_k.size());
        memory::Buffer<float> value(host_v.size());
        memory::Buffer<float> output(host_q.size());
        query.copy_from(host_q.data(), host_q.size());
        key.copy_from(host_k.data(), host_k.size());
        value.copy_from(host_v.data(), host_v.size());

        ring_attn->ring_attention(query, key, value, output, *stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));

        std::vector<float> result(host_q.size());
        output.copy_to(result.data(), result.size());
        const float e_scaled = std::exp(1.0f / std::sqrt(2.0f));
        const float weight0 = e_scaled / (e_scaled + 1.0f);
        for (size_t token = 0; token < 2; ++token) {
            EXPECT_NEAR(result[token * 2], 10.0f * weight0, 1e-4f);
            EXPECT_NEAR(result[token * 2 + 1], 20.0f * (1.0f - weight0), 1e-4f);
        }
    }

    TEST_F(SequenceParallelEdgeTest, RingAttentionRejectsInvalidSingleGpuConfigAndAliasing) {
        memory::Buffer<float> query(4), key(4), value(4), output(4);
        const SequenceParallelConfig missing_hidden {.sequence_parallel_size = 1, .rank = 0, .world_size = 1};
        RingSequenceParallelism missing_hidden_ring(missing_hidden);
        EXPECT_THROW(missing_hidden_ring.ring_attention(query, key, value, output, *stream_), std::invalid_argument);

        const SequenceParallelConfig config {.sequence_parallel_size = 1, .rank = 0, .world_size = 1, .hidden_dim = 2};
        RingSequenceParallelism ring(config);
        EXPECT_THROW(ring.ring_attention(query, key, value, query, *stream_), std::invalid_argument);
        EXPECT_THROW(ring.ring_attention(query, key, value, key, *stream_), std::invalid_argument);
    }

    TEST_F(SequenceParallelEdgeTest, ConfigEqualityCheck) {
        SequenceParallelConfig config1 {.num_model_parallel_gpus = 2, .sequence_parallel_size = 2, .reduce_scatter_output = true, .rank = 0, .world_size = 2};

        SequenceParallelConfig config2 {.num_model_parallel_gpus = 2, .sequence_parallel_size = 2, .reduce_scatter_output = true, .rank = 0, .world_size = 2};

        auto sp_attn1 = std::make_unique<SequenceParallelAttention>(config1);
        auto sp_attn2 = std::make_unique<SequenceParallelAttention>(config2);

        EXPECT_EQ(sp_attn1->config().num_model_parallel_gpus, sp_attn2->config().num_model_parallel_gpus);
        EXPECT_EQ(sp_attn1->config().sequence_parallel_size, sp_attn2->config().sequence_parallel_size);
    }

    TEST_F(SequenceParallelEdgeTest, ConfigModificationThroughAccessor) {
        SequenceParallelConfig config {.num_model_parallel_gpus = 2, .sequence_parallel_size = 2, .rank = 1, .world_size = 2};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        auto retrieved = sp_attn->config();
        EXPECT_EQ(retrieved.rank, 1);
        EXPECT_EQ(retrieved.world_size, 2);
        EXPECT_EQ(sp_attn->get_rank(), 1);
        EXPECT_EQ(sp_attn->get_sequence_parallel_size(), 2);
    }

    TEST_F(SequenceParallelEdgeTest, StreamSynchronizationAfterOperations) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .comm = nullptr};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        const size_t size = 512;
        memory::Buffer<float> local_k(size);
        memory::Buffer<float> local_v(size);
        memory::Buffer<float> gathered_k(size);
        memory::Buffer<float> gathered_v(size);

        sp_attn->gather_kv(gathered_k, gathered_v, local_k, local_v, *stream_);

        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));
        SUCCEED();
    }

    TEST_F(SequenceParallelEdgeTest, MultipleGatherOperations) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .comm = nullptr};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        const size_t size = 256;
        for (int i = 0; i < 10; ++i) {
            memory::Buffer<float> local_k(size);
            memory::Buffer<float> local_v(size);
            memory::Buffer<float> gathered_k(size);
            memory::Buffer<float> gathered_v(size);

            EXPECT_NO_THROW(sp_attn->gather_kv(gathered_k, gathered_v, local_k, local_v, *stream_));
        }

        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));
    }

    TEST_F(SequenceParallelEdgeTest, MultipleScatterOperations) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .comm = nullptr};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        const size_t size = 256;
        for (int i = 0; i < 10; ++i) {
            memory::Buffer<float> local_output(size);
            memory::Buffer<float> full_output(size);

            EXPECT_NO_THROW(sp_attn->scatter_output(local_output, full_output, *stream_));
        }

        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));
    }

    TEST_F(SequenceParallelEdgeTest, MultipleAllReduceOperations) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .comm = nullptr};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        const size_t size = 256;
        for (int i = 0; i < 10; ++i) {
            memory::Buffer<float> data(size);
            EXPECT_NO_THROW(sp_attn->all_reduce_sequence(data, *stream_));
        }

        CUDA_CHECK(cudaStreamSynchronize(stream_->get()));
    }

    TEST_F(SequenceParallelEdgeTest, KVBufferSizesMatch) {
        SequenceParallelConfig config {.sequence_parallel_size = 1, .comm = nullptr};

        auto sp_attn = std::make_unique<SequenceParallelAttention>(config);

        const size_t kv_size = 512;
        memory::Buffer<float> local_k(kv_size);
        memory::Buffer<float> local_v(kv_size);
        memory::Buffer<float> gathered_k(kv_size);
        memory::Buffer<float> gathered_v(kv_size);

        sp_attn->gather_kv(gathered_k, gathered_v, local_k, local_v, *stream_);

        EXPECT_EQ(gathered_k.size(), local_k.size());
        EXPECT_EQ(gathered_v.size(), local_v.size());
    }

    TEST_F(SequenceParallelEdgeTest, ReduceScatterOutputFlag) {
        SequenceParallelConfig config_rs {.sequence_parallel_size = 1, .reduce_scatter_output = true, .comm = nullptr};

        SequenceParallelConfig config_no_rs {.sequence_parallel_size = 1, .reduce_scatter_output = false, .comm = nullptr};

        auto sp_attn_rs = std::make_unique<SequenceParallelAttention>(config_rs);
        auto sp_attn_no_rs = std::make_unique<SequenceParallelAttention>(config_no_rs);

        EXPECT_TRUE(sp_attn_rs->config().reduce_scatter_output);
        EXPECT_FALSE(sp_attn_no_rs->config().reduce_scatter_output);
    }

#if !NOVA_NCCL_ENABLED

    TEST_F(SequenceParallelEdgeTest, MultiGpuOperationsFailFastInANoCcclBuild) {
        SequenceParallelConfig config {.num_model_parallel_gpus = 2,
                                       .sequence_parallel_size = 2,
                                       .reduce_scatter_output = true,
                                       .rank = 0,
                                       .world_size = 2,
                                       .comm = reinterpret_cast<void*>(static_cast<uintptr_t>(1)),
                                       .hidden_dim = 8};

        SequenceParallelAttention sp_attn(config);
        RingSequenceParallelism ring_attn(config);
        memory::Buffer<float> local_k(8), local_v(8), gathered_k(16), gathered_v(16);
        memory::Buffer<float> local_out(8), full_out(16), data(8);
        memory::Buffer<float> query(8), key(8), value(8), output(8);

        EXPECT_THROW(sp_attn.gather_kv(gathered_k, gathered_v, local_k, local_v, *stream_), std::runtime_error);
        EXPECT_THROW(sp_attn.scatter_output(local_out, full_out, *stream_), std::runtime_error);
        EXPECT_THROW(sp_attn.all_reduce_sequence(data, *stream_), std::runtime_error);
        EXPECT_THROW(ring_attn.ring_attention(query, key, value, output, *stream_), std::runtime_error);
    }

#endif

    TEST_F(SequenceParallelEdgeTest, SequenceParallelSizeAccessor) {
        SequenceParallelConfig config1 {.sequence_parallel_size = 1};

        SequenceParallelConfig config4 {.sequence_parallel_size = 4};

        auto sp_attn1 = std::make_unique<SequenceParallelAttention>(config1);
        auto sp_attn4 = std::make_unique<SequenceParallelAttention>(config4);

        EXPECT_EQ(sp_attn1->get_sequence_parallel_size(), 1);
        EXPECT_EQ(sp_attn4->get_sequence_parallel_size(), 4);
        EXPECT_FALSE(sp_attn1->has_sequence_parallelism());
        EXPECT_TRUE(sp_attn4->has_sequence_parallelism());
    }

}  // namespace cuda::distributed::test
