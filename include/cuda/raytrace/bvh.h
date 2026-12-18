#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include "cuda/raytrace/primitives.h"

/**
 * @file bvh.h
 * @brief Bounding volume hierarchy build and traversal
 *
 * @par Every pointer in this header is a HOST pointer
 * All functions are host-side and dereference arguments directly on the CPU; passing
 * cudaMalloc'd buffers causes a host SIGSEGV, not a CUDA error.
 */

namespace cuda::raytrace {

    struct BVHNode {
        AABB bounds;

        union {
            struct {
                uint32_t left_child;
                uint32_t right_child;
                uint32_t prim_count;
                uint32_t first_prim;
            } internal;

            struct {
                uint32_t prim_count;
                uint32_t first_prim;
                uint32_t pad1;
                uint32_t pad2;
            } leaf;
        };

        /// Whether this node has no children. Stored explicitly because the union fields
        /// overlap between internal and leaf nodes and cannot distinguish the two.
        bool is_leaf_flag = true;

        __host__ __device__ bool is_leaf() const { return is_leaf_flag; }
    };

    struct BVHBuildOptions {
        int max_prims_per_leaf = 4;
        int min_prims_per_leaf = 1;
        bool use_sah = true;
        int bins = 12;
    };

    /**
     * @brief Build a BVH over the given primitive bounds
     *
     * @param prim_bounds        Host array of num_prims boxes
     * @param num_prims          Number of primitives
     * @param nodes              Host array of max_nodes nodes, written by this call
     * @param prim_indices       Host array of num_prims indices, reordered by this call
     * @param max_nodes          Capacity of @p nodes; the tree throws std::overflow_error
     *                           rather than writing past it
     * @param options            Build options
     * @return Number of nodes the tree occupies
     */
    size_t build_bvh(const AABB* prim_bounds, size_t num_prims, BVHNode* nodes, uint32_t* prim_indices, size_t max_nodes, const BVHBuildOptions& options = BVHBuildOptions {});

    /**
     * @brief Build a BVH over spheres, using each sphere's enclosing box
     *
     * Same host-pointer contract as build_bvh().
     */
    size_t build_bvh_spheres(
        const Sphere* spheres, size_t num_spheres, BVHNode* nodes, uint32_t* prim_indices, size_t max_nodes, const BVHBuildOptions& options = BVHBuildOptions {});

    struct BVHStats {
        uint32_t nodes_visited = 0;
        uint32_t leafs_visited = 0;
        uint32_t prim_tests = 0;
        uint32_t prim_hits = 0;
    };

    struct BVHTraversalResult {
        bool hit;
        float t;
        Vec3 hit_point;
        Vec3 hit_normal;
        uint32_t prim_idx;
        BVHStats stats;
    };

    /**
     * @brief Find the nearest hit for one ray
     *
     * @param ray            Ray to trace
     * @param nodes          Host array produced by build_bvh()
     * @param num_nodes      Node count returned by build_bvh()
     * @param prim_bounds    Host array of the same boxes passed to build_bvh()
     * @param prim_indices   Host index array produced by build_bvh()
     */
    BVHTraversalResult traverse_bvh(const Ray& ray, const BVHNode* nodes, size_t num_nodes, const AABB* prim_bounds, const uint32_t* prim_indices);

    /**
     * @brief Find the nearest hit for one ray against a sphere BVH
     *
     * Host pointers, same contract as traverse_bvh().
     */
    BVHTraversalResult traverse_bvh_spheres(const Ray& ray, const BVHNode* nodes, size_t num_nodes, const Sphere* spheres, const uint32_t* prim_indices);

    int get_leaf_prim_count(const BVHNode& node);

    uint32_t get_leaf_first_prim_index(const BVHNode& node);

    __host__ __device__ bool ray_hits_bounds(const Ray& ray, const AABB& bounds);

    size_t bvh_memory_estimate(size_t num_prims);

}  // namespace cuda::raytrace
