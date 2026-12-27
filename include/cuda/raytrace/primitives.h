#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

namespace cuda::raytrace {

    struct Vec3 {
        float x, y, z;

        __host__ __device__ Vec3()
            : x(0),
              y(0),
              z(0) {}
        __host__ __device__ Vec3(float x, float y, float z)
            : x(x),
              y(y),
              z(z) {}

        __host__ __device__ Vec3 operator+(const Vec3& v) const { return Vec3(x + v.x, y + v.y, z + v.z); }

        __host__ __device__ Vec3 operator-(const Vec3& v) const { return Vec3(x - v.x, y - v.y, z - v.z); }

        __host__ __device__ Vec3 operator*(float s) const { return Vec3(x * s, y * s, z * s); }

        __host__ __device__ float dot(const Vec3& v) const { return x * v.x + y * v.y + z * v.z; }

        __host__ __device__ Vec3 cross(const Vec3& v) const { return Vec3(y * v.z - z * v.y, z * v.x - x * v.z, x * v.y - y * v.x); }

        __host__ __device__ float length() const { return sqrtf(x * x + y * y + z * z); }

        __host__ __device__ Vec3 normalize() const {
            float len = length();
            return (len > 0) ? Vec3(x / len, y / len, z / len) : Vec3(0, 0, 0);
        }
    };

    struct Ray {
        Vec3 origin;
        Vec3 direction;
        float t_min;
        float t_max;

        __host__ __device__ Ray()
            : t_min(0.0f),
              t_max(1e20f) {}

        __host__ __device__ Ray(const Vec3& orig, const Vec3& dir)
            : origin(orig),
              direction(dir.normalize()),
              t_min(0.0f),
              t_max(1e20f) {}

        __host__ __device__ Vec3 point_at(float t) const { return Vec3(origin.x + direction.x * t, origin.y + direction.y * t, origin.z + direction.z * t); }
    };

    struct AABB {
        Vec3 min_point;
        Vec3 max_point;

        __host__ __device__ AABB() {}

        __host__ __device__ AABB(const Vec3& min_p, const Vec3& max_p)
            : min_point(min_p),
              max_point(max_p) {}

        __host__ __device__ AABB(const Vec3& p1, const Vec3& p2, const Vec3& p3) {
            min_point = Vec3(fminf(fminf(p1.x, p2.x), p3.x), fminf(fminf(p1.y, p2.y), p3.y), fminf(fminf(p1.z, p2.z), p3.z));
            max_point = Vec3(fmaxf(fmaxf(p1.x, p2.x), p3.x), fmaxf(fmaxf(p1.y, p2.y), p3.y), fmaxf(fmaxf(p1.z, p2.z), p3.z));
        }

        __host__ __device__ bool contains(const Vec3& p) const {
            return (p.x >= min_point.x && p.x <= max_point.x && p.y >= min_point.y && p.y <= max_point.y && p.z >= min_point.z && p.z <= max_point.z);
        }

        __host__ __device__ Vec3 center() const { return Vec3((min_point.x + max_point.x) * 0.5f, (min_point.y + max_point.y) * 0.5f, (min_point.z + max_point.z) * 0.5f); }

        __host__ __device__ Vec3 extent() const { return Vec3(max_point.x - min_point.x, max_point.y - min_point.y, max_point.z - min_point.z); }

        __host__ __device__ void expand(const Vec3& p) {
            min_point = Vec3(fminf(min_point.x, p.x), fminf(min_point.y, p.y), fminf(min_point.z, p.z));
            max_point = Vec3(fmaxf(max_point.x, p.x), fmaxf(max_point.y, p.y), fmaxf(max_point.z, p.z));
        }

        __host__ __device__ void expand(const AABB& box) {
            expand(box.min_point);
            expand(box.max_point);
        }

        struct BoxHit {
            bool hit;
            float t_near;
            float t_far;
            Vec3 hit_normal;
        };

        __host__ __device__ BoxHit intersect(const Ray& ray) const {
            BoxHit result = {false, 0.0f, 0.0f, Vec3(0, 0, 0)};

            float tmin = ray.t_min;
            float tmax = ray.t_max;

            float inv_dir_x = (ray.direction.x != 0.0f) ? 1.0f / ray.direction.x : 1e30f;
            float inv_dir_y = (ray.direction.y != 0.0f) ? 1.0f / ray.direction.y : 1e30f;
            float inv_dir_z = (ray.direction.z != 0.0f) ? 1.0f / ray.direction.z : 1e30f;

            float t1, t2, tnear, tfar;

            // Track which slab set tmin so the normal matches the entry face.
            int hit_axis = -1;
            float hit_sign = 0.0f;

            t1 = (min_point.x - ray.origin.x) * inv_dir_x;
            t2 = (max_point.x - ray.origin.x) * inv_dir_x;
            tnear = fminf(t1, t2);
            tfar = fmaxf(t1, t2);
            if (tnear > tmin) {
                tmin = tnear;
                hit_axis = 0;
                hit_sign = (t1 < t2) ? -1.0f : 1.0f;
            }
            tmax = fminf(tmax, tfar);
            if (tmin > tmax) {
                return result;
            }

            t1 = (min_point.y - ray.origin.y) * inv_dir_y;
            t2 = (max_point.y - ray.origin.y) * inv_dir_y;
            tnear = fminf(t1, t2);
            tfar = fmaxf(t1, t2);
            if (tnear > tmin) {
                tmin = tnear;
                hit_axis = 1;
                hit_sign = (t1 < t2) ? -1.0f : 1.0f;
            }
            tmax = fminf(tmax, tfar);
            if (tmin > tmax) {
                return result;
            }

            t1 = (min_point.z - ray.origin.z) * inv_dir_z;
            t2 = (max_point.z - ray.origin.z) * inv_dir_z;
            tnear = fminf(t1, t2);
            tfar = fmaxf(t1, t2);
            if (tnear > tmin) {
                tmin = tnear;
                hit_axis = 2;
                hit_sign = (t1 < t2) ? -1.0f : 1.0f;
            }
            tmax = fminf(tmax, tfar);
            if (tmin > tmax) {
                return result;
            }

            if (tmin >= ray.t_min && tmin <= ray.t_max) {
                result.hit = true;
                result.t_near = tmin;
                result.t_far = tmax;

                // hit_axis stays -1 when the ray starts inside the box; no face was crossed,
                // so report no entry normal.
                if (hit_axis == 0) {
                    result.hit_normal = Vec3(hit_sign, 0, 0);
                } else if (hit_axis == 1) {
                    result.hit_normal = Vec3(0, hit_sign, 0);
                } else if (hit_axis == 2) {
                    result.hit_normal = Vec3(0, 0, hit_sign);
                }
            }

            return result;
        }
    };

    struct Sphere {
        Vec3 center;
        float radius;
        float radius_sq;

        __host__ __device__ Sphere()
            : radius(0),
              radius_sq(0) {}

        __host__ __device__ Sphere(const Vec3& c, float r)
            : center(c),
              radius(r),
              radius_sq(r * r) {}

        struct SphereHit {
            bool hit;
            float t_enter;
            float t_exit;
            Vec3 hit_normal;
            bool inside;
        };

        __host__ __device__ SphereHit intersect(const Ray& ray) const {
            SphereHit result = {false, 0.0f, 0.0f, Vec3(0, 0, 0), false};

            Vec3 oc = Vec3(ray.origin.x - center.x, ray.origin.y - center.y, ray.origin.z - center.z);

            float oc_dot_d = oc.dot(ray.direction);
            float c = oc.dot(oc) - radius_sq;
            float discriminant = oc_dot_d * oc_dot_d - c;

            if (discriminant < 0.0f) {
                return result;
            }

            if (ray.t_min > ray.t_max) {
                return result;
            }

            const float sqrt_disc = sqrtf(discriminant);
            const float t_entry_surface = -oc_dot_d - sqrt_disc;
            const float t_exit_surface = -oc_dot_d + sqrt_disc;

            // Intersect the sphere's [t_entry_surface, t_exit_surface] interval with the
            // ray's [t_min, t_max] interval. When the ray interval starts after the entry
            // surface, the nearest surface in range is the exit point and the ray is inside
            // at t_min. A ray starting at the centre still reports t_enter = t_min (0 by
            // default), matching the existing inside-ray convention.
            const float entry = fmaxf(t_entry_surface, ray.t_min);
            const float exit = t_exit_surface;
            if (exit < entry || entry > ray.t_max || exit < ray.t_min) {
                return result;
            }

            const bool starts_inside = t_entry_surface < ray.t_min;
            result.inside = starts_inside;
            result.hit = true;
            result.t_enter = entry;
            result.t_exit = exit;

            const float normal_t = starts_inside ? exit : entry;
            Vec3 hit_pt = ray.point_at(normal_t);
            result.hit_normal = Vec3((hit_pt.x - center.x) / radius, (hit_pt.y - center.y) / radius, (hit_pt.z - center.z) / radius);

            return result;
        }
    };

    struct IntersectionStats {
        int prim_tests;
        int prim_hits;
        int bvh_nodes;

        __host__ __device__ IntersectionStats()
            : prim_tests(0),
              prim_hits(0),
              bvh_nodes(0) {}

        __host__ __device__ void reset() {
            prim_tests = 0;
            prim_hits = 0;
            bvh_nodes = 0;
        }

        __host__ __device__ float hit_rate() const { return (prim_tests > 0) ? static_cast<float>(prim_hits) / static_cast<float>(prim_tests) : 0.0f; }
    };

    /**
     * @brief Test a batch of rays against a batch of boxes
     *
     * For each ray, every box is tested and the nearest hit (smallest t_near) is
     * written to results[ray_index]. A ray that hits nothing gets hit == false.
     *
     * @param rays Device array of num_rays rays
     * @param boxes Device array of num_boxes boxes
     * @param results Device array receiving one BoxHit per ray
     * @param stream Stream used for the launch
     */
    void ray_box_intersect_batch(const Ray* rays, const AABB* boxes, AABB::BoxHit* results, size_t num_rays, size_t num_boxes, cudaStream_t stream = nullptr);

    /**
     * @brief Test a batch of rays against a batch of spheres
     *
     * Same contract as ray_box_intersect_batch, selecting the nearest hit by
     * t_enter and reporting `inside` for rays that start within a sphere.
     */
    void ray_sphere_intersect_batch(const Ray* rays, const Sphere* spheres, Sphere::SphereHit* results, size_t num_rays, size_t num_spheres, cudaStream_t stream = nullptr);

}  // namespace cuda::raytrace
