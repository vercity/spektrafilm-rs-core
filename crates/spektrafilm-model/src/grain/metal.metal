#include <metal_stdlib>
using namespace metal;

// Domain, coordinates, and word order match spektrafilm_math::grain_rng.
// Rejections only advance this particle population's own 128-bit counter.
inline float4 random_block(uint4 c, uint2 key) {
    constexpr uint a = 0xd2511f53u, b = 0xcd9e8d57u;
    for (int r = 0; r < 10; ++r) {
        c = uint4(mulhi(b, c.z) ^ c.y ^ key.x, b * c.z,
                  mulhi(a, c.x) ^ c.w ^ key.y, a * c.x);
        key += uint2(0x9e3779b9u, 0xbb67ae85u);
    }
    // Unlike f64, f32 can round the largest integers to 2^32.
    return min((float4(c) + 0.5f) * 0x1p-32f, 0x1.fffffep-1f);
}

// Stable f32 form of -mean + k log(mean) - log(k!). Near the mean,
// evaluate log(1+q)-q as a series to avoid catastrophic cancellation.
inline float log_mass(float k, float mean) {
    if (k < 10.0f) {
        constexpr float lf[] = {0.f, 0.f, 0.69314718f, 1.79175947f, 3.17805383f,
            4.78749174f, 6.57925121f, 8.52516136f, 10.60460290f, 12.80182748f};
        return -mean + k * log(mean) - lf[uint(k)];
    }
    float z = 1.0f / k, q = (mean - k) * z;
    float remainder = z * (1.f/12.f - z*z * (1.f/360.f - z*z/1260.f));
    float dev = abs(q) < 0.0625f
        ? k*q*q * (-0.5f + q * (1.f/3.f + q * (-0.25f + q * (0.2f - q/6.f))))
        : k - mean + k * log(mean / k);
    return dev - 0.5f * log(6.28318530718f * k) - remainder;
}

inline float poisson(float mean, uint3 pixel, uint2 key) {
    // A bounded loop protects the command buffer. A sentinel on exhaustion
    // invalidates the whole pass so the caller can replay on the CPU.
    if (mean < 10.f) {
        float threshold = exp(-mean), product = 1.f;
        for (uint b = 0; b < 16; ++b) {
            float4 v = random_block(uint4(pixel, b), key);
            for (uint i = 0; i < 4; ++i) {
                product *= v[i];
                if (product <= threshold) return float(4*b+i);
            }
        }
    } else {
        float b = 0.931f + 2.53f * sqrt(mean);
        float a = -0.059f + 0.02483f * b, vr = 0.9277f - 3.6224f / (b-2.f);
        for (uint n = 0; n < 32; ++n) {
            float4 pair = random_block(uint4(pixel, n), key);
            for (uint i = 0; i < 4; i += 2) {
                float u = pair[i] - 0.5f, v = pair[i+1], us = 0.5f - abs(u);
                if (us == 0.f) continue;
                float k = floor((2.f*a/us + b)*u + mean + 0.43f);
                if (us >= 0.07f && v <= vr) return k;
                if (k < 0.f || (us < 0.013f && v > us)) continue;
                float inv_alpha = 1.1239f + 1.1328f/(b-3.4f);
                if (log(v*inv_alpha/(a/(us*us)+b)) <= log_mass(k, mean)) return k;
            }
        }
    }
    return as_type<float>(0x7fc00000u);
}

// Match the right-biased LayerCurves search (including local reversals).
inline float3 levels(device const float4 *rows, uint n, float d) {
    if (d <= rows[0].x) return rows[0].yzw;
    if (d >= rows[n-1].x) return rows[n-1].yzw;
    uint lo = 0, hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) / 2;
        if (d < rows[mid].x) hi = mid; else lo = mid + 1;
    }
    float4 a = rows[lo-1], b = rows[lo];
    float t = b.x == a.x ? 0.f : (d-a.x)/(b.x-a.x);
    return a.yzw + t * (b.yzw - a.yzw);
}

struct Grain {
    uint count, width, pixels, seed;
    uint rows, sublayers;
    float direction, scale;
    // Per dye channel: (minimum, uniformity, 0, 0) and up to three
    // populations (floor, maximum, particles per pixel, particle density).
    float4 channel[12];
};

kernel void gilt_grain(device const float *input [[buffer(0)]],
                       constant Grain &g [[buffer(1)]],
                       device const float4 *rows [[buffer(2)]],
                       device float *out [[buffer(3)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid >= g.count) return;
    uint ch = tid / g.pixels, i = tid % g.pixels;
    uint2 xy = uint2(i % g.width, i / g.width);
    uint2 key = uint2(g.seed, (g.rows ? 0u : 4u) + ch);
    float d = input[3*i + ch];
    if (!isfinite(d)) { out[tid] = d; return; }
    float3 value = g.rows ? levels(rows + g.rows*ch, g.rows, g.direction*d) : float3(d);
    float2 dye = g.channel[4*ch].xy;
    float sum = 0.f;
    for (uint sl = 0; sl < g.sublayers; ++sl) {
        uint layer = g.rows ? sl : 0u;
        float4 pop = g.channel[4*ch + 1 + layer];
        float p = clamp((value[layer] + pop.x) / pop.y, 1e-6f, 1.f - 1e-6f);
        float sat = 1.f - p * dye.y * (1.f - 1e-6f);
        float count = poisson((pop.z / sat) * p, uint3(xy, sl), key);
        sum += count * pop.w * sat;
    }
    out[tid] = sum * g.scale - dye.x;
}
