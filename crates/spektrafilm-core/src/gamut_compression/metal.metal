#include <metal_stdlib>
using namespace metal;

// Mirrors the packed scalar parameter block assembled by try_metal.
struct Cam16Params {
    float count, nL, nH, whiteResponse;
    float minL, maxL, whiteL, scale;
    float chroma[3], light[3];
    float cz, nbb, c1, c2, eccentricity;
    float forward[9], inverse[9];
};

inline float3 transform(constant const float *matrix, float3 v) {
    return float3(dot(float3(matrix[0], matrix[1], matrix[2]), v),
                  dot(float3(matrix[3], matrix[4], matrix[5]), v),
                  dot(float3(matrix[6], matrix[7], matrix[8]), v));
}

inline float reinhard(float d, constant const float *p) {
    if (d <= p[0]) return d;
    float span = p[1] - p[0];
    float x = (d - p[0]) / span;
    // Evaluate the reciprocal form above unity. At the boundary of the
    // gamut the denominator can be 1e-9 and x^power can overflow f32.
    float y = (x > 1.0f)
        ? pow(1.0f + pow(1.0f / x, p[2]), -1.0f / p[2])
        : x * pow(1.0f + pow(x, p[2]), -1.0f / p[2]);
    return p[0] + span * y;
}

inline float chroma_bound(float l, float h, constant Cam16Params &p, device const float *table) {
    uint stride = uint(p.nH);
    float ih = clamp((h + M_PI_F) / (2.0f * M_PI_F), 0.0f, 1.0f) * p.nH;
    uint h0 = uint(ih) % stride;
    uint h1 = (h0 + 1) % stride;
    float il = saturate((l - p.minL) / (p.maxL - p.minL)) * (p.nL - 1.0f);
    uint l0 = min(uint(il), uint(p.nL) - 2);
    table += l0 * stride;
    float low  = mix(table[h0], table[h1], fract(ih));
    float high = mix(table[h0 + stride], table[h1 + stride], fract(ih));
    return max(1.0e-9f, mix(low, high, il - float(l0)));
}

// Same polar CAM16-UCS conversion and achromatic exceptions as compress_scan.
// A finite sentinel requests an f64 repair on the original RGB triplet.
kernel void scan_cam16(device const packed_float3 *src [[buffer(0)]],
                       constant Cam16Params &p [[buffer(1)]],
                       device const float *table [[buffer(2)]],
                       device packed_float3 *dst [[buffer(3)]],
                       uint tid [[thread_position_in_grid]]) {
    if (tid >= uint(p.count)) return;
    const float3 repair = float3(as_type<float>(0x7f7fffffu));
    float3 rgb = src[tid];
    if (!all(isfinite(rgb)) || any(abs(rgb) > 64.0f)) {
        dst[tid] = repair;
        return;
    }
    float3 cone = transform(p.forward, rgb);
    float3 flr = pow(abs(cone), float3(0.42f));
    float3 a = 400.0f * sign(cone) * flr / (27.13f + flr) + 0.1f;
    float2 uv = float2(a.r - 12.0f * a.g / 11.0f + a.b / 11.0f,
                       (a.r + a.g - 2.0f * a.b) / 9.0f);
    float radius = length(uv);
    float ach = (2.0f * a.r + a.g + a.b / 20.0f - 0.305f) * p.nbb;
    float denom = a.r + a.g + 21.0f * a.b / 20.0f;
    if (radius <= 1.0e-7f || ach <= 1.0e-6f || denom <= 1.0e-6f) {
        dst[tid] = repair;
        return;
    }
    float2 direction = uv / radius;
    float factor = p.eccentricity * (dot(float2(cos(2.0f), -sin(2.0f)), direction) + 3.8f);
    float j = 100.0f * pow(ach / p.whiteResponse, p.cz);
    float gain = 1.0f + 100.0f * p.c1;
    float rawL = gain * j / (1.0f + p.c1 * j);
    float l = p.light[2] > 0.0f ? reinhard(rawL / p.whiteL, p.light) * p.whiteL : rawL;
    float m = pow(factor * radius / denom, 0.9f) * sqrt(j / 100.0f) * p.scale;
    // Stable log1p/expm1 for nearly neutral colors.
    float x = p.c2 * m;
    float c = x < 0.001f ? m * (1.0f - x * 0.5f) : log(1.0f + x) / p.c2;
    float bound = chroma_bound(l, atan2(uv.y, uv.x), p, table);
    float mapped = reinhard(c / bound, p.chroma) * bound;
    float next = l / (gain - p.c1 * l);
    if (next <= 0.0f || mapped <= 0.0f) {
        dst[tid] = repair;
        return;
    }

    float y = p.c2 * mapped;
    float intensity = y < 0.001f ? mapped * (1.0f + y * 0.5f) : (exp(y) - 1.0f) / p.c2;
    float chroma = pow(intensity / (p.scale * sqrt(next / 100.0f)), 1.0f / 0.9f);
    float response = l == rawL ? ach : p.whiteResponse * pow(next / 100.0f, 1.0f / p.cz);
    float p2 = response / p.nbb + 0.305f;
    const float p3 = 21.0f / 20.0f;
    float extent = p2 * (2.0f + p3) * (460.0f / 1403.0f)
        / (factor / chroma + (2.0f + p3) * (220.0f / 1403.0f) * direction.x
           + (p3 * 6300.0f - 27.0f) / 1403.0f * direction.y);
    float3 d = (460.0f * p2
        + float3(451.0f, -891.0f, -220.0f) * (extent * direction.x)
        + float3(288.0f, -261.0f, -6300.0f) * (extent * direction.y)) / 1403.0f - 0.1f;
    if (any(abs(d) >= 400.0f)) {
        dst[tid] = repair;
        return;
    }
    float3 base = 27.13f * abs(d) / (400.0f - abs(d));
    dst[tid] = transform(p.inverse, sign(d) * pow(base, float3(1.0f / 0.42f)));
}
