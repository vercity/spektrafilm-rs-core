#include <metal_stdlib>
using namespace metal;
using RGB = packed_float3;

inline float3 hermite(float3 a, float3 b, float3 da, float3 db, float t) {
    return a + t * (da + t * (3*(b-a) - 2*da - db + t*(da + db - 2*(b-a))));
}

kernel void trial_pchip(device const RGB *src [[buffer(0)]],
                        constant float *params [[buffer(1)]],
                        device const RGB *lut [[buffer(2)]],
                        device const RGB *sx [[buffer(3)]],
                        device const RGB *sy [[buffer(4)]],
                        device const RGB *sz [[buffer(5)]],
                        device const RGB *low [[buffer(6)]],
                        device const RGB *high [[buffer(7)]],
                        device RGB *output [[buffer(8)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= uint(params[0])) return;
    float3 lo(params[1],params[2],params[3]), inv(params[4],params[5],params[6]);
    // Clamp for address safety only. Host checks original f64 bounds and
    // replaces every out-of-domain pixel with its exact spectral integral.
    float3 pos = clamp((float3(src[gid])-lo)*inv, 0.f, 32.f);
    uint3 cell = min(uint3(pos), 31u);
    float3 t = pos - float3(cell);
    uint base = (cell.x*33+cell.y)*33+cell.z;
    float3 z[2], dz[2];
    for (uint k=0;k<2;++k) {
        float3 y[2], dy[2], slope[2];
        for (uint j=0;j<2;++j) {
            uint a = base + j*33 + k, b = a+1089;
            y[j] = hermite(lut[a], lut[b], sx[a], sx[b], t.x);
            dy[j] = mix(float3(sy[a]),float3(sy[b]),t.x);
            slope[j] = mix(float3(sz[a]),float3(sz[b]),t.x);
        }
        z[k] = hermite(y[0], y[1], dy[0], dy[1], t.y);
        dz[k] = mix(slope[0], slope[1], t.y);
    }
    uint i = (cell.x*32+cell.y)*32+cell.z;
    output[gid] = clamp(hermite(z[0], z[1], dz[0], dz[1], t.z), float3(low[i]), float3(high[i]));
}
