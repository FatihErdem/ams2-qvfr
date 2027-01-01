#include "reflections.h"

#include <d3d11shader.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <atomic>
#include <cmath>
#include <cstring>

#include "common.h"
#include "dxbc.h"

namespace qvfr::lighting::reflections {

namespace {

using Microsoft::WRL::ComPtr;

std::atomic<unsigned> g_patched{0};

bool ContainsToken(const void* code, size_t len, const char* needle) {
    const size_t n = strlen(needle);
    if (len < n) return false;
    const auto* p = static_cast<const char*>(code);
    for (size_t i = 0; i + n <= len; ++i) {
        if (memcmp(p + i, needle, n) == 0) return true;
    }
    return false;
}

bool HasReflectionCube(const void* code, size_t len) {
    ComPtr<ID3D11ShaderReflection> ref;
    if (FAILED(D3DReflect(code, len, IID_PPV_ARGS(ref.GetAddressOf())))) return false;
    D3D11_SHADER_DESC sd{};
    if (FAILED(ref->GetDesc(&sd))) return false;
    for (UINT i = 0; i < sd.BoundResources; ++i) {
        D3D11_SHADER_INPUT_BIND_DESC b{};
        if (FAILED(ref->GetResourceBindingDesc(i, &b)) || b.Type != D3D_SIT_TEXTURE || !b.Name) continue;
        if (b.Dimension != D3D_SRV_DIMENSION_TEXTURECUBE && b.Dimension != D3D_SRV_DIMENSION_TEXTURECUBEARRAY)
            continue;
        if (strcmp(b.Name, "environmentMap_tex") == 0 || strcmp(b.Name, "specularIrradianceEnvMap_tex") == 0)
            return true;
    }
    return false;
}

}  // namespace

bool FilterPixelShader(const void* code, size_t len, float reflectionScale, std::vector<uint8_t>& out) {
    if (!code || len < 32 || std::fabs(reflectionScale - 1.0f) < 1e-3f) return false;
    if (!ContainsToken(code, len, "environmentMap_tex") && !ContainsToken(code, len, "specularIrradianceEnvMap_tex"))
        return false;
    if (!HasReflectionCube(code, len)) return false;

    const float s = 1.6f * reflectionScale;
    const struct {
        float from[4];
        float to[4];
    } kPatterns[] = {
        {{1.6f, 1.6f, 1.6f, 0.0f}, {s, s, s, 0.0f}},
        {{0.0f, 1.6f, 1.6f, 1.6f}, {0.0f, s, s, s}},
        {{1.6f, 1.6f, 1.6f, 1.6f}, {s, s, s, s}},
    };

    const void* curCode = code;
    size_t curLen = len;
    std::vector<uint8_t> bufA, bufB;
    int totalMatches = 0;
    for (const auto& pat : kPatterns) {
        std::vector<uint8_t>& next = (curCode == bufA.data()) ? bufB : bufA;
        next.clear();
        const int n = dxbc::ReplaceImmediate4(curCode, curLen, pat.from, pat.to, next);
        if (n > 0) {
            totalMatches += n;
            curCode = next.data();
            curLen = next.size();
        }
    }
    if (totalMatches <= 0) return false;
    out.assign(static_cast<const uint8_t*>(curCode), static_cast<const uint8_t*>(curCode) + curLen);

    const unsigned count = g_patched.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count == 1) {
        Log("Lighting reflections: calibrated cubemap scale 1.60x -> %.2fx (first shader %zu B, %d match(es))",
            s, len, totalMatches);
    }
    return true;
}

unsigned PatchedCount() { return g_patched.load(std::memory_order_relaxed); }

void ResetStats() { g_patched.store(0, std::memory_order_relaxed); }

}  // namespace qvfr::lighting::reflections
