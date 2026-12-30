#include "shadows.h"

#include <d3d11_1.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common.h"
#include "constant_reads.h"
#include "draw_probe.h"
#include "dxbc.h"
#include "hooks.h"
#include "tokens.h"

namespace qvfr::shadows {

std::atomic<bool> g_active{false};

namespace {

using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

struct ShadowVar {
    std::string name;
    uint32_t slot = 0;
    uint32_t at = 0;
    uint32_t bytes = 0;
};

struct ShadowPs {
    char sum[40] = "";
    std::vector<uint8_t> bytes;
    std::vector<ShadowVar> vars;
    uint32_t transSlot = 0;
    uint32_t transAt = 0;
    bool hasTrans = false;
    uint32_t matSlot = 0;
    uint32_t matAt = 0;
    uint32_t matBytes = 0;
    bool hasMat = false;
    uint32_t dimSlot = 0;
    uint32_t dimAt = 0;
    bool hasDim = false;
    bool dumpedAsm = false;
};

struct LightPsInfo {
    char sum[40] = "";
    std::vector<uint8_t> bytes;
    bool hasSpot = false;
    bool unshadowedSpot = false;
    bool hasBlinnSpec = false;
    bool dumpedAsm = false;
    ComPtr<ID3D11PixelShader> cockpitTwin;
    bool twinFailed = false;
};

struct PassBucket {
    ID3D11Resource* dsvRes = nullptr;
    ID3D11Resource* rtvRes = nullptr;
    D3D11_TEXTURE2D_DESC dsvDesc{};
    D3D11_TEXTURE2D_DESC rtvDesc{};
    bool hasDsv = false;
    bool hasRtv = false;
    D3D11_VIEWPORT vp{};
    UINT draws = 0;
};

struct Phase2Bucket {
    ID3D11PixelShader* ps = nullptr;
    UINT draws = 0;
    UINT totalCount = 0;
    UINT maxCount = 0;
};

std::mutex g_m;
std::unordered_map<ID3D11PixelShader*, std::shared_ptr<ShadowPs>> g_ps;
std::unordered_map<ID3D11PixelShader*, std::shared_ptr<LightPsInfo>> g_allPs;
std::vector<Phase2Bucket> g_p2Buckets;

std::atomic<bool> g_probing{false};
std::atomic<bool> g_enabled{false};
bool g_toggleOn = true;  // live Right Ctrl + F8 A/B toggle
bool g_toggleWasDown = false;
uint64_t g_frameNo = 0;

int g_framesLeft = 0;
int g_frameIdx = 0;
bool g_keyWasDown = false;
bool g_inShadowFinish = false;
bool g_inPhase2 = false;
int g_phase2Group = -1;
bool g_phase2LoggedThisFrame = false;

// Active per-pass experiment state (render thread only)
bool g_farSkipThisFrame = false;
bool g_farCacheValid = false;
bool g_farMatValid = false;
bool g_farMatSavedThisFrame = false;
ComPtr<ID3D11Resource> g_shadowAtlas;
ComPtr<ID3D11DepthStencilView> g_shadowAtlasDsv;
D3D11_TEXTURE2D_DESC g_shadowAtlasDesc{};
ComPtr<ID3D11Texture2D> g_farCache;
ComPtr<ID3D11ShaderResourceView> g_farCacheSrv;
ComPtr<ID3D11VertexShader> g_depthBlitVs;
ComPtr<ID3D11PixelShader> g_depthBlitPs;
ComPtr<ID3D11DepthStencilState> g_depthBlitDss;
ComPtr<ID3D11RasterizerState> g_depthBlitRs;
ID3D11Device* g_farCacheDev = nullptr;

int g_p2UnshadowedCount = 0;

// Restore state for BeforeDraw -> AfterDraw
bool g_restoreCb = false;
UINT g_origCbSlot = 0;
ComPtr<ID3D11Buffer> g_origCb;
UINT g_origCbFirst = 0, g_origCbNum = 0;
bool g_restorePs = false;
ComPtr<ID3D11PixelShader> g_origPs;

// GPU-side CB override for cShadowTransitions & cached far cascade matrices (zero CPU readback / zero stall).
// Partial CopySubresourceRegion goes into non-CB g_scratchBuf, then whole-buffer CopyResource into g_mainLightCb.
ComPtr<ID3D11Buffer> g_mainLightCb;
ComPtr<ID3D11Buffer> g_scratchBuf;
UINT g_mainLightCbBytes = 0;
ComPtr<ID3D11Buffer> g_transCb;
ComPtr<ID3D11Buffer> g_farMatCb;  // 128 bytes: cShadowMatrices[2] + cShadowMatrices[3]
ComPtr<ID3D11Buffer> g_dimCb;     // 8 bytes: (1/upscaledW, 1/upscaledH) for cShadowMapDim.zw
ID3D11Device* g_cbDev = nullptr;
bool g_loggedFilter = false, g_loggedFar = false, g_loggedCap = false, g_loggedCockpit = false;

using CreateTex2DFn = HRESULT(STDMETHODCALLTYPE*)(ID3D11Device*, const D3D11_TEXTURE2D_DESC*,
                                                  const D3D11_SUBRESOURCE_DATA*, ID3D11Texture2D**);
CreateTex2DFn o_createTex2D = nullptr;
bool g_texHookInstalled = false;
std::atomic<ID3D11Texture2D*> g_upscaledAtlas{nullptr};
std::atomic<UINT> g_upscaledW{0}, g_upscaledH{0};

int EffectiveResScale() {
    const Config& c = Cfg();
    return c.shadowResScale == 0 ? (c.dlaa ? 1 : 2) : c.shadowResScale;
}

HRESULT STDMETHODCALLTYPE D_CreateTexture2D(ID3D11Device* dev, const D3D11_TEXTURE2D_DESC* desc,
                                            const D3D11_SUBRESOURCE_DATA* init, ID3D11Texture2D** out) {
    if (desc && !init && EffectiveResScale() == 2 &&
        desc->Format == DXGI_FORMAT_R32_TYPELESS &&
        (desc->BindFlags & (D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE)) ==
            (D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE) &&
        desc->ArraySize == 1 && desc->MipLevels == 1 && desc->SampleDesc.Count == 1 &&
        desc->Width >= 1024 && desc->Width <= 2048 && desc->Height == desc->Width * 4) {
        D3D11_TEXTURE2D_DESC scaled = *desc;
        scaled.Width *= 2;
        scaled.Height *= 2;
        const HRESULT hr = o_createTex2D(dev, &scaled, nullptr, out);
        if (SUCCEEDED(hr) && out && *out) {
            g_upscaledW.store(scaled.Width, std::memory_order_relaxed);
            g_upscaledH.store(scaled.Height, std::memory_order_relaxed);
            g_upscaledAtlas.store(*out, std::memory_order_release);
            Log("Shadows: shadow_res_scale=2 upscaled shadow atlas %ux%u -> %ux%u (%p)",
                desc->Width, desc->Height, scaled.Width, scaled.Height, (void*)*out);
        }
        return hr;
    }
    return o_createTex2D(dev, desc, init, out);
}

void InstallTexHookOnDevice(ID3D11Device* dev) {
    if (g_texHookInstalled || !dev) return;
    g_texHookInstalled = true;
    void** dv = *(void***)dev;
    if (hooks::CreateAt(dv[5], (void*)D_CreateTexture2D, (void**)&o_createTex2D, "CreateTexture2D (shadows)")) {
        Log("Shadows: CreateTexture2D hook installed (shadow_res_scale=%d, effective=%dx, dlaa=%d)",
            Cfg().shadowResScale, EffectiveResScale(), (int)Cfg().dlaa);
    } else {
        Log("Shadows: WARNING: failed to hook ID3D11Device::CreateTexture2D for shadow_res_scale");
    }
}

void EnsureTexHook(ID3D11DeviceContext* imm) {
    if (g_texHookInstalled || !imm) return;
    ComPtr<ID3D11Device> dev;
    imm->GetDevice(&dev);
    InstallTexHookOnDevice(dev.Get());
}

std::vector<PassBucket> g_buckets;
LARGE_INTEGER g_freq{};
LARGE_INTEGER g_shadowT0{};
double g_shadowCpuSumMs = 0.0;
int g_shadowCpuCount = 0;

ComPtr<ID3D11Buffer> g_stage;
UINT g_stageBytes = 0;
ID3D11Device* g_stageDev = nullptr;

bool IsShadowVarName(const std::string& n) {
    return n == "cShadowMatrix" || n == "cShadowMatrices" || n == "cShadowViewMatrix" ||
           n == "cShadowMapDim" || n == "cShadowTransitions" || n == "cShadowParamsA" ||
           n == "cFrustumDepth" || n.find("Shadow") != std::string::npos ||
           n.find("shadow") != std::string::npos;
}

bool DescOfRes(ID3D11Resource* r, D3D11_TEXTURE2D_DESC& out) {
    if (!r) return false;
    ComPtr<ID3D11Texture2D> t;
    if (FAILED(r->QueryInterface(IID_PPV_ARGS(&t))) || !t) return false;
    t->GetDesc(&out);
    return true;
}

bool EnsureStaging(ID3D11Device* dev, UINT bytes) {
    if (g_stage && g_stageDev == dev && g_stageBytes >= bytes) return true;
    g_stage.Reset();
    g_stageDev = dev;
    g_stageBytes = 0;
    D3D11_BUFFER_DESC d{};
    d.ByteWidth = std::max(bytes, 4096u);
    d.Usage = D3D11_USAGE_STAGING;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(dev->CreateBuffer(&d, nullptr, &g_stage))) return false;
    g_stageBytes = d.ByteWidth;
    return true;
}

bool EnsureFilterCbs(ID3D11Device* dev, UINT cbBytes) {
    const UINT aligned = (cbBytes + 15u) & ~15u;
    if (!g_transCb || g_cbDev != dev) {
        g_transCb.Reset();
        g_farMatCb.Reset();
        g_mainLightCb.Reset();
        g_scratchBuf.Reset();
        g_mainLightCbBytes = 0;
        g_farMatValid = false;
        g_cbDev = dev;
        // Smooth 3x3 PCF radii across all 4 cascades (vanilla was 2.447, 0.072, 0.0053, 0.000885).
        const float radii[4] = {1.00f, 0.90f, 0.80f, 0.70f};
        D3D11_BUFFER_DESC td{};
        td.ByteWidth = 16;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA init{radii, 0, 0};
        if (FAILED(dev->CreateBuffer(&td, &init, &g_transCb))) return false;

        D3D11_BUFFER_DESC fd{};
        fd.ByteWidth = 128;  // 2 x float4x4 (cShadowMatrices[2..3])
        fd.Usage = D3D11_USAGE_DEFAULT;
        fd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(dev->CreateBuffer(&fd, nullptr, &g_farMatCb))) return false;

        g_dimCb.Reset();
        const UINT uw = g_upscaledW.load(std::memory_order_relaxed);
        const UINT uh = g_upscaledH.load(std::memory_order_relaxed);
        const float invDim[4] = {uw ? 1.0f / (float)uw : 1.0f / 4096.0f,
                                 uh ? 1.0f / (float)uh : 1.0f / 16384.0f, 0.0f, 0.0f};
        D3D11_BUFFER_DESC dd{};
        dd.ByteWidth = 16;
        dd.Usage = D3D11_USAGE_DEFAULT;
        dd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA dinit{invDim, 0, 0};
        if (FAILED(dev->CreateBuffer(&dd, &dinit, &g_dimCb))) return false;
    }
    if (!g_mainLightCb || !g_scratchBuf || g_mainLightCbBytes < aligned) {
        g_mainLightCb.Reset();
        g_scratchBuf.Reset();
        const UINT sz = std::max(aligned, 512u);
        D3D11_BUFFER_DESC md{};
        md.ByteWidth = sz;
        md.Usage = D3D11_USAGE_DEFAULT;
        md.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        if (FAILED(dev->CreateBuffer(&md, nullptr, &g_mainLightCb))) return false;
        md.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        if (FAILED(dev->CreateBuffer(&md, nullptr, &g_scratchBuf))) return false;
        g_mainLightCbBytes = sz;
    }
    return true;
}

bool EnsureFarCache(ID3D11Device* dev, const D3D11_TEXTURE2D_DESC& atlas) {
    if (atlas.Height < 4096 || (atlas.Height & 1)) return false;
    if (g_farCache && g_farCacheSrv && g_depthBlitVs && g_depthBlitPs && g_farCacheDev == dev) {
        D3D11_TEXTURE2D_DESC cd{};
        g_farCache->GetDesc(&cd);
        if (cd.Width == atlas.Width && cd.Height == atlas.Height && cd.Format == atlas.Format) return true;
    }
    g_farCache.Reset();
    g_farCacheSrv.Reset();
    g_depthBlitVs.Reset();
    g_depthBlitPs.Reset();
    g_depthBlitDss.Reset();
    g_depthBlitRs.Reset();
    g_farCacheValid = false;
    g_farCacheDev = dev;

    // Full-size cache texture so CopyResource from the depth-stencil atlas is 100% D3D11-valid.
    D3D11_TEXTURE2D_DESC d{};
    d.Width = atlas.Width;
    d.Height = atlas.Height;
    d.MipLevels = 1;
    d.ArraySize = 1;
    d.Format = atlas.Format;
    d.SampleDesc = atlas.SampleDesc;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(dev->CreateTexture2D(&d, nullptr, &g_farCache))) return false;

    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = (atlas.Format == DXGI_FORMAT_R32_TYPELESS)   ? DXGI_FORMAT_R32_FLOAT
                : (atlas.Format == DXGI_FORMAT_R16_TYPELESS) ? DXGI_FORMAT_R16_UNORM
                                                             : DXGI_FORMAT_R32_FLOAT;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sd.Texture2D.MipLevels = 1;
    if (FAILED(dev->CreateShaderResourceView(g_farCache.Get(), &sd, &g_farCacheSrv))) return false;

    static const char kVs[] =
        "float4 main(uint id : SV_VertexID) : SV_Position {\n"
        "  float2 p = float2((id << 1) & 2, id & 2);\n"
        "  return float4(p * float2(2, -2) + float2(-1, 1), 0, 1);\n"
        "}\n";
    static const char kPs[] =
        "Texture2D<float> src : register(t0);\n"
        "float main(float4 pos : SV_Position) : SV_Depth {\n"
        "  return src.Load(int3((int)pos.x, (int)pos.y, 0));\n"
        "}\n";
    ComPtr<ID3DBlob> vb, pb;
    if (FAILED(D3DCompile(kVs, sizeof(kVs) - 1, nullptr, nullptr, nullptr, "main", "vs_5_0", 0, 0, &vb, nullptr)))
        return false;
    if (FAILED(D3DCompile(kPs, sizeof(kPs) - 1, nullptr, nullptr, nullptr, "main", "ps_5_0", 0, 0, &pb, nullptr)))
        return false;
    if (FAILED(dev->CreateVertexShader(vb->GetBufferPointer(), vb->GetBufferSize(), nullptr, &g_depthBlitVs)))
        return false;
    if (FAILED(dev->CreatePixelShader(pb->GetBufferPointer(), pb->GetBufferSize(), nullptr, &g_depthBlitPs)))
        return false;

    D3D11_DEPTH_STENCIL_DESC dsd{};
    dsd.DepthEnable = TRUE;
    dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    dsd.DepthFunc = D3D11_COMPARISON_ALWAYS;
    if (FAILED(dev->CreateDepthStencilState(&dsd, &g_depthBlitDss))) return false;

    D3D11_RASTERIZER_DESC rsd{};
    rsd.FillMode = D3D11_FILL_SOLID;
    rsd.CullMode = D3D11_CULL_NONE;
    rsd.DepthClipEnable = FALSE;
    if (FAILED(dev->CreateRasterizerState(&rsd, &g_depthBlitRs))) return false;
    return true;
}

// Restores only the bottom half (Cascades 2 & 3, y = H/2..H) of the depth-stencil atlas via a 1-triangle SV_Depth blit.
void RestoreFarHalf(ID3D11DeviceContext* c, ID3D11DepthStencilView* dsv, UINT w, UINT h) {
    ComPtr<ID3D11InputLayout> il;
    D3D11_PRIMITIVE_TOPOLOGY topo = D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> ps;
    ComPtr<ID3D11GeometryShader> gs;
    ComPtr<ID3D11HullShader> hs;
    ComPtr<ID3D11DomainShader> ds;
    ComPtr<ID3D11ShaderResourceView> srv0;
    ComPtr<ID3D11DepthStencilState> dss;
    UINT stencilRef = 0;
    ComPtr<ID3D11RasterizerState> rs;
    ComPtr<ID3D11RenderTargetView> rtv0;
    ComPtr<ID3D11DepthStencilView> oldDsv;
    D3D11_VIEWPORT oldVps[D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE]{};
    UINT oldNvp = D3D11_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE;

    c->IAGetInputLayout(&il);
    c->IAGetPrimitiveTopology(&topo);
    c->VSGetShader(&vs, nullptr, nullptr);
    c->PSGetShader(&ps, nullptr, nullptr);
    c->GSGetShader(&gs, nullptr, nullptr);
    c->HSGetShader(&hs, nullptr, nullptr);
    c->DSGetShader(&ds, nullptr, nullptr);
    c->PSGetShaderResources(0, 1, &srv0);
    c->OMGetDepthStencilState(&dss, &stencilRef);
    c->RSGetState(&rs);
    c->OMGetRenderTargets(1, &rtv0, &oldDsv);
    c->RSGetViewports(&oldNvp, oldVps);

    const D3D11_VIEWPORT vp{0.0f, (float)(h / 2), (float)w, (float)(h / 2), 0.0f, 1.0f};
    ID3D11ShaderResourceView* src = g_farCacheSrv.Get();
    c->IASetInputLayout(nullptr);
    c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c->VSSetShader(g_depthBlitVs.Get(), nullptr, 0);
    c->PSSetShader(g_depthBlitPs.Get(), nullptr, 0);
    c->GSSetShader(nullptr, nullptr, 0);
    c->HSSetShader(nullptr, nullptr, 0);
    c->DSSetShader(nullptr, nullptr, 0);
    c->PSSetShaderResources(0, 1, &src);
    c->OMSetDepthStencilState(g_depthBlitDss.Get(), 0);
    c->RSSetState(g_depthBlitRs.Get());
    c->OMSetRenderTargets(0, nullptr, dsv);
    c->RSSetViewports(1, &vp);
    c->Draw(3, 0);

    ID3D11ShaderResourceView* oldSrv = srv0.Get();
    ID3D11RenderTargetView* oldRtv = rtv0.Get();
    c->OMSetRenderTargets(oldRtv ? 1u : 0u, oldRtv ? &oldRtv : nullptr, oldDsv.Get());
    c->RSSetViewports(oldNvp, oldVps);
    c->RSSetState(rs.Get());
    c->OMSetDepthStencilState(dss.Get(), stencilRef);
    c->PSSetShaderResources(0, 1, &oldSrv);
    c->VSSetShader(vs.Get(), nullptr, 0);
    c->PSSetShader(ps.Get(), nullptr, 0);
    c->GSSetShader(gs.Get(), nullptr, 0);
    c->HSSetShader(hs.Get(), nullptr, 0);
    c->DSSetShader(ds.Get(), nullptr, 0);
    c->IASetInputLayout(il.Get());
    c->IASetPrimitiveTopology(topo);
}

// Patches unshadowed spotlight PS (6c39efdd, 0e837f1f, 9b8138a3) to smoothly fade out both diffuse (o0.xyz) and
// specular (o1.xyz) inside the cockpit (view-space depth 0.8m -> 1.5m), stopping 101 unshadowed rear headlights from
// bleeding through the rear bulkhead/seat while keeping the 4 shadowed headlights and all track lighting (>1.5m) 100%.
ID3D11PixelShader* GetCockpitTwin(ID3D11Device* dev, LightPsInfo& info) {
    if (info.cockpitTwin) return info.cockpitTwin.Get();
    if (info.twinFailed || info.bytes.empty()) return nullptr;
    std::vector<dxbc::Chunk> chunks;
    if (!dxbc::Parse(info.bytes.data(), info.bytes.size(), chunks, nullptr)) {
        info.twinFailed = true;
        return nullptr;
    }
    dxbc::Chunk* shex = dxbc::Find(chunks, dxbc::FourCC('S', 'H', 'E', 'X'));
    if (!shex) shex = dxbc::Find(chunks, dxbc::FourCC('S', 'H', 'D', 'R'));
    if (!shex || shex->data.size() < 8 || (shex->data.size() & 3)) {
        info.twinFailed = true;
        return nullptr;
    }
    using namespace dxbc::tokens;
    const size_t nTok = shex->data.size() / 4;
    std::vector<uint32_t> in(nTok);
    memcpy(in.data(), shex->data.data(), shex->data.size());

    // Find dcl_temps count so we can allocate one fresh temp register rT.
    uint32_t tempCount = 0;
    size_t dclTempsAt = 0;
    for (size_t i = 2; i < nTok;) {
        const uint32_t len = InstrLength(in.data() + i, nTok - i);
        if (!len || i + len > nTok) {
            info.twinFailed = true;
            return nullptr;
        }
        if (Opcode(in[i]) == kOpDclTemps && len >= 2) {
            tempCount = in[i + 1];
            dclTempsAt = i;
            break;
        }
        i += len;
    }
    if (!dclTempsAt || tempCount >= 31) {
        info.twinFailed = true;
        return nullptr;
    }
    const uint32_t rT = tempCount;
    const auto fbits = [](float f) {
        uint32_t u = 0;
        memcpy(&u, &f, 4);
        return u;
    };

    // Rebuild instruction stream:
    //  1) Bump dcl_temps to tempCount + 1
    //  2) Emit `mov rT.x, l(1.0)` right before the first non-declaration instruction
    //  3) Right after `div rD.c, ..., v2.w`, emit `mad_sat rT.x, |rD.c|, l(1/0.7), l(-0.8/0.7)`
    //  4) Replace `mov o0.xyz, rS` / `mov o1.xyz, rS` with `mul oN.xyz, rS, rT.xxxx`
    std::vector<uint32_t> out;
    out.reserve(nTok + 32);
    out.push_back(in[0]);
    out.push_back(0);  // patched with final token count below
    bool initEmitted = false;
    bool depthCaptured = false;
    int outputsScaled = 0;

    for (size_t i = 2; i < nTok;) {
        const uint32_t len = InstrLength(in.data() + i, nTok - i);
        if (!len || i + len > nTok) {
            info.twinFailed = true;
            return nullptr;
        }
        const uint32_t op = Opcode(in[i]);
        if (i == dclTempsAt) {
            out.push_back(in[i]);
            out.push_back(tempCount + 1);
            i += len;
            continue;
        }
        if (!initEmitted && !IsDeclaration(op)) {
            initEmitted = true;
            // mov rT.x, l(1.0f)
            out.push_back(kOpMov | (5u << 24));
            out.push_back(Dst(kOperandTemp, 1u));
            out.push_back(rT);
            out.push_back(kSrcImm1);
            out.push_back(kFloatOne);
        }

        // Check for `mov o0.xyz, rS` or `mov o1.xyz, rS` (5 tokens: op, dstTok, dstIdx, srcTok, srcIdx)
        if (op == kOpMov && len == 5) {
            const uint32_t dTok = in[i + 1], dIdx = in[i + 2];
            const uint32_t sTok = in[i + 3], sIdx = in[i + 4];
            const uint32_t dType = (dTok >> 12) & 0xFF;
            const uint32_t dMask = (dTok >> 4) & 0xF;
            const uint32_t sType = (sTok >> 12) & 0xFF;
            if (dType == 2u /*kOperandOutput*/ && (dIdx == 0 || dIdx == 1) && dMask == 0x7u &&
                sType == kOperandTemp && !(sTok & 0x80000000u)) {
                // mul o{dIdx}.xyz, r{sIdx}.swz, rT.xxxx
                out.push_back(kOpMul | (7u << 24));
                out.push_back(dTok);
                out.push_back(dIdx);
                out.push_back(sTok);
                out.push_back(sIdx);
                out.push_back(Src(kOperandTemp, Swz(0, 0, 0, 0)));
                out.push_back(rT);
                ++outputsScaled;
                i += len;
                continue;
            }
        }

        // Copy original instruction
        out.insert(out.end(), in.begin() + (ptrdiff_t)i, in.begin() + (ptrdiff_t)(i + len));

        // Check for `div rD.c, rA.a, v2.w` (7 tokens: op, dstTok, dstIdx, s0Tok, s0Idx, s1Tok, s1Idx)
        if (!depthCaptured && op == kOpDiv && len == 7) {
            const uint32_t dTok = in[i + 1], dIdx = in[i + 2];
            const uint32_t s1Tok = in[i + 5], s1Idx = in[i + 6];
            const uint32_t dType = (dTok >> 12) & 0xFF;
            const uint32_t dMask = (dTok >> 4) & 0xF;
            const uint32_t s1Type = (s1Tok >> 12) & 0xFF;
            const uint32_t s1Mode = (s1Tok >> 2) & 0x3;
            const uint32_t s1Comp = (s1Mode == 2u) ? ((s1Tok >> 4) & 0x3) : ((s1Tok >> 4) & 0x3);
            if (dType == kOperandTemp && s1Type == kOperandInput && s1Idx == 2u && s1Comp == 3u &&
                (dMask == 1u || dMask == 2u || dMask == 4u || dMask == 8u)) {
                const uint32_t comp = dMask == 1u ? 0u : dMask == 2u ? 1u : dMask == 4u ? 2u : 3u;
                // mul rT.x, rD.comp, v2.z  -> exact view-space Z in meters
                out.push_back(kOpMul | (7u << 24));
                out.push_back(Dst(kOperandTemp, 1u));
                out.push_back(rT);
                out.push_back(Select1(kOperandTemp, comp));
                out.push_back(dIdx);
                out.push_back(Select1(kOperandInput, 2u));  // v2.z
                out.push_back(2u);
                // mad_sat rT.x, |rT.x|, l(1.0 / 0.6), l(-1.2 / 0.6) -> 0 at <=1.2m (wheel/dash/pedals), 1 at >=1.8m
                constexpr uint32_t kSat = 1u << 13;
                constexpr uint32_t kOpMax = 0x34u;
                constexpr uint32_t kSrcCbY = 2u | (2u << 2) | (1u << 4) | (8u << 12) | (2u << 20);  // cb#[#].y
                out.push_back(kOpMad | kSat | (10u << 24));
                out.push_back(Dst(kOperandTemp, 1u));
                out.push_back(rT);
                out.push_back(Select1(kOperandTemp, 0u) | 0x80000000u);  // extended operand follows
                out.push_back(0x81u);  // D3D10_SB_OPERAND_MODIFIER_ABS
                out.push_back(rT);
                out.push_back(kSrcImm1);
                out.push_back(fbits(1.0f / 0.6f));
                out.push_back(kSrcImm1);
                out.push_back(fbits(-1.5f / 0.6f));
                // True world-space height of light above camera (head-pitch/roll/yaw invariant!):
                // worldDeltaY = lightViewPos.x * viewI[0].y + lightViewPos.y * viewI[1].y + lightViewPos.z * viewI[2].y
                // (COMMON_BUFFER2 = cb12, row_major viewI = cb12[4..7])
                constexpr uint32_t kSrcCbZ = 2u | (2u << 2) | (2u << 4) | (8u << 12) | (2u << 20);  // cb#[#].z
                // mul rT.y, cb0[11].x, cb12[4].y
                out.push_back(kOpMul | (9u << 24));
                out.push_back(Dst(kOperandTemp, 2u));
                out.push_back(rT);
                out.push_back(kSrcCbX);
                out.push_back(0u);
                out.push_back(11u);
                out.push_back(kSrcCbY);
                out.push_back(12u);
                out.push_back(4u);
                // mad rT.y, cb0[11].y, cb12[5].y, rT.y
                out.push_back(kOpMad | (11u << 24));
                out.push_back(Dst(kOperandTemp, 2u));
                out.push_back(rT);
                out.push_back(kSrcCbY);
                out.push_back(0u);
                out.push_back(11u);
                out.push_back(kSrcCbY);
                out.push_back(12u);
                out.push_back(5u);
                out.push_back(Select1(kOperandTemp, 1u));
                out.push_back(rT);
                // mad rT.y, cb0[11].z, cb12[6].y, rT.y
                out.push_back(kOpMad | (11u << 24));
                out.push_back(Dst(kOperandTemp, 2u));
                out.push_back(rT);
                out.push_back(kSrcCbZ);
                out.push_back(0u);
                out.push_back(11u);
                out.push_back(kSrcCbY);
                out.push_back(12u);
                out.push_back(6u);
                out.push_back(Select1(kOperandTemp, 1u));
                out.push_back(rT);
                // mad_sat rT.y, rT.y, l(1.0), l(-1.5) -> 0 for car headlights (<=1.5m above eye), 1 for overhead lamps (>=2.5m)
                out.push_back(kOpMad | kSat | (9u << 24));
                out.push_back(Dst(kOperandTemp, 2u));
                out.push_back(rT);
                out.push_back(Select1(kOperandTemp, 1u));
                out.push_back(rT);
                out.push_back(kSrcImm1);
                out.push_back(kFloatOne);
                out.push_back(kSrcImm1);
                out.push_back(fbits(-1.5f));
                // max rT.x, rT.x, rT.y
                out.push_back(kOpMax | (7u << 24));
                out.push_back(Dst(kOperandTemp, 1u));
                out.push_back(rT);
                out.push_back(Select1(kOperandTemp, 0u));
                out.push_back(rT);
                out.push_back(Select1(kOperandTemp, 1u));
                out.push_back(rT);
                depthCaptured = true;
            }
        }
        i += len;
    }

    if (!depthCaptured || outputsScaled == 0) {
        Log("Shadows: cockpit depth patch skipped for %s (depth=%d, outputs=%d)",
            info.sum, (int)depthCaptured, outputsScaled);
        info.twinFailed = true;
        return nullptr;
    }
    out[1] = (uint32_t)out.size();
    shex->data.resize(out.size() * 4);
    memcpy(shex->data.data(), out.data(), shex->data.size());

    std::vector<uint8_t> patched = dxbc::Build(chunks);
    if (FAILED(dev->CreatePixelShader(patched.data(), patched.size(), nullptr, &info.cockpitTwin))) {
        Log("Shadows: WARNING: CreatePixelShader failed for depth-masked twin %s", info.sum);
        info.twinFailed = true;
        return nullptr;
    }
    Log("Shadows: created cockpit firewall-bleed-fixed twin PS for unshadowed spotlight %s (1.5m..2.1m fade, overhead lights kept, %d outputs)",
        info.sum, outputsScaled);
    return info.cockpitTwin.Get();
}

void DumpPsAsm(const ShadowPs& sp) {
    ComPtr<ID3DBlob> text;
    if (FAILED(D3DDisassemble(sp.bytes.data(), sp.bytes.size(), 0, nullptr, &text)) || !text) return;
    const fs::path path = LogDir() / (std::string("shadow-ps-") + sp.sum + ".asm");
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (f) {
        f.write(static_cast<const char*>(text->GetBufferPointer()), (std::streamsize)text->GetBufferSize());
        Log("Shadows probe: wrote %s (%zu bytes)", path.string().c_str(), text->GetBufferSize());
    }
}

void LogBoundSrvs(ID3D11DeviceContext* c) {
    ID3D11ShaderResourceView* srvs[16] = {};
    c->PSGetShaderResources(0, 16, srvs);
    for (UINT i = 0; i < 16; ++i) {
        if (!srvs[i]) continue;
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        srvs[i]->GetDesc(&sd);
        ComPtr<ID3D11Resource> r;
        srvs[i]->GetResource(&r);
        D3D11_TEXTURE2D_DESC td{};
        if (DescOfRes(r.Get(), td)) {
            Log("Shadows probe: Phase2 PS t%u: %ux%u arr=%u mips=%u fmt=%d (srvFmt=%d dim=%d)",
                i, td.Width, td.Height, td.ArraySize, td.MipLevels, (int)td.Format, (int)sd.Format,
                (int)sd.ViewDimension);
        }
        srvs[i]->Release();
    }
}

void LogShadowVars(ID3D11DeviceContext* c, const ShadowPs& sp) {
    ComPtr<ID3D11Device> dev;
    c->GetDevice(&dev);
    ComPtr<ID3D11DeviceContext1> c1;
    c->QueryInterface(IID_PPV_ARGS(&c1));

    std::vector<uint32_t> slots;
    for (const ShadowVar& v : sp.vars)
        if (std::find(slots.begin(), slots.end(), v.slot) == slots.end()) slots.push_back(v.slot);

    for (uint32_t slot : slots) {
        ComPtr<ID3D11Buffer> cb;
        UINT first = 0, num = 0;
        if (c1)
            c1->PSGetConstantBuffers1(slot, 1, &cb, &first, &num);
        else
            c->PSGetConstantBuffers(slot, 1, &cb);
        if (!cb) continue;
        D3D11_BUFFER_DESC bd{};
        cb->GetDesc(&bd);
        const UINT baseByte = first * 16;
        const UINT winBytes = num ? std::min(num * 16, bd.ByteWidth - std::min(baseByte, bd.ByteWidth))
                                  : bd.ByteWidth;
        if (!winBytes || !EnsureStaging(dev.Get(), winBytes)) continue;
        const D3D11_BOX box{baseByte, 0, 0, baseByte + winBytes, 1, 1};
        c->CopySubresourceRegion(g_stage.Get(), 0, 0, 0, 0, cb.Get(), 0, &box);
        D3D11_MAPPED_SUBRESOURCE map{};
        if (FAILED(c->Map(g_stage.Get(), 0, D3D11_MAP_READ, 0, &map))) continue;
        const auto* raw = static_cast<const uint8_t*>(map.pData);
        for (const ShadowVar& v : sp.vars) {
            if (v.slot != slot || v.at + 16 > winBytes) continue;
            const auto* f = reinterpret_cast<const float*>(raw + v.at);
            const UINT nFloats = std::min<UINT>(v.bytes / 4, (winBytes - v.at) / 4);
            if (nFloats <= 4) {
                Log("Shadows probe: [f%d] cb%u+%u %s = (%.6f, %.6f, %.6f, %.6f)",
                    g_frameIdx, slot, v.at, v.name.c_str(),
                    nFloats > 0 ? f[0] : 0.f, nFloats > 1 ? f[1] : 0.f,
                    nFloats > 2 ? f[2] : 0.f, nFloats > 3 ? f[3] : 0.f);
            } else {
                const UINT mats = std::min<UINT>(nFloats / 16, 4);
                for (UINT m = 0; m < mats; ++m) {
                    const float* fm = f + m * 16;
                    Log("Shadows probe: [f%d] cb%u+%u %s[%u] r0=(%.6f,%.6f,%.6f,%.6f) r1=(%.6f,%.6f,%.6f,%.6f) "
                        "r2=(%.6f,%.6f,%.6f,%.6f) r3=(%.6f,%.6f,%.6f,%.6f)",
                        g_frameIdx, slot, v.at, v.name.c_str(), m,
                        fm[0], fm[1], fm[2], fm[3], fm[4], fm[5], fm[6], fm[7],
                        fm[8], fm[9], fm[10], fm[11], fm[12], fm[13], fm[14], fm[15]);
                }
            }
        }
        c->Unmap(g_stage.Get(), 0);
    }
}

void RecordShadowDraw(ID3D11DeviceContext* c) {
    if (g_frameIdx != 0) return;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11DepthStencilView> dsv;
    c->OMGetRenderTargets(1, &rtv, &dsv);
    ComPtr<ID3D11Resource> dsvRes, rtvRes;
    if (dsv) dsv->GetResource(&dsvRes);
    if (rtv) rtv->GetResource(&rtvRes);
    D3D11_VIEWPORT vp{};
    UINT nvp = 1;
    c->RSGetViewports(&nvp, &vp);
    for (PassBucket& b : g_buckets) {
        if (b.dsvRes == dsvRes.Get() && b.rtvRes == rtvRes.Get() &&
            b.vp.TopLeftX == vp.TopLeftX && b.vp.TopLeftY == vp.TopLeftY &&
            b.vp.Width == vp.Width && b.vp.Height == vp.Height) {
            ++b.draws;
            return;
        }
    }
    if (g_buckets.size() >= 64) return;
    PassBucket b;
    b.dsvRes = dsvRes.Get();
    b.rtvRes = rtvRes.Get();
    b.hasDsv = DescOfRes(b.dsvRes, b.dsvDesc);
    b.hasRtv = DescOfRes(b.rtvRes, b.rtvDesc);
    b.vp = vp;
    b.draws = 1;
    g_buckets.push_back(b);
}

void RecordPhase2Draw(ID3D11DeviceContext* c, UINT count) {
    if (g_phase2Group != 0) return;
    ComPtr<ID3D11PixelShader> ps;
    c->PSGetShader(&ps, nullptr, nullptr);
    if (!ps) return;
    if (g_frameIdx == 0) {
        bool found = false;
        for (Phase2Bucket& b : g_p2Buckets) {
            if (b.ps == ps.Get()) {
                ++b.draws;
                b.totalCount += count;
                b.maxCount = std::max(b.maxCount, count);
                found = true;
                break;
            }
        }
        if (!found && g_p2Buckets.size() < 64) g_p2Buckets.push_back({ps.Get(), 1, count, count});
    }
    if (g_phase2LoggedThisFrame) return;
    std::shared_ptr<ShadowPs> sp;
    {
        std::lock_guard lock(g_m);
        auto it = g_ps.find(ps.Get());
        if (it == g_ps.end()) return;
        sp = it->second;
    }
    g_phase2LoggedThisFrame = true;
    if (g_frameIdx == 0) {
        Log("Shadows probe: Phase2 shadow PS %p (sum %s), %zu shadow constants",
            (void*)ps.Get(), sp->sum, sp->vars.size());
        for (const ShadowVar& v : sp->vars)
            Log("Shadows probe:   var %s -> cb%u +%u (%u bytes)", v.name.c_str(), v.slot, v.at, v.bytes);
        LogBoundSrvs(c);
        if (!sp->dumpedAsm) {
            sp->dumpedAsm = true;
            DumpPsAsm(*sp);
        }
    }
    LogShadowVars(c, *sp);
}

void UpdateActive() {
    const Config& c = Cfg();
    const bool upscaled = g_upscaledAtlas.load(std::memory_order_relaxed) != nullptr;
    const bool anyExp = upscaled || (g_toggleOn && (c.shadowFilter || c.shadowFarEvery > 1 ||
                                                    c.headlightMaxLights > 0 || c.headlightCockpitFix));
    g_enabled.store(anyExp, std::memory_order_relaxed);
    g_active.store(anyExp && (g_inShadowFinish || g_inPhase2), std::memory_order_relaxed);
}

}  // namespace

void Install() {
    if (g_texHookInstalled) return;
    HMODULE d3d = LoadLibraryW(L"d3d11.dll");
    auto create = d3d ? reinterpret_cast<PFN_D3D11_CREATE_DEVICE>(GetProcAddress(d3d, "D3D11CreateDevice")) : nullptr;
    if (!create) return;
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    if (SUCCEEDED(create(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx)) && dev) {
        InstallTexHookOnDevice(dev.Get());
    }
}

void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len) {
    if (!ps || !code || len < 32) return;
    // Drop any stale entry at a reused shader address before classifying.
    {
        std::lock_guard lock(g_m);
        g_ps.erase(ps);
        g_allPs.erase(ps);
    }
    const auto* p = static_cast<const char*>(code);
    bool maybeShadow = false;
    bool maybeLight = false;
    for (size_t i = 0; i + 6 <= len; ++i) {
        if ((p[i] == 'S' || p[i] == 's') && p[i + 1] == 'h' && p[i + 2] == 'a' &&
            p[i + 3] == 'd' && p[i + 4] == 'o' && p[i + 5] == 'w')
            maybeShadow = true;
        if ((p[i] == 'S' && p[i + 1] == 'p' && p[i + 2] == 'o' && p[i + 3] == 't') ||
            (p[i] == 'L' && p[i + 1] == 'i' && p[i + 2] == 'g' && p[i + 3] == 'h' && p[i + 4] == 't') ||
            (p[i] == 'l' && p[i + 1] == 'i' && p[i + 2] == 'g' && p[i + 3] == 'h' && p[i + 4] == 't'))
            maybeLight = true;
    }
    if (!maybeShadow && !maybeLight) return;

    std::vector<dxbc::ConstantRead> reads;
    if (!dxbc::ReadConstants(code, len, reads)) return;

    bool hasMainShadow = false;
    bool hasLightViewPos = false;
    bool hasLightColour = false;
    bool readsShadowMat = false;
    std::vector<ShadowVar> vars;
    for (const dxbc::ConstantRead& r : reads) {
        if (r.name == "lightViewPos") hasLightViewPos = true;
        if (r.name == "lightColour") hasLightColour = true;
        if (r.name == "cShadowMatrix" || r.name == "cShadowMatrices") readsShadowMat = true;
        if (!IsShadowVarName(r.name)) continue;
        if (r.name == "cShadowMatrices" || r.name == "cShadowTransitions" || r.name == "cShadowParamsA")
            hasMainShadow = true;
        auto it = std::find_if(vars.begin(), vars.end(), [&](const ShadowVar& v) {
            return v.slot == r.slot && v.name == r.name;
        });
        if (it == vars.end()) {
            vars.push_back({r.name, r.slot, r.at, r.bytes});
        } else {
            const uint32_t lo = std::min(it->at, r.at);
            const uint32_t hi = std::max(it->at + it->bytes, r.at + r.bytes);
            it->at = lo;
            it->bytes = hi - lo;
        }
    }

    uint32_t s[4];
    memcpy(s, static_cast<const uint8_t*>(code) + 4, sizeof(s));

    if (hasLightViewPos && hasLightColour) {
        auto info = std::make_shared<LightPsInfo>();
        snprintf(info->sum, sizeof(info->sum), "%08x-%08x-%08x-%08x", s[0], s[1], s[2], s[3]);
        info->bytes.assign(static_cast<const uint8_t*>(code), static_cast<const uint8_t*>(code) + len);
        info->hasSpot = true;
        info->unshadowedSpot = !readsShadowMat;
        for (size_t i = 0; i + 4 <= len; i += 4) {
            float v = 0.f;
            memcpy(&v, static_cast<const uint8_t*>(code) + i, 4);
            if (std::fabs(v - 0.04547284f) < 1e-5f) {
                info->hasBlinnSpec = true;
                break;
            }
        }
        std::lock_guard lock(g_m);
        g_allPs[ps] = std::move(info);
    }

    if (hasMainShadow) {
        auto sp = std::make_shared<ShadowPs>();
        snprintf(sp->sum, sizeof(sp->sum), "%08x-%08x-%08x-%08x", s[0], s[1], s[2], s[3]);
        sp->bytes.assign(static_cast<const uint8_t*>(code), static_cast<const uint8_t*>(code) + len);
        for (const ShadowVar& v : vars) {
            if (v.name == "cShadowTransitions") {
                sp->transSlot = v.slot;
                sp->transAt = v.at;
                sp->hasTrans = true;
            }
            if (v.name == "cShadowMatrices") {
                sp->matSlot = v.slot;
                sp->matAt = v.at;
                sp->matBytes = v.bytes;
                sp->hasMat = (v.bytes >= 252);
            }
            if (v.name == "cShadowMapDim") {
                sp->dimSlot = v.slot;
                sp->dimAt = v.at;
                sp->hasDim = true;
            }
        }
        sp->vars = std::move(vars);
        std::lock_guard lock(g_m);
        g_ps[ps] = std::move(sp);
    }
}

void OnFrameStart(ID3D11DeviceContext* imm) {
    if (!g_freq.QuadPart) QueryPerformanceFrequency(&g_freq);
    EnsureTexHook(imm);
    ++g_frameNo;
    g_farMatSavedThisFrame = false;
    const Config& c = Cfg();

    const bool tDown = c.shadowToggleKey && (GetAsyncKeyState(c.shadowToggleKey) & 0x8000) &&
                       (!c.shadowToggleKeyMod || (GetAsyncKeyState(c.shadowToggleKeyMod) & 0x8000));
    if (tDown && !g_toggleWasDown) {
        g_toggleOn = !g_toggleOn;
        g_farCacheValid = false;
        g_farMatValid = false;
        const bool on = g_toggleOn;
        std::thread([on] {
            if (on) {
                Beep(1000, 80);
            } else {
                Beep(650, 70);
                Sleep(60);
                Beep(650, 70);
            }
        }).detach();
        Log("Shadows: live A/B toggle -> %s (shadow_filter=%d, shadow_far_every=%d, headlight_max_lights=%d, "
            "headlight_cockpit_fix=%d)",
            on ? "ON" : "OFF", (int)c.shadowFilter, c.shadowFarEvery, c.headlightMaxLights,
            (int)c.headlightCockpitFix);
    }
    g_toggleWasDown = tDown;
    UpdateActive();

    if (!c.shadowProbe) {
        if (g_framesLeft > 0) {
            g_framesLeft = 0;
            g_probing.store(false, std::memory_order_relaxed);
            drawprobe::Set(drawprobe::ShadowProbe, false);
        }
        return;
    }
    const bool down = c.shadowProbeKey && (GetAsyncKeyState(c.shadowProbeKey) & 0x8000) &&
                      (!c.shadowProbeKeyMod || (GetAsyncKeyState(c.shadowProbeKeyMod) & 0x8000));
    if (down && !g_keyWasDown && g_framesLeft == 0) {
        g_framesLeft = 5;
        g_frameIdx = 0;
        g_shadowCpuSumMs = 0.0;
        g_shadowCpuCount = 0;
        g_buckets.clear();
        g_p2Buckets.clear();
        g_probing.store(true, std::memory_order_relaxed);
        drawprobe::Set(drawprobe::ShadowProbe, true);
        Log("Shadows probe: started 5-frame capture (turn head slowly for matrix snap check)");
    }
    g_keyWasDown = down;

    if (g_framesLeft > 0) {
        g_phase2LoggedThisFrame = false;
        if (g_frameIdx >= 5) {
            g_framesLeft = 0;
            g_probing.store(false, std::memory_order_relaxed);
            drawprobe::Set(drawprobe::ShadowProbe, false);
            Log("Shadows probe: capture finished (CShadowRenderFinishTask CPU avg %.3f ms over %d frames)",
                g_shadowCpuCount ? g_shadowCpuSumMs / g_shadowCpuCount : 0.0, g_shadowCpuCount);
        }
    }
}

bool Probing() { return g_probing.load(std::memory_order_relaxed); }
bool Enabled() { return g_enabled.load(std::memory_order_relaxed); }

void BeginShadowFinish(ID3D11DeviceContext*) {
    g_inShadowFinish = true;
    g_shadowAtlas.Reset();
    g_shadowAtlasDsv.Reset();
    const Config& c = Cfg();
    const bool farOn = g_toggleOn && c.shadowFarEvery > 1;
    g_farSkipThisFrame = farOn && g_farCacheValid && g_farMatValid && (g_frameNo % (uint64_t)c.shadowFarEvery != 0);
    if (g_probing.load(std::memory_order_relaxed)) QueryPerformanceCounter(&g_shadowT0);
    UpdateActive();
}

void EndShadowFinish(ID3D11DeviceContext* imm) {
    if (!g_inShadowFinish) return;
    g_inShadowFinish = false;
    UpdateActive();

    const Config& c = Cfg();
    if (g_toggleOn && c.shadowFarEvery > 1 && imm && g_shadowAtlas && g_shadowAtlasDsv &&
        g_shadowAtlasDesc.Height >= 4096) {
        ComPtr<ID3D11Device> dev;
        imm->GetDevice(&dev);
        if (dev && EnsureFarCache(dev.Get(), g_shadowAtlasDesc)) {
            if (g_farSkipThisFrame) {
                RestoreFarHalf(imm, g_shadowAtlasDsv.Get(), g_shadowAtlasDesc.Width, g_shadowAtlasDesc.Height);
            } else {
                // Full-subresource copy from depth-stencil atlas (100% valid D3D11).
                imm->CopyResource(g_farCache.Get(), g_shadowAtlas.Get());
                g_farCacheValid = true;
            }
        }
    }
    g_shadowAtlas.Reset();
    g_shadowAtlasDsv.Reset();

    if (g_probing.load(std::memory_order_relaxed)) {
        LARGE_INTEGER t1{};
        QueryPerformanceCounter(&t1);
        g_shadowCpuSumMs += (double)(t1.QuadPart - g_shadowT0.QuadPart) * 1000.0 / (double)g_freq.QuadPart;
        ++g_shadowCpuCount;
        if (g_frameIdx == 0) {
            UINT totalDraws = 0;
            for (const PassBucket& b : g_buckets) totalDraws += b.draws;
            Log("Shadows probe: CShadowRenderFinishTask frame 0: %zu cascade/target buckets, %u total draws",
                g_buckets.size(), totalDraws);
            for (size_t i = 0; i < g_buckets.size(); ++i) {
                const PassBucket& b = g_buckets[i];
                Log("Shadows probe:   bucket[%zu] draws=%u VP=(%.0f,%.0f %.0fx%.0f) DSV=%ux%u arr=%u mips=%u fmt=%d "
                    "RTV=%ux%u fmt=%d",
                    i, b.draws, b.vp.TopLeftX, b.vp.TopLeftY, b.vp.Width, b.vp.Height,
                    b.hasDsv ? b.dsvDesc.Width : 0u, b.hasDsv ? b.dsvDesc.Height : 0u,
                    b.hasDsv ? b.dsvDesc.ArraySize : 0u, b.hasDsv ? b.dsvDesc.MipLevels : 0u,
                    b.hasDsv ? (int)b.dsvDesc.Format : 0,
                    b.hasRtv ? b.rtvDesc.Width : 0u, b.hasRtv ? b.rtvDesc.Height : 0u,
                    b.hasRtv ? (int)b.rtvDesc.Format : 0);
            }
        }
    }
}

void BeginPhase2(int group) {
    g_inPhase2 = true;
    g_phase2Group = group;
    g_p2UnshadowedCount = 0;
    UpdateActive();
}

void EndPhase2() {
    if (!g_inPhase2) return;
    g_inPhase2 = false;
    UpdateActive();
    if (g_probing.load(std::memory_order_relaxed) && g_phase2Group == 0) {
        if (g_frameIdx == 0) {
            UINT total = 0;
            for (const Phase2Bucket& b : g_p2Buckets) total += b.draws;
            Log("Shadows probe: CPhase2Render OuterL frame 0: %zu distinct PS, %u total draws", g_p2Buckets.size(), total);
            for (size_t i = 0; i < g_p2Buckets.size(); ++i) {
                const Phase2Bucket& b = g_p2Buckets[i];
                std::shared_ptr<LightPsInfo> info;
                {
                    std::lock_guard lock(g_m);
                    auto it = g_allPs.find(b.ps);
                    if (it != g_allPs.end()) info = it->second;
                }
                Log("Shadows probe:   p2[%zu] ps=%p sum=%s draws=%u totalVerts=%u maxVerts=%u",
                    i, (void*)b.ps, info ? info->sum : "?", b.draws, b.totalCount, b.maxCount);
            }
        }
        ++g_frameIdx;
    }
    g_phase2Group = -1;
}

bool MapViewports(ID3D11DeviceContext*, UINT n, D3D11_VIEWPORT* vps) {
    if (!g_inShadowFinish || !vps || !n) return false;
    if (!g_upscaledAtlas.load(std::memory_order_relaxed)) return false;
    const float halfW = (float)(g_upscaledW.load(std::memory_order_relaxed) / 2);
    const float halfH = (float)(g_upscaledH.load(std::memory_order_relaxed) / 2);
    bool changed = false;
    for (UINT i = 0; i < n; ++i) {
        if (vps[i].Width > 0 && vps[i].Width <= halfW && vps[i].Height > 0 && vps[i].Height <= halfH) {
            vps[i].TopLeftX *= 2.0f;
            vps[i].TopLeftY *= 2.0f;
            vps[i].Width *= 2.0f;
            vps[i].Height *= 2.0f;
            changed = true;
        }
    }
    return changed;
}

bool BeforeDraw(ID3D11DeviceContext* c) {
    g_restoreCb = false;
    g_restorePs = false;
    const bool upscaled = g_upscaledAtlas.load(std::memory_order_relaxed) != nullptr;
    if (!g_toggleOn && !upscaled) return false;
    const Config& cfg = Cfg();

    // #3: shadow_far_every — skip Cascades 2 & 3 (bottom half of 2048x8192 atlas) on off-frames
    if (g_inShadowFinish && g_toggleOn && cfg.shadowFarEvery > 1) {
        if (!g_shadowAtlas) {
            ComPtr<ID3D11DepthStencilView> dsv;
            c->OMGetRenderTargets(0, nullptr, &dsv);
            if (dsv) {
                ComPtr<ID3D11Resource> res;
                dsv->GetResource(&res);
                D3D11_TEXTURE2D_DESC td{};
                if (DescOfRes(res.Get(), td) && td.Height >= 4096 && td.Height == td.Width * 4) {
                    g_shadowAtlas = res;
                    g_shadowAtlasDsv = dsv;
                    g_shadowAtlasDesc = td;
                }
            }
        }
        if (g_farSkipThisFrame && g_shadowAtlas) {
            D3D11_VIEWPORT vp{};
            UINT nvp = 1;
            c->RSGetViewports(&nvp, &vp);
            if (nvp && vp.TopLeftY >= (float)(g_shadowAtlasDesc.Height / 2)) {
                if (!g_loggedFar) {
                    g_loggedFar = true;
                    Log("Shadows: shadow_far_every=%d active (skipping Cascades 2 & 3 on off-frames)", cfg.shadowFarEvery);
                }
                return true;
            }
        }
        return false;
    }

    if (!g_inPhase2) return false;
    const bool needMainLightCb = upscaled || (g_toggleOn && (cfg.shadowFilter || cfg.shadowFarEvery > 1));
    if (!needMainLightCb && (!g_toggleOn || (cfg.headlightMaxLights <= 0 && !cfg.headlightCockpitFix))) return false;

    ComPtr<ID3D11PixelShader> ps;
    c->PSGetShader(&ps, nullptr, nullptr);
    if (!ps) return false;

    // #1 (shadow_filter) & #3 (far cascade matrix sync) on mainLight.fx
    if (needMainLightCb) {
        std::shared_ptr<ShadowPs> sp;
        {
            std::lock_guard lock(g_m);
            auto it = g_ps.find(ps.Get());
            if (it != g_ps.end()) sp = it->second;
        }
        if (sp && (sp->hasTrans || sp->hasMat)) {
            const UINT slot = sp->hasTrans ? sp->transSlot : sp->matSlot;
            ComPtr<ID3D11Device> dev;
            c->GetDevice(&dev);
            ComPtr<ID3D11DeviceContext1> c1;
            c->QueryInterface(IID_PPV_ARGS(&c1));
            g_origCb.Reset();
            g_origCbSlot = slot;
            g_origCbFirst = g_origCbNum = 0;
            if (c1)
                c1->PSGetConstantBuffers1(slot, 1, &g_origCb, &g_origCbFirst, &g_origCbNum);
            else
                c->PSGetConstantBuffers(slot, 1, &g_origCb);
            if (g_origCb && dev) {
                D3D11_BUFFER_DESC bd{};
                g_origCb->GetDesc(&bd);
                const UINT baseByte = g_origCbFirst * 16;
                const UINT winBytes = g_origCbNum
                                          ? std::min(g_origCbNum * 16, bd.ByteWidth - std::min(baseByte, bd.ByteWidth))
                                          : bd.ByteWidth;
                if (EnsureFilterCbs(dev.Get(), winBytes)) {
                    // Save cShadowMatrices[2..3] on render frames so skip frames sample with matching matrices.
                    if (cfg.shadowFarEvery > 1 && !g_farSkipThisFrame && !g_farMatSavedThisFrame &&
                        sp->hasMat && sp->matSlot == slot && sp->matAt + 256 <= winBytes) {
                        const D3D11_BOX matBox{baseByte + sp->matAt + 128, 0, 0, baseByte + sp->matAt + 256, 1, 1};
                        c->CopySubresourceRegion(g_farMatCb.Get(), 0, 0, 0, 0, g_origCb.Get(), 0, &matBox);
                        g_farMatValid = true;
                        g_farMatSavedThisFrame = true;
                    }
                    const bool patchTrans = g_toggleOn && cfg.shadowFilter && sp->hasTrans && sp->transAt + 16 <= winBytes;
                    const bool patchFarMat = g_toggleOn && cfg.shadowFarEvery > 1 && g_farSkipThisFrame && g_farMatValid &&
                                             sp->hasMat && sp->matSlot == slot && sp->matAt + 256 <= winBytes;
                    const bool patchDim = upscaled && sp->hasDim && sp->dimSlot == slot && sp->dimAt + 8 <= winBytes;
                    if (patchTrans || patchFarMat || patchDim) {
                        const D3D11_BOX srcBox{baseByte, 0, 0, baseByte + winBytes, 1, 1};
                        c->CopySubresourceRegion(g_scratchBuf.Get(), 0, 0, 0, 0, g_origCb.Get(), 0, &srcBox);
                        if (patchDim) {
                            const D3D11_BOX dimBox{0, 0, 0, 8, 1, 1};
                            c->CopySubresourceRegion(g_scratchBuf.Get(), 0, sp->dimAt, 0, 0, g_dimCb.Get(), 0, &dimBox);
                        }
                        if (patchTrans) {
                            c->CopySubresourceRegion(g_scratchBuf.Get(), 0, sp->transAt, 0, 0, g_transCb.Get(), 0, nullptr);
                            if (!g_loggedFilter) {
                                g_loggedFilter = true;
                                Log("Shadows: shadow_filter active on PS %s (cb%u +%u -> 1.00, 0.90, 0.80, 0.70)",
                                    sp->sum, slot, sp->transAt);
                            }
                        }
                        if (patchFarMat)
                            c->CopySubresourceRegion(g_scratchBuf.Get(), 0, sp->matAt + 128, 0, 0, g_farMatCb.Get(), 0, nullptr);
                        c->CopyResource(g_mainLightCb.Get(), g_scratchBuf.Get());
                        ID3D11Buffer* b = g_mainLightCb.Get();
                        c->PSSetConstantBuffers(slot, 1, &b);
                        g_restoreCb = true;
                    }
                }
            }
            return false;
        }
    }

    // #4 (headlight_max_lights) & #2 (headlight_cockpit_fix) on unshadowed spotlight shaders
    if (g_toggleOn && (cfg.headlightMaxLights > 0 || cfg.headlightCockpitFix)) {
        std::shared_ptr<LightPsInfo> info;
        {
            std::lock_guard lock(g_m);
            auto it = g_allPs.find(ps.Get());
            if (it != g_allPs.end()) info = it->second;
        }
        if (info && info->unshadowedSpot) {
            // Apply headlight_max_lights to outer L/R (periphery) only so focus L/R never pops headlights.
            if (cfg.headlightMaxLights > 0 && g_phase2Group < 2 && ++g_p2UnshadowedCount > cfg.headlightMaxLights) {
                if (!g_loggedCap) {
                    g_loggedCap = true;
                    Log("Shadows: headlight_max_lights=%d active on outer L/R (focus views keep all headlights)",
                        cfg.headlightMaxLights);
                }
                return true;
            }
            if (cfg.headlightCockpitFix) {
                ComPtr<ID3D11Device> dev;
                c->GetDevice(&dev);
                if (dev) {
                    if (ID3D11PixelShader* twin = GetCockpitTwin(dev.Get(), *info)) {
                        if (!g_loggedCockpit) {
                            g_loggedCockpit = true;
                            Log("Shadows: headlight_cockpit_fix active on spotlight PS %s", info->sum);
                        }
                        g_origPs = ps;
                        c->PSSetShader(twin, nullptr, 0);
                        g_restorePs = true;
                    }
                }
            }
        }
    }
    return false;
}

void AfterDraw(ID3D11DeviceContext* c) {
    if (g_restoreCb) {
        g_restoreCb = false;
        ComPtr<ID3D11DeviceContext1> c1;
        c->QueryInterface(IID_PPV_ARGS(&c1));
        ID3D11Buffer* b = g_origCb.Get();
        if (c1 && g_origCbNum)
            c1->PSSetConstantBuffers1(g_origCbSlot, 1, &b, &g_origCbFirst, &g_origCbNum);
        else
            c->PSSetConstantBuffers(g_origCbSlot, 1, &b);
        g_origCb.Reset();
    }
    if (g_restorePs) {
        g_restorePs = false;
        c->PSSetShader(g_origPs.Get(), nullptr, 0);
        g_origPs.Reset();
    }
}

void OnDraw(ID3D11DeviceContext* c, const char*, UINT count, UINT) {
    if (!g_probing.load(std::memory_order_relaxed)) return;
    if (g_inShadowFinish) RecordShadowDraw(c);
    if (g_inPhase2) RecordPhase2Draw(c, count);
}

void Shutdown() {
    g_framesLeft = 0;
    g_probing.store(false, std::memory_order_relaxed);
    g_enabled.store(false, std::memory_order_relaxed);
    g_active.store(false, std::memory_order_relaxed);
    drawprobe::Set(drawprobe::ShadowProbe, false);
    g_stage.Reset();
    g_stageDev = nullptr;
    g_stageBytes = 0;
    g_mainLightCb.Reset();
    g_scratchBuf.Reset();
    g_transCb.Reset();
    g_farMatCb.Reset();
    g_dimCb.Reset();
    g_cbDev = nullptr;
    g_upscaledAtlas.store(nullptr, std::memory_order_relaxed);
    g_upscaledW.store(0, std::memory_order_relaxed);
    g_upscaledH.store(0, std::memory_order_relaxed);
    g_shadowAtlas.Reset();
    g_shadowAtlasDsv.Reset();
    g_farCache.Reset();
    g_farCacheSrv.Reset();
    g_depthBlitVs.Reset();
    g_depthBlitPs.Reset();
    g_depthBlitDss.Reset();
    g_depthBlitRs.Reset();
    g_farCacheDev = nullptr;
    g_farCacheValid = false;
    g_farMatValid = false;
    g_origCb.Reset();
    g_origPs.Reset();
    std::lock_guard lock(g_m);
    g_ps.clear();
    g_allPs.clear();
}

}  // namespace qvfr::shadows
