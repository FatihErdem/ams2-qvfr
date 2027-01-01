#include "postprocess.h"

#include <d3d11shader.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

#include "clones.h"
#include "common.h"
#include "lighting_adapt_ps.h"
#include "lighting_bloom_down_ps.h"
#include "lighting_bloom_up_ps.h"
#include "lighting_full_vs.h"
#include "lighting_tonemap_ps.h"
#include "mvr_pass.h"
#include "sun_fx.h"

namespace qvfr::lighting::postprocess {

namespace {

using Microsoft::WRL::ComPtr;

std::mutex g_m;
std::unordered_map<ID3D11PixelShader*, ShaderRole> g_roles;

// Shader objects created lazily on the game's device.
struct Pipeline {
    ID3D11Device* dev = nullptr;  // compared only
    ComPtr<ID3D11VertexShader> fullVs;
    ComPtr<ID3D11PixelShader> tonemapPs;
    ComPtr<ID3D11PixelShader> customTonemapPs;
    ComPtr<ID3D11PixelShader> adaptPs;
    ComPtr<ID3D11PixelShader> bloomDownPs;
    ComPtr<ID3D11PixelShader> bloomUpPs;
    ComPtr<ID3D11SamplerState> linClamp;
    ComPtr<ID3D11BlendState> opaqueBlend;
    ComPtr<ID3D11DepthStencilState> noDepth;
    ComPtr<ID3D11RasterizerState> noCull;
    bool failed = false;
};
Pipeline g_p;

struct BloomScratch {
    UINT w = 0, h = 0;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    ComPtr<ID3D11Texture2D> downTex, upTex;
    ComPtr<ID3D11RenderTargetView> downRtv, upRtv;
    ComPtr<ID3D11ShaderResourceView> downSrv, upSrv;
};
constexpr int kBloomCacheSlots = 4;
BloomScratch g_bloom[kBloomCacheSlots];
int g_bloomNext = 0;

// Per-frame game bloom detection.
bool g_gameBloomThisFrame = false;
bool g_gameBloomLastFrame = false;

// Live HLSL hot-reload tracking.
double g_lastReloadCheckMs = -10000.0;
FILETIME g_lastWriteTime{};
bool g_hasCustomFile = false;

// State saved by BeforeDraw and restored by AfterDraw.
bool g_restorePs = false;
bool g_restoreCb8 = false;
bool g_restoreT0 = false;
bool g_loggedTonemap = false;
bool g_loggedAdapt = false;
ComPtr<ID3D11PixelShader> g_origPs;
ComPtr<ID3D11Buffer> g_origCb8;
ComPtr<ID3D11ShaderResourceView> g_origT0;

bool ContainsToken(const void* code, size_t len, const char* needle) {
    const size_t n = strlen(needle);
    if (len < n) return false;
    const auto* p = static_cast<const char*>(code);
    for (size_t i = 0; i + n <= len; ++i) {
        if (memcmp(p + i, needle, n) == 0) return true;
    }
    return false;
}

bool EnsurePipeline(ID3D11Device* dev) {
    if (g_p.dev == dev && g_p.tonemapPs && g_p.adaptPs && g_p.bloomDownPs && g_p.bloomUpPs && g_p.fullVs)
        return true;
    if (g_p.dev != dev) {
        g_p = Pipeline{};
        for (auto& b : g_bloom) b = BloomScratch{};
        g_bloomNext = 0;
        g_p.dev = dev;
        g_lastWriteTime = FILETIME{};
        g_hasCustomFile = false;
    }
    if (g_p.failed) return false;

    HRESULT hr = dev->CreateVertexShader(kLightingFullVS, sizeof(kLightingFullVS), nullptr, &g_p.fullVs);
    if (SUCCEEDED(hr)) hr = dev->CreatePixelShader(kLightingTonemapPS, sizeof(kLightingTonemapPS), nullptr, &g_p.tonemapPs);
    if (SUCCEEDED(hr)) hr = dev->CreatePixelShader(kLightingAdaptPS, sizeof(kLightingAdaptPS), nullptr, &g_p.adaptPs);
    if (SUCCEEDED(hr)) hr = dev->CreatePixelShader(kLightingBloomDownPS, sizeof(kLightingBloomDownPS), nullptr, &g_p.bloomDownPs);
    if (SUCCEEDED(hr)) hr = dev->CreatePixelShader(kLightingBloomUpPS, sizeof(kLightingBloomUpPS), nullptr, &g_p.bloomUpPs);

    if (SUCCEEDED(hr)) {
        D3D11_SAMPLER_DESC sd{};
        sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
        sd.MaxLOD = D3D11_FLOAT32_MAX;
        hr = dev->CreateSamplerState(&sd, &g_p.linClamp);
    }
    if (SUCCEEDED(hr)) {
        D3D11_BLEND_DESC bd{};
        bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
        hr = dev->CreateBlendState(&bd, &g_p.opaqueBlend);
    }
    if (SUCCEEDED(hr)) {
        D3D11_DEPTH_STENCIL_DESC dsd{};
        dsd.DepthEnable = FALSE;
        dsd.StencilEnable = FALSE;
        hr = dev->CreateDepthStencilState(&dsd, &g_p.noDepth);
    }
    if (SUCCEEDED(hr)) {
        D3D11_RASTERIZER_DESC rd{};
        rd.FillMode = D3D11_FILL_SOLID;
        rd.CullMode = D3D11_CULL_NONE;
        rd.DepthClipEnable = TRUE;
        hr = dev->CreateRasterizerState(&rd, &g_p.noCull);
    }
    if (FAILED(hr)) {
        g_p.failed = true;
        Log("Lighting postprocess: WARNING: pipeline creation failed (0x%08lX)", (unsigned long)hr);
        return false;
    }
    return true;
}

void PollShaderHotReload(ID3D11DeviceContext* imm, const Settings& s) {
    if (!s.reloadShaders || !imm) return;
    const double now = NowMs();
    if (now - g_lastReloadCheckMs < 1000.0) return;
    g_lastReloadCheckMs = now;

    const fs::path path = BaseDir() / L"lighting" / L"tonemap.hlsl";
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &fad)) {
        if (g_hasCustomFile) {
            g_hasCustomFile = false;
            g_p.customTonemapPs.Reset();
            Log("Lighting postprocess: custom tonemap.hlsl removed, reverted to built-in shader");
        }
        return;
    }
    if (g_hasCustomFile && CompareFileTime(&fad.ftLastWriteTime, &g_lastWriteTime) == 0) return;

    g_lastWriteTime = fad.ftLastWriteTime;
    g_hasCustomFile = true;

    ComPtr<ID3DBlob> blob, err;
    const HRESULT hr = D3DCompileFromFile(path.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE, "PSTonemap",
                                          "ps_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &err);
    if (FAILED(hr) || !blob) {
        Log("Lighting postprocess: WARNING: tonemap.hlsl compile failed: %s",
            err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
        return;
    }
    ComPtr<ID3D11Device> dev;
    imm->GetDevice(&dev);
    if (!dev) return;
    ComPtr<ID3D11PixelShader> ps;
    if (SUCCEEDED(dev->CreatePixelShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &ps))) {
        g_p.customTonemapPs = std::move(ps);
        Log("Lighting postprocess: hot-reloaded %s", Narrow(path.wstring()).c_str());
    }
}

BloomScratch* EnsureBloomScratch(ID3D11Device* dev, UINT fullW, UINT fullH) {
    const UINT w = (std::max)(fullW / 4u, 16u);
    const UINT h = (std::max)(fullH / 4u, 16u);
    const DXGI_FORMAT fmt = DXGI_FORMAT_R11G11B10_FLOAT;
    for (auto& slot : g_bloom) {
        if (slot.downTex && slot.w == w && slot.h == h && slot.fmt == fmt) return &slot;
    }

    int target = -1;
    for (int i = 0; i < kBloomCacheSlots; ++i) {
        if (!g_bloom[i].downTex) {
            target = i;
            break;
        }
    }
    if (target < 0) {
        target = g_bloomNext;
        g_bloomNext = (g_bloomNext + 1) % kBloomCacheSlots;
    }

    BloomScratch& b = g_bloom[target];
    b = BloomScratch{};
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;

    if (FAILED(dev->CreateTexture2D(&td, nullptr, &b.downTex)) ||
        FAILED(dev->CreateTexture2D(&td, nullptr, &b.upTex)) ||
        FAILED(dev->CreateRenderTargetView(b.downTex.Get(), nullptr, &b.downRtv)) ||
        FAILED(dev->CreateRenderTargetView(b.upTex.Get(), nullptr, &b.upRtv)) ||
        FAILED(dev->CreateShaderResourceView(b.downTex.Get(), nullptr, &b.downSrv)) ||
        FAILED(dev->CreateShaderResourceView(b.upTex.Get(), nullptr, &b.upSrv))) {
        b = BloomScratch{};
        return nullptr;
    }
    b.w = w;
    b.h = h;
    b.fmt = fmt;
    return &b;
}

// Runs quarter-res Karis downsample -> 9-tap tent blur from HDRSceneInput_tex (t1), restoring all D3D11 state.
ID3D11ShaderResourceView* RunBuiltinBloom(ID3D11DeviceContext* c, ID3D11Buffer* cb8) {
    ComPtr<ID3D11ShaderResourceView> sceneSrv;
    c->PSGetShaderResources(1, 1, &sceneSrv);
    if (!sceneSrv) return nullptr;
    D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
    sceneSrv->GetDesc(&srvDesc);
    if (srvDesc.ViewDimension != D3D11_SRV_DIMENSION_TEXTURE2D) return nullptr;

    ComPtr<ID3D11Resource> sceneRes;
    sceneSrv->GetResource(&sceneRes);
    ComPtr<ID3D11Texture2D> sceneTex;
    if (!sceneRes || FAILED(sceneRes.As(&sceneTex))) return nullptr;
    D3D11_TEXTURE2D_DESC sd{};
    sceneTex->GetDesc(&sd);
    if (sd.SampleDesc.Count != 1) return nullptr;

    ComPtr<ID3D11Device> dev;
    c->GetDevice(&dev);
    BloomScratch* scratch = dev ? EnsureBloomScratch(dev.Get(), sd.Width, sd.Height) : nullptr;
    if (!scratch) return nullptr;

    // Isolate all internal D3D11 calls from clones/MVR/sun_fx/windscreen/lighting hooks.
    clones::RawScope rawClones;
    mvrpass::OwnCalls ownMvr;

    // Save pipeline state touched by the 2-pass bloom.
    ID3D11RenderTargetView* savedRtv[4] = {};
    ID3D11DepthStencilView* savedDsv = nullptr;
    c->OMGetRenderTargets(4, savedRtv, &savedDsv);
    UINT numVp = 1;
    D3D11_VIEWPORT savedVp{};
    c->RSGetViewports(&numVp, &savedVp);
    ComPtr<ID3D11VertexShader> savedVs;
    ComPtr<ID3D11HullShader> savedHs;
    ComPtr<ID3D11DomainShader> savedDs;
    ComPtr<ID3D11GeometryShader> savedGs;
    ComPtr<ID3D11PixelShader> savedPs;
    c->VSGetShader(&savedVs, nullptr, nullptr);
    c->HSGetShader(&savedHs, nullptr, nullptr);
    c->DSGetShader(&savedDs, nullptr, nullptr);
    c->GSGetShader(&savedGs, nullptr, nullptr);
    c->PSGetShader(&savedPs, nullptr, nullptr);
    D3D11_PRIMITIVE_TOPOLOGY savedTopo = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
    c->IAGetPrimitiveTopology(&savedTopo);
    ComPtr<ID3D11InputLayout> savedLayout;
    c->IAGetInputLayout(&savedLayout);
    ComPtr<ID3D11BlendState> savedBlend;
    float savedFactor[4] = {};
    UINT savedMask = 0;
    c->OMGetBlendState(&savedBlend, savedFactor, &savedMask);
    ComPtr<ID3D11DepthStencilState> savedDss;
    UINT savedRef = 0;
    c->OMGetDepthStencilState(&savedDss, &savedRef);
    ComPtr<ID3D11RasterizerState> savedRs;
    c->RSGetState(&savedRs);
    ComPtr<ID3D11ShaderResourceView> savedT0;
    c->PSGetShaderResources(0, 1, &savedT0);
    ComPtr<ID3D11SamplerState> savedS0;
    c->PSGetSamplers(0, 1, &savedS0);
    ComPtr<ID3D11Buffer> savedCb8;
    c->PSGetConstantBuffers(8, 1, &savedCb8);

    // Clear t0 before binding scratch RTVs to prevent any SRV/RTV hazard.
    ID3D11ShaderResourceView* nullSrv = nullptr;
    c->PSSetShaderResources(0, 1, &nullSrv);

    D3D11_VIEWPORT vp{0.0f, 0.0f, static_cast<float>(scratch->w), static_cast<float>(scratch->h), 0.0f, 1.0f};
    c->RSSetViewports(1, &vp);
    c->RSSetState(g_p.noCull.Get());
    c->OMSetBlendState(g_p.opaqueBlend.Get(), nullptr, 0xFFFFFFFFu);
    c->OMSetDepthStencilState(g_p.noDepth.Get(), 0);
    c->IASetInputLayout(nullptr);
    c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c->VSSetShader(g_p.fullVs.Get(), nullptr, 0);
    c->HSSetShader(nullptr, nullptr, 0);
    c->DSSetShader(nullptr, nullptr, 0);
    c->GSSetShader(nullptr, nullptr, 0);
    ID3D11SamplerState* lin = g_p.linClamp.Get();
    c->PSSetSamplers(0, 1, &lin);
    c->PSSetConstantBuffers(8, 1, &cb8);

    // Pass 1: Karis thresholded downsample HDRScene -> downTex.
    ID3D11RenderTargetView* rtv = scratch->downRtv.Get();
    c->OMSetRenderTargets(1, &rtv, nullptr);
    ID3D11ShaderResourceView* src = sceneSrv.Get();
    c->PSSetShaderResources(0, 1, &src);
    c->PSSetShader(g_p.bloomDownPs.Get(), nullptr, 0);
    mvrpass::OneViewNow(c);
    sunfx::DrawRaw(c, 3, 0);

    // Pass 2: 9-tap tent blur downTex -> upTex.
    c->PSSetShaderResources(0, 1, &nullSrv);
    rtv = scratch->upRtv.Get();
    c->OMSetRenderTargets(1, &rtv, nullptr);
    src = scratch->downSrv.Get();
    c->PSSetShaderResources(0, 1, &src);
    c->PSSetShader(g_p.bloomUpPs.Get(), nullptr, 0);
    mvrpass::OneViewNow(c);
    sunfx::DrawRaw(c, 3, 0);

    // Restore original pipeline state completely.
    c->PSSetShaderResources(0, 1, &nullSrv);
    c->OMSetRenderTargets(4, savedRtv, savedDsv);
    for (auto*& r : savedRtv) {
        if (r) r->Release();
    }
    if (savedDsv) savedDsv->Release();
    if (numVp) c->RSSetViewports(numVp, &savedVp);
    c->RSSetState(savedRs.Get());
    c->OMSetBlendState(savedBlend.Get(), savedFactor, savedMask);
    c->OMSetDepthStencilState(savedDss.Get(), savedRef);
    c->IASetInputLayout(savedLayout.Get());
    c->IASetPrimitiveTopology(savedTopo);
    c->VSSetShader(savedVs.Get(), nullptr, 0);
    c->HSSetShader(savedHs.Get(), nullptr, 0);
    c->DSSetShader(savedDs.Get(), nullptr, 0);
    c->GSSetShader(savedGs.Get(), nullptr, 0);
    c->PSSetShader(savedPs.Get(), nullptr, 0);
    ID3D11ShaderResourceView* sT0 = savedT0.Get();
    c->PSSetShaderResources(0, 1, &sT0);
    ID3D11SamplerState* sS0 = savedS0.Get();
    c->PSSetSamplers(0, 1, &sS0);
    ID3D11Buffer* sCb8 = savedCb8.Get();
    c->PSSetConstantBuffers(8, 1, &sCb8);

    return scratch->upSrv.Get();
}

}  // namespace

void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len) {
    if (!ps || !code || len < 32) return;
    {
        std::lock_guard lock(g_m);
        g_roles.erase(ps);
    }

    const bool maybeTone = ContainsToken(code, len, "HDRSceneInput_tex") && ContainsToken(code, len, "cInsomniac0");
    const bool maybeAdapt = ContainsToken(code, len, "luminanceConvergence_tex") && ContainsToken(code, len, "convergenceFactor");
    const bool maybeBloom = ContainsToken(code, len, "bloomLowerThreshold") || ContainsToken(code, len, "bloomThresholdOffsets");
    if (!maybeTone && !maybeAdapt && !maybeBloom) return;

    ComPtr<ID3D11ShaderReflection> ref;
    if (FAILED(D3DReflect(code, len, IID_PPV_ARGS(ref.GetAddressOf())))) return;
    D3D11_SHADER_DESC sd{};
    if (FAILED(ref->GetDesc(&sd))) return;

    bool hasHdrScene = false, hasLumIn = false, hasLumConv = false;
    bool hasBloomTex = false, hasLutTex = false;
    UINT hdrSlot = UINT_MAX, lumInSlot = UINT_MAX, lumConvSlot = UINT_MAX;
    UINT bloomSlot = UINT_MAX, lutSlot = UINT_MAX;
    D3D_SRV_DIMENSION lutDim = D3D_SRV_DIMENSION_UNKNOWN;
    std::unordered_map<std::string, UINT> cbSlots;

    bool hasInsomniac0 = false, hasConvFactor = false, hasBloomThr = false;
    bool hasColourCube = false;
    UINT insomniacSlot = UINT_MAX, insomniacOff = UINT_MAX;
    UINT convSlot = UINT_MAX, convOff = UINT_MAX;
    UINT colourCubeSlot = UINT_MAX, colourCubeOff = UINT_MAX;

    for (UINT i = 0; i < sd.BoundResources; ++i) {
        D3D11_SHADER_INPUT_BIND_DESC b{};
        if (FAILED(ref->GetResourceBindingDesc(i, &b)) || !b.Name) continue;
        if (b.Type == D3D_SIT_CBUFFER) {
            cbSlots[b.Name] = b.BindPoint;
        } else if (b.Type == D3D_SIT_TEXTURE) {
            if (strcmp(b.Name, "HDRSceneInput_tex") == 0) { hasHdrScene = true; hdrSlot = b.BindPoint; }
            if (strcmp(b.Name, "bloomInput0_tex") == 0) { hasBloomTex = true; bloomSlot = b.BindPoint; }
            if (strcmp(b.Name, "postProcessingInput_tex") == 0) {
                hasLutTex = true;
                lutSlot = b.BindPoint;
                lutDim = b.Dimension;
            }
            if (strcmp(b.Name, "luminanceInput_tex") == 0) { hasLumIn = true; lumInSlot = b.BindPoint; }
            if (strcmp(b.Name, "luminanceConvergence_tex") == 0) { hasLumConv = true; lumConvSlot = b.BindPoint; }
        }
    }
    for (UINT i = 0; i < sd.ConstantBuffers; ++i) {
        ID3D11ShaderReflectionConstantBuffer* cb = ref->GetConstantBufferByIndex(i);
        D3D11_SHADER_BUFFER_DESC bd{};
        if (!cb || FAILED(cb->GetDesc(&bd))) continue;
        const UINT slot = bd.Name && cbSlots.count(bd.Name) ? cbSlots[bd.Name] : UINT_MAX;
        for (UINT v = 0; v < bd.Variables; ++v) {
            ID3D11ShaderReflectionVariable* var = cb->GetVariableByIndex(v);
            D3D11_SHADER_VARIABLE_DESC vd{};
            if (!var || FAILED(var->GetDesc(&vd)) || !vd.Name || !(vd.uFlags & D3D_SVF_USED)) continue;
            if (strcmp(vd.Name, "cInsomniac0") == 0) {
                hasInsomniac0 = true;
                insomniacSlot = slot;
                insomniacOff = vd.StartOffset;
            }
            if (strcmp(vd.Name, "colourCubeIntensity") == 0) {
                hasColourCube = true;
                colourCubeSlot = slot;
                colourCubeOff = vd.StartOffset;
            }
            if (strcmp(vd.Name, "convergenceFactor") == 0) {
                hasConvFactor = true;
                convSlot = slot;
                convOff = vd.StartOffset;
            }
            if (strcmp(vd.Name, "bloomLowerThreshold") == 0) hasBloomThr = true;
        }
    }

    ShaderRole role = ShaderRole::None;
    if (hasHdrScene && hasInsomniac0) {
        const bool slotsOk = hdrSlot == 1u && (!hasBloomTex || bloomSlot == 0u) &&
                             (!hasLutTex || (lutSlot == 2u && lutDim == D3D_SRV_DIMENSION_TEXTURE3D)) &&
                             insomniacSlot == 0u && insomniacOff == 64u &&
                             (!hasColourCube || (colourCubeSlot == 0u && colourCubeOff == 132u));
        if (slotsOk) {
            role = ShaderRole::Tonemap;
        } else {
            Log("Lighting postprocess: WARNING: Tonemap PS %p layout mismatch (hdr=t%u bloom=t%u lut=t%u dim=%d "
                "cInsomniac0=cb%u+%u colourCube=cb%u+%u); leaving stock",
                ps, hdrSlot, bloomSlot, lutSlot, (int)lutDim, insomniacSlot, insomniacOff,
                colourCubeSlot, colourCubeOff);
        }
    } else if (hasLumIn && hasLumConv && hasConvFactor) {
        const bool slotsOk = lumInSlot == 0u && lumConvSlot == 1u && convSlot == 0u && convOff == 404u;
        if (slotsOk) {
            role = ShaderRole::Adapt;
        } else {
            Log("Lighting postprocess: WARNING: Adapt PS %p layout mismatch (lumIn=t%u lumConv=t%u "
                "convergenceFactor=cb%u+%u); leaving stock",
                ps, lumInSlot, lumConvSlot, convSlot, convOff);
        }
    } else if (hasBloomThr) {
        role = ShaderRole::GameBloom;
    }

    if (role != ShaderRole::None) {
        std::lock_guard lock(g_m);
        g_roles[ps] = role;
        Log("Lighting postprocess: classified PS %p as %s",
            ps, role == ShaderRole::Tonemap ? "Tonemap" : role == ShaderRole::Adapt ? "Adapt" : "GameBloom");
    }
}

ShaderRole Classify(ID3D11PixelShader* ps) {
    if (!ps) return ShaderRole::None;
    std::lock_guard lock(g_m);
    const auto it = g_roles.find(ps);
    return it == g_roles.end() ? ShaderRole::None : it->second;
}

void OnFrameStart(ID3D11DeviceContext* imm, const Settings& s) {
    g_gameBloomLastFrame = g_gameBloomThisFrame;
    g_gameBloomThisFrame = false;
    PollShaderHotReload(imm, s);
}

bool BeforeDraw(ID3D11DeviceContext* c, ID3D11PixelShader* ps, ID3D11Buffer* cb8, const Settings& s) {
    if (!c || !ps || !cb8 || !s.enabled) return false;
    const ShaderRole role = Classify(ps);
    if (role == ShaderRole::GameBloom) {
        g_gameBloomThisFrame = true;
        return false;
    }
    if (role == ShaderRole::None) return false;

    ComPtr<ID3D11Device> dev;
    c->GetDevice(&dev);
    if (!dev || !EnsurePipeline(dev.Get())) return false;

    const bool useBuiltin = role == ShaderRole::Tonemap &&
                            (s.bloomMode == BloomMode::Builtin ||
                             (s.bloomMode == BloomMode::Auto && !g_gameBloomThisFrame && !g_gameBloomLastFrame)) &&
                            s.bloomStrength > 0.001f;
    const bool bloomOff = s.bloomMode == BloomMode::Off || s.bloomStrength <= 0.001f;

    ID3D11ShaderResourceView* bloomSrv = nullptr;
    if (useBuiltin) {
        const LightingCbData cb = BuildCbData(s, true, false);
        c->UpdateSubresource(cb8, 0, nullptr, &cb, 0, 0);
        bloomSrv = RunBuiltinBloom(c, cb8);
    }
    const LightingCbData cb = BuildCbData(s, bloomSrv != nullptr, bloomOff);
    c->UpdateSubresource(cb8, 0, nullptr, &cb, 0, 0);

    {
        mvrpass::OwnCalls ownMvr;
        c->PSGetConstantBuffers(8, 1, &g_origCb8);
        c->PSSetConstantBuffers(8, 1, &cb8);
    }
    g_restoreCb8 = true;

    if (bloomSrv) {
        clones::RawScope rawClones;
        c->PSGetShaderResources(0, 1, &g_origT0);
        c->PSSetShaderResources(0, 1, &bloomSrv);
        g_restoreT0 = true;
    }

    ID3D11PixelShader* replacement = role == ShaderRole::Tonemap
        ? (g_p.customTonemapPs ? g_p.customTonemapPs.Get() : g_p.tonemapPs.Get())
        : g_p.adaptPs.Get();

    if (role == ShaderRole::Tonemap && !g_loggedTonemap) {
        g_loggedTonemap = true;
        Log("Lighting postprocess: tonemap active (mode=%d, bloom=%s)",
            (int)s.tonemapper, bloomSrv ? "builtin-karis" : g_gameBloomThisFrame ? "game-tamed" : "off");
    } else if (role == ShaderRole::Adapt && !g_loggedAdapt) {
        g_loggedAdapt = true;
        Log("Lighting postprocess: bounded auto-exposure active (logLum %.2f..%.2f, speed x%.2f)",
            s.exposureMin, s.exposureMax, s.adaptationSpeed);
    }

    g_origPs = ps;
    {
        mvrpass::OwnCalls ownMvr;
        c->PSSetShader(replacement, nullptr, 0);
    }
    g_restorePs = true;
    return true;
}

void AfterDraw(ID3D11DeviceContext* c) {
    if (g_restorePs) {
        g_restorePs = false;
        mvrpass::OwnCalls ownMvr;
        c->PSSetShader(g_origPs.Get(), nullptr, 0);
        g_origPs.Reset();
    }
    if (g_restoreT0) {
        g_restoreT0 = false;
        clones::RawScope rawClones;
        ID3D11ShaderResourceView* v = g_origT0.Get();
        c->PSSetShaderResources(0, 1, &v);
        g_origT0.Reset();
    }
    if (g_restoreCb8) {
        g_restoreCb8 = false;
        mvrpass::OwnCalls ownMvr;
        ID3D11Buffer* b = g_origCb8.Get();
        c->PSSetConstantBuffers(8, 1, &b);
        g_origCb8.Reset();
    }
}

bool GameBloomSeenLastFrame() { return g_gameBloomLastFrame || g_gameBloomThisFrame; }

void Shutdown() {
    g_restorePs = g_restoreCb8 = g_restoreT0 = false;
    g_origPs.Reset();
    g_origCb8.Reset();
    g_origT0.Reset();
    g_loggedTonemap = g_loggedAdapt = false;
    g_gameBloomThisFrame = g_gameBloomLastFrame = false;
    g_lastReloadCheckMs = -10000.0;
    g_lastWriteTime = FILETIME{};
    g_hasCustomFile = false;
    for (auto& b : g_bloom) b = BloomScratch{};
    g_bloomNext = 0;
    g_p = Pipeline{};
    std::lock_guard lock(g_m);
    g_roles.clear();
}

}  // namespace qvfr::lighting::postprocess
