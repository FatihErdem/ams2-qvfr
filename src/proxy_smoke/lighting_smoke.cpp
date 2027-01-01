// --lighting: verifies all pillars of the modular lighting engine (src/render/lighting/) on a real D3D11 device:
// 1. Deferred cockpit_light_fix + live cb8 specular soft-knee (unshadowed & shadowed) + max_outer_lights culling
// 2. Ambient IBL dielectric F0 patch (0.06 -> 0.04 via cb8) + ambientScale
// 3. Reflection 1.6x cubemap multiplier calibration (ExecuteCommandList-safe CreatePixelShader filter)
// 4. Post-process CHDRProcessing tonemapper (AgX / GT7 / PbrNeutral vs Game Insomniac) + built-in Karis bloom
// 5. Post-process PSAdapt bounded exposure clamping (+50.0 -> maxLogLum)
// 6. Deep 1-frame pipeline probe (report.txt + .asm/.dxbc shader dumps)
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "common.h"
#include "lighting/lighting.h"

namespace {

using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

const char* kVsSrc = R"(
struct VSOut {
    float4 pos : SV_Position;
    float4 v1  : TEXCOORD0;
    float4 v2  : TEXCOORD1;
};
cbuffer VsCb : register(b0) { float4 v2Val; float4 v1Val; };
VSOut main(uint id : SV_VertexID) {
    VSOut o;
    float2 p = float2((id == 1) ? 3.0 : -1.0, (id == 2) ? -3.0 : 1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.v1 = v1Val;
    o.v2 = v2Val;
    return o;
}
)";

const char* kUnshadowedPsSrc = R"(
cbuffer LightCb : register(b0) {
    float4 pad0[4];
    float4 lightViewPos;
    float4 lightColour;
};
cbuffer CommonBuf2 : register(b12) {
    float4 cb12Pad[4];
    float4 viewI[4];
};
struct PSOut {
    float4 o0 : SV_Target0;
    float4 o1 : SV_Target1;
};
PSOut main(float4 pos : SV_Position, float4 v1 : TEXCOORD0, float4 v2 : TEXCOORD1) {
    float nd = v2.x / v2.w;
    float k = saturate(1.0 + 1e-6 * (lightViewPos.x + viewI[3].y + nd + v2.z));
    float3 c = lightColour.rgb * k;
    PSOut o;
    o.o0 = float4(c, 1.0);
    o.o1 = float4(c * 4.0, 1.0);
    return o;
}
)";

const char* kShadowedPsSrc = R"(
cbuffer LightCb : register(b0) {
    float4 pad0[4];
    float4 lightViewPos;
    float4 lightColour;
    float4 cShadowMatrix[4];
};
cbuffer CommonBuf2 : register(b12) {
    float4 cb12Pad[4];
    float4 viewI[4];
};
struct PSOut {
    float4 o0 : SV_Target0;
    float4 o1 : SV_Target1;
};
PSOut main(float4 pos : SV_Position, float4 v1 : TEXCOORD0, float4 v2 : TEXCOORD1) {
    float nd = v2.x / v2.w;
    float3 c = lightColour.rgb + 1e-6 * (lightViewPos.x + cShadowMatrix[0].x + viewI[0].x + nd);
    PSOut o;
    o.o0 = float4(c, 1.0);
    o.o1 = float4(c * 4.0, 1.0);
    return o;
}
)";

// Mirrors AMS2 ambient IBL PS: irradianceMap_tex Cube + mad(..., 0.94, 0.06) Fresnel.
const char* kAmbientPsSrc = R"(
TextureCube<float4> irradianceMap_tex : register(t0);
SamplerState s0 : register(s0);
cbuffer AmbCb : register(b0) { float4 fresnelInput; };
struct PSOut {
    float4 o0 : SV_Target0;
    float4 o1 : SV_Target1;
};
PSOut main(float4 pos : SV_Position, float4 v1 : TEXCOORD0, float4 v2 : TEXCOORD1) {
    float3 env = irradianceMap_tex.Sample(s0, float3(0, 1, 0)).rgb;
    float f = fresnelInput.x * 0.94 + 0.06;
    PSOut o;
    o.o0 = float4(env, 0.0);
    o.o1 = float4(env * f, 0.0);
    return o;
}
)";

// Mirrors AMS2 CPhase3Render cubemap PS with hardcoded 1.6x boost (both xyzw and yzw immediate4 layouts).
const char* kCubeReflPsSrc = R"(
TextureCube<float4> environmentMap_tex : register(t0);
SamplerState s0 : register(s0);
float4 main(float4 pos : SV_Position, float4 v1 : TEXCOORD0, float4 v2 : TEXCOORD1) : SV_Target0 {
    float3 r = environmentMap_tex.Sample(s0, float3(0, 1, 0)).rgb * 1.6;
    return float4(r, 1.0);
}
)";
const char* kCubeReflYzwPsSrc = R"(
TextureCube<float4> environmentMap_tex : register(t0);
SamplerState s0 : register(s0);
float4 main(float4 pos : SV_Position, float4 v1 : TEXCOORD0, float4 v2 : TEXCOORD1) : SV_Target0 {
    float3 s = environmentMap_tex.Sample(s0, float3(0, 1, 0)).rgb;
    float4 v = float4(0.0, s) * float4(0.0, 1.6, 1.6, 1.6);
    return v;
}
)";

// Mirrors AMS2 CHDRProcessing tonemap PS (t0 bloom, t1 HDRScene, t2 3D LUT, cInsomniac0..2, cb0[8].y LUT intensity).
const char* kTonemapPsSrc = R"(
Texture2D<float4> bloomInput0_tex : register(t0);
Texture2D<float4> HDRSceneInput_tex : register(t1);
Texture3D<float4> postProcessingInput_tex : register(t2);
SamplerState s0 : register(s0);
SamplerState s1 : register(s1);
cbuffer PostCB : register(b0) {
    float4 cb0_0;
    float4 cb0_1;
    float4 sceneClamp;
    float4 cb0_3;
    float4 cInsomniac0;
    float4 cInsomniac1;
    float4 cInsomniac2;
    float4 cb0_7;
    float4 colourCubeRow;
};
float4 main(float4 pos : SV_Position, float4 v1 : TEXCOORD0, float4 v2 : TEXCOORD1) : SV_Target0 {
    float3 b = bloomInput0_tex.Sample(s0, min(v1.xy, sceneClamp.xy)).rgb;
    float3 s = HDRSceneInput_tex.Sample(s0, v1.xy).rgb;
    float3 h = (s + b) * v1.z;
    float3 lo = (cInsomniac0.x * h + cInsomniac0.z) / (cInsomniac0.y * h + cInsomniac0.w);
    float3 hi = (cInsomniac1.x * h + cInsomniac1.z) / (cInsomniac1.y * h + cInsomniac1.w);
    float3 m = saturate((h < cInsomniac2.x) ? lo : hi);
    float3 lut = postProcessingInput_tex.Sample(s1, (m * 31.0 + 0.5) / 32.0).rgb;
    return float4(lerp(m, lut, colourCubeRow.y), 0.0);
}
)";

// Mirrors AMS2 CHDRProcessing temporal exposure adaptation PS (empty input sig, cb0[25].y = convergenceFactor).
const char* kAdaptPsSrc = R"(
Texture2D<float4> luminanceInput_tex : register(t0);
Texture2D<float4> luminanceConvergence_tex : register(t1);
SamplerState s0 : register(s0);
cbuffer AdaptCB : register(b0) {
    float4 pad[25];
    float pad25x;
    float convergenceFactor;
    float2 pad25zw;
};
float4 main() : SV_Target0 {
    float2 prev = luminanceConvergence_tex.Sample(s0, float2(0.5, 0.5)).xy;
    float2 cur  = luminanceInput_tex.Sample(s0, float2(0.5, 0.5)).xy;
    float k = convergenceFactor;
    return float4(lerp(prev, cur, k), 0.0, 1.0);
}
)";

struct LightCbData {
    float pad0[16];
    float lightViewPos[4];
    float lightColour[4];
};
struct CommonCb12Data {
    float pad[16];
    float viewI[16];
};
struct VsCbData {
    float v2[4];
    float v1[4];
};

bool Compile(const char* src, const char* target, ComPtr<ID3DBlob>& out) {
    ComPtr<ID3DBlob> err;
    const HRESULT hr = D3DCompile(src, strlen(src), nullptr, nullptr, nullptr, "main", target,
                                  D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &out, &err);
    if (FAILED(hr)) {
        printf("  FAIL: D3DCompile(%s): %s\n", target, err ? (const char*)err->GetBufferPointer() : "?");
        return false;
    }
    return true;
}

std::string ReadAll(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

int RunLighting() {
    printf("Lighting engine smoke (--lighting)\n");
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0,
                                   D3D11_SDK_VERSION, &dev, nullptr, &ctx);
    if (FAILED(hr) || !dev || !ctx) {
        hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0,
                               D3D11_SDK_VERSION, &dev, nullptr, &ctx);
    }
    if (FAILED(hr) || !dev || !ctx) {
        printf("  FAIL: D3D11CreateDevice failed\n");
        return 1;
    }

    int failures = 0;
    auto check = [&](bool ok, const char* msg) {
        printf("  %s: %s\n", ok ? "ok  " : "FAIL", msg);
        if (!ok) ++failures;
    };

    ComPtr<ID3DBlob> vsBlob, unshBlob, shadBlob, ambBlob, cubeBlob, cubeYzwBlob, tmBlob, adaptBlob;
    if (!Compile(kVsSrc, "vs_5_0", vsBlob) || !Compile(kUnshadowedPsSrc, "ps_5_0", unshBlob) ||
        !Compile(kShadowedPsSrc, "ps_5_0", shadBlob) || !Compile(kAmbientPsSrc, "ps_5_0", ambBlob) ||
        !Compile(kCubeReflPsSrc, "ps_5_0", cubeBlob) || !Compile(kCubeReflYzwPsSrc, "ps_5_0", cubeYzwBlob) ||
        !Compile(kTonemapPsSrc, "ps_5_0", tmBlob) || !Compile(kAdaptPsSrc, "ps_5_0", adaptBlob))
        return 1;

    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> unshPs, shadPs, ambPs, cubePs, tmPs, adaptPs;
    check(SUCCEEDED(dev->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &vs)), "create VS");
    check(SUCCEEDED(dev->CreatePixelShader(unshBlob->GetBufferPointer(), unshBlob->GetBufferSize(), nullptr, &unshPs)), "create unshadowed PS");
    check(SUCCEEDED(dev->CreatePixelShader(shadBlob->GetBufferPointer(), shadBlob->GetBufferSize(), nullptr, &shadPs)), "create shadowed PS");
    check(SUCCEEDED(dev->CreatePixelShader(ambBlob->GetBufferPointer(), ambBlob->GetBufferSize(), nullptr, &ambPs)), "create ambient IBL PS");
    check(SUCCEEDED(dev->CreatePixelShader(cubeBlob->GetBufferPointer(), cubeBlob->GetBufferSize(), nullptr, &cubePs)), "create cubemap reflection PS");
    check(SUCCEEDED(dev->CreatePixelShader(tmBlob->GetBufferPointer(), tmBlob->GetBufferSize(), nullptr, &tmPs)), "create tonemap PS");
    check(SUCCEEDED(dev->CreatePixelShader(adaptBlob->GetBufferPointer(), adaptBlob->GetBufferSize(), nullptr, &adaptPs)), "create adapt PS");

    // Reset state & test disabled config.
    qvfr::lighting::Shutdown();
    qvfr::WritableCfg().cockpitLightFix = false;
    qvfr::WritableCfg().lighting.enabled = false;
    qvfr::lighting::OnFrameStart(ctx.Get());
    check(!qvfr::lighting::Enabled() && !qvfr::lighting::Active(), "disabled config leaves Active() false");

    // Enable Natural preset + register shaders.
    qvfr::WritableCfg().cockpitLightFix = true;
    qvfr::lighting::ApplyPreset(qvfr::lighting::Preset::Natural, qvfr::WritableCfg().lighting);
    qvfr::WritableCfg().lighting.toggleKey = 0;  // avoid interfering with desktop keys during test
    qvfr::lighting::OnPixelShaderMade(unshPs.Get(), unshBlob->GetBufferPointer(), unshBlob->GetBufferSize());
    qvfr::lighting::OnPixelShaderMade(shadPs.Get(), shadBlob->GetBufferPointer(), shadBlob->GetBufferSize());
    qvfr::lighting::OnPixelShaderMade(ambPs.Get(), ambBlob->GetBufferPointer(), ambBlob->GetBufferSize());
    qvfr::lighting::OnPixelShaderMade(tmPs.Get(), tmBlob->GetBufferPointer(), tmBlob->GetBufferSize());
    qvfr::lighting::OnPixelShaderMade(adaptPs.Get(), adaptBlob->GetBufferPointer(), adaptBlob->GetBufferSize());
    qvfr::lighting::OnFrameStart(ctx.Get());
    check(qvfr::lighting::Enabled() && !qvfr::lighting::Active(), "enabled config keeps Active() false outside Phase2/HDR");

    // Reflection 1.6x cubemap filter check (both {1.6,1.6,1.6,0} and {0,1.6,1.6,1.6} layouts).
    std::vector<uint8_t> reflPatched;
    const bool didPatchRefl = qvfr::lighting::FilterPixelShader(cubeBlob->GetBufferPointer(), cubeBlob->GetBufferSize(), reflPatched);
    check(didPatchRefl && !reflPatched.empty(), "reflections::FilterPixelShader patches 1.6x cubemap shader");
    std::vector<uint8_t> reflYzwPatched;
    const bool didPatchReflYzw = qvfr::lighting::FilterPixelShader(cubeYzwBlob->GetBufferPointer(), cubeYzwBlob->GetBufferSize(), reflYzwPatched);
    check(didPatchReflYzw && !reflYzwPatched.empty(), "reflections::FilterPixelShader patches {0,1.6,1.6,1.6} cubemap shader");
    std::vector<uint8_t> nonCubePatched;
    check(!qvfr::lighting::FilterPixelShader(unshBlob->GetBufferPointer(), unshBlob->GetBufferSize(), nonCubePatched),
          "reflections::FilterPixelShader ignores non-cubemap shader");

    // Allocate render targets & textures.
    D3D11_TEXTURE2D_DESC td{};
    td.Width = 16;
    td.Height = 16;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    ComPtr<ID3D11Texture2D> rt0, rt1, stage0, stage1;
    dev->CreateTexture2D(&td, nullptr, &rt0);
    dev->CreateTexture2D(&td, nullptr, &rt1);
    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    dev->CreateTexture2D(&td, nullptr, &stage0);
    dev->CreateTexture2D(&td, nullptr, &stage1);
    ComPtr<ID3D11RenderTargetView> rtv0, rtv1;
    dev->CreateRenderTargetView(rt0.Get(), nullptr, &rtv0);
    dev->CreateRenderTargetView(rt1.Get(), nullptr, &rtv1);

    // Bright HDR scene texture (4.0, 2.0, 0.5, 1.0) + empty bloom texture (0,0,0,0).
    D3D11_TEXTURE2D_DESC hdrTd{};
    hdrTd.Width = 16; hdrTd.Height = 16; hdrTd.MipLevels = 1; hdrTd.ArraySize = 1;
    hdrTd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT; hdrTd.SampleDesc.Count = 1;
    hdrTd.Usage = D3D11_USAGE_DEFAULT; hdrTd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    std::vector<float> hdrInit(16 * 16 * 4);
    std::vector<float> zeroInit(16 * 16 * 4, 0.0f);
    for (int i = 0; i < 16 * 16; ++i) {
        hdrInit[i * 4 + 0] = 4.0f;
        hdrInit[i * 4 + 1] = 2.0f;
        hdrInit[i * 4 + 2] = 0.5f;
        hdrInit[i * 4 + 3] = 1.0f;
    }
    D3D11_SUBRESOURCE_DATA hdrSub{hdrInit.data(), 16 * 16, 0};
    D3D11_SUBRESOURCE_DATA zeroSub{zeroInit.data(), 16 * 16, 0};
    ComPtr<ID3D11Texture2D> hdrTex, bloomTex;
    dev->CreateTexture2D(&hdrTd, &hdrSub, &hdrTex);
    dev->CreateTexture2D(&hdrTd, &zeroSub, &bloomTex);
    ComPtr<ID3D11ShaderResourceView> hdrSrv, bloomSrv;
    dev->CreateShaderResourceView(hdrTex.Get(), nullptr, &hdrSrv);
    dev->CreateShaderResourceView(bloomTex.Get(), nullptr, &bloomSrv);

    // 1x1 white cubemap (1,1,1,1) for ambient F0 & reflection test.
    D3D11_TEXTURE2D_DESC cubeTd{};
    cubeTd.Width = 1; cubeTd.Height = 1; cubeTd.MipLevels = 1; cubeTd.ArraySize = 6;
    cubeTd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT; cubeTd.SampleDesc.Count = 1;
    cubeTd.Usage = D3D11_USAGE_DEFAULT; cubeTd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    cubeTd.MiscFlags = D3D11_RESOURCE_MISC_TEXTURECUBE;
    float whitePx[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    D3D11_SUBRESOURCE_DATA cubeSub[6];
    for (int i = 0; i < 6; ++i) cubeSub[i] = {whitePx, 16, 0};
    ComPtr<ID3D11Texture2D> cubeTex;
    dev->CreateTexture2D(&cubeTd, cubeSub, &cubeTex);
    ComPtr<ID3D11ShaderResourceView> cubeSrv;
    dev->CreateShaderResourceView(cubeTex.Get(), nullptr, &cubeSrv);

    // 2x2x2 identity 3D LUT.
    D3D11_TEXTURE3D_DESC lutTd{};
    lutTd.Width = 2; lutTd.Height = 2; lutTd.Depth = 2; lutTd.MipLevels = 1;
    lutTd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT; lutTd.Usage = D3D11_USAGE_DEFAULT;
    lutTd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    std::vector<float> lutData(2 * 2 * 2 * 4, 0.5f);
    D3D11_SUBRESOURCE_DATA lutSub{lutData.data(), 2 * 16, 2 * 2 * 16};
    ComPtr<ID3D11Texture3D> lutTex;
    dev->CreateTexture3D(&lutTd, &lutSub, &lutTex);
    ComPtr<ID3D11ShaderResourceView> lutSrv;
    dev->CreateShaderResourceView(lutTex.Get(), nullptr, &lutSrv);

    // 1x1 luminance textures for PSAdapt (+50.0, 0.75 current, 0.0, 0.25 prev).
    D3D11_TEXTURE2D_DESC lumTd = hdrTd;
    lumTd.Width = 1; lumTd.Height = 1;
    float lumCurPx[4] = {50.0f, 0.75f, 0.0f, 1.0f};
    float lumPrevPx[4] = {0.0f, 0.25f, 0.0f, 1.0f};
    D3D11_SUBRESOURCE_DATA lumCurSub{lumCurPx, 16, 0};
    D3D11_SUBRESOURCE_DATA lumPrevSub{lumPrevPx, 16, 0};
    ComPtr<ID3D11Texture2D> lumCurTex, lumPrevTex;
    dev->CreateTexture2D(&lumTd, &lumCurSub, &lumCurTex);
    dev->CreateTexture2D(&lumTd, &lumPrevSub, &lumPrevTex);
    ComPtr<ID3D11ShaderResourceView> lumCurSrv, lumPrevSrv;
    dev->CreateShaderResourceView(lumCurTex.Get(), nullptr, &lumCurSrv);
    dev->CreateShaderResourceView(lumPrevTex.Get(), nullptr, &lumPrevSrv);

    D3D11_SAMPLER_DESC sampDesc{};
    sampDesc.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sampDesc.AddressU = sampDesc.AddressV = sampDesc.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    ComPtr<ID3D11SamplerState> samp;
    dev->CreateSamplerState(&sampDesc, &samp);

    auto makeCb = [&](UINT bytes) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = bytes; bd.Usage = D3D11_USAGE_DEFAULT; bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        ComPtr<ID3D11Buffer> b;
        dev->CreateBuffer(&bd, nullptr, &b);
        return b;
    };
    ComPtr<ID3D11Buffer> vsCb = makeCb(sizeof(VsCbData));
    ComPtr<ID3D11Buffer> psCb0 = makeCb(sizeof(LightCbData));
    ComPtr<ID3D11Buffer> psCb12 = makeCb(sizeof(CommonCb12Data));
    ComPtr<ID3D11Buffer> ambCb = makeCb(16);
    ComPtr<ID3D11Buffer> tmCb = makeCb(144);
    ComPtr<ID3D11Buffer> adaptCb = makeCb(26 * 16);

    auto readback = [&](float out0[4], float out1[4]) {
        ctx->CopyResource(stage0.Get(), rt0.Get());
        ctx->CopyResource(stage1.Get(), rt1.Get());
        D3D11_MAPPED_SUBRESOURCE m0{}, m1{};
        if (SUCCEEDED(ctx->Map(stage0.Get(), 0, D3D11_MAP_READ, 0, &m0))) {
            memcpy(out0, m0.pData, 16);
            ctx->Unmap(stage0.Get(), 0);
        }
        if (SUCCEEDED(ctx->Map(stage1.Get(), 0, D3D11_MAP_READ, 0, &m1))) {
            memcpy(out1, m1.pData, 16);
            ctx->Unmap(stage1.Get(), 0);
        }
    };

    auto evalPhase2 = [&](ID3D11PixelShader* ps, float depthM, const float lightPos[3], const float viewI[16],
                          float out0[4], float out1[4], bool* wasSkipped = nullptr) {
        VsCbData vcb{{depthM / 10.0f, 0.0f, 10.0f, 1.0f}, {0.5f, 0.5f, 1.0f, 0.0f}};
        LightCbData lcb{};
        memcpy(lcb.lightViewPos, lightPos, 12);
        lcb.lightColour[0] = 0.8f; lcb.lightColour[1] = 0.6f; lcb.lightColour[2] = 0.4f; lcb.lightColour[3] = 1.0f;
        CommonCb12Data c12{};
        memcpy(c12.viewI, viewI, sizeof(c12.viewI));
        ctx->UpdateSubresource(vsCb.Get(), 0, nullptr, &vcb, 0, 0);
        ctx->UpdateSubresource(psCb0.Get(), 0, nullptr, &lcb, 0, 0);
        ctx->UpdateSubresource(psCb12.Get(), 0, nullptr, &c12, 0, 0);

        ID3D11RenderTargetView* rtvs[2] = {rtv0.Get(), rtv1.Get()};
        ctx->OMSetRenderTargets(2, rtvs, nullptr);
        D3D11_VIEWPORT vp{0, 0, 16, 16, 0, 1};
        ctx->RSSetViewports(1, &vp);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->IASetInputLayout(nullptr);
        ctx->VSSetShader(vs.Get(), nullptr, 0);
        ID3D11Buffer* vb = vsCb.Get();
        ctx->VSSetConstantBuffers(0, 1, &vb);
        ctx->PSSetShader(ps, nullptr, 0);
        ID3D11Buffer* pb0 = psCb0.Get();
        ID3D11Buffer* pb12 = psCb12.Get();
        ctx->PSSetConstantBuffers(0, 1, &pb0);
        ctx->PSSetConstantBuffers(12, 1, &pb12);

        const bool skip = qvfr::lighting::BeforeDraw(ctx.Get(), false, 3);
        if (wasSkipped) *wasSkipped = skip;
        if (!skip) {
            ctx->Draw(3, 0);
            qvfr::lighting::AfterDraw(ctx.Get());
        }
        readback(out0, out1);
    };

    const float idViewI[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    const float carLight[3] = {0.0f, 0.0f, -5.0f};
    const float c45 = 0.70710678f;
    const float pitchedViewI[16] = {1, 0, 0, 0, 0, c45, -c45, 0, 0, c45, c45, 0, 0, 0, 0, 1};
    const float overheadLight[3] = {0.0f, 4.0f * c45, 4.0f * c45};

    // --- 1. Deferred local lights (cockpit fix + live spec soft-knee + shadowed + culling) ---
    qvfr::lighting::BeginGroup(0);
    const int p2Tok = qvfr::lighting::BeginTask("CPhase2Render", 0, true, false);
    check(qvfr::lighting::Active(), "Active() true inside CPhase2Render");

    float o0[4]{}, o1[4]{};
    evalPhase2(unshPs.Get(), 1.0f, carLight, idViewI, o0, o1);
    check(std::fabs(o0[0]) < 1e-4f && std::fabs(o1[0]) < 1e-4f,
          "cockpit depth 1.0 m + car headlight -> faded to 0");

    // Outside cockpit 3.0 m: diffuse=0.8 preserved, raw spec=3.2 rolled off by (3.2*0.65)/(1+3.2*0.45)=0.8525.
    evalPhase2(unshPs.Get(), 3.0f, carLight, idViewI, o0, o1);
    check(std::fabs(o0[0] - 0.8f) < 1e-3f && o1[0] > 0.75f && o1[0] < 0.95f,
          "outside cockpit 3.0 m -> diffuse 100%, spec rolled off via cb8");

    evalPhase2(unshPs.Get(), 1.0f, overheadLight, pitchedViewI, o0, o1);
    check(std::fabs(o0[0] - 0.8f) < 1e-3f && o1[0] > 0.75f,
          "cockpit depth 1.0 m + overhead lamp (45 deg pitch) -> preserved");

    // Shadowed light PS keeps diffuse at 1.0 m, rolls off spec via cb8.
    evalPhase2(shadPs.Get(), 1.0f, carLight, idViewI, o0, o1);
    check(std::fabs(o0[0] - 0.8f) < 1e-3f && o1[0] > 0.75f && o1[0] < 0.95f,
          "shadowed light PS keeps diffuse at 1.0 m and applies spec soft-knee");

    // --- 2. Ambient IBL F0 patch (0.06 -> 0.04 at normal incidence, fresnelInput=0) ---
    const float fresZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ctx->UpdateSubresource(ambCb.Get(), 0, nullptr, fresZero, 0, 0);
    ID3D11Buffer* ab = ambCb.Get();
    ctx->PSSetConstantBuffers(0, 1, &ab);
    ID3D11ShaderResourceView* cs = cubeSrv.Get();
    ctx->PSSetShaderResources(0, 1, &cs);
    ID3D11SamplerState* ss = samp.Get();
    ctx->PSSetSamplers(0, 1, &ss);
    ctx->PSSetShader(ambPs.Get(), nullptr, 0);
    qvfr::lighting::BeforeDraw(ctx.Get(), false, 3);
    ctx->Draw(3, 0);
    qvfr::lighting::AfterDraw(ctx.Get());
    readback(o0, o1);
    check(std::fabs(o0[0] - 1.0f) < 1e-3f && std::fabs(o1[0] - 0.04f) < 1e-3f,
          "ambient IBL dielectric F0 patched live from 0.06 -> 0.04");

    // --- 3. Peripheral light culling (max_outer_lights = 1) ---
    qvfr::WritableCfg().lighting.maxOuterLights = 1;
    qvfr::lighting::OnFrameStart(ctx.Get());
    bool skip1 = false, skip2 = false;
    evalPhase2(unshPs.Get(), 3.0f, carLight, idViewI, o0, o1, &skip1);
    evalPhase2(unshPs.Get(), 3.0f, carLight, idViewI, o0, o1, &skip2);
    check(!skip1 && skip2, "max_outer_lights=1 allows 1st OuterL unshadowed light and skips 2nd");
    qvfr::WritableCfg().lighting.maxOuterLights = 0;

    qvfr::lighting::EndTask(p2Tok);
    qvfr::lighting::EndGroup();
    check(!qvfr::lighting::Active(), "Active() false after CPhase2Render");

    // --- 4. Post-process CHDRProcessing: Tonemapper (AgX) + Built-in Karis Bloom + Bounded Exposure Adapt ---
    qvfr::lighting::OnFrameStart(ctx.Get());
    qvfr::lighting::BeginGroup(0);
    const int hdrTok = qvfr::lighting::BeginTask("CHDRProcessing", 0, false, true);
    check(qvfr::lighting::Active(), "Active() true inside CHDRProcessing");

    // Bounded adaptation: prev=(0.0, 0.25), cur=(+50.0, 0.75), cb0[25].y=1.0, adaptSpeed=0.6 ->
    // cur.x clamped to exposureMax (3.5), lerped at k=0.6 -> x=2.10, y=0.55.
    {
        const auto& ls = qvfr::WritableCfg().lighting;
        float adaptData[26 * 4] = {};
        adaptData[25 * 4 + 1] = 1.0f;  // convergenceFactor = 1.0
        ctx->UpdateSubresource(adaptCb.Get(), 0, nullptr, adaptData, 0, 0);
        ID3D11RenderTargetView* rtv = rtv0.Get();
        ctx->OMSetRenderTargets(1, &rtv, nullptr);
        ctx->PSSetShader(adaptPs.Get(), nullptr, 0);
        ID3D11ShaderResourceView* srvs[2] = {lumCurSrv.Get(), lumPrevSrv.Get()};
        ctx->PSSetShaderResources(0, 2, srvs);
        ID3D11Buffer* acb = adaptCb.Get();
        ctx->PSSetConstantBuffers(0, 1, &acb);
        qvfr::lighting::BeforeDraw(ctx.Get(), false, 3);
        ctx->Draw(3, 0);
        qvfr::lighting::AfterDraw(ctx.Get());
        readback(o0, o1);
        const float k = ls.adaptationSpeed;
        const float expectedX = ls.exposureMax * k;
        const float expectedY = 0.25f + (0.75f - 0.25f) * k;
        const bool ok = std::fabs(o0[0] - expectedX) < 1e-2f && std::fabs(o0[1] - expectedY) < 1e-2f;
        if (!ok) printf("    (got o0=%.3f,%.3f expected=%.3f,%.3f)\n", o0[0], o0[1], expectedX, expectedY);
        check(ok, "PSAdapt clamps extreme luminance (+50.0 -> exposureMax=3.5), scales speed, and preserves .y");
    }

    // Tonemap AgX with built-in Karis bloom (game bloom texture is empty).
    {
        VsCbData vcb{{0, 0, 1, 1}, {0.5f, 0.5f, 1.0f, 0.0f}};
        ctx->UpdateSubresource(vsCb.Get(), 0, nullptr, &vcb, 0, 0);
        float tmData[36] = {};
        tmData[2 * 4 + 0] = 1.0f; tmData[2 * 4 + 1] = 1.0f;  // sceneClamp
        tmData[4 * 4 + 0] = 1.0f; tmData[4 * 4 + 3] = 1.0f;  // cInsomniac0
        tmData[5 * 4 + 0] = 1.0f; tmData[5 * 4 + 3] = 1.0f;  // cInsomniac1
        tmData[6 * 4 + 0] = 1.0f;                            // cInsomniac2
        tmData[8 * 4 + 1] = 0.0f;                            // colourCubeIntensity = 0 (no LUT)
        ctx->UpdateSubresource(tmCb.Get(), 0, nullptr, tmData, 0, 0);

        ID3D11RenderTargetView* rtv = rtv0.Get();
        ctx->OMSetRenderTargets(1, &rtv, nullptr);
        ctx->PSSetShader(tmPs.Get(), nullptr, 0);
        ID3D11ShaderResourceView* srvs[3] = {bloomSrv.Get(), hdrSrv.Get(), lutSrv.Get()};
        ctx->PSSetShaderResources(0, 3, srvs);
        ID3D11SamplerState* samps[2] = {samp.Get(), samp.Get()};
        ctx->PSSetSamplers(0, 2, samps);
        ID3D11Buffer* tcb = tmCb.Get();
        ctx->PSSetConstantBuffers(0, 1, &tcb);

        qvfr::lighting::BeforeDraw(ctx.Get(), false, 3);
        ctx->Draw(3, 0);
        qvfr::lighting::AfterDraw(ctx.Get());
        readback(o0, o1);
        // Bright orange HDR (4.0, 2.0, 0.5) under AgX should be smoothly rolled off in linear [0, 1]
        // (not clipped to 1.0,1.0,1.0 and not double-gamma'd) and keep original PS restored.
        check(o0[0] > 0.30f && o0[0] < 0.99f && o0[0] > o0[1] && o0[1] > o0[2] && o0[2] > 0.03f,
              "PSTonemap (AgX + built-in Karis bloom) rolls off HDR (4,2,0.5) in linear space without clipping");
        ComPtr<ID3D11PixelShader> restored;
        ctx->PSGetShader(&restored, nullptr, nullptr);
        check(restored.Get() == tmPs.Get(), "tonemap original PS restored after draw");

        // Linear mid-grey (0.18) verification for AgX, GT7 & PBR Neutral + alternating bloom scratch sizes (16x16 <-> 32x32).
        D3D11_TEXTURE2D_DESC midTd = hdrTd;
        std::vector<float> mid16(16 * 16 * 4);
        for (int i = 0; i < 16 * 16; ++i) {
            mid16[i * 4 + 0] = 0.18f; mid16[i * 4 + 1] = 0.18f; mid16[i * 4 + 2] = 0.18f; mid16[i * 4 + 3] = 1.0f;
        }
        D3D11_SUBRESOURCE_DATA mid16Sub{mid16.data(), 16 * 16, 0};
        ComPtr<ID3D11Texture2D> midTex16;
        dev->CreateTexture2D(&midTd, &mid16Sub, &midTex16);
        ComPtr<ID3D11ShaderResourceView> midSrv16;
        dev->CreateShaderResourceView(midTex16.Get(), nullptr, &midSrv16);

        midTd.Width = 32; midTd.Height = 32;
        std::vector<float> mid32(32 * 32 * 4);
        for (int i = 0; i < 32 * 32; ++i) {
            mid32[i * 4 + 0] = 0.18f; mid32[i * 4 + 1] = 0.18f; mid32[i * 4 + 2] = 0.18f; mid32[i * 4 + 3] = 1.0f;
        }
        D3D11_SUBRESOURCE_DATA mid32Sub{mid32.data(), 32 * 16, 0};
        ComPtr<ID3D11Texture2D> midTex32;
        dev->CreateTexture2D(&midTd, &mid32Sub, &midTex32);
        ComPtr<ID3D11ShaderResourceView> midSrv32;
        dev->CreateShaderResourceView(midTex32.Get(), nullptr, &midSrv32);

        qvfr::WritableCfg().lighting.contrast = 1.0f;
        ID3D11ShaderResourceView* midSrvs16[3] = {bloomSrv.Get(), midSrv16.Get(), lutSrv.Get()};
        ctx->PSSetShaderResources(0, 3, midSrvs16);

        qvfr::WritableCfg().lighting.tonemapper = qvfr::lighting::Tonemapper::AgX;
        qvfr::lighting::BeforeDraw(ctx.Get(), false, 3);
        ctx->Draw(3, 0);
        qvfr::lighting::AfterDraw(ctx.Get());
        readback(o0, o1);
        check(o0[0] >= 0.12f && o0[0] <= 0.24f && std::fabs(o0[0] - o0[1]) < 1e-3f,
              "PSTonemap (AgX) outputs linear mid-grey (0.18) in [0.12, 0.24] (no double-gamma)");

        qvfr::WritableCfg().lighting.tonemapper = qvfr::lighting::Tonemapper::GT7;
        qvfr::lighting::BeforeDraw(ctx.Get(), false, 3);
        ctx->Draw(3, 0);
        qvfr::lighting::AfterDraw(ctx.Get());
        readback(o0, o1);
        check(o0[0] >= 0.12f && o0[0] <= 0.24f && std::fabs(o0[0] - o0[1]) < 1e-3f,
              "PSTonemap (GT7) outputs linear mid-grey (0.18) in [0.12, 0.24] (no double-gamma)");

        qvfr::WritableCfg().lighting.tonemapper = qvfr::lighting::Tonemapper::PbrNeutral;
        ID3D11ShaderResourceView* midSrvs32[3] = {bloomSrv.Get(), midSrv32.Get(), lutSrv.Get()};
        ctx->PSSetShaderResources(0, 3, midSrvs32);
        qvfr::lighting::BeforeDraw(ctx.Get(), false, 3);
        ctx->Draw(3, 0);
        qvfr::lighting::AfterDraw(ctx.Get());
        readback(o0, o1);
        check(o0[0] >= 0.12f && o0[0] <= 0.24f && std::fabs(o0[0] - o0[1]) < 1e-3f,
              "PSTonemap (PBR Neutral, 32x32 cached bloom) outputs linear mid-grey in [0.12, 0.24]");

        // Alternate back to 16x16 to exercise the bloom cache without reallocating.
        ctx->PSSetShaderResources(0, 3, midSrvs16);
        qvfr::lighting::BeforeDraw(ctx.Get(), false, 3);
        ctx->Draw(3, 0);
        qvfr::lighting::AfterDraw(ctx.Get());
        readback(o0, o1);
        check(o0[0] >= 0.12f && o0[0] <= 0.24f,
              "PSTonemap alternating 32x32 -> 16x16 cached bloom succeeds");

        qvfr::lighting::ApplyPreset(qvfr::lighting::Preset::Natural, qvfr::WritableCfg().lighting);
        qvfr::WritableCfg().lighting.toggleKey = 0;
    }

    qvfr::lighting::EndTask(hdrTok);
    qvfr::lighting::EndGroup();
    check(!qvfr::lighting::Active(), "Active() false after CHDRProcessing");

    // --- 5. Deep 1-frame pipeline probe test ---
    const fs::path probeDir = fs::temp_directory_path() / L"qvfr_lighting_smoke_probe";
    std::error_code ec;
    fs::remove_all(probeDir, ec);
    check(qvfr::lighting::RequestProbe(ctx.Get(), probeDir), "RequestProbe armed");
    qvfr::lighting::BeginGroup(0);
    {
        const int t = qvfr::lighting::BeginTask("CPhase2Render", 0, true, false);
        evalPhase2(unshPs.Get(), 3.0f, carLight, idViewI, o0, o1);
        evalPhase2(shadPs.Get(), 3.0f, carLight, idViewI, o0, o1);
        qvfr::lighting::EndTask(t);
    }
    {
        const int t = qvfr::lighting::BeginTask("CHDRProcessing", 0, false, true);
        ID3D11RenderTargetView* rtv = rtv0.Get();
        ctx->OMSetRenderTargets(1, &rtv, nullptr);
        ctx->PSSetShader(tmPs.Get(), nullptr, 0);
        ID3D11ShaderResourceView* srvs[3] = {bloomSrv.Get(), hdrSrv.Get(), lutSrv.Get()};
        ctx->PSSetShaderResources(0, 3, srvs);
        qvfr::lighting::BeforeDraw(ctx.Get(), false, 3);
        ctx->Draw(3, 0);
        qvfr::lighting::AfterDraw(ctx.Get());
        qvfr::lighting::EndTask(t);
    }
    qvfr::lighting::EndGroup();
    check(qvfr::lighting::FlushProbeForTest(ctx.Get()), "FlushProbeForTest resolved cleanly");

    const std::string report = ReadAll(probeDir / L"report.txt");
    check(report.find("CPhase2Render") != std::string::npos && report.find("CHDRProcessing") != std::string::npos,
          "report.txt contains CPhase2Render and CHDRProcessing");
    fs::remove_all(probeDir, ec);

    qvfr::lighting::Shutdown();
    printf("lighting smoke: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
