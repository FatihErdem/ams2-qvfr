// --lighting: verifies the modular lighting engine (src/render/lighting/) on a real D3D11 device:
// - compiles unshadowed & shadowed deferred-light PS plus a mock post-process tonemap PS (reading sceneColor_tex +
//   bloomMap_tex into R8G8B8A8_UNORM),
// - verifies cockpit_light_fix creates a valid DXBC twin PS, fades rear headlights at 1.0 m, preserves 3.0 m and
//   overhead track lamps with 45 deg pitched viewI, and leaves shadowed lights untouched,
// - triggers lighting::RequestProbe into a temp dir, simulates CPhase2Render / CPhase3Render / CToneMapRender draws,
//   flushes and resolves, and verifies report.txt and disassembled .asm/.dxbc shader dumps are written.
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
cbuffer VsCb : register(b0) { float4 v2Val; };
VSOut main(uint id : SV_VertexID) {
    VSOut o;
    float2 p = float2((id == 1) ? 3.0 : -1.0, (id == 2) ? -3.0 : 1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.v1 = float4(0, 0, 0, 0);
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
    o.o1 = float4(c, 1.0);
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
float4 main(float4 pos : SV_Position, float4 v1 : TEXCOORD0, float4 v2 : TEXCOORD1) : SV_Target0 {
    float nd = v2.x / v2.w;
    return float4(lightColour.rgb + 0.0 * (lightViewPos.x + cShadowMatrix[0].x + viewI[0].x + nd), 1.0);
}
)";

const char* kPostTonemapPsSrc = R"(
Texture2D<float4> sceneColor_tex : register(t0);
Texture2D<float4> bloomMap_tex : register(t1);
SamplerState linSamp : register(s0);
cbuffer PostParams : register(b0) {
    float exposureScale;
    float bloomStrength;
    float2 pad;
};
float4 main(float4 pos : SV_Position, float4 v1 : TEXCOORD0, float4 v2 : TEXCOORD1) : SV_Target0 {
    float2 uv = float2(0.5, 0.5);
    float3 col = sceneColor_tex.Sample(linSamp, uv).rgb + bloomMap_tex.Sample(linSamp, uv).rgb * bloomStrength;
    col *= exposureScale;
    return float4(col / (1.0 + col), 1.0);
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

    ComPtr<ID3DBlob> vsBlob, unshBlob, shadBlob, postBlob;
    if (!Compile(kVsSrc, "vs_5_0", vsBlob) || !Compile(kUnshadowedPsSrc, "ps_5_0", unshBlob) ||
        !Compile(kShadowedPsSrc, "ps_5_0", shadBlob) || !Compile(kPostTonemapPsSrc, "ps_5_0", postBlob))
        return 1;

    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> unshPs, shadPs, postPs;
    check(SUCCEEDED(dev->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &vs)),
          "create VS");
    check(SUCCEEDED(dev->CreatePixelShader(unshBlob->GetBufferPointer(), unshBlob->GetBufferSize(), nullptr, &unshPs)),
          "create unshadowed light PS");
    check(SUCCEEDED(dev->CreatePixelShader(shadBlob->GetBufferPointer(), shadBlob->GetBufferSize(), nullptr, &shadPs)),
          "create shadowed light PS");
    check(SUCCEEDED(dev->CreatePixelShader(postBlob->GetBufferPointer(), postBlob->GetBufferSize(), nullptr, &postPs)),
          "create post-process tonemap PS");

    qvfr::lighting::Shutdown();
    qvfr::WritableCfg().cockpitLightFix = false;
    qvfr::lighting::OnFrameStart(ctx.Get());
    check(!qvfr::lighting::Enabled() && !qvfr::lighting::Active(), "disabled config leaves Active() false");

    qvfr::WritableCfg().cockpitLightFix = true;
    qvfr::lighting::OnPixelShaderMade(unshPs.Get(), unshBlob->GetBufferPointer(), unshBlob->GetBufferSize());
    qvfr::lighting::OnPixelShaderMade(shadPs.Get(), shadBlob->GetBufferPointer(), shadBlob->GetBufferSize());
    qvfr::lighting::OnPixelShaderMade(postPs.Get(), postBlob->GetBufferPointer(), postBlob->GetBufferSize());
    qvfr::lighting::OnFrameStart(ctx.Get());
    check(qvfr::lighting::Enabled() && !qvfr::lighting::Active(),
          "enabled config keeps Active() false outside Phase 2");

    // Render targets (2x float4 for Phase 2 + 1x RGBA8 for post-process)
    D3D11_TEXTURE2D_DESC td{};
    td.Width = 4;
    td.Height = 4;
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
    ComPtr<ID3D11ShaderResourceView> srv0, srv1;
    dev->CreateShaderResourceView(rt0.Get(), nullptr, &srv0);
    dev->CreateShaderResourceView(rt1.Get(), nullptr, &srv1);

    D3D11_TEXTURE2D_DESC postTd = td;
    postTd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    postTd.Usage = D3D11_USAGE_DEFAULT;
    postTd.BindFlags = D3D11_BIND_RENDER_TARGET;
    postTd.CPUAccessFlags = 0;
    ComPtr<ID3D11Texture2D> postRt;
    dev->CreateTexture2D(&postTd, nullptr, &postRt);
    ComPtr<ID3D11RenderTargetView> postRtv;
    dev->CreateRenderTargetView(postRt.Get(), nullptr, &postRtv);

    D3D11_SAMPLER_DESC sampDesc{};
    sampDesc.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sampDesc.AddressU = sampDesc.AddressV = sampDesc.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    ComPtr<ID3D11SamplerState> samp;
    dev->CreateSamplerState(&sampDesc, &samp);

    auto makeCb = [&](UINT bytes) {
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = bytes;
        bd.Usage = D3D11_USAGE_DEFAULT;
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        ComPtr<ID3D11Buffer> b;
        dev->CreateBuffer(&bd, nullptr, &b);
        return b;
    };
    ComPtr<ID3D11Buffer> vsCb = makeCb(16);
    ComPtr<ID3D11Buffer> psCb0 = makeCb(sizeof(LightCbData));
    ComPtr<ID3D11Buffer> psCb12 = makeCb(sizeof(CommonCb12Data));
    ComPtr<ID3D11Buffer> postCb = makeCb(16);
    const float postParams[4] = {1.0f, 0.25f, 0.0f, 0.0f};
    ctx->UpdateSubresource(postCb.Get(), 0, nullptr, postParams, 0, 0);

    auto evalPhase2 = [&](ID3D11PixelShader* ps, float depthM, const float lightPos[3], const float viewI[16],
                          float out0[4], float out1[4]) {
        const float v2[4] = {depthM / 10.0f, 0.0f, 10.0f, 1.0f};
        LightCbData lcb{};
        memcpy(lcb.lightViewPos, lightPos, 12);
        lcb.lightColour[0] = 0.8f;
        lcb.lightColour[1] = 0.6f;
        lcb.lightColour[2] = 0.4f;
        lcb.lightColour[3] = 1.0f;
        CommonCb12Data c12{};
        memcpy(c12.viewI, viewI, sizeof(c12.viewI));
        ctx->UpdateSubresource(vsCb.Get(), 0, nullptr, v2, 0, 0);
        ctx->UpdateSubresource(psCb0.Get(), 0, nullptr, &lcb, 0, 0);
        ctx->UpdateSubresource(psCb12.Get(), 0, nullptr, &c12, 0, 0);

        ID3D11RenderTargetView* rtvs[2] = {rtv0.Get(), rtv1.Get()};
        ctx->OMSetRenderTargets(2, rtvs, nullptr);
        D3D11_VIEWPORT vp{0, 0, 4, 4, 0, 1};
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

        qvfr::lighting::BeforeDraw(ctx.Get(), false, 3);
        ctx->Draw(3, 0);
        qvfr::lighting::AfterDraw(ctx.Get());

        ComPtr<ID3D11PixelShader> afterPs;
        ctx->PSGetShader(&afterPs, nullptr, nullptr);
        if (afterPs.Get() != ps) {
            printf("  FAIL: original PS was not restored after draw\n");
            ++failures;
        }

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

    const float idViewI[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    const float carLight[3] = {0.0f, 0.0f, -5.0f};
    const float c45 = 0.70710678f;
    const float pitchedViewI[16] = {1, 0, 0, 0, 0, c45, -c45, 0, 0, c45, c45, 0, 0, 0, 0, 1};
    const float overheadLight[3] = {0.0f, 4.0f * c45, 4.0f * c45};

    // 1. Cockpit bleed fix tests inside CPhase2Render
    qvfr::lighting::BeginGroup(0);
    const int p2Tok = qvfr::lighting::BeginTask("CPhase2Render", 0, true);
    check(qvfr::lighting::Active(), "Active() true inside CPhase2Render");

    float o0[4]{}, o1[4]{};
    evalPhase2(unshPs.Get(), 1.0f, carLight, idViewI, o0, o1);
    check(std::fabs(o0[0]) < 1e-4f && std::fabs(o1[0]) < 1e-4f,
          "cockpit depth 1.0 m + car headlight -> faded to 0");

    evalPhase2(unshPs.Get(), 3.0f, carLight, idViewI, o0, o1);
    check(std::fabs(o0[0] - 0.8f) < 1e-3f && std::fabs(o1[0] - 0.8f) < 1e-3f,
          "outside cockpit 3.0 m + car headlight -> 100% preserved");

    evalPhase2(unshPs.Get(), 1.0f, overheadLight, pitchedViewI, o0, o1);
    check(std::fabs(o0[0] - 0.8f) < 1e-3f && std::fabs(o1[0] - 0.8f) < 1e-3f,
          "cockpit depth 1.0 m + overhead lamp (45 deg pitch) -> 100% preserved");

    evalPhase2(shadPs.Get(), 1.0f, carLight, idViewI, o0, o1);
    check(std::fabs(o0[0] - 0.8f) < 1e-3f, "shadowed light PS untouched at 1.0 m");

    qvfr::lighting::EndTask(p2Tok);
    qvfr::lighting::EndGroup();
    check(!qvfr::lighting::Active(), "Active() false after CPhase2Render");

    // 2. Deep 1-frame pipeline probe test
    const fs::path probeDir = fs::temp_directory_path() / L"qvfr_lighting_smoke_probe";
    std::error_code ec;
    fs::remove_all(probeDir, ec);
    check(qvfr::lighting::RequestProbe(ctx.Get(), probeDir), "RequestProbe armed");
    check(qvfr::lighting::Probing() && qvfr::lighting::Active(), "Probing() and Active() true while armed");

    qvfr::lighting::BeginGroup(0);
    {
        const int t = qvfr::lighting::BeginTask("CPhase2Render", 0, true);
        evalPhase2(unshPs.Get(), 3.0f, carLight, idViewI, o0, o1);
        evalPhase2(shadPs.Get(), 3.0f, carLight, idViewI, o0, o1);
        qvfr::lighting::EndTask(t);
    }
    {
        const int t = qvfr::lighting::BeginTask("CPhase3Render", 0, false);
        qvfr::lighting::EndTask(t);
    }
    {
        const int t = qvfr::lighting::BeginTask("CToneMapRender", 0, false);
        ID3D11RenderTargetView* prtv = postRtv.Get();
        ctx->OMSetRenderTargets(1, &prtv, nullptr);
        ctx->PSSetShader(postPs.Get(), nullptr, 0);
        ID3D11ShaderResourceView* srvs[2] = {srv0.Get(), srv1.Get()};
        ctx->PSSetShaderResources(0, 2, srvs);
        ID3D11SamplerState* ss = samp.Get();
        ctx->PSSetSamplers(0, 1, &ss);
        ID3D11Buffer* pcb = postCb.Get();
        ctx->PSSetConstantBuffers(0, 1, &pcb);
        qvfr::lighting::BeforeDraw(ctx.Get(), false, 3);
        ctx->Draw(3, 0);
        qvfr::lighting::AfterDraw(ctx.Get());
        qvfr::lighting::EndTask(t);
    }
    qvfr::lighting::EndGroup();

    const bool resolved = qvfr::lighting::FlushProbeForTest(ctx.Get());
    check(resolved, "FlushProbeForTest resolved cleanly");

    const fs::path reportPath = probeDir / L"report.txt";
    const fs::path shaderDir = probeDir / L"shaders";
    check(fs::exists(reportPath), "report.txt written");

    const std::string report = ReadAll(reportPath);
    check(report.find("CPhase2Render") != std::string::npos, "report contains CPhase2Render");
    check(report.find("CToneMapRender") != std::string::npos, "report contains CToneMapRender");
    check(report.find("sceneColor_tex") != std::string::npos, "report contains sceneColor_tex RDEF name");
    check(report.find("bloomMap_tex") != std::string::npos, "report contains bloomMap_tex RDEF name");

    int p2Asm = 0, p2Dxbc = 0, postAsm = 0, postDxbc = 0;
    if (fs::exists(shaderDir)) {
        for (const auto& entry : fs::directory_iterator(shaderDir)) {
            const std::string fn = entry.path().filename().string();
            if (fn.rfind("phase2_", 0) == 0 && entry.path().extension() == ".asm") ++p2Asm;
            if (fn.rfind("phase2_", 0) == 0 && entry.path().extension() == ".dxbc") ++p2Dxbc;
            if (fn.rfind("post_", 0) == 0 && entry.path().extension() == ".asm") ++postAsm;
            if (fn.rfind("post_", 0) == 0 && entry.path().extension() == ".dxbc") ++postDxbc;
        }
    }
    check(p2Asm >= 2 && p2Dxbc >= 2, "phase2 .asm/.dxbc dumps written (unshadowed + shadowed)");
    check(postAsm >= 1 && postDxbc >= 1, "post .asm/.dxbc dumps written (tonemap)");

    fs::remove_all(probeDir, ec);
    qvfr::lighting::Shutdown();
    printf("lighting smoke: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
