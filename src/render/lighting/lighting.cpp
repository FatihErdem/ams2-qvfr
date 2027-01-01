#include "lighting.h"

#include <wrl/client.h>

#include <thread>

#include "config.h"
#include "deferred.h"
#include "postprocess.h"
#include "probe.h"
#include "reflections.h"

namespace qvfr::lighting {

std::atomic<bool> g_active{false};

namespace {

using Microsoft::WRL::ComPtr;

std::atomic<bool> g_enabled{false};
std::atomic<DWORD> g_activeTid{0};
int g_phase2Depth = 0;
int g_hdrDepth = 0;
int g_currentGroup = -1;
bool g_restoreDeferred = false;
bool g_restorePost = false;
bool g_toggleWasDown = false;
bool g_liveOverride = true;  // Right Ctrl + F8 live A/B toggle

ID3D11Device* g_cbDev = nullptr;  // compared only
ComPtr<ID3D11Buffer> g_cb8;

Settings EffectiveSettings() {
    Settings s = Cfg().lighting;
    s.cockpitLightFix = Cfg().cockpitLightFix;
    if (!g_liveOverride) s.enabled = false;
    return s;
}

ID3D11Buffer* EnsureCb8(ID3D11DeviceContext* c) {
    ComPtr<ID3D11Device> dev;
    c->GetDevice(&dev);
    if (!dev) return nullptr;
    if (g_cbDev != dev.Get() || !g_cb8) {
        g_cbDev = dev.Get();
        g_cb8.Reset();
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = sizeof(LightingCbData);
        bd.Usage = D3D11_USAGE_DEFAULT;
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        if (FAILED(dev->CreateBuffer(&bd, nullptr, &g_cb8))) {
            g_cb8.Reset();
            return nullptr;
        }
    }
    return g_cb8.Get();
}

void UpdateActive() {
    const Settings s = EffectiveSettings();
    const bool anyFeature = s.enabled || s.cockpitLightFix;
    const bool probing = probe::Recording();
    g_enabled.store(anyFeature, std::memory_order_relaxed);
    const bool needDrawHook = probing || (anyFeature && (g_phase2Depth > 0 || (s.enabled && g_hdrDepth > 0)));
    g_active.store(needDrawHook, std::memory_order_relaxed);
}

}  // namespace

bool Enabled() { return g_enabled.load(std::memory_order_relaxed); }
bool Probing() { return probe::Recording(); }

bool FilterPixelShader(const void* code, size_t len, std::vector<uint8_t>& out) {
    const Settings& s = Cfg().lighting;
    if (!s.enabled) return false;
    return reflections::FilterPixelShader(code, len, s.reflectionScale, out);
}

void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len) {
    deferred::OnPixelShaderMade(ps, code, len);
    postprocess::OnPixelShaderMade(ps, code, len);
    probe::OnPixelShaderMade(ps, code, len);
}

void OnFrameStart(ID3D11DeviceContext* imm) {
    const Settings& raw = Cfg().lighting;
    const bool down = raw.toggleKey != 0 && (GetAsyncKeyState(raw.toggleKey) & 0x8000) &&
                      (raw.toggleMod == 0 || (GetAsyncKeyState(raw.toggleMod) & 0x8000));
    if (down && !g_toggleWasDown) {
        g_liveOverride = !g_liveOverride;
        const bool on = g_liveOverride;
        Log("Lighting: live toggle -> %s", on ? "ON" : "OFF");
        std::thread([on] {
            if (on) {
                Beep(1100, 75);
            } else {
                Beep(620, 65);
                Sleep(50);
                Beep(620, 65);
            }
        }).detach();
    }
    g_toggleWasDown = down;

    deferred::OnFrameStart();
    postprocess::OnFrameStart(imm, EffectiveSettings());
    probe::OnFrameStart(imm);
    if (probe::Recording()) g_activeTid.store(GetCurrentThreadId(), std::memory_order_relaxed);
    UpdateActive();
}

bool RequestProbe(ID3D11DeviceContext* imm, const fs::path& outDir) {
    g_activeTid.store(GetCurrentThreadId(), std::memory_order_relaxed);
    const bool ok = probe::Request(imm, outDir);
    UpdateActive();
    return ok;
}

bool FlushProbeForTest(ID3D11DeviceContext* imm) {
    const bool ok = probe::FlushForTest(imm);
    UpdateActive();
    return ok;
}

void BeginGroup(int group) {
    g_currentGroup = group;
    probe::BeginGroup(group);
}

void EndGroup() {
    g_currentGroup = -1;
    probe::EndGroup();
}

int BeginTask(const char* name, int group, bool isPhase2, bool isHdr) {
    g_activeTid.store(GetCurrentThreadId(), std::memory_order_relaxed);
    if (isPhase2) ++g_phase2Depth;
    if (isHdr) ++g_hdrDepth;
    if (group >= 0 && group < 4) g_currentGroup = group;
    const int probeTok = probe::Recording() ? probe::BeginTask(name, group, isPhase2) : -1;
    UpdateActive();
    return (probeTok >= 0 ? probeTok + 1 : 0) | (isPhase2 ? (1 << 20) : 0) | (isHdr ? (1 << 21) : 0);
}

void EndTask(int token) {
    const bool wasPhase2 = (token & (1 << 20)) != 0;
    const bool wasHdr = (token & (1 << 21)) != 0;
    const int probeTok = (token & ((1 << 20) - 1)) - 1;
    if (probeTok >= 0) probe::EndTask(probeTok);
    if (wasPhase2 && g_phase2Depth > 0) --g_phase2Depth;
    if (wasHdr && g_hdrDepth > 0) --g_hdrDepth;
    if (g_phase2Depth == 0 && g_hdrDepth == 0 && !probe::Recording())
        g_activeTid.store(0, std::memory_order_relaxed);
    UpdateActive();
}

bool BeforeDraw(ID3D11DeviceContext* c, bool isIndexed, uint32_t count) {
    if (!c) return false;
    const DWORD tid = g_activeTid.load(std::memory_order_relaxed);
    if (tid != 0 && GetCurrentThreadId() != tid) return false;

    const Settings s = EffectiveSettings();
    const bool probing = probe::Recording();
    const bool wantDeferred = g_phase2Depth > 0 && (s.enabled || s.cockpitLightFix);
    const bool wantHdr = g_hdrDepth > 0 && s.enabled;
    if (!probing && !wantDeferred && !wantHdr) return false;

    ComPtr<ID3D11PixelShader> ps;
    c->PSGetShader(&ps, nullptr, nullptr);

    if (probing) probe::BeforeDraw(c, ps.Get(), isIndexed, count);

    if (wantDeferred && ps) {
        ID3D11Buffer* cb8 = s.enabled ? EnsureCb8(c) : nullptr;
        const deferred::DrawAction act = deferred::BeforeDraw(c, ps.Get(), cb8, g_currentGroup, s);
        if (act == deferred::DrawAction::SkipDraw) {
            if (probing) probe::AfterDraw(c);
            return true;
        }
        g_restoreDeferred = (act == deferred::DrawAction::Swapped);
    }

    if (wantHdr && ps && !g_restoreDeferred) {
        if (ID3D11Buffer* cb8 = EnsureCb8(c)) {
            g_restorePost = postprocess::BeforeDraw(c, ps.Get(), cb8, s);
        }
    }
    return false;
}

void AfterDraw(ID3D11DeviceContext* c) {
    const DWORD tid = g_activeTid.load(std::memory_order_relaxed);
    if (tid != 0 && GetCurrentThreadId() != tid) return;
    if (probe::Recording()) probe::AfterDraw(c);
    if (g_restoreDeferred) {
        g_restoreDeferred = false;
        deferred::AfterDraw(c);
    }
    if (g_restorePost) {
        g_restorePost = false;
        postprocess::AfterDraw(c);
    }
}

void Shutdown() {
    g_enabled.store(false, std::memory_order_relaxed);
    g_active.store(false, std::memory_order_relaxed);
    g_activeTid.store(0, std::memory_order_relaxed);
    g_phase2Depth = 0;
    g_hdrDepth = 0;
    g_currentGroup = -1;
    g_restoreDeferred = false;
    g_restorePost = false;
    g_toggleWasDown = false;
    g_liveOverride = true;
    g_cb8.Reset();
    g_cbDev = nullptr;
    probe::Shutdown();
    postprocess::Shutdown();
    deferred::Shutdown();
    reflections::ResetStats();
}

}  // namespace qvfr::lighting
