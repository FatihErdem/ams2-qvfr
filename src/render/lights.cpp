#include "lights.h"

#include <wrl/client.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common.h"
#include "constant_reads.h"
#include "dxbc.h"
#include "tokens.h"

namespace qvfr::lights {

std::atomic<bool> g_active{false};

namespace {

using Microsoft::WRL::ComPtr;

struct LightPs {
    bool shadowed = false;
    char sum[40] = "";
    std::vector<uint8_t> bytes;
    uint32_t lightPosSlot = 0;
    uint32_t lightPosReg = 0;
    bool hasLightPosReg = false;
    ComPtr<ID3D11PixelShader> cockpitTwin;      // cockpit fix only (unshadowed)
    ComPtr<ID3D11PixelShader> specTwin;         // soft-knee specular (+ cockpit fix if unshadowed)
    bool cockpitFailed = false;
    bool specFailed = false;
};

std::mutex g_m;
std::unordered_map<ID3D11PixelShader*, std::shared_ptr<LightPs>> g_ps;

std::atomic<bool> g_enabled{false};
std::atomic<DWORD> g_phase2Tid{0};
bool g_inPhase2 = false;
bool g_specOn = true;  // live Right Ctrl + F8 A/B toggle for headlight specular soft-knee
bool g_f8WasDown = false;

bool g_restorePs = false;
ComPtr<ID3D11PixelShader> g_origPs;
bool g_loggedCockpit = false;
bool g_loggedSpec = false;

void UpdateActive() {
    const bool on = Cfg().cockpitLightFix || g_specOn;
    g_enabled.store(on, std::memory_order_relaxed);
    g_active.store(on && g_inPhase2, std::memory_order_relaxed);
}

// Builds a DXBC-patched twin PS:
// - withCockpit: fades o0.xyz & o1.xyz inside cockpit (1.5..2.1 m), preserving overhead lamps (worldDeltaY >= 2.5 m).
// - withSpec: applies soft-knee compression to o1.xyz (specular) only: o1' = (o1 * 0.40) / (1.0 + o1 * 0.60),
//   taming harsh blinding headlight reflections on cars ahead and asphalt while keeping diffuse (o0.xyz) at 100%.
ID3D11PixelShader* BuildTwin(ID3D11Device* dev, LightPs& info, bool withCockpit, bool withSpec) {
    ComPtr<ID3D11PixelShader>& slot = withSpec ? info.specTwin : info.cockpitTwin;
    bool& failed = withSpec ? info.specFailed : info.cockpitFailed;
    if (slot) return slot.Get();
    if (failed || info.bytes.empty()) return nullptr;
    if (withCockpit && (!info.hasLightPosReg || info.shadowed)) withCockpit = false;
    if (!withCockpit && !withSpec) return nullptr;

    std::vector<dxbc::Chunk> chunks;
    if (!dxbc::Parse(info.bytes.data(), info.bytes.size(), chunks, nullptr)) {
        failed = true;
        return nullptr;
    }
    dxbc::Chunk* shex = dxbc::Find(chunks, dxbc::FourCC('S', 'H', 'E', 'X'));
    if (!shex) shex = dxbc::Find(chunks, dxbc::FourCC('S', 'H', 'D', 'R'));
    if (!shex || shex->data.size() < 8 || (shex->data.size() & 3)) {
        failed = true;
        return nullptr;
    }
    using namespace dxbc::tokens;
    const size_t nTok = shex->data.size() / 4;
    std::vector<uint32_t> in(nTok);
    memcpy(in.data(), shex->data.data(), shex->data.size());

    uint32_t tempCount = 0;
    size_t dclTempsAt = 0;
    bool hasCb12 = false;
    for (size_t i = 2; i < nTok;) {
        const uint32_t len = InstrLength(in.data() + i, nTok - i);
        if (!len || i + len > nTok) {
            failed = true;
            return nullptr;
        }
        const uint32_t op = Opcode(in[i]);
        if (op == kOpDclTemps && len >= 2) {
            tempCount = in[i + 1];
            dclTempsAt = i;
        } else if (op == kOpDclConstantBuffer && len >= 4 && in[i + 2] == 12u && in[i + 3] >= 7u) {
            hasCb12 = true;
        } else if (!IsDeclaration(op)) {
            break;
        }
        i += len;
    }
    if (withCockpit && !hasCb12) withCockpit = false;
    if (!withCockpit && !withSpec) {
        failed = true;
        return nullptr;
    }
    const uint32_t extraTemps = withSpec ? 2u : 1u;
    if (!dclTempsAt || tempCount + extraTemps > 32u) {
        failed = true;
        return nullptr;
    }
    const uint32_t rT = tempCount;
    const uint32_t rK = tempCount + 1u;
    const auto fbits = [](float f) {
        uint32_t u = 0;
        memcpy(&u, &f, 4);
        return u;
    };
    constexpr uint32_t kSat = 1u << 13;
    constexpr uint32_t kOpMax = 0x34u;

    auto emitSpecRollOff = [&](std::vector<uint32_t>& out, uint32_t origOp, uint32_t dTok, uint32_t dIdx) {
        // rK.xyz holds the raw (or cockpit-faded) specular output.
        // max rK.xyz, rK.xyz, l(0, 0, 0, 0)
        out.push_back(kOpMax | (10u << 24));
        out.push_back(Dst(kOperandTemp, 0x7u));
        out.push_back(rK);
        out.push_back(Src(kOperandTemp, Swz(0, 1, 2, 3)));
        out.push_back(rK);
        out.push_back(kSrcImm4);
        out.push_back(0u);
        out.push_back(0u);
        out.push_back(0u);
        out.push_back(0u);

        // mul rK.xyz, rK.xyz, l(0.40, 0.40, 0.40, 0)
        out.push_back(kOpMul | (10u << 24));
        out.push_back(Dst(kOperandTemp, 0x7u));
        out.push_back(rK);
        out.push_back(Src(kOperandTemp, Swz(0, 1, 2, 3)));
        out.push_back(rK);
        out.push_back(kSrcImm4);
        out.push_back(fbits(0.40f));
        out.push_back(fbits(0.40f));
        out.push_back(fbits(0.40f));
        out.push_back(0u);

        // mad rT.yzw, rK.xyz, l(0, 1.50, 1.50, 1.50), l(0, 1.0, 1.0, 1.0)
        // Note: rT.x holds cockpit fade; rT.yzw is free! Write to rT.yzw using rK.xxyz swizzle.
        out.push_back(kOpMad | (15u << 24));
        out.push_back(Dst(kOperandTemp, 0xEu));  // yzw
        out.push_back(rT);
        out.push_back(Src(kOperandTemp, Swz(0, 0, 1, 2)));
        out.push_back(rK);
        out.push_back(kSrcImm4);
        out.push_back(0u);
        out.push_back(fbits(1.50f));
        out.push_back(fbits(1.50f));
        out.push_back(fbits(1.50f));
        out.push_back(kSrcImm4);
        out.push_back(0u);
        out.push_back(kFloatOne);
        out.push_back(kFloatOne);
        out.push_back(kFloatOne);

        // div[_sat] o1.xyz, rK.xyz, rT.yzwx
        out.push_back(kOpDiv | (origOp & kSat) | (7u << 24));
        out.push_back(dTok);
        out.push_back(dIdx);
        out.push_back(Src(kOperandTemp, Swz(0, 1, 2, 3)));
        out.push_back(rK);
        out.push_back(Src(kOperandTemp, Swz(1, 2, 3, 0)));
        out.push_back(rT);
    };

    std::vector<uint32_t> out;
    out.reserve(nTok + 128);
    out.push_back(in[0]);
    out.push_back(0);
    bool initEmitted = false;
    bool depthCaptured = false;
    int outputsScaled = 0;
    int specPatched = 0;

    for (size_t i = 2; i < nTok;) {
        const uint32_t len = InstrLength(in.data() + i, nTok - i);
        if (!len || i + len > nTok) {
            failed = true;
            return nullptr;
        }
        const uint32_t op = Opcode(in[i]);
        if (i == dclTempsAt) {
            out.push_back(in[i]);
            out.push_back(tempCount + extraTemps);
            i += len;
            continue;
        }
        if (withCockpit && !initEmitted && !IsDeclaration(op)) {
            initEmitted = true;
            out.push_back(kOpMov | (5u << 24));
            out.push_back(Dst(kOperandTemp, 1u));
            out.push_back(rT);
            out.push_back(kSrcImm1);
            out.push_back(kFloatOne);
        }

        // Intercept writes to o0.xyz (diffuse) and o1.xyz (specular).
        if (!IsDeclaration(op) && len >= 3) {
            const uint32_t dTok = in[i + 1], dIdx = in[i + 2];
            const uint32_t dType = (dTok >> 12) & 0xFF;
            const uint32_t dMask = (dTok >> 4) & 0xF;
            const bool isO0 = (dType == 2u && dIdx == 0u && dMask == 0x7u);
            const bool isO1 = (dType == 2u && dIdx == 1u && dMask == 0x7u);

            if (op == kOpMov && len == 5 && (isO0 || isO1)) {
                const uint32_t sTok = in[i + 3], sIdx = in[i + 4];
                const uint32_t sType = (sTok >> 12) & 0xFF;
                if (sType == kOperandTemp && !(sTok & 0x80000000u)) {
                    if (isO0 && withCockpit) {
                        out.push_back(kOpMul | (in[i] & kSat) | (7u << 24));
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
                    if (isO1) {
                        if (withSpec) {
                            if (withCockpit) {
                                out.push_back(kOpMul | (7u << 24));
                                out.push_back(Dst(kOperandTemp, 0x7u));
                                out.push_back(rK);
                                out.push_back(sTok);
                                out.push_back(sIdx);
                                out.push_back(Src(kOperandTemp, Swz(0, 0, 0, 0)));
                                out.push_back(rT);
                                ++outputsScaled;
                            } else {
                                out.push_back(kOpMov | (5u << 24));
                                out.push_back(Dst(kOperandTemp, 0x7u));
                                out.push_back(rK);
                                out.push_back(sTok);
                                out.push_back(sIdx);
                            }
                            emitSpecRollOff(out, in[i], dTok, dIdx);
                            ++specPatched;
                            i += len;
                            continue;
                        } else if (withCockpit) {
                            out.push_back(kOpMul | (in[i] & kSat) | (7u << 24));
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
                }
            } else if (isO1 && withSpec && !(dTok & 0x80000000u)) {
                // Any other instruction writing directly to o1.xyz (e.g. mul/mad/add): redirect to rK.xyz then roll off.
                out.push_back(in[i] & ~kSat);
                out.push_back(Dst(kOperandTemp, 0x7u));
                out.push_back(rK);
                out.insert(out.end(), in.begin() + (ptrdiff_t)(i + 3), in.begin() + (ptrdiff_t)(i + len));
                if (withCockpit) {
                    out.push_back(kOpMul | (7u << 24));
                    out.push_back(Dst(kOperandTemp, 0x7u));
                    out.push_back(rK);
                    out.push_back(Src(kOperandTemp, Swz(0, 1, 2, 3)));
                    out.push_back(rK);
                    out.push_back(Src(kOperandTemp, Swz(0, 0, 0, 0)));
                    out.push_back(rT);
                    ++outputsScaled;
                }
                emitSpecRollOff(out, in[i], dTok, dIdx);
                ++specPatched;
                i += len;
                continue;
            }
        }

        out.insert(out.end(), in.begin() + (ptrdiff_t)i, in.begin() + (ptrdiff_t)(i + len));

        if (withCockpit && !depthCaptured && op == kOpDiv && len == 7) {
            const uint32_t dTok = in[i + 1], dIdx = in[i + 2];
            const uint32_t s1Tok = in[i + 5], s1Idx = in[i + 6];
            const uint32_t dType = (dTok >> 12) & 0xFF;
            const uint32_t dMask = (dTok >> 4) & 0xF;
            const uint32_t s1Type = (s1Tok >> 12) & 0xFF;
            const uint32_t s1Comp = (s1Tok >> 4) & 0x3;
            if (dType == kOperandTemp && s1Type == kOperandInput && s1Idx == 2u && s1Comp == 3u &&
                (dMask == 1u || dMask == 2u || dMask == 4u || dMask == 8u)) {
                const uint32_t comp = dMask == 1u ? 0u : dMask == 2u ? 1u : dMask == 4u ? 2u : 3u;
                out.push_back(kOpMul | (7u << 24));
                out.push_back(Dst(kOperandTemp, 1u));
                out.push_back(rT);
                out.push_back(Select1(kOperandTemp, comp));
                out.push_back(dIdx);
                out.push_back(Select1(kOperandInput, 2u));
                out.push_back(2u);

                constexpr uint32_t kSrcCbY = 2u | (2u << 2) | (1u << 4) | (8u << 12) | (2u << 20);
                constexpr uint32_t kSrcCbZ = 2u | (2u << 2) | (2u << 4) | (8u << 12) | (2u << 20);
                out.push_back(kOpMad | kSat | (10u << 24));
                out.push_back(Dst(kOperandTemp, 1u));
                out.push_back(rT);
                out.push_back(Select1(kOperandTemp, 0u) | 0x80000000u);
                out.push_back(0x81u);
                out.push_back(rT);
                out.push_back(kSrcImm1);
                out.push_back(fbits(1.0f / 0.6f));
                out.push_back(kSrcImm1);
                out.push_back(fbits(-1.5f / 0.6f));

                out.push_back(kOpMul | (9u << 24));
                out.push_back(Dst(kOperandTemp, 2u));
                out.push_back(rT);
                out.push_back(kSrcCbX);
                out.push_back(info.lightPosSlot);
                out.push_back(info.lightPosReg);
                out.push_back(kSrcCbY);
                out.push_back(12u);
                out.push_back(4u);

                out.push_back(kOpMad | (11u << 24));
                out.push_back(Dst(kOperandTemp, 2u));
                out.push_back(rT);
                out.push_back(kSrcCbY);
                out.push_back(info.lightPosSlot);
                out.push_back(info.lightPosReg);
                out.push_back(kSrcCbY);
                out.push_back(12u);
                out.push_back(5u);
                out.push_back(Select1(kOperandTemp, 1u));
                out.push_back(rT);

                out.push_back(kOpMad | (11u << 24));
                out.push_back(Dst(kOperandTemp, 2u));
                out.push_back(rT);
                out.push_back(kSrcCbZ);
                out.push_back(info.lightPosSlot);
                out.push_back(info.lightPosReg);
                out.push_back(kSrcCbY);
                out.push_back(12u);
                out.push_back(6u);
                out.push_back(Select1(kOperandTemp, 1u));
                out.push_back(rT);

                out.push_back(kOpMad | kSat | (9u << 24));
                out.push_back(Dst(kOperandTemp, 2u));
                out.push_back(rT);
                out.push_back(Select1(kOperandTemp, 1u));
                out.push_back(rT);
                out.push_back(kSrcImm1);
                out.push_back(kFloatOne);
                out.push_back(kSrcImm1);
                out.push_back(fbits(-1.5f));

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

    if ((withCockpit && (!depthCaptured || outputsScaled == 0)) && (!withSpec || specPatched == 0)) {
        failed = true;
        return nullptr;
    }
    if (outputsScaled == 0 && specPatched == 0) {
        failed = true;
        return nullptr;
    }
    out[1] = (uint32_t)out.size();
    shex->data.resize(out.size() * 4);
    memcpy(shex->data.data(), out.data(), shex->data.size());

    std::vector<uint8_t> patched = dxbc::Build(chunks);
    if (FAILED(dev->CreatePixelShader(patched.data(), patched.size(), nullptr, &slot))) {
        Log("Lights: WARNING: CreatePixelShader failed for %s (shadowed=%d, cockpit=%d, spec=%d)",
            info.sum, (int)info.shadowed, (int)withCockpit, (int)withSpec);
        failed = true;
        return nullptr;
    }
    Log("Lights: created twin PS %s (shadowed=%d, cockpit=%d, spec=%d, o1Patched=%d)",
        info.sum, (int)info.shadowed, (int)withCockpit, (int)withSpec, specPatched);
    return slot.Get();
}

}  // namespace

void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len) {
    if (!ps || !code || len < 32) return;
    {
        std::lock_guard lock(g_m);
        g_ps.erase(ps);
    }
    const auto* p = static_cast<const char*>(code);
    bool maybeLight = false;
    for (size_t i = 0; i + 12 <= len; ++i) {
        if (memcmp(p + i, "lightViewPos", 12) == 0) {
            maybeLight = true;
            break;
        }
    }
    if (!maybeLight) return;

    std::vector<dxbc::ConstantRead> reads;
    if (!dxbc::ReadConstants(code, len, reads)) return;

    bool hasLightViewPos = false;
    bool hasLightColour = false;
    bool readsShadowMat = false;
    uint32_t lightPosSlot = 0;
    uint32_t lightPosAt = 0;
    for (const dxbc::ConstantRead& r : reads) {
        if (r.name == "lightViewPos" && !hasLightViewPos) {
            hasLightViewPos = true;
            lightPosSlot = r.slot;
            lightPosAt = r.at;
        }
        if (r.name == "lightColour") hasLightColour = true;
        if (r.name == "cShadowMatrix" || r.name == "cShadowMatrices") readsShadowMat = true;
    }
    if (!hasLightViewPos || !hasLightColour) return;

    uint32_t s[4];
    memcpy(s, static_cast<const uint8_t*>(code) + 4, sizeof(s));

    auto info = std::make_shared<LightPs>();
    info->shadowed = readsShadowMat;
    snprintf(info->sum, sizeof(info->sum), "%08x-%08x-%08x-%08x", s[0], s[1], s[2], s[3]);
    info->bytes.assign(static_cast<const uint8_t*>(code), static_cast<const uint8_t*>(code) + len);
    if ((lightPosAt & 15u) == 0) {
        info->lightPosSlot = lightPosSlot;
        info->lightPosReg = lightPosAt / 16u;
        info->hasLightPosReg = true;
    }
    std::lock_guard lock(g_m);
    g_ps[ps] = std::move(info);
}

void OnFrameStart() {
    const bool f8 = (GetAsyncKeyState(VK_F8) & 0x8000) && (GetAsyncKeyState(VK_RCONTROL) & 0x8000);
    if (f8 && !g_f8WasDown) {
        g_specOn = !g_specOn;
        const bool on = g_specOn;
        std::thread([on] {
            if (on) {
                Beep(1000, 80);
            } else {
                Beep(650, 70);
                Sleep(60);
                Beep(650, 70);
            }
        }).detach();
        Log("Lights: headlight specular soft-knee -> %s", on ? "ON" : "OFF");
    }
    g_f8WasDown = f8;
    UpdateActive();
}

bool Enabled() { return g_enabled.load(std::memory_order_relaxed); }

void BeginPhase2() {
    g_phase2Tid.store(GetCurrentThreadId(), std::memory_order_relaxed);
    g_inPhase2 = true;
    UpdateActive();
}

void EndPhase2() {
    g_inPhase2 = false;
    g_phase2Tid.store(0, std::memory_order_relaxed);
    UpdateActive();
}

void BeforeDraw(ID3D11DeviceContext* c) {
    if (GetCurrentThreadId() != g_phase2Tid.load(std::memory_order_relaxed) || !g_inPhase2) return;
    const bool wantCockpit = Cfg().cockpitLightFix;
    const bool wantSpec = g_specOn;
    if (!wantCockpit && !wantSpec) return;

    ComPtr<ID3D11PixelShader> ps;
    c->PSGetShader(&ps, nullptr, nullptr);
    if (!ps) return;

    std::shared_ptr<LightPs> info;
    {
        std::lock_guard lock(g_m);
        auto it = g_ps.find(ps.Get());
        if (it != g_ps.end()) info = it->second;
    }
    if (!info) return;
    if (info->shadowed && !wantSpec) return;

    ID3D11PixelShader* twin = wantSpec ? info->specTwin.Get() : info->cockpitTwin.Get();
    const bool failed = wantSpec ? info->specFailed : info->cockpitFailed;
    if (!twin && !failed) {
        ComPtr<ID3D11Device> dev;
        c->GetDevice(&dev);
        if (dev) twin = BuildTwin(dev.Get(), *info, wantCockpit && !info->shadowed, wantSpec);
    }
    if (twin) {
        if (wantSpec && !g_loggedSpec) {
            g_loggedSpec = true;
            Log("Lights: headlight specular soft-knee active on %s (shadowed=%d)", info->sum, (int)info->shadowed);
        } else if (!wantSpec && !g_loggedCockpit) {
            g_loggedCockpit = true;
            Log("Lights: cockpit_light_fix active on %s", info->sum);
        }
        g_origPs = ps;
        c->PSSetShader(twin, nullptr, 0);
        g_restorePs = true;
    }
}

void AfterDraw(ID3D11DeviceContext* c) {
    if (GetCurrentThreadId() != g_phase2Tid.load(std::memory_order_relaxed)) return;
    if (g_restorePs) {
        g_restorePs = false;
        c->PSSetShader(g_origPs.Get(), nullptr, 0);
        g_origPs.Reset();
    }
}

void Shutdown() {
    g_enabled.store(false, std::memory_order_relaxed);
    g_active.store(false, std::memory_order_relaxed);
    g_phase2Tid.store(0, std::memory_order_relaxed);
    g_inPhase2 = false;
    g_specOn = true;
    g_f8WasDown = false;
    g_restorePs = false;
    g_origPs.Reset();
    g_loggedCockpit = false;
    g_loggedSpec = false;
    std::lock_guard lock(g_m);
    g_ps.clear();
}

}  // namespace qvfr::lights
