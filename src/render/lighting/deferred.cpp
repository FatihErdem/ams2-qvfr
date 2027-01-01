#include "deferred.h"

#include <wrl/client.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "common.h"
#include "constant_reads.h"
#include "dxbc.h"
#include "mvr_pass.h"
#include "tokens.h"

namespace qvfr::lighting::deferred {

namespace {

using Microsoft::WRL::ComPtr;

constexpr uint32_t kLightingCbSlot = 8u;
constexpr uint32_t kOpMax = 0x34u;
constexpr uint32_t kSat = 1u << 13;

constexpr uint32_t CbSwz(uint32_t c) {
    return 2u | (1u << 2) | (dxbc::tokens::Swz(c, c, c, c) << 4) | (8u << 12) | (2u << 20);
}

struct LightPs {
    ShaderRole role = ShaderRole::None;
    char sum[40] = "";
    std::vector<uint8_t> bytes;
    uint32_t lightPosSlot = 0;
    uint32_t lightPosReg = 0;
    bool hasLightPosReg = false;
    // Bitmask for local lights: bit0 = cockpitFix, bit1 = specRollOff (cb8[3].xy)
    ComPtr<ID3D11PixelShader> twin[4];
    bool twinFailed[4] = {};
    // Ambient IBL twin (cb8[3].zw: ambientF0, ambientScale)
    ComPtr<ID3D11PixelShader> ambientTwin;
    bool ambientFailed = false;
};

std::mutex g_m;
std::unordered_map<ID3D11PixelShader*, std::shared_ptr<LightPs>> g_ps;

int g_outerLightsDrawn[2] = {};  // per frame, OuterL / OuterR
bool g_restorePs = false;
bool g_restoreCb8 = false;
ComPtr<ID3D11PixelShader> g_origPs;
ComPtr<ID3D11Buffer> g_origCb8;
bool g_loggedCockpit = false;
bool g_loggedSpec = false;
bool g_loggedAmbient = false;

bool ContainsToken(const void* code, size_t len, const char* needle) {
    const size_t n = strlen(needle);
    if (len < n) return false;
    const auto* p = static_cast<const char*>(code);
    for (size_t i = 0; i + n <= len; ++i) {
        if (memcmp(p + i, needle, n) == 0) return true;
    }
    return false;
}

float BitsToFloat(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

uint32_t FloatToBits(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    return u;
}

// Matches `mad dst, src0, l(0.94), l(0.06)` for any valid src0 operand (temp, cbuffer, etc.) using OperandParser.
bool MatchAmbientFresnelMad(const uint32_t* ins, uint32_t len, dxbc::tokens::Operand ops[4], size_t& src0End) {
    using namespace dxbc::tokens;
    if (Opcode(ins[0]) != kOpMad || (ins[0] & 0x80000000u) || len < 5) return false;
    OperandParser p;
    size_t k = 1;
    int count = 0;
    while (k < len && count < 4) {
        Operand o;
        o.at = k;
        o.len = p.Parse(ins, k, len - k, &o);
        if (p.error) return false;
        ops[count++] = o;
        k += o.len;
    }
    if (k != len || count != 4 || ops[0].len != 2) return false;
    if (ops[2].len != 2 || ins[ops[2].at] != kSrcImm1) return false;
    if (ops[3].len != 2 || ins[ops[3].at] != kSrcImm1) return false;
    if (std::fabs(BitsToFloat(ins[ops[2].at + 1]) - 0.94f) >= 1e-4f) return false;
    if (std::fabs(BitsToFloat(ins[ops[3].at + 1]) - 0.06f) >= 1e-4f) return false;
    src0End = ops[1].at + ops[1].len;
    return true;
}

// Checks whether a SHEX/SHDR bytecode contains the ambient dielectric Fresnel instruction `mad r?, src0, l(0.94), l(0.06)`.
bool HasAmbientFresnelPattern(const void* code, size_t len) {
    std::vector<dxbc::Chunk> chunks;
    if (!dxbc::Parse(code, len, chunks, nullptr)) return false;
    dxbc::Chunk* shex = dxbc::Find(chunks, dxbc::FourCC('S', 'H', 'E', 'X'));
    if (!shex) shex = dxbc::Find(chunks, dxbc::FourCC('S', 'H', 'D', 'R'));
    if (!shex || shex->data.size() < 8 || (shex->data.size() & 3)) return false;
    using namespace dxbc::tokens;
    const size_t nTok = shex->data.size() / 4;
    const auto* in = reinterpret_cast<const uint32_t*>(shex->data.data());
    for (size_t i = 2; i < nTok;) {
        const uint32_t ilen = InstrLength(in + i, nTok - i);
        if (!ilen || i + ilen > nTok) return false;
        Operand ops[4];
        size_t src0End = 0;
        if (MatchAmbientFresnelMad(in + i, ilen, ops, src0End)) return true;
        i += ilen;
    }
    return false;
}

// Patches shadowed/unshadowed local-light PS:
// - withCockpit: fades o0.xyz & o1.xyz at 1.5..2.1 m, preserving overhead lamps (worldDeltaY >= 2.5 m).
// - withSpec: applies live CB8 soft-knee roll-off to o1.xyz: o1' = (o1 * cb8[3].x) / (1.0 + o1 * cb8[3].y).
ID3D11PixelShader* BuildLocalTwin(ID3D11Device* dev, LightPs& info, int idx) {
    bool withCockpit = (idx & 1) != 0;
    const bool withSpec = (idx & 2) != 0;
    if (withCockpit && (!info.hasLightPosReg || info.role != ShaderRole::UnshadowedLocal)) withCockpit = false;
    if (info.twin[idx]) return info.twin[idx].Get();
    if (info.twinFailed[idx] || info.bytes.empty() || (!withCockpit && !withSpec)) return nullptr;

    std::vector<dxbc::Chunk> chunks;
    if (!dxbc::Parse(info.bytes.data(), info.bytes.size(), chunks, nullptr)) {
        info.twinFailed[idx] = true;
        return nullptr;
    }
    dxbc::Chunk* shex = dxbc::Find(chunks, dxbc::FourCC('S', 'H', 'E', 'X'));
    if (!shex) shex = dxbc::Find(chunks, dxbc::FourCC('S', 'H', 'D', 'R'));
    if (!shex || shex->data.size() < 8 || (shex->data.size() & 3)) {
        info.twinFailed[idx] = true;
        return nullptr;
    }
    using namespace dxbc::tokens;
    const size_t nTok = shex->data.size() / 4;
    std::vector<uint32_t> in(nTok);
    memcpy(in.data(), shex->data.data(), shex->data.size());

    uint32_t tempCount = 0;
    size_t dclTempsAt = 0, lastCbEnd = 0, declEnd = 2;
    bool hasCb12 = false, hasCb8 = false;
    for (size_t i = 2; i < nTok;) {
        const uint32_t len = InstrLength(in.data() + i, nTok - i);
        if (!len || i + len > nTok) {
            info.twinFailed[idx] = true;
            return nullptr;
        }
        const uint32_t op = Opcode(in[i]);
        if (op == kOpDclTemps && len >= 2) {
            tempCount = in[i + 1];
            dclTempsAt = i;
        } else if (op == kOpDclConstantBuffer && len >= 4) {
            lastCbEnd = i + len;
            if (in[i + 2] == 12u && in[i + 3] >= 7u) hasCb12 = true;
            if (in[i + 2] == kLightingCbSlot) hasCb8 = true;
        } else if (!IsDeclaration(op)) {
            declEnd = i;
            break;
        }
        i += len;
    }
    if (withCockpit && !hasCb12) withCockpit = false;
    if (withSpec && hasCb8) {
        info.twinFailed[idx] = true;
        return nullptr;
    }
    if (!withCockpit && !withSpec) {
        info.twinFailed[idx] = true;
        return nullptr;
    }
    const uint32_t extraTemps = 2u;
    if (!dclTempsAt || tempCount + extraTemps > 32u) {
        info.twinFailed[idx] = true;
        return nullptr;
    }
    const uint32_t rT = tempCount;
    const uint32_t rK = tempCount + 1u;
    const size_t cbInsert = lastCbEnd ? lastCbEnd : declEnd;
    const uint32_t cbDecl[4] = {kOpDclConstantBuffer | (4u << 24), kSrcCbXyzw, kLightingCbSlot, 4u};

    auto emitSpecRollOff = [&](std::vector<uint32_t>& out, uint32_t origOp, uint32_t dTok, uint32_t dIdx) {
        // max rK.xyz, rK.xyz, l(0, 0, 0, 0)
        out.insert(out.end(), {kOpMax | (10u << 24), Dst(kOperandTemp, 0x7u), rK,
                               Src(kOperandTemp, kXyzw), rK, kSrcImm4, 0u, 0u, 0u, 0u});
        // mad rT.yzw, rK.xxyz, cb8[3].yyyy, l(0, 1, 1, 1)  (1 + raw * knee)
        out.insert(out.end(), {kOpMad | (13u << 24), Dst(kOperandTemp, 0xEu), rT,
                               Src(kOperandTemp, Swz(0, 0, 1, 2)), rK,
                               CbSwz(1), kLightingCbSlot, 3u,
                               kSrcImm4, 0u, kFloatOne, kFloatOne, kFloatOne});
        // mul rK.xyz, rK.xyz, cb8[3].xxxx  (raw * scale)
        out.insert(out.end(), {kOpMul | (8u << 24), Dst(kOperandTemp, 0x7u), rK,
                               Src(kOperandTemp, kXyzw), rK, CbSwz(0), kLightingCbSlot, 3u});
        // div[_sat] o1.xyz, rK.xyz, rT.yzwx
        out.insert(out.end(), {kOpDiv | (origOp & kSat) | (7u << 24), dTok, dIdx,
                               Src(kOperandTemp, kXyzw), rK,
                               Src(kOperandTemp, Swz(1, 2, 3, 0)), rT});
    };

    std::vector<uint32_t> out;
    out.reserve(nTok + 128);
    out.push_back(in[0]);
    out.push_back(0);
    bool cbInserted = false, initEmitted = false, depthCaptured = false;
    int outputsScaled = 0, specPatched = 0;

    for (size_t i = 2; i < nTok;) {
        const uint32_t len = InstrLength(in.data() + i, nTok - i);
        if (!len || i + len > nTok) {
            info.twinFailed[idx] = true;
            return nullptr;
        }
        const uint32_t op = Opcode(in[i]);
        if (withSpec && !cbInserted && i == cbInsert) {
            cbInserted = true;
            out.insert(out.end(), cbDecl, cbDecl + 4);
        }
        if (i == dclTempsAt) {
            out.push_back(in[i]);
            out.push_back(tempCount + extraTemps);
            i += len;
            continue;
        }
        if (withCockpit && !initEmitted && !IsDeclaration(op)) {
            initEmitted = true;
            out.insert(out.end(), {kOpMov | (5u << 24), Dst(kOperandTemp, 1u), rT, kSrcImm1, kFloatOne});
        }

        if (!IsDeclaration(op) && !(in[i] & 0x80000000u) && len >= 3) {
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
                        out.insert(out.end(), {kOpMul | (in[i] & kSat) | (7u << 24), dTok, dIdx,
                                               sTok, sIdx, Src(kOperandTemp, Swz(0, 0, 0, 0)), rT});
                        ++outputsScaled;
                        i += len;
                        continue;
                    }
                    if (isO1 && withSpec) {
                        if (withCockpit) {
                            out.insert(out.end(), {kOpMul | (7u << 24), Dst(kOperandTemp, 0x7u), rK,
                                                   sTok, sIdx, Src(kOperandTemp, Swz(0, 0, 0, 0)), rT});
                            ++outputsScaled;
                        } else {
                            out.insert(out.end(), {kOpMov | (5u << 24), Dst(kOperandTemp, 0x7u), rK, sTok, sIdx});
                        }
                        emitSpecRollOff(out, in[i], dTok, dIdx);
                        ++specPatched;
                        i += len;
                        continue;
                    }
                    if (isO1 && withCockpit) {
                        out.insert(out.end(), {kOpMul | (in[i] & kSat) | (7u << 24), dTok, dIdx,
                                               sTok, sIdx, Src(kOperandTemp, Swz(0, 0, 0, 0)), rT});
                        ++outputsScaled;
                        i += len;
                        continue;
                    }
                }
            } else if (isO0 && withCockpit && !(dTok & 0x80000000u)) {
                out.push_back(in[i] & ~kSat);
                out.push_back(Dst(kOperandTemp, 0x7u));
                out.push_back(rK);
                out.insert(out.end(), in.begin() + (ptrdiff_t)(i + 3), in.begin() + (ptrdiff_t)(i + len));
                out.insert(out.end(), {kOpMul | (in[i] & kSat) | (8u << 24), dTok, dIdx,
                                       Src(kOperandTemp, kXyzw), rK,
                                       Src(kOperandTemp, Swz(0, 0, 0, 0)), rT});
                ++outputsScaled;
                i += len;
                continue;
            } else if (isO1 && withCockpit && !withSpec && !(dTok & 0x80000000u)) {
                out.push_back(in[i] & ~kSat);
                out.push_back(Dst(kOperandTemp, 0x7u));
                out.push_back(rK);
                out.insert(out.end(), in.begin() + (ptrdiff_t)(i + 3), in.begin() + (ptrdiff_t)(i + len));
                out.insert(out.end(), {kOpMul | (in[i] & kSat) | (8u << 24), dTok, dIdx,
                                       Src(kOperandTemp, kXyzw), rK,
                                       Src(kOperandTemp, Swz(0, 0, 0, 0)), rT});
                ++outputsScaled;
                i += len;
                continue;
            } else if (isO1 && withSpec && !(dTok & 0x80000000u)) {
                out.push_back(in[i] & ~kSat);
                out.push_back(Dst(kOperandTemp, 0x7u));
                out.push_back(rK);
                out.insert(out.end(), in.begin() + (ptrdiff_t)(i + 3), in.begin() + (ptrdiff_t)(i + len));
                if (withCockpit) {
                    out.insert(out.end(), {kOpMul | (7u << 24), Dst(kOperandTemp, 0x7u), rK,
                                           Src(kOperandTemp, kXyzw), rK, Src(kOperandTemp, Swz(0, 0, 0, 0)), rT});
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
                constexpr uint32_t kSrcCbY = 2u | (2u << 2) | (1u << 4) | (8u << 12) | (2u << 20);
                constexpr uint32_t kSrcCbZ = 2u | (2u << 2) | (2u << 4) | (8u << 12) | (2u << 20);
                out.insert(out.end(), {kOpMul | (7u << 24), Dst(kOperandTemp, 1u), rT,
                                       Select1(kOperandTemp, comp), dIdx, Select1(kOperandInput, 2u), 2u});
                out.insert(out.end(), {kOpMad | kSat | (10u << 24), Dst(kOperandTemp, 1u), rT,
                                       Select1(kOperandTemp, 0u) | 0x80000000u, 0x81u, rT,
                                       kSrcImm1, FloatToBits(1.0f / 0.6f), kSrcImm1, FloatToBits(-1.5f / 0.6f)});
                out.insert(out.end(), {kOpMul | (9u << 24), Dst(kOperandTemp, 2u), rT,
                                       kSrcCbX, info.lightPosSlot, info.lightPosReg, kSrcCbY, 12u, 4u});
                out.insert(out.end(), {kOpMad | (11u << 24), Dst(kOperandTemp, 2u), rT,
                                       kSrcCbY, info.lightPosSlot, info.lightPosReg, kSrcCbY, 12u, 5u,
                                       Select1(kOperandTemp, 1u), rT});
                out.insert(out.end(), {kOpMad | (11u << 24), Dst(kOperandTemp, 2u), rT,
                                       kSrcCbZ, info.lightPosSlot, info.lightPosReg, kSrcCbY, 12u, 6u,
                                       Select1(kOperandTemp, 1u), rT});
                out.insert(out.end(), {kOpMad | kSat | (9u << 24), Dst(kOperandTemp, 2u), rT,
                                       Select1(kOperandTemp, 1u), rT, kSrcImm1, kFloatOne,
                                       kSrcImm1, FloatToBits(-1.5f)});
                out.insert(out.end(), {kOpMax | (7u << 24), Dst(kOperandTemp, 1u), rT,
                                       Select1(kOperandTemp, 0u), rT, Select1(kOperandTemp, 1u), rT});
                depthCaptured = true;
            }
        }
        i += len;
    }

    if ((withCockpit && (!depthCaptured || outputsScaled == 0)) || (withSpec && specPatched == 0)) {
        info.twinFailed[idx] = true;
        return nullptr;
    }
    if (!outputsScaled && !specPatched) {
        info.twinFailed[idx] = true;
        return nullptr;
    }
    out[1] = static_cast<uint32_t>(out.size());
    shex->data.resize(out.size() * 4);
    memcpy(shex->data.data(), out.data(), shex->data.size());

    std::vector<uint8_t> patched = dxbc::Build(chunks);
    if (FAILED(dev->CreatePixelShader(patched.data(), patched.size(), nullptr, &info.twin[idx]))) {
        Log("Lighting deferred: WARNING: CreatePixelShader failed for %s (cockpit=%d, spec=%d)",
            info.sum, (int)withCockpit, (int)withSpec);
        info.twinFailed[idx] = true;
        return nullptr;
    }
    Log("Lighting deferred: created local twin %s (role=%d, cockpit=%d, spec=%d)",
        info.sum, (int)info.role, (int)withCockpit, (int)withSpec);
    return info.twin[idx].Get();
}

// Patches ambient IBL PS: replaces hardcoded F0=0.06 with live cb8[3].z and scales o0/o1 RGB by cb8[3].w.
ID3D11PixelShader* BuildAmbientTwin(ID3D11Device* dev, LightPs& info) {
    if (info.ambientTwin) return info.ambientTwin.Get();
    if (info.ambientFailed || info.bytes.empty()) return nullptr;

    std::vector<dxbc::Chunk> chunks;
    if (!dxbc::Parse(info.bytes.data(), info.bytes.size(), chunks, nullptr)) {
        info.ambientFailed = true;
        return nullptr;
    }
    dxbc::Chunk* shex = dxbc::Find(chunks, dxbc::FourCC('S', 'H', 'E', 'X'));
    if (!shex) shex = dxbc::Find(chunks, dxbc::FourCC('S', 'H', 'D', 'R'));
    if (!shex || shex->data.size() < 8 || (shex->data.size() & 3)) {
        info.ambientFailed = true;
        return nullptr;
    }
    using namespace dxbc::tokens;
    const size_t nTok = shex->data.size() / 4;
    std::vector<uint32_t> in(nTok);
    memcpy(in.data(), shex->data.data(), shex->data.size());

    uint32_t tempCount = 0;
    size_t dclTempsAt = 0, lastCbEnd = 0, declEnd = 2;
    bool hasCb8 = false;
    for (size_t i = 2; i < nTok;) {
        const uint32_t len = InstrLength(in.data() + i, nTok - i);
        if (!len || i + len > nTok) {
            info.ambientFailed = true;
            return nullptr;
        }
        const uint32_t op = Opcode(in[i]);
        if (op == kOpDclTemps && len >= 2) {
            tempCount = in[i + 1];
            dclTempsAt = i;
        } else if (op == kOpDclConstantBuffer && len >= 4) {
            lastCbEnd = i + len;
            if (in[i + 2] == kLightingCbSlot) hasCb8 = true;
        } else if (!IsDeclaration(op)) {
            declEnd = i;
            break;
        }
        i += len;
    }
    if (hasCb8 || !dclTempsAt || tempCount + 2u > 32u) {
        info.ambientFailed = true;
        return nullptr;
    }
    const uint32_t rT = tempCount;
    const size_t cbInsert = lastCbEnd ? lastCbEnd : declEnd;
    const uint32_t cbDecl[4] = {kOpDclConstantBuffer | (4u << 24), kSrcCbXyzw, kLightingCbSlot, 4u};
    constexpr uint32_t kSrcCbZ = 2u | (2u << 2) | (2u << 4) | (8u << 12) | (2u << 20);

    std::vector<uint32_t> out;
    out.reserve(nTok + 64);
    out.push_back(in[0]);
    out.push_back(0);
    bool cbInserted = false;
    int f0Patched = 0, outScaled = 0;

    for (size_t i = 2; i < nTok;) {
        const uint32_t len = InstrLength(in.data() + i, nTok - i);
        if (!len || i + len > nTok) {
            info.ambientFailed = true;
            return nullptr;
        }
        const uint32_t op = Opcode(in[i]);
        if (!cbInserted && i == cbInsert) {
            cbInserted = true;
            out.insert(out.end(), cbDecl, cbDecl + 4);
        }
        if (i == dclTempsAt) {
            out.push_back(in[i]);
            out.push_back(tempCount + 2u);
            i += len;
            continue;
        }

        // Replace `mad rD.c, src0, l(0.94), l(0.06)` with dynamic `(1 - F0) * src0 + F0` from cb8[3].z.
        Operand fOps[4];
        size_t src0End = 0;
        if (MatchAmbientFresnelMad(in.data() + i, len, fOps, src0End)) {
            // add rT.x, l(1.0), -cb8[3].z
            out.insert(out.end(), {kOpAdd | (9u << 24), Dst(kOperandTemp, 1u), rT,
                                   kSrcImm1, kFloatOne, kSrcCbZ | 0x80000000u, 0x41u, kLightingCbSlot, 3u});
            // mad rD.c, src0, rT.x, cb8[3].z
            const uint32_t madLen = static_cast<uint32_t>(1u + fOps[0].len + fOps[1].len + 2u + 3u);
            out.push_back(kOpMad | (in[i] & kSat) | (madLen << 24));
            out.insert(out.end(), in.begin() + (ptrdiff_t)(i + fOps[0].at),
                       in.begin() + (ptrdiff_t)(i + fOps[0].at + fOps[0].len));
            out.insert(out.end(), in.begin() + (ptrdiff_t)(i + fOps[1].at),
                       in.begin() + (ptrdiff_t)(i + src0End));
            out.insert(out.end(), {Select1(kOperandTemp, 0u), rT, kSrcCbZ, kLightingCbSlot, 3u});
            ++f0Patched;
            i += len;
            continue;
        }

        // Scale o0.xyz / o1.xyz by cb8[3].wwww (ambientScale).
        if (!IsDeclaration(op) && !(in[i] & 0x80000000u) && len >= 3) {
            const uint32_t dTok = in[i + 1], dIdx = in[i + 2];
            const uint32_t dType = (dTok >> 12) & 0xFF;
            const uint32_t dMask = (dTok >> 4) & 0xF;
            if (dType == 2u && (dIdx == 0u || dIdx == 1u) && dMask == 0x7u && !(dTok & 0x80000000u)) {
                out.push_back(in[i] & ~kSat);
                out.push_back(Dst(kOperandTemp, 0x7u));
                out.push_back(rT);
                out.insert(out.end(), in.begin() + (ptrdiff_t)(i + 3), in.begin() + (ptrdiff_t)(i + len));
                out.insert(out.end(), {kOpMul | (in[i] & kSat) | (8u << 24), dTok, dIdx,
                                       Src(kOperandTemp, kXyzw), rT, CbSwz(3), kLightingCbSlot, 3u});
                ++outScaled;
                i += len;
                continue;
            }
        }

        out.insert(out.end(), in.begin() + (ptrdiff_t)i, in.begin() + (ptrdiff_t)(i + len));
        i += len;
    }

    if (!f0Patched) {
        info.ambientFailed = true;
        return nullptr;
    }
    out[1] = static_cast<uint32_t>(out.size());
    shex->data.resize(out.size() * 4);
    memcpy(shex->data.data(), out.data(), shex->data.size());

    std::vector<uint8_t> patched = dxbc::Build(chunks);
    if (FAILED(dev->CreatePixelShader(patched.data(), patched.size(), nullptr, &info.ambientTwin))) {
        Log("Lighting deferred: WARNING: CreatePixelShader failed for ambient twin %s", info.sum);
        info.ambientFailed = true;
        return nullptr;
    }
    Log("Lighting deferred: created ambient IBL twin %s (f0=%d, outputsScaled=%d)", info.sum, f0Patched, outScaled);
    return info.ambientTwin.Get();
}

}  // namespace

void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len) {
    if (!ps || !code || len < 32) return;
    {
        std::lock_guard lock(g_m);
        g_ps.erase(ps);
    }

    const bool maybeLocalOrMain = ContainsToken(code, len, "lightViewPos") ||
                                  ContainsToken(code, len, "cShadowMatri") ||
                                  ContainsToken(code, len, "cShadowTrans");
    const bool maybeAmbient = ContainsToken(code, len, "irradianceMap_tex");
    if (!maybeLocalOrMain && !maybeAmbient) return;

    uint32_t s[4] = {};
    memcpy(s, static_cast<const uint8_t*>(code) + 4, sizeof(s));

    if (maybeLocalOrMain) {
        std::vector<dxbc::ConstantRead> reads;
        if (dxbc::ReadConstants(code, len, reads)) {
            bool hasLightViewPos = false, hasLightColour = false, readsShadowMat = false, hasMainShadow = false;
            uint32_t lightPosSlot = 0, lightPosAt = 0;
            for (const dxbc::ConstantRead& r : reads) {
                if (r.name == "lightViewPos" && !hasLightViewPos) {
                    hasLightViewPos = true;
                    lightPosSlot = r.slot;
                    lightPosAt = r.at;
                }
                if (r.name == "lightColour") hasLightColour = true;
                if (r.name == "cShadowMatrix" || r.name == "cShadowMatrices") readsShadowMat = true;
                if (r.name == "cShadowMatrices" || r.name == "cShadowTransitions") hasMainShadow = true;
            }
            const bool local = hasLightViewPos && hasLightColour;
            if (local || hasMainShadow) {
                auto info = std::make_shared<LightPs>();
                info->role = !local ? ShaderRole::MainLight
                           : readsShadowMat ? ShaderRole::ShadowedLocal
                                            : ShaderRole::UnshadowedLocal;
                snprintf(info->sum, sizeof(info->sum), "%08x-%08x-%08x-%08x", s[0], s[1], s[2], s[3]);
                if (local) {
                    info->bytes.assign(static_cast<const uint8_t*>(code), static_cast<const uint8_t*>(code) + len);
                    if ((lightPosAt & 15u) == 0) {
                        info->lightPosSlot = lightPosSlot;
                        info->lightPosReg = lightPosAt / 16u;
                        info->hasLightPosReg = true;
                    }
                }
                std::lock_guard lock(g_m);
                g_ps[ps] = std::move(info);
                return;
            }
        }
    }

    if (maybeAmbient && HasAmbientFresnelPattern(code, len)) {
        auto info = std::make_shared<LightPs>();
        info->role = ShaderRole::AmbientIbl;
        snprintf(info->sum, sizeof(info->sum), "%08x-%08x-%08x-%08x", s[0], s[1], s[2], s[3]);
        info->bytes.assign(static_cast<const uint8_t*>(code), static_cast<const uint8_t*>(code) + len);
        std::lock_guard lock(g_m);
        g_ps[ps] = std::move(info);
    }
}

ShaderRole Classify(ID3D11PixelShader* ps) {
    if (!ps) return ShaderRole::None;
    std::lock_guard lock(g_m);
    const auto it = g_ps.find(ps);
    return it == g_ps.end() ? ShaderRole::None : it->second->role;
}

void OnFrameStart() {
    g_outerLightsDrawn[0] = 0;
    g_outerLightsDrawn[1] = 0;
}

DrawAction BeforeDraw(ID3D11DeviceContext* c, ID3D11PixelShader* ps, ID3D11Buffer* cb8, int group, const Settings& s) {
    if (!c || !ps) return DrawAction::Pass;
    std::shared_ptr<LightPs> info;
    {
        std::lock_guard lock(g_m);
        const auto it = g_ps.find(ps);
        if (it != g_ps.end()) info = it->second;
    }
    if (!info) return DrawAction::Pass;

    // Optional night peripheral light cap (OuterL / OuterR unshadowed local lights only).
    if (s.enabled && s.maxOuterLights > 0 && info->role == ShaderRole::UnshadowedLocal && (group == 0 || group == 1)) {
        if (++g_outerLightsDrawn[group] > s.maxOuterLights) return DrawAction::SkipDraw;
    }

    if (info->role == ShaderRole::AmbientIbl) {
        if (!s.enabled || !cb8) return DrawAction::Pass;
        const bool needAmbient = std::fabs(s.ambientF0 - 0.06f) > 1e-3f || std::fabs(s.ambientScale - 1.0f) > 1e-3f;
        if (!needAmbient) return DrawAction::Pass;
        ID3D11PixelShader* twin = info->ambientTwin.Get();
        if (!twin && !info->ambientFailed) {
            ComPtr<ID3D11Device> dev;
            c->GetDevice(&dev);
            if (dev) twin = BuildAmbientTwin(dev.Get(), *info);
        }
        if (!twin) return DrawAction::Pass;
        if (!g_loggedAmbient) {
            g_loggedAmbient = true;
            Log("Lighting deferred: ambient IBL active on %s (F0=%.3f, scale=%.2f)",
                info->sum, s.ambientF0, s.ambientScale);
        }
        const LightingCbData cb = BuildCbData(s, false, false);
        c->UpdateSubresource(cb8, 0, nullptr, &cb, 0, 0);
        {
            mvrpass::OwnCalls ownMvr;
            c->PSGetConstantBuffers(8, 1, &g_origCb8);
            c->PSSetConstantBuffers(8, 1, &cb8);
            g_restoreCb8 = true;
            g_origPs = ps;
            c->PSSetShader(twin, nullptr, 0);
        }
        g_restorePs = true;
        return DrawAction::Swapped;
    }

    if (info->role != ShaderRole::UnshadowedLocal && info->role != ShaderRole::ShadowedLocal) return DrawAction::Pass;

    const bool wantCockpit = s.cockpitLightFix && info->role == ShaderRole::UnshadowedLocal && info->hasLightPosReg;
    const bool wantSpec = s.enabled && cb8 != nullptr &&
                          (std::fabs(s.headlightSpecScale - 1.0f) > 1e-3f || s.headlightSpecKnee > 1e-3f);
    const int idx = (wantCockpit ? 1 : 0) | (wantSpec ? 2 : 0);
    if (!idx) return DrawAction::Pass;

    ID3D11PixelShader* twin = info->twin[idx].Get();
    if (!twin && !info->twinFailed[idx]) {
        ComPtr<ID3D11Device> dev;
        c->GetDevice(&dev);
        if (dev) twin = BuildLocalTwin(dev.Get(), *info, idx);
    }
    if (!twin && wantCockpit && wantSpec) {
        // Fallback to cockpit-only if spec patch failed for any reason.
        twin = info->twin[1].Get();
        if (!twin && !info->twinFailed[1]) {
            ComPtr<ID3D11Device> dev;
            c->GetDevice(&dev);
            if (dev) twin = BuildLocalTwin(dev.Get(), *info, 1);
        }
    }
    if (!twin) return DrawAction::Pass;

    if (wantSpec && twin != info->twin[1].Get() && cb8) {
        const LightingCbData cb = BuildCbData(s, false, false);
        c->UpdateSubresource(cb8, 0, nullptr, &cb, 0, 0);
        mvrpass::OwnCalls ownMvr;
        c->PSGetConstantBuffers(8, 1, &g_origCb8);
        c->PSSetConstantBuffers(8, 1, &cb8);
        g_restoreCb8 = true;
        if (!g_loggedSpec) {
            g_loggedSpec = true;
            Log("Lighting deferred: headlight specular soft-knee active on %s (scale=%.2f, knee=%.2f)",
                info->sum, s.headlightSpecScale, s.headlightSpecKnee);
        }
    } else if (wantCockpit && !g_loggedCockpit) {
        g_loggedCockpit = true;
        Log("Lighting deferred: cockpit_light_fix active on %s", info->sum);
    }
    g_origPs = ps;
    {
        mvrpass::OwnCalls ownMvr;
        c->PSSetShader(twin, nullptr, 0);
    }
    g_restorePs = true;
    return DrawAction::Swapped;
}

void AfterDraw(ID3D11DeviceContext* c) {
    mvrpass::OwnCalls ownMvr;
    if (g_restorePs) {
        g_restorePs = false;
        c->PSSetShader(g_origPs.Get(), nullptr, 0);
        g_origPs.Reset();
    }
    if (g_restoreCb8) {
        g_restoreCb8 = false;
        ID3D11Buffer* b = g_origCb8.Get();
        c->PSSetConstantBuffers(8, 1, &b);
        g_origCb8.Reset();
    }
}

void Shutdown() {
    g_restorePs = g_restoreCb8 = false;
    g_origPs.Reset();
    g_origCb8.Reset();
    g_loggedCockpit = g_loggedSpec = g_loggedAmbient = false;
    g_outerLightsDrawn[0] = g_outerLightsDrawn[1] = 0;
    std::lock_guard lock(g_m);
    g_ps.clear();
}

}  // namespace qvfr::lighting::deferred
