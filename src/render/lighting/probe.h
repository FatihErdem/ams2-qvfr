// Deep 1-frame lighting & post-process pipeline probe (Right Ctrl+F7).
// Captures task execution order, GPU timestamps, Phase 2 light breakdown, every post-process / post-TAA / SSAO draw
// (bindings, RTV/SRV formats & sizes, blend state), and cubemap-reading CPhase3Render / CFinishDynEnvMapRender shaders.
// Writes report.txt plus disassembled shaders (shaders/<category>_<checksum>.{dxbc,asm}) to the log directory.
#pragma once

#include <d3d11.h>

#include <cstddef>
#include <cstdint>

#include "common.h"

namespace qvfr::lighting::probe {

// Stores DXBC bytes for newly created pixel shaders (up to a global cap) so the probe can reflect/disassemble offline.
void OnPixelShaderMade(ID3D11PixelShader* ps, const void* code, size_t len);

// True while a 1-frame probe capture is actively recording.
bool Recording();

// True when a probe capture is pending GPU timestamp readback.
bool Pending();

// Arms a 1-frame capture on `imm`. Empty `outDir` uses LogDir() / "lighting_probe_<timestamp>".
bool Request(ID3D11DeviceContext* imm, const fs::path& outDir = {});

// Called once per frame on the render thread: finalizes an active recording, polls pending resolve.
void OnFrameStart(ID3D11DeviceContext* imm);

// Deterministically resolves a pending probe (for D3D11 smoke tests on WARP/hardware).
bool FlushForTest(ID3D11DeviceContext* imm);

void BeginGroup(int group);
void EndGroup();

int BeginTask(const char* name, int group, bool isPhase2);
void EndTask(int token);

void BeforeDraw(ID3D11DeviceContext* c, ID3D11PixelShader* ps, bool isIndexed, uint32_t count);
void AfterDraw(ID3D11DeviceContext* c);

void Shutdown();

}  // namespace qvfr::lighting::probe
