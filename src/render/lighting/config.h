// Configuration types, presets, and shared CB8 layout for the modular lighting engine (src/render/lighting/).
// All settings live-reload from [lighting] in qvfr.ini.
#pragma once

#include <windows.h>

#include <cstdint>

namespace qvfr::lighting {

enum class Preset : int {
    Off = 0,
    Natural = 1,
    Broadcast = 2,
    NightEndurance = 3,
    Custom = 4,
};

enum class Tonemapper : int {
    Game = 0,        // Stock AMS2 per-channel Insomniac rational curve
    AgX = 1,         // Filmic AgX (smooth highlight desaturation, natural daylight)
    GT7 = 2,         // GT7 / Uchimura (crisp broadcast punch, clean toe & shoulder)
    PbrNeutral = 3,  // Khronos PBR Neutral (color-accurate material preservation)
};

enum class BloomMode : int {
    Auto = 0,     // Use AMS2's bloom if active (tamed), else built-in Karis physical bloom
    Game = 1,     // Only tame AMS2's bloom input (no extra pass when game bloom is off)
    Builtin = 2,  // Always compute built-in quarter-res Karis physical bloom
    Off = 3,      // No bloom contribution
};

struct Settings {
    bool enabled = true;
    Preset preset = Preset::Natural;

    // Post-process (CHDRProcessing: tonemap, color, exposure, bloom)
    Tonemapper tonemapper = Tonemapper::AgX;
    float exposure = 1.0f;          // Linear exposure multiplier
    float exposureMin = -3.5f;      // Min natural-log luminance ln(L) clamp (matches AMS2 post_6a8b3e89)
    float exposureMax = 3.5f;       // Max natural-log luminance ln(L) clamp (matches AMS2 post_6a8b3e89)
    float adaptationSpeed = 0.6f;   // Multiplier on AMS2 convergenceFactor
    float contrast = 1.02f;         // Mid-grey contrast
    float saturation = 0.96f;       // Rec.709 luma-preserving saturation
    float temperature = 0.0f;       // White balance shift (-1 cool .. +1 warm)
    float lutStrength = 0.65f;      // Multiplier on AMS2's 32^3 3D LUT intensity
    BloomMode bloomMode = BloomMode::Auto;
    float bloomStrength = 0.30f;    // Bloom intensity multiplier
    float bloomThreshold = 1.8f;    // Built-in Karis bloom luminance threshold

    // Deferred lighting (CPhase2Render)
    bool cockpitLightFix = true;      // Fade unshadowed rear local lights inside cockpit (1.5..2.1 m)
    float headlightSpecScale = 0.65f; // Linear multiplier on local-light specular (o1) before roll-off
    float headlightSpecKnee = 0.45f;  // Soft-knee roll-off strength: (s*scale)/(1 + s*knee)
    int maxOuterLights = 0;           // 0 = unlimited; >0 caps unshadowed local lights in OuterL/OuterR
    float ambientF0 = 0.04f;          // Dielectric Fresnel F0 in ambient IBL (AMS2 stock: 0.06)
    float ambientScale = 1.0f;        // Global multiplier on ambient IBL (diffuse + specular)

    // Reflections & cubemaps (CPhase3Render / CFinishDynEnvMapRender, applied at CreatePixelShader)
    float reflectionScale = 0.65f;    // Scales AMS2's hardcoded 1.6x cubemap multiplier (1.0 = stock)

    // Workflow & hotkeys
    bool reloadShaders = true;        // Watch x64\qvfr\lighting\tonemap.hlsl for live edits
    int toggleMod = VK_RCONTROL;      // Live A/B toggle modifier
    int toggleKey = VK_F8;            // Live A/B toggle key (0 = disabled)
};

// 16-byte-aligned 64-byte constant buffer bound to PS slot cb8 (unused by AMS2 & ams2-qvfr).
struct alignas(16) LightingCbData {
    float tonemapMode;        // cb8[0].x
    float exposure;           // cb8[0].y
    float contrast;           // cb8[0].z
    float saturation;         // cb8[0].w

    float temperature;        // cb8[1].x
    float lutStrength;        // cb8[1].y
    float bloomStrength;      // cb8[1].z
    float bloomThreshold;     // cb8[1].w

    float minLogLum;          // cb8[2].x
    float maxLogLum;          // cb8[2].y
    float adaptSpeedScale;    // cb8[2].z
    float useBuiltinBloom;    // cb8[2].w (1.0 = built-in Karis, 0.0 = game bloom)

    float headlightSpecScale; // cb8[3].x
    float headlightSpecKnee;  // cb8[3].y
    float ambientF0;          // cb8[3].z
    float ambientScale;       // cb8[3].w
};
static_assert(sizeof(LightingCbData) == 64, "LightingCbData must be 4 float4s");

inline void ApplyPreset(Preset p, Settings& s) {
    s.preset = p;
    switch (p) {
        case Preset::Off:
            s.enabled = false;
            break;
        case Preset::Natural:
            s.enabled = true;
            s.tonemapper = Tonemapper::AgX;
            s.exposure = 1.0f;
            s.exposureMin = -3.5f;
            s.exposureMax = 3.5f;
            s.adaptationSpeed = 0.6f;
            s.contrast = 1.02f;
            s.saturation = 0.96f;
            s.temperature = 0.0f;
            s.lutStrength = 0.65f;
            s.bloomStrength = 0.30f;
            s.bloomThreshold = 1.8f;
            s.headlightSpecScale = 0.65f;
            s.headlightSpecKnee = 0.45f;
            s.maxOuterLights = 0;
            s.ambientF0 = 0.04f;
            s.ambientScale = 1.0f;
            s.reflectionScale = 0.65f;
            break;
        case Preset::Broadcast:
            s.enabled = true;
            s.tonemapper = Tonemapper::GT7;
            s.exposure = 1.0f;
            s.exposureMin = -3.0f;
            s.exposureMax = 3.5f;
            s.adaptationSpeed = 0.5f;
            s.contrast = 1.08f;
            s.saturation = 0.90f;
            s.temperature = -0.04f;
            s.lutStrength = 0.50f;
            s.bloomStrength = 0.25f;
            s.bloomThreshold = 2.0f;
            s.headlightSpecScale = 0.60f;
            s.headlightSpecKnee = 0.50f;
            s.maxOuterLights = 0;
            s.ambientF0 = 0.038f;
            s.ambientScale = 0.98f;
            s.reflectionScale = 0.60f;
            break;
        case Preset::NightEndurance:
            s.enabled = true;
            s.tonemapper = Tonemapper::AgX;
            s.exposure = 1.05f;
            s.exposureMin = -4.2f;
            s.exposureMax = 3.0f;
            s.adaptationSpeed = 0.45f;
            s.contrast = 1.04f;
            s.saturation = 0.94f;
            s.temperature = 0.0f;
            s.lutStrength = 0.60f;
            s.bloomStrength = 0.22f;
            s.bloomThreshold = 2.2f;
            s.headlightSpecScale = 0.50f;
            s.headlightSpecKnee = 0.55f;
            s.maxOuterLights = 48;
            s.ambientF0 = 0.038f;
            s.ambientScale = 1.0f;
            s.reflectionScale = 0.55f;
            break;
        case Preset::Custom:
            break;
    }
}

inline LightingCbData BuildCbData(const Settings& s, bool useBuiltinBloom, bool bloomOff) {
    LightingCbData d{};
    d.tonemapMode = static_cast<float>(s.tonemapper);
    d.exposure = s.exposure;
    d.contrast = s.contrast;
    d.saturation = s.saturation;
    d.temperature = s.temperature;
    d.lutStrength = s.lutStrength;
    d.bloomStrength = bloomOff ? 0.0f : s.bloomStrength;
    d.bloomThreshold = s.bloomThreshold;
    d.minLogLum = s.exposureMin;
    d.maxLogLum = s.exposureMax;
    d.adaptSpeedScale = s.adaptationSpeed;
    d.useBuiltinBloom = useBuiltinBloom ? 1.0f : 0.0f;
    d.headlightSpecScale = s.headlightSpecScale;
    d.headlightSpecKnee = s.headlightSpecKnee;
    d.ambientF0 = s.ambientF0;
    d.ambientScale = s.ambientScale;
    return d;
}

}  // namespace qvfr::lighting
