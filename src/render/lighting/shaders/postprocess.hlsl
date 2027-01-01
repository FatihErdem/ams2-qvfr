// AMS2 Modular Lighting Engine — Post-Process Shaders (SM5.0)
// Matches AMS2 CHDRProcessing bindings identically across all graphics settings levels.
// Optional live hot-reload override: x64\qvfr\lighting\tonemap.hlsl (entry point PSTonemap).

Texture2D<float4>   tBloomOrSrc : register(t0);  // bloomInput0_tex (or built-in bloom SRV) / adapt lumInput / bloom src
Texture2D<float4>   tSceneOrPrev : register(t1); // HDRSceneInput_tex / luminanceConvergence_tex
Texture3D<float4>   tLut3D      : register(t2);  // postProcessingInput_tex (32x32x32 3D LUT)
SamplerState        sLin        : register(s0);
SamplerState        sLut        : register(s1);

cbuffer GamePostCB : register(b0) {
    float4 cb0_0;        // viewport/size
    float4 cb0_1;        // viewportScale
    float4 cb0_2;        // sceneClamp (.xy = bloom UV clamp)
    float4 cb0_3;        // lower/upper/exposure
    float4 cInsomniac0;  // cb0[4]
    float4 cInsomniac1;  // cb0[5]
    float4 cInsomniac2;  // cb0[6] (.x = toe/shoulder split)
    float4 cb0_7;        // PaperWhiteNits etc.
    float4 cb0_8;        // (.y = colourCubeIntensity)
    float4 cb0_pad[16];
    float4 cb0_25;       // (.y = convergenceFactor in PSAdapt)
};

cbuffer LightingCB : register(b8) {
    float4 lTonemap;     // x: mode (0=Game,1=AgX,2=GT7,3=PbrNeutral), y: exposure, z: contrast, w: saturation
    float4 lColorBloom;  // x: temperature, y: lutStrength, z: bloomStrength, w: bloomThreshold
    float4 lExposure;    // x: minLogLum, y: maxLogLum, z: adaptSpeedScale, w: useBuiltinBloom
    float4 lDeferred;    // x: headlightSpecScale, y: headlightSpecKnee, z: ambientF0, w: ambientScale
};

struct VSFullOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSFullOut VSFull(uint id : SV_VertexID) {
    VSFullOut o;
    o.uv = float2((id == 1) ? 2.0 : 0.0, (id == 2) ? 2.0 : 0.0);
    o.pos = float4(o.uv.x * 2.0 - 1.0, 1.0 - o.uv.y * 2.0, 0.0, 1.0);
    return o;
}

float3 ApplyWhiteBalance(float3 c, float temp) {
    // Subtle linear temperature shift around D65 (warm +temp -> +R/-B, cool -temp -> -R/+B)
    float3 gain = float3(1.0 + temp * 0.14, 1.0, 1.0 - temp * 0.14);
    return max(c * gain, 0.0);
}

float3 SrgbToLinear(float3 c) {
    c = saturate(c);
    float3 lo = c / 12.92;
    float3 hi = pow(max((c + 0.055) / 1.055, 1e-6), 2.4);
    return (c <= 0.04045) ? lo : hi;
}

// Stock AMS2 per-channel Insomniac rational curve (exact match to post_c241e56c).
float3 TonemapInsomniac(float3 hdr) {
    float3 lo = (cInsomniac0.x * hdr + cInsomniac0.z) / (cInsomniac0.y * hdr + cInsomniac0.w);
    float3 hi = (cInsomniac1.x * hdr + cInsomniac1.z) / (cInsomniac1.y * hdr + cInsomniac1.w);
    return saturate((hdr < cInsomniac2.x) ? lo : hi);
}

// Troy Sobotka's AgX (minimal analytic 6th-order approximation — fast, smooth highlight desaturation).
float3 AgXDefaultContrastApprox(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return +15.5     * x4 * x2
           - 40.14   * x4 * x
           + 31.96   * x4
           - 6.868   * x2 * x
           + 0.4298  * x2
           + 0.1191  * x
           - 0.00232;
}

float3 TonemapAgX(float3 color) {
    const float3x3 agxMat = float3x3(
        0.842479062253094,  0.0784335999999992, 0.0792237451477643,
        0.0423282422610123, 0.878468636469772,  0.0791661274605434,
        0.0423756549057051, 0.0784336,          0.879142973793104);
    const float3x3 agxMatInv = float3x3(
        1.19687900512017,   -0.0980208811401368, -0.0990297440797205,
        -0.0528968517574562, 1.15190312990417,   -0.0989611768448433,
        -0.0529716355144438, -0.0980434501171241, 1.15107367264116);

    const float minEv = -12.47393;
    const float maxEv = 4.026069;

    color = max(mul(agxMat, color), 1e-10);
    color = clamp(log2(color), minEv, maxEv);
    color = (color - minEv) / (maxEv - minEv);
    color = saturate(AgXDefaultContrastApprox(color));
    color = mul(agxMatInv, color);
    // Punchy slight power/saturation restore for crisp VR clarity (matches AgX "Punchy" feel).
    color = max(color, 0.0);
    color = pow(color, 1.12);
    float l = dot(color, float3(0.2126, 0.7152, 0.0722));
    color = saturate(l + (color - l) * 1.10);
    return SrgbToLinear(color);
}

// Uchimura (GT7 / Gran Turismo Sport) filmic curve with slight hue-preserving blend on peaks.
float GT7Curve(float x) {
    const float P = 1.0;   // max brightness
    const float a = 1.0;   // contrast
    const float m = 0.22;  // linear section start
    const float l = 0.40;  // linear section length
    const float c = 1.33;  // black tightness
    const float b = 0.0;   // pedestal

    float l0 = ((P - m) * l) / a;
    float S0 = m + l0;
    float S1 = m + a * l0;
    float C2 = (a * P) / (P - S1);
    float CP = -C2 / P;

    float w0 = 1.0 - smoothstep(0.0, m, x);
    float w2 = step(m + l0, x);
    float w1 = 1.0 - w0 - w2;

    float T = m * pow(max(x / m, 0.0), c) + b;
    float S = P - (P - S1) * exp(CP * (x - S0));
    float L = m + a * (x - m);
    return T * w0 + L * w1 + S * w2;
}

float3 TonemapGT7(float3 hdr) {
    float3 perCh = float3(GT7Curve(hdr.r), GT7Curve(hdr.g), GT7Curve(hdr.b));
    float peak = max(hdr.r, max(hdr.g, hdr.b));
    float mappedPeak = GT7Curve(peak);
    float3 norm = hdr * (mappedPeak / max(peak, 1e-5));
    // Blend toward gentle highlight desaturation on very bright headlights.
    float desat = saturate((mappedPeak - 0.75) * 2.5);
    return saturate(lerp(lerp(perCh, norm, 0.35), mappedPeak.xxx, desat * 0.45));
}

// Khronos PBR Neutral tone mapper (minimal hue shift, realistic car paint & tarmac).
float3 TonemapPbrNeutral(float3 color) {
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;

    float x = min(color.r, min(color.g, color.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;

    float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) return saturate(color);

    const float d = 1.0 - startCompression;
    float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / max(peak, 1e-5);

    float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return saturate(lerp(color, newPeak.xxx, g));
}

float4 PSTonemap(float4 pos : SV_Position, float4 v1 : TEXCOORD0) : SV_Target0 {
    float2 uv = v1.xy;
    float gameExp = v1.z;

    float useBuiltin = lExposure.w;
    float2 maxUv = (cb0_2.x > 0.01 && cb0_2.y > 0.01) ? cb0_2.xy : float2(1.0, 1.0);
    float2 bloomUv = (useBuiltin > 0.5) ? min(uv, maxUv) : min(uv, cb0_2.xy);
    float3 bloom = max(tBloomOrSrc.Sample(sLin, bloomUv).rgb, 0.0);
    float3 scene = max(tSceneOrPrev.Sample(sLin, uv).rgb, 0.0);

    // Tame game bloom spikes with soft shoulder; built-in Karis bloom is already firefly-suppressed.
    float3 bloomTerm = (useBuiltin > 0.5)
        ? bloom * lColorBloom.z
        : (bloom / (1.0 + bloom * 0.5)) * lColorBloom.z;

    float3 hdr = (scene + bloomTerm) * (gameExp * lTonemap.y);
    hdr = ApplyWhiteBalance(hdr, lColorBloom.x);
    hdr = min(hdr, 100000.0);

    int mode = (int)round(lTonemap.x);
    float3 mapped;
    if (mode == 1)      mapped = TonemapAgX(hdr);
    else if (mode == 2) mapped = TonemapGT7(hdr);
    else if (mode == 3) mapped = TonemapPbrNeutral(hdr);
    else                mapped = TonemapInsomniac(hdr);

    // Rec.709 luma-preserving saturation & linear mid-grey (0.18) power contrast (matches CHDRProcessing fmt=24 linear output).
    float luma = dot(mapped, float3(0.2126, 0.7152, 0.0722));
    mapped = max(lerp(luma.xxx, mapped, lTonemap.w), 0.0);
    if (abs(lTonemap.z - 1.0) > 1e-4) {
        mapped = saturate(0.18 * pow(max(mapped / 0.18, 1e-6), lTonemap.z));
    }

    // Blend AMS2's 32^3 3D LUT without AMS2's +0.5/32 lifted-black bug.
    float lutW = saturate(cb0_8.y * lColorBloom.y);
    if (lutW > 0.001) {
        float3 lutCoord = (mapped * 31.0 + 0.5) / 32.0;
        float3 graded = tLut3D.Sample(sLut, lutCoord).rgb;
        mapped = lerp(mapped, graded, lutW);
    }

    return float4(saturate(mapped), 0.0);
}

// Bounded, smoothed temporal auto-exposure adaptation (replaces post_99e15423).
float4 PSAdapt() : SV_Target0 {
    float minL = lExposure.x;
    float maxL = max(lExposure.y, minL + 0.1);
    float2 prev = tSceneOrPrev.Sample(sLin, float2(0.5, 0.5)).xy;
    float2 cur  = tBloomOrSrc.Sample(sLin, float2(0.5, 0.5)).xy;
    prev.x = clamp(prev.x, minL, maxL);
    cur.x  = clamp(cur.x,  minL, maxL);
    prev.y = clamp(prev.y, -99999.0, 99999.0);
    cur.y  = clamp(cur.y,  -99999.0, 99999.0);
    float k = saturate(cb0_25.y * lExposure.z);
    float2 outL = lerp(prev, cur, k);
    outL.x = clamp(outL.x, minL, maxL);
    return float4(outL.x, outL.y, 0.0, 1.0);
}

// Built-in Karis-weighted 5-tap thresholded bloom downsample (suppresses single-pixel headlight fireflies).
float4 PSBloomDown(VSFullOut i) : SV_Target0 {
    uint w, h;
    tBloomOrSrc.GetDimensions(w, h);
    float2 texel = 1.0 / max(float2(w, h), 1.0);
    float2 maxUv = (cb0_2.x > 0.01 && cb0_2.y > 0.01) ? cb0_2.xy : float2(1.0, 1.0);
    float2 uv = i.uv;

    float3 c0 = max(tBloomOrSrc.Sample(sLin, clamp(uv, 0.0, maxUv)).rgb, 0.0);
    float3 c1 = max(tBloomOrSrc.Sample(sLin, clamp(uv + float2(-texel.x, -texel.y), 0.0, maxUv)).rgb, 0.0);
    float3 c2 = max(tBloomOrSrc.Sample(sLin, clamp(uv + float2( texel.x, -texel.y), 0.0, maxUv)).rgb, 0.0);
    float3 c3 = max(tBloomOrSrc.Sample(sLin, clamp(uv + float2(-texel.x,  texel.y), 0.0, maxUv)).rgb, 0.0);
    float3 c4 = max(tBloomOrSrc.Sample(sLin, clamp(uv + float2( texel.x,  texel.y), 0.0, maxUv)).rgb, 0.0);

    float w0 = 1.0 / (1.0 + dot(c0, float3(0.2126, 0.7152, 0.0722)));
    float w1 = 1.0 / (1.0 + dot(c1, float3(0.2126, 0.7152, 0.0722)));
    float w2 = 1.0 / (1.0 + dot(c2, float3(0.2126, 0.7152, 0.0722)));
    float w3 = 1.0 / (1.0 + dot(c3, float3(0.2126, 0.7152, 0.0722)));
    float w4 = 1.0 / (1.0 + dot(c4, float3(0.2126, 0.7152, 0.0722)));
    float3 avg = (c0 * w0 * 2.0 + c1 * w1 + c2 * w2 + c3 * w3 + c4 * w4) / max(w0 * 2.0 + w1 + w2 + w3 + w4, 1e-4);

    // Soft-knee threshold so bright lights bloom naturally while daylight tarmac stays crisp.
    float lum = max(avg.r, max(avg.g, avg.b));
    float thr = max(lColorBloom.w, 0.1);
    float knee = thr * 0.5;
    float soft = clamp(lum - thr + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee + 1e-4);
    float contrib = max(soft, lum - thr) / max(lum, 1e-4);
    float3 outC = min(avg * contrib, 8.0);  // cap extreme firefly energy
    return float4(outC, 1.0);
}

// 9-tap tent blur for smooth, halo-free quarter-res bloom.
float4 PSBloomUp(VSFullOut i) : SV_Target0 {
    uint w, h;
    tBloomOrSrc.GetDimensions(w, h);
    float2 texel = 1.5 / max(float2(w, h), 1.0);
    float2 maxUv = (cb0_2.x > 0.01 && cb0_2.y > 0.01) ? cb0_2.xy : float2(1.0, 1.0);
    float2 uv = i.uv;

    float3 s = 0.0;
    s += tBloomOrSrc.Sample(sLin, clamp(uv + float2(-texel.x, -texel.y), 0.0, maxUv)).rgb * 1.0;
    s += tBloomOrSrc.Sample(sLin, clamp(uv + float2( 0.0,     -texel.y), 0.0, maxUv)).rgb * 2.0;
    s += tBloomOrSrc.Sample(sLin, clamp(uv + float2( texel.x, -texel.y), 0.0, maxUv)).rgb * 1.0;
    s += tBloomOrSrc.Sample(sLin, clamp(uv + float2(-texel.x,  0.0    ), 0.0, maxUv)).rgb * 2.0;
    s += tBloomOrSrc.Sample(sLin, clamp(uv,                              0.0, maxUv)).rgb * 4.0;
    s += tBloomOrSrc.Sample(sLin, clamp(uv + float2( texel.x,  0.0    ), 0.0, maxUv)).rgb * 2.0;
    s += tBloomOrSrc.Sample(sLin, clamp(uv + float2(-texel.x,  texel.y), 0.0, maxUv)).rgb * 1.0;
    s += tBloomOrSrc.Sample(sLin, clamp(uv + float2( 0.0,      texel.y), 0.0, maxUv)).rgb * 2.0;
    s += tBloomOrSrc.Sample(sLin, clamp(uv + float2( texel.x,  texel.y), 0.0, maxUv)).rgb * 1.0;
    return float4(max(s * (1.0 / 16.0), 0.0), 1.0);
}
