// The shaded object pass, the sun shadow map and the sky: Direct3D 12's half of
// Coral.
//
// The game's Coral side (extras/coral_d3d12.cpp) owns the model: which light
// this hour has, what a material's texture means, how a shadow lands. This file
// is the device half of it, and it is a port of the shader the Direct3D 9
// pipeline runs (extras/shaders/coralPbr_PS.hlsl) rather than a second look:
// the same cells of the same records, the same terms, the same tint, the same
// exposure and the same fog. Where the Direct3D 9 shader decodes a shadow depth
// from two colour bytes, this one reads a real depth target - the one thing the
// port is allowed to do differently, because Direct3D 12 has depth rasters the
// Direct3D 9 path could only fake.
//
// One shader pair serves the world and the objects. A world surface has no
// normal, and its triangle's own normal is derived from the screen-space
// derivatives of the world position; that is what lets the sun light a facade
// the game never normalled.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>

#include "../rwbase.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"

#include "rwd3d12.h"

#ifdef RW_D3D12

#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>

#include "d3d12impl.h"

namespace rw {
namespace d3d12 {

// The shader's source. It is the Direct3D 9 source's model with the registers
// turned into constant buffers and the shadow depth decode replaced: every
// expression below is coralPbr_PS.hlsl's, so a change there is a change here.
static const char *coralSource = R"(
cbuffer Object : register(b0)
{
	float4x4 transform;	// world * view * proj
	float4x4 world;		// the atomic's own frame
};

cbuffer Frame : register(b1)
{
	float4 sunDir;
	float4 sunColor;
	float4 skyTop;
	float4 skyHorizon;
	float4 ground;
	float4 ambient;
	float4 ambientC0;
	float4 ambientC1;
	float4 eye;
	float4 misc;		// exposure, HDR target, daylight, debug view
	float4 occlusion;	// x: sky visibility strength (0 = off)
	float4 shadowRow0, shadowRow1, shadowRow2;
	float4 shadowDirection;
	float4 shadowTexel;
	float4 shadowDepth;
	float4 shadowBias;
	float4 nearRow0, nearRow1, nearRow2;
	float4 nearTexel;
	float4 nearDepth;
	float4 nearBias;
	float4 lights[64];
	float4 lightParams;
	float4 fogColor;
	float4 fogData;
};

cbuffer Material : register(b2)
{
	float4 coralMat;	// metalness, roughness, lightmap strength, gloss strength
	float4 coralFlags;
	float4 coralMatColour;
	float4 coralNormal;	// has a map, strength, tiling u, tiling v
	float4 coralNormalSize;	// width, height, world projection, unused
	float4 materialMaps;	// packed map, has ao, has roughness, has metalness
	float4 materialMisc;	// has emissive map, ao strength, unused, unused
	float4 emissionParams;	// emissive, strength, unused, unused
	float4 emissionColour;
};

Texture2D tex0 : register(t0);
Texture2D tex1 : register(t1);
Texture2D tex2 : register(t2);
Texture2D tex3 : register(t3);
Texture2D tex4 : register(t4);
Texture2D tex5 : register(t5);
Texture2D<float> shadowMap : register(t6);
Texture2D<float> skyVisTex : register(t7);
SamplerState samp0 : register(s0);
SamplerState sampPoint : register(s1);

struct VSIn
{
	float3 pos : POSITION;
	float3 normal : NORMAL;
	float4 color : COLOR0;
	float2 uv : TEXCOORD0;
};

struct VSOut
{
	float4 pos : SV_Position;
	float4 color : COLOR0;
	float2 uv : TEXCOORD0;
	float2 uv1 : TEXCOORD1;
	float3 worldPos : TEXCOORD2;
	float3 normal : TEXCOORD3;
	float3 fog : TEXCOORD4;
};

VSOut VSMain(VSIn i)
{
	VSOut o;
	float4 p = mul(transform, float4(i.pos, 1.0));
	o.pos = p;
	o.worldPos = mul(world, float4(i.pos, 1.0)).xyz;
	o.normal = mul((float3x3)world, i.normal);
	o.color = i.color;
	o.uv = i.uv;
	// The Direct3D 12 vertex layout carries one texture coordinate set; the
	// lightmap's second set is not in it, and the pipeline that uploads one is a
	// later phase.
	o.uv1 = float2(0.0, 0.0);
	// The fog is linear in view depth, as the Direct3D 9 shader computes it.
	float fog = clamp((p.w - fogData.y)*fogData.z, fogData.w, 1.0);
	o.fog = float3(fog, fog, fog);
	return o;
}

#define metalness	(coralMat.x)
#define roughness	(coralMat.y)
#define lightMapMul	(coralMat.z)
#define glossMul	(coralMat.w)

#define hasGloss	(coralFlags.x)
#define hasLightMap	(coralFlags.y)
#define surfAmbient	(coralFlags.z)

#define ldrExposure	(misc.x)
#define hdrTarget	(misc.y)
#define daylight	(misc.z)
#define debugView	(misc.w)

#define PI 3.14159265
#define CORAL_LIGHT_MAX 16
#define TINT_AMOUNT 0.35
#define OBJECT_LIFT 1.6
// The occlusion taps: how fast a depth difference in front of the local plane
// saturates, and the floor that keeps a reconstruction's own error from
// darkening an open surface. The pair is a dial's worth of tuning and the
// default is deliberately conservative - a contact has to be clearly in front
// of the plane before it darkens anything.
#define AO_GAIN 220.0
#define AO_FLOOR 0.55

float3 ToLinear(float3 c)
{
	return pow(max(c, 0.0), 2.2);
}

float3 ToSrgb(float3 c)
{
	return pow(max(c, 0.0), 1.0/2.2);
}

float3 ToneCurve(float3 x)
{
	float3 c = saturate((x*(2.51*x + 0.03))/(x*(2.43*x + 0.59) + 0.14));
	return c*(1.0/0.8035);
}

float3 SkyRadiance(float3 dir, float rough)
{
	float up = dir.y*0.5 + 0.5;
	float3 sky = lerp(skyHorizon.rgb, skyTop.rgb, up*up);
	float3 blur = lerp(skyHorizon.rgb, skyTop.rgb, 0.5);
	sky = lerp(sky, blur, sqrt(rough));
	return lerp(ground.rgb, sky, smoothstep(-0.25, 0.15, dir.y));
}

// The environment light at a normal: the two bands Coral built from the hour's
// own colours.
float3 AmbientLight(float3 n)
{
	return max(ambientC0.rgb + ambientC1.rgb*n.y, 0.0);
}

/*
 * The occlusion a surface's ambient is multiplied by, computed here from the
 * frame's depth snapshot.
 *
 * Eight taps in a disc in screen space. Each one is compared against the depth
 * the pixel's *own local plane* predicts there - the plane's gradient comes from
 * the pixel's own ddx/ddy - and only what stands in front of that plane counts.
 * The plane term is the whole point: a flat pavement's depth changes at a
 * constant gradient, so it predicts its neighbours exactly and stays lit, while
 * a car's underside, a wall's foot and a post's base put geometry in front of
 * the plane and darken. Device depth is not linear, but a difference against the
 * local linearisation is small and in the same units, which is all this needs.
 *
 * `occlusion.x` is the dial: 0 returns exactly 1.0, so "AO off" is a multiply by
 * one and not a different frame.
 */
#define AO_TAPS 8
static const float2 aoTaps[AO_TAPS] = {
	float2( 1.0,  0.0), float2(-1.0,  0.0),
	float2( 0.0,  1.0), float2( 0.0, -1.0),
	float2( 0.7,  0.7), float2(-0.7,  0.7),
	float2( 0.7, -0.7), float2(-0.7, -0.7),
};

float SkyVisibility(float2 uv)
{
	float strength = occlusion.x;
	if(strength <= 0.0)
		return 1.0;
	float2 texel = occlusion.zw;          // 1/width, 1/height
	float d = skyVisTex.SampleLevel(sampPoint, uv, 0.0).r;
	float dx = ddx(d);
	float dy = ddy(d);
	float radius = occlusion.y;           // taps' radius, in pixels
	float occ = 0.0;
	[unroll] for(int i = 0; i < AO_TAPS; i++){
		float2 o = aoTaps[i]*radius;
		float dn = skyVisTex.SampleLevel(sampPoint, uv + o*texel, 0.0).r;
		// A neighbour in front of the plane occludes; the floor keeps the
		// reconstruction's own error from darkening an open surface.
		float front = (d + dx*o.x + dy*o.y) - dn;
		occ += saturate(front*AO_GAIN - AO_FLOOR);
	}
	float ao = 1.0 - strength*saturate(occ*(1.0/AO_TAPS));
	// Where the surface is nearly edge-on the plane fit is worth nothing and the
	// taps straddle a silhouette, which darkens a whole grazing band instead of a
	// contact. The gradient relative to the pixel's own depth says how edge-on it
	// is, and the occlusion fades out there rather than painting a stripe.
	float rel = length(float2(dx, dy))/max(d, 1e-4);
	return lerp(1.0, ao, 1.0 - smoothstep(0.008, 0.03, rel));
}

float2 EnvBRDF(float NoV, float rough)
{
	float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
	float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
	float4 r = rough*c0 + c1;
	float a004 = min(r.x*r.x, exp2(-9.28*NoV))*r.x + r.y;
	return float2(-1.04, 1.04)*a004 + r.zw;
}

float3 CoralLights(float3 N, float3 worldPos, float3 albedo)
{
	float count = lightParams.x;
	float gain = lightParams.y;
	float3 sum = float3(0.0, 0.0, 0.0);
	[loop] for(int i = 0; i < CORAL_LIGHT_MAX; i++){
		if(float(i) >= count)
			break;
		float4 posRange = lights[i*4 + 0];
		float4 colour = lights[i*4 + 1];
		float4 dirOuter = lights[i*4 + 2];
		float4 typeSlope = lights[i*4 + 3];
		float3 L;
		float atten;
		if(typeSlope.x > 1.5){
			L = -dirOuter.xyz;
			atten = 1.0;
		}else{
			float3 d = posRange.xyz - worldPos;
			float d2 = dot(d, d);
			float inv = rsqrt(max(d2, 1e-6));
			L = d*inv;
			float t = saturate(1.0 - d2*posRange.w);
			atten = t*t;
		}
		float cone = 1.0;
		if(typeSlope.x > 0.5 && typeSlope.x < 1.5)
			cone = saturate((dot(-L, dirOuter.xyz) - dirOuter.w)*typeSlope.y);
		float ndl = saturate(dot(N, L));
		sum += colour.rgb*(albedo*(ndl*atten*cone*gain*colour.w));
	}
	return sum;
}

float DistributionGGX(float NoH, float a)
{
	float a2 = a*a;
	float d = NoH*NoH*(a2 - 1.0) + 1.0;
	return a2/(PI*d*d);
}

float VisibilitySmith(float NoV, float NoL, float rough)
{
	float k = (rough + 1.0)*(rough + 1.0)/8.0;
	return (NoV/(NoV*(1.0 - k) + k))*(NoL/(NoL*(1.0 - k) + k));
}

// --- the sun shadow map -----------------------------------------------------

float3 CoralShadowCoordOf(float4 row0, float4 row1, float4 row2, float3 worldPos)
{
	float4 p = float4(worldPos, 1.0);
	return float3(dot(row0, p), dot(row1, p), dot(row2, p));
}

// This backend renders the map as a real depth target, so the depth is the
// texel's own value instead of two colour bytes.
float CoralShadowDepth(float2 uv)
{
	return shadowMap.SampleLevel(sampPoint, uv, 0);
}

// Interleaved gradient noise: a per-pixel angle from the pixel coordinate, no
// texture and no neighbour. The ring's own geometry is what draws a visible
// stencil into a shadow's penumbra, and rotating it per pixel is what stops it
// being one. The old hash was a sine of the uv, which at these scales put whole
// blocks of pixels on the same angle.
float CoralShadowAngle(float2 px)
{
	return 6.2831853 * frac(52.9829189 *
	                        frac(dot(px, float2(0.06711056, 0.00583715))));
}

// Taps in a ring, turned per pixel, over a width that is the penumbra's: crisp
// where the receiver and its blocker meet, wider as the gap grows. The taps are
// averaged, not voted, so the edge is a gradient and not a step.
float CoralShadowRing(float2 uv, float2 texel, float depth, float spread,
                      float ang)
{
	// A Vogel spiral, not a ring: the samples are evenly spread over the disc's
	// *area* and have no preferred direction, so a wide penumbra is not sampled
	// along eight spokes. A ring leaves a visible stencil where the factor is
	// intermediate - measured on a car's bonnet at 1920x1080, where the factor
	// view showed the hatch in the factor itself - and sixteen is the smallest
	// count that stops the pattern being legible at that resolution.
	float lit = 0.0;
	[unroll] for(int i = 0; i < 16; i++){
		float r = sqrt(((float)i + 0.5) * 0.0625);
		float a = ang + (float)i * 2.39996323;
		float2 o = float2(cos(a), sin(a)) * (r * spread);
		lit += depth > CoralShadowDepth(uv + o * texel) ? 0.0 : 1.0;
	}
	return lit * 0.0625;
}

float CoralShadowFactorFar(float3 worldPos, float3 normal, float2 px)
{
	if(shadowTexel.w < 0.5)
		return 1.0;
	float texelWorld = shadowTexel.x * shadowDepth.z;
	// The step along the normal is the texel's footprint on the receiver, which
	// is texelWorld / N.L on a surface tilted away from the light - the same
	// quantity the bias is made of. It was a constant 1.5 texels, which is right
	// for the ground and far too small for a facade seen nearly edge-on from the
	// sun: the sample then lands inside the receiver's own texel and the surface
	// shadows itself in stripes. Capped at four texels, because a step that
	// keeps growing lifts the shadow off the caster it belongs to.
	float cosSun = saturate(dot(normal, -shadowDirection.xyz));
	float stepTexels = 1.5f / max(cosSun, 0.15f);
	if(stepTexels > 4.0f)
		stepTexels = 4.0f;
	float3 sc = CoralShadowCoordOf(shadowRow0, shadowRow1, shadowRow2,
	                               worldPos + normal * (texelWorld * stepTexels));
	if(any(sc < 0.0) || any(sc > 1.0))
		return 1.0;
	// The receiver's own depth spans texelWorld / N.L light-axis metres across
	// one texel, so that is the bias its own gradient needs; the floor keeps a
	// surface edge-on to the sun from asking for an unbounded one. It is capped
	// at two texels: an uncapped slope term on the ground is peter-panning, and
	// a car's shadow lifting off its tyres reads as a decal, not as light.
	// cosSun is the one computed above, at the normal step: it is the same dot
	// product, and declaring it again here is what stopped the whole shader
	// compiling (HLSL X3003), which costs the world's pipeline and therefore the
	// world - while the sky, the water and the HUD, which have their own
	// pipelines, still draw.
	float slope = min(shadowBias.y / max(cosSun, 0.1), 2.0 * shadowBias.y);
	float bias = (shadowBias.x + slope) / shadowDepth.y;
	// And the receiver's own depth across one screen pixel: fwidth is exactly
	// the quantity that causes acne where a surface is nearly edge-on, it needs
	// no pose constant, and it is combined with the texel term rather than
	// replacing it. The larger of the two, because either can dominate.
	float deriv = fwidth(sc.z) * 2.0;
	if(deriv > bias)
		bias = deriv;
	float receiver = sc.z - bias;

	// The penumbra's width comes from every blocker search tap, averaged, not
	// from the nearest one: a binary "found a blocker" makes the width jump
	// between neighbours, and the jump is the contour band a large shadow shows.
	float gapSum = 0.0;
	[unroll] for(int i = 0; i < 4; i++){
		float a = 0.78539816 * 2.0 * (float)i + 0.4;
		float d = CoralShadowDepth(sc.xy + float2(cos(a), sin(a)) *
		                           shadowTexel.xy * 1.5);
		gapSum += max(receiver - d, 0.0);
	}
	// Smoothed across the zero crossing, so a receiver at the contact does not
	// snap from a hard edge to a soft one between two pixels, and slow.
	float gap = gapSum * 0.25;
	gap = gap * smoothstep(0.0, 0.02, gap);
	float gapMetres = gap * shadowDepth.y;
	float penumbra = clamp(gapMetres * 0.12, 0.0, 1.2);
	// The floor is not a constant: at the contact the ring is one texel, which
	// is the narrowest an eight-tap ring can be, and it widens to a texel and a
	// half within the first two metres of blocker distance. A constant floor is
	// what kept the tyre's contact a hand's width off the rubber.
	float base = 1.0 + saturate(gapMetres * 0.5);
	float spread = clamp(base + penumbra / texelWorld, 1.0, 12.0);

	return lerp(1.0, CoralShadowRing(sc.xy, shadowTexel.xy, receiver, spread,
	                                 CoralShadowAngle(px)),
	            shadowDirection.w);
}

float CoralShadowFactor(float3 worldPos, float3 normal, float2 px)
{
	return CoralShadowFactorFar(worldPos, normal, px);
}

float4 PSMain(VSOut input) : SV_Target
{
	float2 uv = input.uv;
	float4 t0 = tex0.Sample(samp0, uv);
	float3 base = t0.rgb;
	float alpha = input.color.a*coralMatColour.a*t0.a;

	float3 V = normalize(eye.xyz - input.worldPos);
	float3 N = input.normal;
	float nlen = length(N);
	float derived = 0.0;
	if(nlen > 1e-3)
		N = N/nlen;
	else{
		N = normalize(cross(ddx(input.worldPos), ddy(input.worldPos)));
		if(dot(N, V) < 0.0)
			N = -N;
		derived = 1.0;
	}

	// The material table's normal map, on the same solved tangent frame the
	// Direct3D 9 shader uses.
	float2 suv;
	if(coralNormalSize.z > 0.5){
		float3 an = abs(N);
		suv = an.y >= max(an.x, an.z) ? input.worldPos.xz
		    : (an.x >= an.z ? input.worldPos.zy : input.worldPos.xy);
	}else
		suv = uv;
	float2 nuv = suv * coralNormal.zw;
	float2 d1 = ddx(nuv);
	float2 d2 = ddy(nuv);
	float l1 = length(d1);
	float l2 = length(d2);
	float det = d1.x*d2.y - d1.y*d2.x;
	float normalOrtho = abs(det) / max(l1*l2, 1e-20);
	float footPrint = max(l1*coralNormalSize.x, l2*coralNormalSize.y);
	float usedNormal = 0.0;
	if(coralNormal.x > 0.5)
		usedNormal = smoothstep(0.10, 0.35, normalOrtho) *
		             (1.0 - smoothstep(3.0, 12.0, footPrint));
	if(usedNormal > 0.002){
		if(abs(det) < 1e-12)
			det = 1e-12;
		float3 dp1 = ddx(input.worldPos);
		float3 dp2 = ddy(input.worldPos);
		float3 pu = (dp1*d2.y - dp2*d1.y) / det;
		float3 pv = (dp2*d1.x - dp1*d2.x) / det;
		float4 texel = tex3.Sample(samp0, nuv);
		float3 n = texel.rgb*2.0 - 1.0;
		if(texel.a < 0.9995)
			n.x = texel.a*2.0 - 1.0;
		if(n.z < 0.0)
			n.z = sqrt(saturate(1.0 - dot(n.xy, n.xy)));
		n.xy *= coralNormal.y * usedNormal;
		float3 pert = n.x*pu / max(dot(pu, pu), 1e-12) +
		              n.y*pv / max(dot(pv, pv), 1e-12);
		N = normalize(N*n.z + pert - N*dot(N, pert));
	}
	float NoV = max(dot(N, V), 1e-4);

	// The standard set: R occlusion, G roughness, B metalness, A height, in one
	// sampler. A channel the table did not name keeps the scalar; a map minified
	// past a few texels per pixel fades back to it.
	float4 mapTexel = tex4.Sample(samp0, nuv);
	float mapFade = 1.0 - smoothstep(3.0, 12.0, footPrint);
	float roughPixel = lerp(roughness, mapTexel.g, materialMaps.z*mapFade);
	float metalPixel = lerp(metalness, mapTexel.b, materialMaps.w*mapFade);
	float aoPixel = lerp(1.0, mapTexel.r, materialMaps.y*materialMisc.y*mapFade);
	float3 emissiveTexel = lerp(float3(1.0, 1.0, 1.0),
	                            tex5.Sample(samp0, nuv).rgb, materialMisc.x);

	float2 screenUV = input.pos.xy*occlusion.zw;
	float skyVis = SkyVisibility(screenUV);
	float occlusionAmount = min(skyVis, aoPixel);
	float3 env = AmbientLight(N)*occlusionAmount;

	float3 L = normalize(sunDir.xyz);
	float NoL = saturate(dot(N, L));
	float3 receiver = input.worldPos;
	if(derived < 0.5)
		receiver -= float3(0.0, 0.0, OBJECT_LIFT);
	float shadow = saturate(CoralShadowFactor(receiver, N, input.pos.xy));

	float3 color;
	float displaySpace = 0.0;
	float3 preOut = float3(0.0, 0.0, 0.0);

	if(derived > 0.5){
		// The world: the bake tints the albedo and is not a light.
		float3 tint = lerp(float3(1.0, 1.0, 1.0), saturate(input.color.rgb),
		                   TINT_AMOUNT);
		float3 albedo = ToLinear(base*coralMatColour.rgb*tint);
		if(hasLightMap > 0.5)
			albedo *= lerp(float3(1.0, 1.0, 1.0),
			               tex1.Sample(samp0, input.uv1).rgb, lightMapMul);
		float3 termAmb = albedo*env;
		float3 termSun = albedo*sunColor.rgb*(NoL*shadow);
		float3 termPts = CoralLights(N, input.worldPos, albedo);
		float mapSpec = saturate(materialMaps.z + materialMaps.w);
		float keepDiffuse = 1.0 - metalPixel*mapSpec;
		float3 spec = float3(0.0, 0.0, 0.0);
		if(mapSpec > 0.002){
			float rough = clamp(roughPixel, 0.03, 1.0);
			float a = rough*rough;
			float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metalPixel);
			float3 H = normalize(V + L);
			float NoH = saturate(dot(N, H));
			float VoH = saturate(dot(V, H));
			float3 Fs = f0 + (1.0 - f0)*pow(1.0 - VoH, 5.0);
			float D = DistributionGGX(NoH, a);
			float vis = VisibilitySmith(NoV, max(NoL, 1e-4), rough);
			spec = D*vis*Fs*sunColor.rgb*NoL*shadow/(4.0*NoV);
			float3 R = reflect(-V, N);
			float2 ab = EnvBRDF(NoV, rough);
			spec += SkyRadiance(R, rough)*(f0*ab.x + ab.y)*occlusionAmount;
		}
		float3 lit = (termAmb + termSun + termPts)*keepDiffuse + spec*mapSpec;
		if(emissionParams.x > 0.5)
			lit += emissionColour.rgb*emissionParams.y*emissiveTexel;
		if(hasGloss > 0.5){
			float3 gloss = tex2.Sample(samp0, uv).rgb;
			float fres = 0.04 + 0.96*pow(1.0 - NoV, 5.0);
			lit += gloss*glossMul*fres*(env + sunColor.rgb*NoL);
		}
		// Views 16-18 are the albedo stage's three numbers, in the order the
		// shader applies them: the vertex colour (Vice City's baked prelight, a
		// tint on the albedo), the texture sample, and their product. They exist
		// because one backend's albedo stage measures 1.3x the other's and these
		// are the only inputs that could differ.
		// A marker, not a measurement: view 30 paints magenta. It exists so "is
		// the debug branch in the running module at all" has an answer that does
		// not depend on a value being subtle - a view that is in the source and
		// not in the module reads as "the scene is dark", and only a marker tells
		// the two apart.
		if(debugView > 29.5 && debugView < 30.5)
			return float4(1.0, 0.0, 1.0, 1.0);
		if(debugView > 19.5 && debugView < 22.5){
			float3 baseLinear = ToLinear(base);
			float3 term = debugView < 20.5 ? saturate(input.color.rgb)
			              : debugView < 21.5 ? baseLinear
			              : ToSrgb(min(albedo, float3(1.0, 1.0, 1.0)));
			return float4(min(term, float3(1.0, 1.0, 1.0)), 1.0);
		}
		if(debugView > 14.5 && debugView < 16.5){
			float3 term = debugView < 15.5
			              ? float3(NoL, occlusionAmount, 0.0)
			              : float3(env.r, NoL, occlusionAmount);
			return float4(min(term, float3(1.0, 1.0, 1.0)), 1.0);
		}
		if(debugView > 8.5 && debugView < 15.5){
			float3 term = debugView < 9.5 ? termAmb
			              : debugView < 10.5 ? termSun
			              : debugView < 11.5 ? termPts
			              : debugView < 12.5 ? lit
			              : debugView < 13.5 ? env
			              : debugView < 14.5 ? SkyVisibility(input.pos.xy*occlusion.zw).xxx
			              : occlusionAmount.xxx;
			return float4(min(term, float3(1.0, 1.0, 1.0)), 1.0);
		}
		if(hdrTarget > 0.5)
			color = lit*ldrExposure;
		else{
			color = ToSrgb(min(lit, float3(1.0, 1.0, 1.0)));
			displaySpace = 1.0;
		}
	}else{
		// A surface with real normals: the full metallic/roughness model.
		float3 albedo = ToLinear(base*coralMatColour.rgb);
		if(hasLightMap > 0.5)
			albedo *= lerp(float3(1.0, 1.0, 1.0),
			               tex1.Sample(samp0, input.uv1).rgb, lightMapMul);
		float rough = clamp(roughPixel, 0.03, 1.0);
		float a = rough*rough;
		float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metalPixel);
		float3 H = normalize(V + L);
		float NoH = saturate(dot(N, H));
		float VoH = saturate(dot(V, H));
		float3 Fs = f0 + (1.0 - f0)*pow(1.0 - VoH, 5.0);
		float D = DistributionGGX(NoH, a);
		float vis = VisibilitySmith(NoV, max(NoL, 1e-4), rough);
		float3 kD = (1.0 - Fs)*(1.0 - metalPixel);
		float3 sun = sunColor.rgb;
		color = kD*albedo*(env + sun*NoL*shadow);
		color += D*vis*Fs*sun*NoL*shadow/(4.0*NoV);
		color += CoralLights(N, input.worldPos, albedo)*(kD*PI);
		float3 R = reflect(-V, N);
		float2 ab = EnvBRDF(NoV, rough);
		color += SkyRadiance(R, rough)*(f0*ab.x + ab.y);
		if(hasGloss > 0.5){
			float3 gloss = ToLinear(tex2.Sample(samp0, uv).rgb);
			float fres = 0.04 + 0.96*pow(1.0 - NoV, 5.0);
			color += gloss*glossMul*fres;
		}
		if(emissionParams.x > 0.5)
			color += emissionColour.rgb*emissionParams.y*emissiveTexel;
		color *= ldrExposure;
		if(hdrTarget < 0.5)
			color = ToSrgb(ToneCurve(color));
	}

	preOut = saturate(color);
	float3 fog = displaySpace > 0.5 ? fogColor.rgb : ToLinear(fogColor.rgb);
	color = lerp(fog, color, input.fog.x);

	if(debugView > 0.5){
		if(debugView < 1.5)
			color = base;		else if(debugView < 2.5)
			color = N*0.5 + 0.5;
		else if(debugView < 3.5)
			color = input.color.rgb;
		else if(debugView < 4.5)
			color = saturate(shadow).xxx;
		else if(debugView < 5.5)
			color = input.color.rgb;
		else if(debugView < 6.5)
			color = input.fog.xxx;
		else if(debugView < 7.5)
			color = float3(derived, metalPixel, roughPixel);
		else if(debugView < 8.5)
			color = preOut;
		else
			color = saturate(sunColor);
	}

	return float4(color, alpha);
}
)";

static const char *shadowSource = R"(
cbuffer Shadow : register(b0)
{
	float4x4 world;		// the atomic's own frame
	float4 shadowRow0;	// world -> u
	float4 shadowRow1;	// world -> v
	float4 shadowRow2;	// world -> depth
};

struct VSIn
{
	float3 pos : POSITION;
};

float4 VSMain(VSIn i) : SV_Position
{
	// The same three dot products the pixel shader samples with, so the map and
	// the receivers cannot disagree about where a point lands.
	//
	// u and v are mapped to clip space: column u is x_ndc = 2u-1 and row v is
	// y_ndc = 1-2v (v = 0 is the top row, ndc +1). The depth row is written
	// straight in, because Direct3D's clip z is [0, w] and not [-1, 1]: the
	// viewport maps it to [0,1] unchanged, which is the same [0,1] the shader
	// compares against. Mapping it to [-1,1] as well clips every receiver past
	// the middle of the box and stores 2d-1 for the rest - the ground at d 0.5
	// stored 0 and every pixel compared as shadowed.
	float4 p = mul(world, float4(i.pos, 1.0));
	float4 q = float4(p.xyz, 1.0);
	return float4(2.0*dot(shadowRow0, q) - 1.0,
	              1.0 - 2.0*dot(shadowRow1, q),
	              dot(shadowRow2, q),
	              1.0);
}
)";

// Coral's sky, ported from coralSky_PS.hlsl: the same gradient, sun, corona,
// clouds and stars, in the same linear space, so a sky pixel and a street pixel
// come out of one exposure.
static const char *skySource = R"(
cbuffer Sky : register(b0)
{
	float4 skySunDir;
	float4 skySunCore;
	float4 skySunCorona;
	float4 skyTop;
	float4 skyHorizon;
	float4 skyFog;
	float4 skyCamRight;
	float4 skyCamUp;
	float4 skyCamAt;
	float4 skyViewWindow;	// x, y: half extents; z: indoor
	float4 skyParams;	// daylight, cloud cover, seconds, HDR target
	float4 skyMisc;		// exposure, HDR target, unused, unused
};

#define daylight	(skyParams.x)
#define cloudCover	(skyParams.y)
#define skyTime		(skyParams.z)
#define indoor		(skyViewWindow.z)
#define ldrExposure	(skyMisc.x)
#define hdrTarget	(skyMisc.y)

float3 ToSrgb(float3 c)
{
	return pow(max(c, 0.0), 1.0/2.2);
}

float Hash(float2 p)
{
	return frac(sin(dot(p, float2(127.1, 311.7)))*43758.5453);
}

float Noise(float2 p)
{
	float2 i = floor(p);
	float2 f = frac(p);
	float2 u = f*f*(3.0 - 2.0*f);
	return lerp(lerp(Hash(i), Hash(i + float2(1.0, 0.0)), u.x),
	            lerp(Hash(i + float2(0.0, 1.0)),
	                 Hash(i + float2(1.0, 1.0)), u.x), u.y);
}

float Fbm(float2 p)
{
	float sum = 0.0;
	float amp = 0.5;
	[unroll] for(int i = 0; i < 5; i++){
		sum += amp*Noise(p);
		p = p*2.03 + float2(11.3, 7.1);
		amp *= 0.5;
	}
	return sum;
}

struct VSOut
{
	float4 pos : SV_Position;
	float2 ndc : TEXCOORD0;
};

VSOut VSMain(uint id : SV_VertexID)
{
	VSOut o;
	// One triangle over the screen: (-1,-1), (3,-1), (-1,3).
	float2 ndc = float2((id << 1) & 2, id & 2)*2.0 - 1.0;
	o.pos = float4(ndc, 0.0, 1.0);
	o.ndc = ndc;
	return o;
}

float4 PSMain(VSOut input) : SV_Target
{
	float3 dir = skyCamRight.xyz*(input.ndc.x*skyViewWindow.x) +
	             skyCamUp.xyz*(input.ndc.y*skyViewWindow.y) -
	             skyCamAt.xyz;
	dir = normalize(dir);

	if(indoor > 0.5)
		return float4(ToSrgb(skyFog.rgb), 1.0);

	float h = dir.z;
	float up = saturate(h);

	float3 haze = lerp(skyFog.rgb, float3(1.0, 0.98, 0.94),
	                   0.40*saturate(daylight));
	float3 horizon = lerp(skyHorizon.rgb, haze, 0.35);
	float3 zenith = skyTop.rgb*0.55;
	float3 sky = lerp(horizon, zenith, pow(up, 0.75));

	float3 flatDir = normalize(float3(dir.x, dir.y, 0.0001));
	float3 flatSun = normalize(float3(skySunDir.x, skySunDir.y, 0.0001));
	float towardsSun = saturate(dot(flatDir, flatSun)*0.5 + 0.5);
	float lowSun = saturate(skySunDir.z*6.0);
	sky += skySunCorona.rgb*pow(towardsSun, 6.0)*exp(-abs(h)*5.0)*0.30*lowSun;

	float cosSun = dot(dir, skySunDir.xyz);
	float visSun = saturate(skySunDir.z*25.0 + 0.9);
	float radius = max(0.04, skySunCore.w*0.013);
	float disc = smoothstep(cos(radius*1.25), cos(radius*0.8), cosSun)*visSun;
	float glow = pow(saturate(cosSun), 300.0)*0.55 +
	             pow(saturate(cosSun), 28.0)*0.07;
	sky += skySunCore.rgb*disc*2.5 + skySunCorona.rgb*glow*visSun;

	float2 cloudUV = dir.xy/(1.0 + max(h, 0.0))*2.2;
	cloudUV += float2(skyTime*0.006, skyTime*0.0025);
	float f = Fbm(cloudUV*1.3);
	float cover = saturate((f - (1.0 - cloudCover))*2.2);
	cover *= smoothstep(0.015, 0.16, h);
	float3 cloudLit = lerp(float3(0.02, 0.025, 0.035),
	                       lerp(skyFog.rgb, float3(1.0, 1.0, 1.0), 0.55)*1.15,
	                       saturate(daylight));
	cloudLit = lerp(cloudLit, skySunCorona.rgb*1.4,
	                lowSun*0.55*saturate(daylight*2.0));
	cloudLit *= 0.75 + 0.35*saturate(skySunDir.z);
	sky = lerp(sky, cloudLit, cover*0.9);

	float star = step(0.9975, Hash(floor(dir.xy*420.0 + dir.z*13.0)));
	sky += star*(1.0 - saturate(daylight*3.0))*0.7;

	float horizonFade = saturate(1.0 - abs(h)*16.0);
	sky = lerp(sky, skyFog.rgb, horizonFade*0.7);

	if(hdrTarget > 0.5)
		return float4(sky*ldrExposure, 1.0);
	return float4(ToSrgb(min(sky, float3(1.0, 1.0, 1.0))), 1.0);
}
)";

static bool32
compile(const char *source, const char *name, const char *entry,
        const char *target, ID3DBlob **blob)
{
	ID3DBlob *errors = nil;
	UINT flags = D3DCOMPILE_ENABLE_STRICTNESS;
#ifdef _DEBUG
	flags |= D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION;
#endif
	HRESULT hr = D3DCompile(source, strlen(source), name, nil, nil, entry,
	                        target, flags, 0, blob, &errors);
	if(FAILED(hr)){
		printf("d3d12: %s %s failed to compile: %s\n", name, entry,
		       errors ? (const char*)errors->GetBufferPointer() : "(no message)");
		{
			FILE *f = fopen("d3d12-device.txt", "a");
			if(f){
				fprintf(f, "shader %s %s failed: %s\n", name, entry,
				        errors ? (const char*)errors->GetBufferPointer()
				               : "(no message)");
				fclose(f);
			}
		}
		if(errors)
			errors->Release();
		return 0;
	}
	if(errors)
		errors->Release();
	return 1;
}

// --- the shaded pipeline state ---------------------------------------------

static bool32
createCoralRoot(void)
{
	// b0: the transform (32 dwords); b1: the frame; b2: the material; t0..t5:
	// the six material textures as root descriptors; t6: the shadow map, a typed
	// view of a typeless depth resource, so it needs a descriptor slot.
	D3D12_ROOT_PARAMETER params[11];
	memset(params, 0, sizeof(params));

	params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	params[0].Constants.ShaderRegister = 0;
	params[0].Constants.Num32BitValues = 32;
	params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

	params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
	params[1].Descriptor.ShaderRegister = 1;
	params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

	params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
	params[2].Descriptor.ShaderRegister = 2;
	params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

	for(int32 i = 0; i < 6; i++){
		// One single-descriptor table per texture. A root descriptor cannot be a
		// texture (it is a raw buffer view), and a table of one descriptor costs
		// one DWORD and lets the slot stay the texture's own: binding is
		// srvGpu(slot) and nothing is copied.
		static D3D12_DESCRIPTOR_RANGE ranges[6];
		memset(&ranges[i], 0, sizeof(ranges[i]));
		ranges[i].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
		ranges[i].NumDescriptors = 1;
		ranges[i].BaseShaderRegister = i;
		ranges[i].RegisterSpace = 0;
		ranges[i].OffsetInDescriptorsFromTableStart = 0;
		params[3+i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		params[3+i].DescriptorTable.NumDescriptorRanges = 1;
		params[3+i].DescriptorTable.pDescriptorRanges = &ranges[i];
		params[3+i].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
	}

	D3D12_DESCRIPTOR_RANGE range;
	memset(&range, 0, sizeof(range));
	range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
	range.NumDescriptors = 1;
	range.BaseShaderRegister = 6;
	range.RegisterSpace = 0;
	range.OffsetInDescriptorsFromTableStart = 0;

	params[9].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	params[9].DescriptorTable.NumDescriptorRanges = 1;
	params[9].DescriptorTable.pDescriptorRanges = &range;
	params[9].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

	// t7: CoralAO's sky visibility. The slot was declared and left empty, which is
	// what the validation layer has been reporting as an empty root descriptor
	// table: the shader's SkyVisibility() was a stub returning 1.0 because nothing
	// could bind a texture to it. An empty table in a root signature is a missing
	// feature, not a validation nuisance.
	static D3D12_DESCRIPTOR_RANGE aoRange;
	memset(&aoRange, 0, sizeof(aoRange));
	aoRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
	aoRange.NumDescriptors = 1;
	aoRange.BaseShaderRegister = 7;
	aoRange.RegisterSpace = 0;
	aoRange.OffsetInDescriptorsFromTableStart = 0;
	params[10].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	params[10].DescriptorTable.NumDescriptorRanges = 1;
	params[10].DescriptorTable.pDescriptorRanges = &aoRange;
	params[10].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

	D3D12_STATIC_SAMPLER_DESC samplers[2];
	memset(samplers, 0, sizeof(samplers));
	samplers[0].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
	samplers[0].AddressU = samplers[0].AddressV = samplers[0].AddressW =
		D3D12_TEXTURE_ADDRESS_MODE_WRAP;
	samplers[0].ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
	samplers[0].BorderColor = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK;
	samplers[0].MaxLOD = D3D12_FLOAT32_MAX;
	samplers[0].ShaderRegister = 0;
	samplers[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
	// The shadow map is point sampled: a filtered tap would average two depths
	// into a third that belongs to neither, which is why the PCF is taken in the
	// shader.
	samplers[1].Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
	samplers[1].AddressU = samplers[1].AddressV = samplers[1].AddressW =
		D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
	samplers[1].ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
	samplers[1].BorderColor = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK;
	samplers[1].MaxLOD = D3D12_FLOAT32_MAX;
	samplers[1].ShaderRegister = 1;
	samplers[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

	D3D12_ROOT_SIGNATURE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.NumParameters = 11;
	desc.pParameters = params;
	desc.NumStaticSamplers = 2;
	desc.pStaticSamplers = samplers;
	desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;

	ID3DBlob *sig = nil, *errors = nil;
	HRESULT hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1,
	                                         &sig, &errors);
	if(FAILED(hr)){
		printf("d3d12: coral root signature failed: %s\n",
		       errors ? (const char*)errors->GetBufferPointer() : "(no message)");
		if(errors)
			errors->Release();
		return 0;
	}
	hr = d12.dev->CreateRootSignature(0, sig->GetBufferPointer(),
	                                  sig->GetBufferSize(),
	                                  IID_PPV_ARGS(&d12.coralRoot));
	sig->Release();
	return SUCCEEDED(hr);
}

static void
fillCoralState(D3D12_GRAPHICS_PIPELINE_STATE_DESC &pso, bool32 additive,
               bool32 depthWrite)
{
	pso.BlendState.RenderTarget[0].BlendEnable = TRUE;
	if(additive){
		pso.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
		pso.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_ONE;
		pso.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
		pso.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ONE;
	}else{
		pso.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
		pso.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
		pso.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
		pso.BlendState.RenderTarget[0].DestBlendAlpha =
			D3D12_BLEND_INV_SRC_ALPHA;
	}
	pso.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
	pso.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
	pso.BlendState.RenderTarget[0].RenderTargetWriteMask =
		D3D12_COLOR_WRITE_ENABLE_ALL;

	pso.DepthStencilState.DepthEnable = TRUE;
	pso.DepthStencilState.DepthWriteMask = depthWrite
		? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
	pso.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
	pso.DepthStencilState.StencilEnable = FALSE;

	pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	pso.RasterizerState.FrontCounterClockwise = FALSE;
	pso.RasterizerState.DepthClipEnable = TRUE;
	pso.RasterizerState.MultisampleEnable = FALSE;

	pso.SampleMask = UINT_MAX;
	pso.NumRenderTargets = 1;
	pso.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
	pso.DSVFormat = DXGI_FORMAT_D32_FLOAT;
	pso.SampleDesc.Count = 1;
}

static bool32
createCoralPipeline(void)
{
	if(d12.coralReady)
		return 1;
	if(!createCoralRoot()){
		printf("d3d12: coral root signature failed\n");
		return 0;
	}

	ID3DBlob *vs = nil, *ps = nil;
	if(!compile(coralSource, "coral.hlsl", "VSMain", "vs_5_1", &vs))
		return 0;
	if(!compile(coralSource, "coral.hlsl", "PSMain", "ps_5_1", &ps)){
		vs->Release();
		return 0;
	}

	D3D12_INPUT_ELEMENT_DESC layout[4] = {
		{ "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0,
		  (UINT)offsetof(Im3DVertex, position),
		  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0,
		  (UINT)offsetof(Im3DVertex, normal),
		  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "COLOR", 0, DXGI_FORMAT_B8G8R8A8_UNORM, 0,
		  (UINT)offsetof(Im3DVertex, color),
		  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0,
		  (UINT)offsetof(Im3DVertex, u),
		  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
	};

	struct { bool32 additive; bool32 depthWrite; ID3D12PipelineState **out; }
	states[4] = {
		{ 0, 1, &d12.coralPSO },
		{ 1, 1, &d12.coralPSOAdd },
		{ 0, 0, &d12.coralPSOAlphaNoZ },
		{ 1, 0, &d12.coralPSOAddNoZ },
	};
	for(int i = 0; i < 4; i++){
		D3D12_GRAPHICS_PIPELINE_STATE_DESC pso;
		memset(&pso, 0, sizeof(pso));
		pso.pRootSignature = d12.coralRoot;
		pso.VS.pShaderBytecode = vs->GetBufferPointer();
		pso.VS.BytecodeLength = vs->GetBufferSize();
		pso.PS.pShaderBytecode = ps->GetBufferPointer();
		pso.PS.BytecodeLength = ps->GetBufferSize();
		pso.InputLayout.pInputElementDescs = layout;
		pso.InputLayout.NumElements = 4;
		pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
		fillCoralState(pso, states[i].additive, states[i].depthWrite);
		HRESULT hr = d12.dev->CreateGraphicsPipelineState(
			&pso, IID_PPV_ARGS(states[i].out));
		if(FAILED(hr)){
			printf("d3d12: coral pipeline failed: 0x%08x\n", (unsigned)hr);
			vs->Release();
			ps->Release();
			return 0;
		}
	}
	vs->Release();
	ps->Release();
	d12.coralReady = 1;
	{
		FILE *f = fopen("d3d12-device.txt", "a");
		if(f){ fprintf(f, "coral object pipeline ready\n"); fclose(f); }
	}
	return 1;
}

// --- the shaded pass -------------------------------------------------------

static ObjFrameLighting pendingFrame;
static bool32 havePendingFrame;
static uint64 frameUploaded;
static D3D12_GPU_VIRTUAL_ADDRESS frameAddress;
static uint32 textureSlots[OBJTEX_COUNT];

void
objSetFrameLighting(const ObjFrameLighting *lighting)
{
	if(lighting == nil)
		return;
	pendingFrame = *lighting;
	havePendingFrame = 1;
}

// The frame's fog comes from the engine's own state, not from the game: it is
// the camera's range and the colour the frame set, exactly what the Direct3D 9
// uploader's c0 carries.
static void
fillFrameFog(ObjFrameLighting *frame)
{
	RGBA fog = stateCache.fogColor;
	frame->fogColor[0] = fog.red/255.0f;
	frame->fogColor[1] = fog.green/255.0f;
	frame->fogColor[2] = fog.blue/255.0f;
	frame->fogColor[3] = 1.0f;

	Camera *cam = (Camera*)engine->currentCamera;
	float32 start = 0.0f, end = 0.0f;
	if(cam){
		start = cam->fogPlane;
		end = cam->farPlane;
	}
	frame->fogData[0] = start;
	frame->fogData[1] = end;
	frame->fogData[2] = start != end ? 1.0f/(start - end) : 0.0f;
	frame->fogData[3] = stateCache.fogEnable ? 0.0f : 1.0f;
}

static bool32
ensureFrameRecord(void)
{
	if(frameUploaded == d12.frameSerial && frameAddress != 0)
		return 1;
	if(!havePendingFrame)
		return 0;
	ObjFrameLighting frame = pendingFrame;
	fillFrameFog(&frame);

	void *cpu;
	D3D12_GPU_VIRTUAL_ADDRESS gpu;
	if(!allocConstants(sizeof(frame), &cpu, &gpu))
		return 0;
	memcpy(cpu, &frame, sizeof(frame));
	frameAddress = gpu;
	frameUploaded = d12.frameSerial;
	return 1;
}

void
objSetMaterial(const ObjMaterial *material)
{
	if(material == nil)
		return;
	void *cpu;
	D3D12_GPU_VIRTUAL_ADDRESS gpu;
	if(!allocConstants(sizeof(*material), &cpu, &gpu))
		return;
	memcpy(cpu, material, sizeof(*material));
	d12.list->SetGraphicsRootConstantBufferView(2, gpu);
}

void
objSetTexture(int32 slot, Raster *raster)
{
	if(slot < 0 || slot >= OBJTEX_COUNT)
		return;
	uint32 srv = 0xFFFFFFFF;
	if(raster && raster->platform == PLATFORM_D3D12){
		RasterExt *ext = getRasterExt(raster);
		if(ext)
			srv = ext->srv;
	}
	if(srv == 0xFFFFFFFF)
		srv = whiteSrvSlot();
	textureSlots[slot] = srv;
}

// A scene draw outside the scene target is a frame whose world is missing: the
// object pipeline is compiled for the float target, the bound RTV is the UNORM
// backbuffer, and the debug layer drops every such draw. That is the "sea
// frame" - sky, water, radar, no city - and it is a state bug, not a scene one,
// so it is counted and named rather than left to a picture. Defined below with
// the HDR state it reads.
static uint32 outsideSceneDraws;
// Shaded atomics drawn this frame, and the last completed frame's count. A
// picture cannot tell a lit street from a sky, so the shutter records the
// number: zero is a frame without a world, and that is the acceptance. Two
// paths draw an object - Coral's shaded one and the default one - and the world
// may take either, so both are counted.
static uint32 frameWorldDraws, lastWorldDraws;
static uint32 frameDefaultDraws, lastDefaultDraws;
static void CheckSceneTarget(void);

bool32
objBeginAtomic(Atomic *atomic)
{
	if(!d12.real || atomic == nil || atomic->geometry == nil)
		return 0;
	if(atomic->geometry->flags & Geometry::NATIVE)
		return 0;
	if(!createCoralPipeline())
		return 0;
	if(!d12.frameOpen)
		beginFrame();
	if(!d12.frameOpen)
		return 0;
	CheckSceneTarget();
	frameWorldDraws++;
	if(!ensureFrameRecord())
		return 0;

	Camera *cam = (Camera*)engine->currentCamera;
	if(cam == nil)
		return 0;
	RawMatrix world, worldview, combined;
	convMatrix(&world, atomic->getFrame()->getLTM());
	RawMatrix::mult(&worldview, &world, &cam->devView);
	RawMatrix::mult(&combined, &worldview, &cam->devProj);

	bool32 additive = stateCache.srcBlend == BLENDONE &&
	                  stateCache.destBlend == BLENDONE;
	bool32 depthWrite = stateCache.zWrite != 0;
	ID3D12PipelineState *pso;
	if(additive)
		pso = depthWrite ? d12.coralPSOAdd : d12.coralPSOAddNoZ;
	else
		pso = depthWrite ? d12.coralPSO : d12.coralPSOAlphaNoZ;

	d12.list->SetGraphicsRootSignature(d12.coralRoot);
	d12.list->SetPipelineState(pso);

	float transform[32];
	memcpy(transform, &combined, 16*sizeof(float));
	memcpy(transform+16, &world, 16*sizeof(float));
	d12.list->SetGraphicsRoot32BitConstants(0, 32, transform, 0);
	d12.list->SetGraphicsRootConstantBufferView(1, frameAddress);
	uint32 shadow = shadowSrvSlot();
	if(shadow == 0xFFFFFFFF)
		shadow = whiteSrvSlot();
	d12.list->SetGraphicsRootDescriptorTable(9, srvGpu(shadow));
	// The occlusion: computed in this program from the frame's depth snapshot
	// (see the shader's SkyVisibility). The old AO pass is not bound here at all,
	// so what the picture does with AO on cannot come from that path.
	uint32 visibility = d12.depthSnapshotSrv;
	if(visibility == 0xFFFFFFFF || d12.depthSnapshot == nil)
		visibility = whiteSrvSlot();
	d12.list->SetGraphicsRootDescriptorTable(10, srvGpu(visibility));
	return 1;
}

static void
objDrawMeshWith(InstanceDataHeader *header, InstanceMesh *mesh,
                uint32 ringOffset)
{
	if(d12.list == nil || header == nil || mesh == nil)
		return;
	// The six material textures, each its own one-descriptor table.
	for(int32 i = 0; i < 6; i++){
		uint32 slot = textureSlots[i];
		if(slot == 0xFFFFFFFF)
			slot = whiteSrvSlot();
		d12.list->SetGraphicsRootDescriptorTable(3+i, srvGpu(slot));
	}

	D3D12_VERTEX_BUFFER_VIEW vb;
	if(ringOffset == NO_RING_OFFSET){
		vb.BufferLocation = header->vertexBuffer->GetGPUVirtualAddress();
		vb.SizeInBytes = header->totalNumVertex*header->stride;
	}else{
		// The skinned path's vertices, already deformed, at the offset
		// uploadVerticesRing returned.
		vb.BufferLocation =
			d12.vertexRing->GetGPUVirtualAddress() + ringOffset;
		vb.SizeInBytes = mesh->numVertices*sizeof(Im3DVertex);
	}
	vb.StrideInBytes = header->stride;
	d12.list->IASetVertexBuffers(0, 1, &vb);

	D3D12_INDEX_BUFFER_VIEW ib;
	ib.BufferLocation = header->indexBuffer->GetGPUVirtualAddress();
	ib.SizeInBytes = header->totalNumIndex*2;
	ib.Format = DXGI_FORMAT_R16_UINT;
	d12.list->IASetIndexBuffer(&ib);

	d12.list->IASetPrimitiveTopology(header->strip
		? D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP
		: D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	// The index was rebased on the mesh's first vertex when the geometry was
	// converted; BaseVertex puts it back. A ring draw starts at vertex zero, so
	// it needs no base.
	d12.list->DrawIndexedInstanced(mesh->numIndices, 1, mesh->startIndex,
	                               ringOffset == NO_RING_OFFSET ?
	                                   (INT)mesh->minVert : 0, 0);
	drawCalls++;
	if(header->strip){
		if(mesh->numIndices >= 3)
			drawnTriangles += mesh->numIndices-2;
	}else
		drawnTriangles += mesh->numIndices/3;
}

void
objDrawMesh(InstanceDataHeader *header, InstanceMesh *mesh)
{
	objDrawMeshWith(header, mesh, NO_RING_OFFSET);
}

void
objDrawMeshAt(InstanceDataHeader *header, InstanceMesh *mesh,
              uint32 ringOffset)
{
	objDrawMeshWith(header, mesh, ringOffset);
}

void
objEndAtomic(void)
{
	// Nothing to unbind: the next atomic binds its own records, and the frame's
	// own passes (Im2D, Im3D) bind their own pipeline state.
}

// --- the shadow map --------------------------------------------------------

// The map's typed view, allocated once: the resource itself is typeless, so the
// shader's Texture2D<float> needs a descriptor with R32_FLOAT on it, and a root
// descriptor carries no format.
static uint32 shadowSrv = 0xFFFFFFFF;
static float shadowRowsSrc[12];
// The last frame's ground point under the camera and whether there is one, so
// the map dump can print the same compare the shader made for a grid across the
// road: receiver depth, stored depth, bias in metres, factor.
static float shadowProbeCentre[3];
static bool32 shadowProbeHave;

uint32
shadowSrvSlot(void)
{
	return shadowSrv;
}

static bool32
createShadowMap(int32 resolution)
{
	if(resolution < 64)
		resolution = 64;
	if(resolution > SHADOW_MAX_RESOLUTION)
		resolution = SHADOW_MAX_RESOLUTION;

	if(d12.shadowMap && d12.shadowResolution == resolution)
		return 1;
	if(d12.shadowMap){
		d12.shadowMap->Release();
		d12.shadowMap = nil;
	}

	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;

	D3D12_RESOURCE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	desc.Width = resolution;
	desc.Height = resolution;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.Format = DXGI_FORMAT_R32_TYPELESS;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
	desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

	D3D12_CLEAR_VALUE clear;
	memset(&clear, 0, sizeof(clear));
	clear.Format = DXGI_FORMAT_D32_FLOAT;
	clear.DepthStencil.Depth = 1.0f;

	HRESULT hr = d12.dev->CreateCommittedResource(
		&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_DEPTH_WRITE,
		&clear, IID_PPV_ARGS(&d12.shadowMap));
	if(FAILED(hr)){
		printf("d3d12: shadow map creation failed: 0x%08x\n", (unsigned)hr);
		return 0;
	}
	d12.shadowResolution = resolution;
	d12.shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;

	D3D12_CPU_DESCRIPTOR_HANDLE dsv =
		d12.dsvHeap->GetCPUDescriptorHandleForHeapStart();
	dsv.ptr += d12.dev->GetDescriptorHandleIncrementSize(
		D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
	// The resource is typeless (it is read back through an R32_FLOAT view), so
	// the depth view must say what format it is: D3D12 has no default for a
	// typeless resource, and a view made without one is not a depth view.
	D3D12_DEPTH_STENCIL_VIEW_DESC dsvDesc;
	memset(&dsvDesc, 0, sizeof(dsvDesc));
	dsvDesc.Format = DXGI_FORMAT_D32_FLOAT;
	dsvDesc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
	d12.dev->CreateDepthStencilView(d12.shadowMap, &dsvDesc, dsv);

	if(shadowSrv == 0xFFFFFFFF)
		shadowSrv = allocSrvSlot();
	D3D12_SHADER_RESOURCE_VIEW_DESC srv;
	memset(&srv, 0, sizeof(srv));
	srv.Format = DXGI_FORMAT_R32_FLOAT;
	srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	srv.Texture2D.MostDetailedMip = 0;
	srv.Texture2D.MipLevels = 1;
	d12.dev->CreateShaderResourceView(d12.shadowMap, &srv, srvCpu(shadowSrv));

	if(d12.shadowPSO == nil){
		ID3DBlob *vs = nil;
		if(!compile(shadowSource, "coralShadow.hlsl", "VSMain", "vs_5_1", &vs))
			return 0;
		D3D12_ROOT_PARAMETER param;
		memset(&param, 0, sizeof(param));
		param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		param.Constants.ShaderRegister = 0;
		param.Constants.Num32BitValues = 32;
		param.ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX;
		D3D12_ROOT_SIGNATURE_DESC sigdesc;
		memset(&sigdesc, 0, sizeof(sigdesc));
		sigdesc.NumParameters = 1;
		sigdesc.pParameters = &param;
		sigdesc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
		ID3DBlob *sig = nil;
		if(FAILED(D3D12SerializeRootSignature(&sigdesc,
		                                      D3D_ROOT_SIGNATURE_VERSION_1,
		                                      &sig, nil))){
			vs->Release();
			return 0;
		}
		hr = d12.dev->CreateRootSignature(0, sig->GetBufferPointer(),
		                                  sig->GetBufferSize(),
		                                  IID_PPV_ARGS(&d12.shadowRoot));
		sig->Release();
		if(FAILED(hr)){
			vs->Release();
			return 0;
		}

		D3D12_INPUT_ELEMENT_DESC layout[1] = {
			{ "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0,
			  (UINT)offsetof(Im3DVertex, position),
			  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		};
		D3D12_GRAPHICS_PIPELINE_STATE_DESC pso;
		memset(&pso, 0, sizeof(pso));
		pso.pRootSignature = d12.shadowRoot;
		pso.VS.pShaderBytecode = vs->GetBufferPointer();
		pso.VS.BytecodeLength = vs->GetBufferSize();
		pso.InputLayout.pInputElementDescs = layout;
		pso.InputLayout.NumElements = 1;
		pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
		pso.PS.pShaderBytecode = nil;
		pso.PS.BytecodeLength = 0;
		pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
		// The depth pass keeps the back faces: the map then stores the far
		// side of a caster, so a receiver never competes with its own front
		// face and the surface cannot shadow itself. That is the acne killer;
		// a bias large enough to do the same job turns the shadow into a decal.
		pso.RasterizerState.CullMode = D3D12_CULL_MODE_FRONT;
		pso.RasterizerState.DepthClipEnable = TRUE;
		pso.DepthStencilState.DepthEnable = TRUE;
		pso.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
		pso.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
		pso.SampleMask = UINT_MAX;
		pso.NumRenderTargets = 0;
		pso.DSVFormat = DXGI_FORMAT_D32_FLOAT;
		pso.SampleDesc.Count = 1;
		hr = d12.dev->CreateGraphicsPipelineState(&pso,
		                                          IID_PPV_ARGS(&d12.shadowPSO));
		vs->Release();
		if(FAILED(hr)){
			printf("d3d12: shadow pipeline failed: 0x%08x\n", (unsigned)hr);
			return 0;
		}
	}
	return 1;
}

void
shadowBegin(int32 resolution, const float rows[12])
{
	if(!d12.real || rows == nil)
		return;
	// The light's three rows, once a second. A shadow's direction belongs to
	// the sun, so these must not move when only the camera's yaw does: the map
	// and every receiver are built from them, and a yaw-dependent row is a
	// shadow that follows the view.
	{
		static uint32 lastLog;
		uint32 now = (uint32)GetTickCount64();
		if(now - lastLog > 1000){
			lastLog = now;
			printf("d3d12 shadow: rows %.6f %.6f %.6f %.6f | "
			       "%.6f %.6f %.6f %.6f | %.6f %.6f %.6f %.6f\n",
			       rows[0], rows[1], rows[2], rows[3],
			       rows[4], rows[5], rows[6], rows[7],
			       rows[8], rows[9], rows[10], rows[11]);
			// A receiver's coordinates for the ground under the camera, so the
			// numbers the shader computes can be read against the map's own
			// distribution in the dump at close.
			Camera *cam = (Camera*)engine->currentCamera;
			if(cam != nil && cam->getFrame() != nil){
				V3d g = cam->getFrame()->getLTM()->pos;
				g.z -= 1.0f;
				float u = rows[0]*g.x + rows[1]*g.y + rows[2]*g.z + rows[3];
				float v = rows[4]*g.x + rows[5]*g.y + rows[6]*g.z + rows[7];
				float d = rows[8]*g.x + rows[9]*g.y + rows[10]*g.z + rows[11];
				printf("d3d12 shadow probe: ground %.2f %.2f %.2f -> "
				       "u %.4f v %.4f d %.4f\n", g.x, g.y, g.z, u, v, d);
				shadowProbeCentre[0] = g.x;
				shadowProbeCentre[1] = g.y;
				shadowProbeCentre[2] = g.z;
				shadowProbeHave = 1;
			}
		}
	}
	if(!d12.frameOpen)
		beginFrame();
	if(!d12.frameOpen)
		return;
	if(!createShadowMap(resolution))
		return;

	// The rows go to the shader as they are: its vertex stage reconstructs u, v
	// and the depth with the same dot products the pixel stage samples with. A
	// matrix built here would have to be their transpose in the engine's
	// row-vector convention, and getting that wrong is a half-depth map that
	// shadows everything.
	memcpy(shadowRowsSrc, rows, sizeof(shadowRowsSrc));

	if(d12.shadowState != (int32)D3D12_RESOURCE_STATE_DEPTH_WRITE){
		D3D12_RESOURCE_BARRIER b;
		memset(&b, 0, sizeof(b));
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition.pResource = d12.shadowMap;
		b.Transition.Subresource = 0;
		b.Transition.StateBefore =
			(D3D12_RESOURCE_STATES)d12.shadowState;
		b.Transition.StateAfter = D3D12_RESOURCE_STATE_DEPTH_WRITE;
		d12.list->ResourceBarrier(1, &b);
		d12.shadowState = D3D12_RESOURCE_STATE_DEPTH_WRITE;
	}

	D3D12_CPU_DESCRIPTOR_HANDLE dsv =
		d12.dsvHeap->GetCPUDescriptorHandleForHeapStart();
	dsv.ptr += d12.dev->GetDescriptorHandleIncrementSize(
		D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
	d12.list->OMSetRenderTargets(0, nil, FALSE, &dsv);

	D3D12_VIEWPORT vp;
	vp.TopLeftX = 0.0f;
	vp.TopLeftY = 0.0f;
	vp.Width = (float)d12.shadowResolution;
	vp.Height = (float)d12.shadowResolution;
	vp.MinDepth = 0.0f;
	vp.MaxDepth = 1.0f;
	d12.list->RSSetViewports(1, &vp);
	D3D12_RECT sc;
	sc.left = 0;
	sc.top = 0;
	sc.right = d12.shadowResolution;
	sc.bottom = d12.shadowResolution;
	d12.list->RSSetScissorRects(1, &sc);
	d12.list->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0,
	                                nil);

	d12.list->SetGraphicsRootSignature(d12.shadowRoot);
	d12.list->SetPipelineState(d12.shadowPSO);
	d12.shadowReady = 1;
}

static void
shadowDrawGeometry(InstanceDataHeader *header, InstanceMesh *mesh,
                   uint32 ringOffset)
{
	if(header == nil || mesh == nil)
		return;
	D3D12_VERTEX_BUFFER_VIEW vb;
	if(ringOffset == NO_RING_OFFSET){
		vb.BufferLocation = header->vertexBuffer->GetGPUVirtualAddress();
		vb.SizeInBytes = header->totalNumVertex*header->stride;
	}else{
		vb.BufferLocation =
			d12.vertexRing->GetGPUVirtualAddress() + ringOffset;
		vb.SizeInBytes = mesh->numVertices*sizeof(Im3DVertex);
	}
	vb.StrideInBytes = header->stride;
	d12.list->IASetVertexBuffers(0, 1, &vb);

	D3D12_INDEX_BUFFER_VIEW ib;
	ib.BufferLocation = header->indexBuffer->GetGPUVirtualAddress();
	ib.SizeInBytes = header->totalNumIndex*2;
	ib.Format = DXGI_FORMAT_R16_UINT;
	d12.list->IASetIndexBuffer(&ib);

	d12.list->IASetPrimitiveTopology(header->strip
		? D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP
		: D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	// The index was rebased on the mesh's first vertex when the geometry was
	// converted; BaseVertex puts it back. A ring draw starts at vertex zero.
	d12.list->DrawIndexedInstanced(mesh->numIndices, 1, mesh->startIndex,
	                               ringOffset == NO_RING_OFFSET ?
	                                   (INT)mesh->minVert : 0, 0);
	drawCalls++;
}

void
shadowDrawAtomic(Atomic *atomic)
{
	if(!d12.real || !d12.swapchainValid || atomic == nil ||
	   atomic->geometry == nil || d12.shadowReady == 0)
		return;
	Geometry *geo = atomic->geometry;
	if(geo->flags & Geometry::NATIVE)
		return;
	// A caster on another pipeline keeps its own instance data in its own
	// layout; a skinned ped does, and reading it as this backend's header is a
	// heap corruption, not a wrong shadow.
	if(!isObjectPipeline(atomic->getPipeline()))
		return;
	InstanceDataHeader *header = (InstanceDataHeader*)geo->instData;
	if(header == nil){
		// The scene has not drawn this geometry yet, so it has no vertex
		// buffer. Instancing it here is the same conversion the first draw
		// would have made.
		ObjPipeline *pipe = (ObjPipeline*)atomic->getPipeline();
		if(pipe == nil || pipe->instanceCB == nil)
			return;
		header = rwNewT(InstanceDataHeader, 1,
		                memHint(MEMDUR_EVENT, ID_GEOMETRY));
		header->platform = PLATFORM_D3D12;
		geo->instData = header;
		pipe->instanceCB(geo, header, 0);
	}
	if(header == nil || header->vertexBuffer == nil || header->indexBuffer == nil)
		return;

	RawMatrix world;
	convMatrix(&world, atomic->getFrame()->getLTM());
	float constants[32];
	memcpy(constants, &world, 16*sizeof(float));
	memcpy(constants+16, shadowRowsSrc, 12*sizeof(float));
	d12.list->SetGraphicsRoot32BitConstants(0, 32, constants, 0);

	// A skinned caster's vertex buffer is the bind pose; the pose is the
	// hierarchy's. Deform it into the frame's ring the way the object pass does,
	// or a walking ped casts the shadow of a mannequin standing still.
	bool32 skinned = skinBeginAtomic(atomic, header);
	InstanceMesh *inst = header->meshes;
	for(uint32 i = 0; i < header->numMeshes; i++, inst++){
		if(skinned){
			uint32 offset;
			if(!skinUploadMesh(inst, &offset))
				continue;
			shadowDrawGeometry(header, inst, offset);
		}else
			shadowDrawGeometry(header, inst, NO_RING_OFFSET);
	}
}

void
shadowEnd(void)
{
	if(!d12.real || d12.shadowReady == 0)
		return;
	if(d12.shadowState == (int32)D3D12_RESOURCE_STATE_DEPTH_WRITE){
		D3D12_RESOURCE_BARRIER b;
		memset(&b, 0, sizeof(b));
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition.pResource = d12.shadowMap;
		b.Transition.Subresource = 0;
		b.Transition.StateBefore = D3D12_RESOURCE_STATE_DEPTH_WRITE;
		b.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
		d12.list->ResourceBarrier(1, &b);
		d12.shadowState = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	}

	// Hand the frame's own targets back: the pass runs inside the scene
	// camera's command list, and the draw after it is the world. The scene
	// target is the backbuffer's unless CoralHDR is drawing the frame.
	D3D12_CPU_DESCRIPTOR_HANDLE dsv =
		d12.dsvHeap->GetCPUDescriptorHandleForHeapStart();
	d12.list->OMSetRenderTargets(1, &d12.sceneRTV, FALSE, &dsv);
	D3D12_VIEWPORT vp;
	vp.TopLeftX = 0.0f;
	vp.TopLeftY = 0.0f;
	vp.Width = (float)d12.width;
	vp.Height = (float)d12.height;
	vp.MinDepth = 0.0f;
	vp.MaxDepth = 1.0f;
	d12.list->RSSetViewports(1, &vp);
	D3D12_RECT sc;
	sc.left = 0;
	sc.top = 0;
	sc.right = d12.width;
	sc.bottom = d12.height;
	d12.list->RSSetScissorRects(1, &sc);
}

// --- the sky ---------------------------------------------------------------

static bool32
createSkyPipeline(void)
{
	if(d12.skyPSO)
		return 1;
	ID3DBlob *vs = nil, *ps = nil;
	if(!compile(skySource, "coralSky.hlsl", "VSMain", "vs_5_1", &vs))
		return 0;
	if(!compile(skySource, "coralSky.hlsl", "PSMain", "ps_5_1", &ps)){
		vs->Release();
		return 0;
	}

	D3D12_ROOT_PARAMETER param;
	memset(&param, 0, sizeof(param));
	param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
	param.Descriptor.ShaderRegister = 0;
	param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
	D3D12_ROOT_SIGNATURE_DESC sigdesc;
	memset(&sigdesc, 0, sizeof(sigdesc));
	sigdesc.NumParameters = 1;
	sigdesc.pParameters = &param;
	sigdesc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
	ID3DBlob *sig = nil;
	if(FAILED(D3D12SerializeRootSignature(&sigdesc, D3D_ROOT_SIGNATURE_VERSION_1,
	                                      &sig, nil))){
		vs->Release();
		ps->Release();
		return 0;
	}
	HRESULT hr = d12.dev->CreateRootSignature(0, sig->GetBufferPointer(),
	                                          sig->GetBufferSize(),
	                                          IID_PPV_ARGS(&d12.skyRoot));
	sig->Release();
	if(FAILED(hr)){
		vs->Release();
		ps->Release();
		return 0;
	}

	D3D12_GRAPHICS_PIPELINE_STATE_DESC pso;
	memset(&pso, 0, sizeof(pso));
	pso.pRootSignature = d12.skyRoot;
	pso.VS.pShaderBytecode = vs->GetBufferPointer();
	pso.VS.BytecodeLength = vs->GetBufferSize();
	pso.PS.pShaderBytecode = ps->GetBufferPointer();
	pso.PS.BytecodeLength = ps->GetBufferSize();
	pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	pso.RasterizerState.DepthClipEnable = FALSE;
	// The sky is behind everything: no depth test, no depth write, no blend.
	pso.DepthStencilState.DepthEnable = FALSE;
	pso.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
	pso.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
	pso.BlendState.RenderTarget[0].BlendEnable = FALSE;
	pso.BlendState.RenderTarget[0].RenderTargetWriteMask =
		D3D12_COLOR_WRITE_ENABLE_ALL;
	pso.SampleMask = UINT_MAX;
	pso.NumRenderTargets = 1;
	pso.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
	pso.DSVFormat = DXGI_FORMAT_D32_FLOAT;
	pso.SampleDesc.Count = 1;
	hr = d12.dev->CreateGraphicsPipelineState(&pso, IID_PPV_ARGS(&d12.skyPSO));
	vs->Release();
	ps->Release();
	if(FAILED(hr)){
		printf("d3d12: sky pipeline failed: 0x%08x\n", (unsigned)hr);
		return 0;
	}
	return 1;
}

void
skyDraw(const SkyRecord *sky)
{
	if(!d12.real || sky == nil)
		return;
	if(!d12.frameOpen)
		beginFrame();
	if(!d12.frameOpen)
		return;
	if(!createSkyPipeline())
		return;

	void *cpu;
	D3D12_GPU_VIRTUAL_ADDRESS gpu;
	if(!allocConstants(sizeof(*sky), &cpu, &gpu))
		return;
	memcpy(cpu, sky, sizeof(*sky));

	d12.list->SetGraphicsRootSignature(d12.skyRoot);
	d12.list->SetPipelineState(d12.skyPSO);
	d12.list->SetGraphicsRootConstantBufferView(0, gpu);
	d12.list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	d12.list->DrawInstanced(3, 1, 0, 0);
	drawCalls++;
	drawnTriangles++;
}

// --- the HDR resolve -------------------------------------------------------

// Coral draws the scene into a floating point target and this pass resolves it
// onto the backbuffer: exposure, the same tone curve the Direct3D 9 resolve
// applies, an optional quarter resolution bloom, and the display encoding the
// backbuffer expects. The backbuffer is UNORM, so the resolve is the only place
// a linear scene becomes a display frame.
static const char *hdrSource = R"(
cbuffer Hdr : register(b0)
{
	float4 params;	// x: exposure or threshold, y: bloom or knee
	                // z: tone map mode, w: Reinhard white
	float4 texel;	// xy: one texel of the source
};

Texture2D hdrSrc : register(t0);
Texture2D hdrBloom : register(t1);
SamplerState hdrSamp : register(s0);

struct VSOut
{
	float4 pos : SV_Position;
	float2 uv : TEXCOORD0;
};

VSOut VSMain(uint id : SV_VertexID)
{
	VSOut o;
	float2 ndc = float2((id << 1) & 2, id & 2)*2.0 - 1.0;
	o.pos = float4(ndc, 0.0, 1.0);
	// The texture's row 0 is the top of the frame, clip y grows upwards.
	o.uv = float2(ndc.x*0.5 + 0.5, 0.5 - ndc.y*0.5);
	return o;
}

float3 Aces(float3 x)
{
	x = max(x, 0.0);
	return saturate((x*(2.51*x + 0.03))/(x*(2.43*x + 0.59) + 0.14));
}

float3 Reinhard(float3 x, float white)
{
	x = max(x, 0.0);
	return saturate(x*(1.0 + x/(white*white))/(1.0 + x));
}

// Quarter sized: four taps, then everything over the threshold with the soft
// knee the Direct3D 9 pass uses.
float4 PSBright(VSOut i) : SV_Target
{
	float3 c = hdrSrc.Sample(hdrSamp, i.uv + texel.xy*float2(-1.0, -1.0)).rgb;
	c += hdrSrc.Sample(hdrSamp, i.uv + texel.xy*float2( 1.0, -1.0)).rgb;
	c += hdrSrc.Sample(hdrSamp, i.uv + texel.xy*float2(-1.0,  1.0)).rgb;
	c += hdrSrc.Sample(hdrSamp, i.uv + texel.xy*float2( 1.0,  1.0)).rgb;
	c *= 0.25;
	float l = dot(c, float3(0.2126, 0.7152, 0.0722));
	float soft = saturate((l - params.x + params.y) / (2.0*params.y + 0.0001));
	float keep = max(l - params.x, soft*soft*params.y*0.5);
	return float4(c*keep/max(l, 0.0001), 1.0);
}

// Separable five tap blur, one axis per draw.
float4 PSBlur(VSOut i) : SV_Target
{
	float3 c = hdrSrc.Sample(hdrSamp, i.uv).rgb*0.4;
	c += (hdrSrc.Sample(hdrSamp, i.uv + texel.xy).rgb +
	      hdrSrc.Sample(hdrSamp, i.uv - texel.xy).rgb)*0.25;
	c += (hdrSrc.Sample(hdrSamp, i.uv + texel.xy*2.0).rgb +
	      hdrSrc.Sample(hdrSamp, i.uv - texel.xy*2.0).rgb)*0.05;
	return float4(c, 1.0);
}

// The curves themselves, on one value. The Direct3D 9 shader applies them per
// channel, which moves a saturated colour's hue: ACES compresses the red of a
// blue sky harder than its blue, and the ratio that comes out is cyan. The
// curves are the same expressions; what changes here is that they are applied
// to a luminance and the colour is rescaled, so the hue cannot move.
float AcesY(float x)
{
	x = max(x, 0.0);
	return saturate((x*(2.51*x + 0.03))/(x*(2.43*x + 0.59) + 0.14));
}

float ReinhardY(float x, float white)
{
	x = max(x, 0.0);
	return saturate(x*(1.0 + x/(white*white))/(1.0 + x));
}

// Max-channel: curve the largest channel and scale all three by the same
// factor. The ratio between the channels - the hue and the saturation - is
// untouched by construction, so this cannot tint the sky and the frame's mean
// chroma stays what the LDR frame had; the price is that a saturated highlight
// flattens a little more than a ratio-preserving desaturation would.
float3 HueCurve(float3 c)
{
	float m = max(c.r, max(c.g, c.b));
	float curved;
	// Normalised at the white point, not at one: white is the light that should
	// read as white, and at noon the sun is several times a white surface. The
	// Direct3D 9 resolve precomputes these reciprocals on the CPU; here the pass
	// has the arithmetic slots to evaluate them, and the value must be the same
	// one, or the two halves settle at different exposure.
	if(params.z > 1.5)
		curved = ReinhardY(m, params.w)/ReinhardY(params.w, params.w);
	else
		curved = AcesY(m)/AcesY(params.w);
	return c*(curved/max(m, 1e-5));
}

// The resolve: exposure and bloom in linear light, the hue-preserving curve,
// then the display encoding. A tone of -1 is the copy the LDR frame takes: the
// scene already holds display values, so it is passed through untouched.
float4 PSTone(VSOut i) : SV_Target
{
	float3 c = hdrSrc.Sample(hdrSamp, i.uv).rgb*params.x +
	           hdrBloom.Sample(hdrSamp, i.uv).rgb*params.y;
	if(params.z < -0.5)
		return float4(saturate(c), 1.0);
	float3 curve = HueCurve(c);
	// Mode 0 is the engine's own frame: display values, no curve.
	curve = lerp(saturate(c), curve, step(0.5, params.z));
	return float4(pow(max(curve, 0.0), 1.0/2.2), 1.0);
}
)";

struct HdrState
{
	ID3D12Resource *scene;
	ID3D12Resource *bloom[2];
	int32 sceneState;
	int32 bloomState[2];
	int32 width, height, bloomWidth, bloomHeight;
	D3D12_CPU_DESCRIPTOR_HANDLE sceneRTV;
	D3D12_CPU_DESCRIPTOR_HANDLE bloomRTV[2];
	uint32 sceneSrv, bloomSrv[2];
	ID3D12DescriptorHeap *rtvHeap;
	ID3D12RootSignature *root;
	ID3D12PipelineState *bright, *blur, *tone;
	bool32 inScene;
	// What the game asked the resolve for this frame. With no scene open these
	// are the copy an LDR frame takes.
	float exposure, bloomStrength, reinhardWhite;
	int32 toneMap;
	bool32 haveParams;
};
static HdrState hdr;

// The frame's own accounting: one begin and one resolve per frame, and a count
// of scene draws that happened after the resolve. The last number is the one
// that must stay zero; the first two say whether a frame opened twice.
static uint32 hdrBegins, hdrResolves;
static uint64 hdrResolveErrors;  // validation errors the resolve's own draws made
// The acceptance number: a scene frame that drew nothing has no world, and one
// such frame in a run fails the run. `minAtomics` is the floor the run actually
// reached, so the two together say "no empty frame" and how much room there was.
static uint32 emptyFrames, minAtomics = 0xFFFFFFFFu;
static uint32 firstEmptyFrame;   // 0 = none

static void
CheckSceneTarget(void)
{
	if(!hdr.inScene)
		outsideSceneDraws++;
}

bool32
hdrSceneIsOpen(void)
{
	return hdr.inScene;
}

void
hdrNoteSceneDraw(void)
{
	CheckSceneTarget();
}

uint32
WorldDrawsThisFrame(void)
{
	return frameWorldDraws + frameDefaultDraws;
}

uint32
WorldDrawsLastFrame(void)
{
	return lastWorldDraws + lastDefaultDraws;
}

void
NoteDefaultDraw(void)
{
	frameDefaultDraws++;
}

uint32
VertexRingPeak(void)
{
	return (uint32)d12.vertexPeak;
}

uint32
VertexRingCapacity(void)
{
	return (uint32)(VERTEX_RING_SIZE / NUM_BUFFERS);
}

uint32
VertexRingWraps(void)
{
	return d12.ringWraps;
}

static bool32
hdrCreateTarget(int32 width, int32 height, int32 slot,
                ID3D12Resource **out, D3D12_CPU_DESCRIPTOR_HANDLE *rtv,
                uint32 *srv)
{
	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;

	D3D12_RESOURCE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	desc.Width = width;
	desc.Height = height;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
	desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;

	D3D12_CLEAR_VALUE clear;
	memset(&clear, 0, sizeof(clear));
	clear.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
	clear.Color[0] = 0.0f;
	clear.Color[1] = 0.0f;
	clear.Color[2] = 0.0f;
	clear.Color[3] = 1.0f;

	HRESULT hr = d12.dev->CreateCommittedResource(
		&heap, D3D12_HEAP_FLAG_NONE, &desc,
		D3D12_RESOURCE_STATE_RENDER_TARGET, &clear, IID_PPV_ARGS(out));
	if(FAILED(hr)){
		printf("d3d12: hdr target %dx%d failed: 0x%08x\n", width, height,
		       (unsigned)hr);
		return 0;
	}

	rtv->ptr = hdr.rtvHeap->GetCPUDescriptorHandleForHeapStart().ptr +
	           (SIZE_T)slot*d12.dev->GetDescriptorHandleIncrementSize(
	                   D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
	d12.dev->CreateRenderTargetView(*out, nil, *rtv);

	if(*srv == 0xFFFFFFFF)
		*srv = allocSrvSlot();
	D3D12_SHADER_RESOURCE_VIEW_DESC view;
	memset(&view, 0, sizeof(view));
	view.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
	view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	view.Texture2D.MipLevels = 1;
	d12.dev->CreateShaderResourceView(*out, &view, srvCpu(*srv));
	return 1;
}

static void
hdrReleaseTargets(void)
{
	if(hdr.scene){ hdr.scene->Release(); hdr.scene = nil; }
	if(hdr.bloom[0]){ hdr.bloom[0]->Release(); hdr.bloom[0] = nil; }
	if(hdr.bloom[1]){ hdr.bloom[1]->Release(); hdr.bloom[1] = nil; }
	hdr.width = hdr.height = 0;
}

static bool32
hdrEnsureTargets(void)
{
	if(hdr.width == d12.width && hdr.height == d12.height && hdr.scene)
		return 1;
	hdrReleaseTargets();

	if(hdr.rtvHeap == nil){
		D3D12_DESCRIPTOR_HEAP_DESC desc;
		memset(&desc, 0, sizeof(desc));
		desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
		desc.NumDescriptors = 3;
		if(FAILED(d12.dev->CreateDescriptorHeap(&desc,
		                                        IID_PPV_ARGS(&hdr.rtvHeap))))
			return 0;
	}
	if(!hdrCreateTarget(d12.width, d12.height, 0, &hdr.scene,
	                    &hdr.sceneRTV, &hdr.sceneSrv))
		return 0;
	hdr.bloomWidth = d12.width/4 > 0 ? d12.width/4 : 1;
	hdr.bloomHeight = d12.height/4 > 0 ? d12.height/4 : 1;
	if(!hdrCreateTarget(hdr.bloomWidth, hdr.bloomHeight, 1, &hdr.bloom[0],
	                    &hdr.bloomRTV[0], &hdr.bloomSrv[0]))
		return 0;
	if(!hdrCreateTarget(hdr.bloomWidth, hdr.bloomHeight, 2, &hdr.bloom[1],
	                    &hdr.bloomRTV[1], &hdr.bloomSrv[1]))
		return 0;
	hdr.sceneState = hdr.bloomState[0] = hdr.bloomState[1] =
		(int32)D3D12_RESOURCE_STATE_RENDER_TARGET;
	hdr.width = d12.width;
	hdr.height = d12.height;
	hdr.inScene = 0;
	hdr.haveParams = 0;
	return 1;
}

static bool32
hdrCreatePipeline(void)
{
	if(hdr.tone)
		return 1;

	if(hdr.root == nil){
		D3D12_ROOT_PARAMETER params[3];
		memset(params, 0, sizeof(params));
		params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		params[0].Constants.ShaderRegister = 0;
		params[0].Constants.Num32BitValues = 8;
		params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

		D3D12_DESCRIPTOR_RANGE ranges[2];
		memset(ranges, 0, sizeof(ranges));
		for(int32 i = 0; i < 2; i++){
			ranges[i].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
			ranges[i].NumDescriptors = 1;
			ranges[i].BaseShaderRegister = i;
			ranges[i].OffsetInDescriptorsFromTableStart = 0;
			params[1+i].ParameterType =
				D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
			params[1+i].DescriptorTable.NumDescriptorRanges = 1;
			params[1+i].DescriptorTable.pDescriptorRanges = &ranges[i];
			params[1+i].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
		}

		D3D12_STATIC_SAMPLER_DESC sampler;
		memset(&sampler, 0, sizeof(sampler));
		sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
		sampler.AddressU = sampler.AddressV = sampler.AddressW =
			D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
		sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
		sampler.BorderColor = D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK;
		sampler.MaxLOD = D3D12_FLOAT32_MAX;
		sampler.ShaderRegister = 0;
		sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

		D3D12_ROOT_SIGNATURE_DESC desc;
		memset(&desc, 0, sizeof(desc));
		desc.NumParameters = 3;
		desc.pParameters = params;
		desc.NumStaticSamplers = 1;
		desc.pStaticSamplers = &sampler;
		desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;

		ID3DBlob *sig = nil;
		if(FAILED(D3D12SerializeRootSignature(&desc,
		                                      D3D_ROOT_SIGNATURE_VERSION_1,
		                                      &sig, nil)))
			return 0;
		HRESULT hr = d12.dev->CreateRootSignature(0, sig->GetBufferPointer(),
		                                          sig->GetBufferSize(),
		                                          IID_PPV_ARGS(&hdr.root));
		sig->Release();
		if(FAILED(hr))
			return 0;
	}

	ID3DBlob *vs = nil, *bright = nil, *blur = nil, *tone = nil;
	if(!compile(hdrSource, "coralHDR.hlsl", "VSMain", "vs_5_1", &vs))
		return 0;
	if(!compile(hdrSource, "coralHDR.hlsl", "PSBright", "ps_5_1", &bright) ||
	   !compile(hdrSource, "coralHDR.hlsl", "PSBlur", "ps_5_1", &blur) ||
	   !compile(hdrSource, "coralHDR.hlsl", "PSTone", "ps_5_1", &tone)){
		if(bright) bright->Release();
		if(blur) blur->Release();
		if(tone) tone->Release();
		vs->Release();
		return 0;
	}

	struct { ID3DBlob *ps; DXGI_FORMAT format; ID3D12PipelineState **out; }
	states[3] = {
		{ bright, DXGI_FORMAT_R16G16B16A16_FLOAT, &hdr.bright },
		{ blur, DXGI_FORMAT_R16G16B16A16_FLOAT, &hdr.blur },
		{ tone, DXGI_FORMAT_B8G8R8A8_UNORM, &hdr.tone },
	};
	for(int i = 0; i < 3; i++){
		D3D12_GRAPHICS_PIPELINE_STATE_DESC pso;
		memset(&pso, 0, sizeof(pso));
		pso.pRootSignature = hdr.root;
		pso.VS.pShaderBytecode = vs->GetBufferPointer();
		pso.VS.BytecodeLength = vs->GetBufferSize();
		pso.PS.pShaderBytecode = states[i].ps->GetBufferPointer();
		pso.PS.BytecodeLength = states[i].ps->GetBufferSize();
		pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
		pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
		pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
		pso.RasterizerState.DepthClipEnable = FALSE;
		pso.DepthStencilState.DepthEnable = FALSE;
		pso.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
		pso.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
		pso.BlendState.RenderTarget[0].BlendEnable = FALSE;
		pso.BlendState.RenderTarget[0].RenderTargetWriteMask =
			D3D12_COLOR_WRITE_ENABLE_ALL;
		pso.SampleMask = UINT_MAX;
		pso.NumRenderTargets = 1;
		pso.RTVFormats[0] = states[i].format;
		pso.SampleDesc.Count = 1;
		if(FAILED(d12.dev->CreateGraphicsPipelineState(&pso,
		                                               IID_PPV_ARGS(states[i].out)))){
			vs->Release();
			bright->Release();
			blur->Release();
			tone->Release();
			return 0;
		}
	}
	vs->Release();
	bright->Release();
	blur->Release();
	tone->Release();
	return 1;
}

static void
hdrBarrier(ID3D12Resource *resource, int32 *state, D3D12_RESOURCE_STATES after)
{
	if(*state == (int32)after)
		return;
	D3D12_RESOURCE_BARRIER b;
	memset(&b, 0, sizeof(b));
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = resource;
	b.Transition.Subresource = 0;
	b.Transition.StateBefore = (D3D12_RESOURCE_STATES)*state;
	b.Transition.StateAfter = after;
	d12.list->ResourceBarrier(1, &b);
	*state = (int32)after;
}

// The scene target is the frame's own target now, for every frame: the scene
// PSOs are built for one format, and a switchable backbuffer/float target would
// need every one of them twice. An LDR frame is the same target resolved with a
// copy, an HDR frame with the tone curve.
bool32
hdrFrameBegin(void)
{
	if(!d12.real || !d12.frameOpen || !d12.swapchainValid)
		return 0;
	if(!hdrEnsureTargets() || !hdrCreatePipeline())
		return 0;

	// Once a second: the frame's own handles and formats beside the slots the AO
	// path has taken. A toggle that changes the picture while the shading samples
	// nothing from it can be a re-created target (a format change brightens
	// without any binding moving) or a heap index the frame's passes assume is
	// theirs. Four fields, so the two runs can be diffed.
	{
		static uint32 lastLog;
		uint32 now = (uint32)GetTickCount64();
		if(now - lastLog > 1000){
			lastLog = now;
			printf("d12 frame: depth %p dsvfmt %d | rtv %p fmt %d scene %p\n",
			       (void *)d12.depth, (int)DXGI_FORMAT_D32_FLOAT,
			       (void *)d12.sceneRTV.ptr,
			       (int)DXGI_FORMAT_R16G16B16A16_FLOAT, (void *)hdr.scene);
			fflush(stdout);
		}
	}

	hdrBarrier(hdr.scene, &hdr.sceneState,
	           D3D12_RESOURCE_STATE_RENDER_TARGET);
	D3D12_CPU_DESCRIPTOR_HANDLE dsv =
		d12.dsvHeap->GetCPUDescriptorHandleForHeapStart();
	d12.list->OMSetRenderTargets(1, &hdr.sceneRTV, FALSE, &dsv);
	const FLOAT black[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
	d12.list->ClearRenderTargetView(hdr.sceneRTV, black, 0, nil);
	D3D12_VIEWPORT vp;
	vp.TopLeftX = 0.0f;
	vp.TopLeftY = 0.0f;
	vp.Width = (float)d12.width;
	vp.Height = (float)d12.height;
	vp.MinDepth = 0.0f;
	vp.MaxDepth = 1.0f;
	d12.list->RSSetViewports(1, &vp);
	D3D12_RECT sc;
	sc.left = 0;
	sc.top = 0;
	sc.right = d12.width;
	sc.bottom = d12.height;
	d12.list->RSSetScissorRects(1, &sc);
	d12.sceneRTV = hdr.sceneRTV;
	hdr.inScene = 1;
	hdrBegins++;
	lastWorldDraws = frameWorldDraws;
	lastDefaultDraws = frameDefaultDraws;
	frameWorldDraws = 0;
	frameDefaultDraws = 0;
	hdr.haveParams = 0;
	hdr.exposure = 1.0f;
	hdr.bloomStrength = 0.0f;
	hdr.toneMap = -1;
	hdr.reinhardWhite = 2.0f;
	return 1;
}

bool32
hdrBeginScene(void)
{
	// The target is bound at frame begin; the game's call is kept because it is
	// the frame's marker in the game code, and answers whether a float frame is
	// running.
	return hdr.inScene;
}

static void
hdrFullscreen(ID3D12PipelineState *pso, D3D12_CPU_DESCRIPTOR_HANDLE target,
              uint32 width, uint32 height, const float *params,
              uint32 srcSrv, uint32 bloomSrv)
{
	d12.list->OMSetRenderTargets(1, &target, FALSE, nil);
	D3D12_VIEWPORT vp;
	vp.TopLeftX = 0.0f;
	vp.TopLeftY = 0.0f;
	vp.Width = (float)width;
	vp.Height = (float)height;
	vp.MinDepth = 0.0f;
	vp.MaxDepth = 1.0f;
	d12.list->RSSetViewports(1, &vp);
	D3D12_RECT sc;
	sc.left = 0;
	sc.top = 0;
	sc.right = width;
	sc.bottom = height;
	d12.list->RSSetScissorRects(1, &sc);

	d12.list->SetGraphicsRootSignature(hdr.root);
	d12.list->SetPipelineState(pso);
	d12.list->SetGraphicsRoot32BitConstants(0, 8, params, 0);
	d12.list->SetGraphicsRootDescriptorTable(1, srvGpu(srcSrv));
	d12.list->SetGraphicsRootDescriptorTable(2, srvGpu(bloomSrv));
	d12.list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	d12.list->DrawInstanced(3, 1, 0, 0);
	drawCalls++;
	drawnTriangles++;
}

void
hdrEndScene(float exposure, float bloom, int32 toneMap, float reinhardWhite)
{
	hdr.exposure = exposure;
	hdr.bloomStrength = bloom;
	hdr.toneMap = toneMap;
	hdr.reinhardWhite = reinhardWhite;
	hdr.haveParams = 1;

	// The game calls this when the scene is finished and before the HUD is
	// drawn (main.cpp: CoralHDR::EndScene, then Render2dStuff). So this is where
	// the frame stops being a scene: the AO composite and the resolve have to
	// happen now, while the float target still holds the world, and they leave
	// the backbuffer as the target. Everything drawn after this - the radar, the
	// fonts, the front end - is display space and must not go through the tone
	// curve. Resolving at present instead is what made the HUD white: the HUD was
	// rendering into the float target and being curved like a lit surface.
	aoRun();
	hdrResolve();
}

// Called by the device just before the frame is presented: bloom, then the tone
// curve (or the copy an LDR frame takes) onto the backbuffer.
void
hdrResolve(void)
{
	if(!d12.real || !d12.frameOpen || !hdr.inScene || hdr.scene == nil)
		return;
	hdr.inScene = 0;
	hdrResolves++;

	// Split the debug layer's report by phase: what the scene drew, and what the
	// resolve draws. The format mismatch that costs a frame's world is one or the
	// other, and this says which without a picture.
	d3d12ReportValidation();
	uint64 sceneErrors = validationErrors;

	if(lastWorldDraws + lastDefaultDraws == 0){
		emptyFrames++;
		if(firstEmptyFrame == 0)
			firstEmptyFrame = (uint32)d12.frameSerial;
	}else if(lastWorldDraws + lastDefaultDraws < minAtomics)
		minAtomics = lastWorldDraws + lastDefaultDraws;

	// Once a second: the frame's own numbers. `begins` and `resolves` are one
	// each per healthy frame; `outside` is a scene draw that the resolve had
	// already moved to the backbuffer, and any non-zero value there is a frame
	// whose world the format check drops.
	{
		static uint32 lastLog;
		static uint32 seenBegins, seenResolves, seenOutside;
		static uint64 seenTotal;
		static uint64 seenSceneErrors;
		uint32 now = (uint32)GetTickCount64();
		if(now - lastLog > 1000){
			if(outsideSceneDraws != 0 || hdrBegins != hdrResolves + 1 ||
			   validationErrors != seenTotal){
				printf("d3d12 hdr frame: begin %u, resolve %u, outside-scene "
				       "draws %u, validation errors total %llu (scene %llu, "
				       "resolve %llu, display %llu), shaded atomics last frame "
				       "%u (frame %u)\n",
				       hdrBegins - seenBegins, hdrResolves - seenResolves,
				       outsideSceneDraws - seenOutside,
				       (unsigned long long)(validationErrors - seenTotal),
				       (unsigned long long)(sceneErrors - seenSceneErrors),
				       (unsigned long long)hdrResolveErrors,
				       (unsigned long long)(validationErrors - sceneErrors -
				                            hdrResolveErrors),
				       lastWorldDraws, (uint32)d12.frameSerial);
			}
			seenBegins = hdrBegins;
			seenResolves = hdrResolves;
			seenOutside = outsideSceneDraws;
			seenSceneErrors = sceneErrors;
			seenTotal = validationErrors;
			lastLog = now;
		}
	}

	// The world's own line, once a second: the run's empty-frame count and the
	// lowest object count any frame reached. A run is accepted on `empty 0`.
	{
		static uint32 lastWorldLog;
		uint32 now = (uint32)GetTickCount64();
		if(now - lastWorldLog > 1000){
			lastWorldLog = now;
			printf("coral world: frames %u, empty %u (first at %u), min atomics "
			       "%u, last %u, ring %u/%u bytes, wraps %u\n",
			       (uint32)d12.frameSerial, emptyFrames, firstEmptyFrame,
			       minAtomics == 0xFFFFFFFFu ? 0u : minAtomics,
			       lastWorldDraws + lastDefaultDraws, VertexRingPeak(),
			       VertexRingCapacity(), VertexRingWraps());
			fflush(stdout);
		}
	}

	// The check that would have caught the Direct3D 9 bug on the day: the target
	// the frame drew into at its end must be the one it drew into at its start.
	// If a pass ever re-binds something else, this line says so.
	{
		static int32 logged;
		if(logged < 2){
			logged++;
			FILE *f = fopen("d3d12-device.txt", "a");
			if(f){
				fprintf(f, "hdr target: scene begin %llu, scene end %llu, "
				        "same %d, backbuffer %llu\n",
				        (unsigned long long)hdr.sceneRTV.ptr,
				        (unsigned long long)d12.sceneRTV.ptr,
				        d12.sceneRTV.ptr == hdr.sceneRTV.ptr ? 1 : 0,
				        (unsigned long long)d12.currentRTV.ptr);
				fclose(f);
			}
		}
	}

	uint32 black = whiteSrvSlot();
	float px = 1.0f/(float)hdr.bloomWidth;
	float py = 1.0f/(float)hdr.bloomHeight;
	float brightParams[8] = { 0.8f, 0.2f, 0.0f, 0.0f, px, py, 0.0f, 0.0f };
	float bloom = hdr.haveParams ? hdr.bloomStrength : 0.0f;

	if(bloom > 0.0f){
		hdrBarrier(hdr.scene, &hdr.sceneState,
		           D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
		hdrBarrier(hdr.bloom[0], &hdr.bloomState[0],
		           D3D12_RESOURCE_STATE_RENDER_TARGET);
		hdrFullscreen(hdr.bright, hdr.bloomRTV[0], hdr.bloomWidth,
		              hdr.bloomHeight, brightParams, hdr.sceneSrv, black);

		hdrBarrier(hdr.bloom[0], &hdr.bloomState[0],
		           D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
		hdrBarrier(hdr.bloom[1], &hdr.bloomState[1],
		           D3D12_RESOURCE_STATE_RENDER_TARGET);
		float blurX[8] = { 0, 0, 0, 0, px, 0.0f, 0, 0 };
		hdrFullscreen(hdr.blur, hdr.bloomRTV[1], hdr.bloomWidth,
		              hdr.bloomHeight, blurX, hdr.bloomSrv[0], black);

		hdrBarrier(hdr.bloom[1], &hdr.bloomState[1],
		           D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
		hdrBarrier(hdr.bloom[0], &hdr.bloomState[0],
		           D3D12_RESOURCE_STATE_RENDER_TARGET);
		float blurY[8] = { 0, 0, 0, 0, 0.0f, py, 0, 0 };
		hdrFullscreen(hdr.blur, hdr.bloomRTV[0], hdr.bloomWidth,
		              hdr.bloomHeight, blurY, hdr.bloomSrv[1], black);

		hdrBarrier(hdr.bloom[0], &hdr.bloomState[0],
		           D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
	}else
		hdrBarrier(hdr.scene, &hdr.sceneState,
		           D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

	float toneParams[8] = { hdr.haveParams ? hdr.exposure : 1.0f,
	                       bloom > 0.0f ? bloom : 0.0f,
	                       hdr.haveParams ? (float)hdr.toneMap : -1.0f,
	                       hdr.reinhardWhite,
	                       1.0f/(float)hdr.width, 1.0f/(float)hdr.height,
	                       0.0f, 0.0f };
	hdrFullscreen(hdr.tone, d12.currentRTV, d12.width, d12.height, toneParams,
	              hdr.sceneSrv, bloom > 0.0f ? hdr.bloomSrv[0] : black);

	d12.sceneRTV = d12.currentRTV;
	d3d12ReportValidation();
	hdrResolveErrors = validationErrors - sceneErrors;

	// The 2D path draws after this into the backbuffer, and it needs the frame's
	// depth: the radar's mask writes the near depth and its tiles are tested
	// against it. The AO pass left the depth as a sampled texture (it reads it),
	// so it goes back to a depth target here, and the DSV - which the resolve
	// itself did not need - is bound again.
	if(d12.depth != nil &&
	   d12.depthState != (int32)D3D12_RESOURCE_STATE_DEPTH_WRITE){
		D3D12_RESOURCE_BARRIER b;
		memset(&b, 0, sizeof(b));
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition.pResource = d12.depth;
		b.Transition.Subresource = 0;
		b.Transition.StateBefore = (D3D12_RESOURCE_STATES)d12.depthState;
		b.Transition.StateAfter = D3D12_RESOURCE_STATE_DEPTH_WRITE;
		d12.list->ResourceBarrier(1, &b);
		d12.depthState = (int32)D3D12_RESOURCE_STATE_DEPTH_WRITE;
	}
	D3D12_CPU_DESCRIPTOR_HANDLE dsv =
		d12.dsvHeap->GetCPUDescriptorHandleForHeapStart();
	d12.list->OMSetRenderTargets(1, &d12.currentRTV, FALSE, &dsv);
}

bool32
hdrActive(void)
{
	return hdr.inScene ? 1 : 0;
}

// IEEE half to float, for the HDR audit line: the scene target is
// R16G16B16A16_FLOAT and the peak is what says the frame really was HDR.
static float
halfToFloat(uint16 h)
{
	uint32 sign = (h >> 15) & 1;
	uint32 exp = (h >> 10) & 0x1F;
	uint32 mant = h & 0x3FF;
	float v;
	if(exp == 0)
		v = mant ? ldexpf((float)mant, -24) : 0.0f;
	else if(exp == 31)
		v = mant ? 0.0f : 65504.0f;
	else
		v = ldexpf((float)(mant | 0x400), (int)exp - 25);
	return sign ? -v : v;
}

// The scene target's peak and mean, read back once at close. This is the number
// that separates "a float target" from "an LDR frame in a float box": a scene
// that never passes 1.0 has no range for a tone curve to shape.
static void
hdrDump(void)
{
	if(!d12.real || hdr.scene == nil || hdr.width <= 0 || hdr.height <= 0)
		return;
	flushGpu();

	int32 w = hdr.width, h = hdr.height;
	uint64 rowPitch = (uint64)w*8;
	uint64 bytes = rowPitch*h;

	ID3D12Resource *readback = nil;
	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_READBACK;
	D3D12_RESOURCE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	desc.Width = bytes;
	desc.Height = 1;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	if(FAILED(d12.dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE,
	                                           &desc,
	                                           D3D12_RESOURCE_STATE_COPY_DEST,
	                                           nil, IID_PPV_ARGS(&readback))))
		return;

	ID3D12CommandAllocator *alloc = nil;
	ID3D12GraphicsCommandList *list = nil;
	if(FAILED(d12.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                          IID_PPV_ARGS(&alloc))) ||
	   FAILED(d12.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                     alloc, nil, IID_PPV_ARGS(&list)))){
		if(alloc)
			alloc->Release();
		readback->Release();
		return;
	}

	// The frame's list is closed and executed first, so the copy is its own
	// list and the scene target is in whatever state the last frame left it.
	flushGpu();

	D3D12_TEXTURE_COPY_LOCATION dst;
	memset(&dst, 0, sizeof(dst));
	dst.pResource = readback;
	dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	dst.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
	dst.PlacedFootprint.Footprint.Width = w;
	dst.PlacedFootprint.Footprint.Height = h;
	dst.PlacedFootprint.Footprint.Depth = 1;
	dst.PlacedFootprint.Footprint.RowPitch = (UINT)rowPitch;
	D3D12_TEXTURE_COPY_LOCATION src;
	memset(&src, 0, sizeof(src));
	src.pResource = hdr.scene;
	src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	src.SubresourceIndex = 0;

	D3D12_RESOURCE_BARRIER b;
	memset(&b, 0, sizeof(b));
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = hdr.scene;
	b.Transition.Subresource = 0;
	b.Transition.StateBefore = (D3D12_RESOURCE_STATES)hdr.sceneState;
	b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
	list->ResourceBarrier(1, &b);
	list->CopyTextureRegion(&dst, 0, 0, 0, &src, nil);
	b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
	b.Transition.StateAfter = (D3D12_RESOURCE_STATES)hdr.sceneState;
	list->ResourceBarrier(1, &b);
	list->Close();
	ID3D12CommandList *lists[1] = { list };
	d12.queue->ExecuteCommandLists(1, lists);
	d12.fenceCounter++;
	d12.queue->Signal(d12.fence, d12.fenceCounter);
	if(d12.fence->GetCompletedValue() < d12.fenceCounter){
		d12.fence->SetEventOnCompletion(d12.fenceCounter, d12.fenceEvent);
		WaitForSingleObject(d12.fenceEvent, 8000);
	}

	FILE *f = fopen("d3d12-device.txt", "a");
	if(f){
		float peak = 0.0f, peakChan = 0.0f, worldPeak = 0.0f;
		double sum = 0.0;
		uint32 count = 0;
		uint8 *pixels = nil;
		if(SUCCEEDED(readback->Map(0, nil, (void**)&pixels))){
			for(int32 y = 0; y < h; y += 4){
				uint16 *row = (uint16*)(pixels + (size_t)y*rowPitch);
				for(int32 x = 0; x < w; x += 4){
					float r = halfToFloat(row[x*4+0]);
					float g = halfToFloat(row[x*4+1]);
					float b = halfToFloat(row[x*4+2]);
					float lum = 0.2126f*r + 0.7152f*g + 0.0722f*b;
					if(lum > peak) peak = lum;
					if(r > peakChan) peakChan = r;
					if(g > peakChan) peakChan = g;
					if(b > peakChan) peakChan = b;
					// The world crop: the HUD and the radar are drawn into the
					// target as display values and would cap the peak at one.
					if(y > h/4 && y < h*4/5 && x > w/6 && x < w*11/12 &&
					   lum > worldPeak)
						worldPeak = lum;
					sum += lum;
					count++;
				}
			}
			readback->Unmap(0, nil);
		}
		fprintf(f, "hdr scene: %dx%d RGBA16F, peak luminance %.3f, peak "
		        "channel %.3f, world peak %.3f, mean %.3f\n", w, h, peak,
		        peakChan, worldPeak, count ? (float)(sum/count) : 0.0f);
		fclose(f);
	}

	list->Release();
	alloc->Release();
	readback->Release();
}

// --- ambient occlusion -----------------------------------------------------
//
// CoralAO's shape, on the depth this backend already has: the scene's own D32
// buffer is read as a texture, the hemisphere and the two blurs run at half
// resolution, and the contact term is composited into the frame before the HDR
// resolve. The Direct3D 9 half renders a packed-distance prepass only because
// it has no depth texture to read; the geometry, radius, kernel, sample count
// and blur weight are the same, which is what makes the two deltas comparable.
//
// The sky term is the same hemisphere opened to AOSkyRadius and blurred over two
// metres; the object shader multiplies its ambient band by it, never the sun.
static const char *aoSource = R"(
Texture2D<float> aoSrc : register(t0);
Texture2D<float> aoSecond : register(t1);
SamplerState aoSample : register(s0);
SamplerState aoPoint : register(s1);

cbuffer AO : register(b0)
{
	float4 projection;	// xy: tan(half fov), z: near, w: far
	float4 params;		// x: radius, y: bias, z: samples, w: strength
	float4 texel;		// xy: 1/size, zw: size
};

cbuffer AOKernel : register(b1)
{
	float4 kernel[32];	// tangent space, scaled by the sample's distance
	float4 noise[16];	// the 4x4 tile the Direct3D 9 half generates
};

struct VSOut
{
	float4 pos : SV_Position;
	float2 uv : TEXCOORD0;
};

VSOut VSMain(uint id : SV_VertexID)
{
	VSOut o;
	float2 ndc = float2((id << 1) & 2, id & 2)*2.0 - 1.0;
	o.pos = float4(ndc, 0.0, 1.0);
	o.uv = float2(ndc.x*0.5 + 0.5, 0.5 - ndc.y*0.5);
	return o;
}

float ViewDepth(float2 uv)
{
	float d = aoSrc.SampleLevel(aoSample, uv, 0);
	// The projection stores z_view in [near, far]; a depth of 1 is the far plane
	// and therefore background.
	return projection.z*projection.w /
	       max(projection.w - d*(projection.w - projection.z), 1e-6);
}

float3 ViewPosition(float2 uv, float distance)
{
	float2 ndc = float2(uv.x*2.0 - 1.0, 1.0 - uv.y*2.0);
	return float3(ndc.x*distance*projection.x, ndc.y*distance*projection.y,
	              distance);
}

float2 ProjectToUV(float3 p)
{
	return float2(p.x/(p.z*projection.x)*0.5 + 0.5,
	              0.5 - p.y/(p.z*projection.y)*0.5);
}

float4 PSAO(VSOut i) : SV_Target
{
	float d = aoSrc.SampleLevel(aoSample, i.uv, 0);
	if(d >= 0.99999)
		return float4(1.0, 1.0, 1.0, 1.0);

	float distance = ViewDepth(i.uv);
	float3 P = ViewPosition(i.uv, distance);

	float3 dpx = ddx(P);
	float3 dpy = ddy(P);
	float3 N = cross(dpx, dpy);
	float len = length(N);
	if(len < 1e-6)
		return float4(1.0, 1.0, 1.0, 1.0);
	N /= len;
	float3 toEye = normalize(-P);
	if(dot(N, toEye) < 0.0)
		N = -N;

	// The same 4x4 tile the Direct3D 9 half uploads, so the two AO patterns are
	// the same, not merely the same kind.
	int nx = ((int)(i.uv.x*texel.z)) & 3;
	int ny = ((int)(i.uv.y*texel.w)) & 3;
	float3 rnd = noise[ny*4 + nx].xyz*2.0 - 1.0;
	float3 T = rnd - N*dot(rnd, N);
	float tlen = length(T);
	T = tlen > 1e-4 ? T/tlen : float3(1.0, 0.0, 0.0);
	float3 B = cross(N, T);

	float radius = min(params.x, distance*0.5);
	float bias = params.y;
	float count = max(params.z, 1.0);
	float occlusion = 0.0;

	[loop] for(int i = 0; i < 32; i++){
		if((float)i >= count)
			break;
		float3 s = kernel[i].xyz;
		float3 sp = P + float3(s.x*T.x + s.y*B.x + s.z*N.x,
		                       s.x*T.y + s.y*B.y + s.z*N.y,
		                       s.x*T.z + s.y*B.z + s.z*N.z)*radius;
		if(sp.z <= 0.05)
			continue;
		float2 suv = ProjectToUV(sp);
		if(suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0)
			continue;
		float sd = ViewDepth(suv);
		float behind = sp.z - sd;
		float range = saturate(radius/max(abs(distance - sd), 1e-3));
		if(behind > bias)
			occlusion += range;
	}

	float ao = 1.0 - occlusion/count;
	return float4(ao, ao, ao, 1.0);
}

// Five by five, weighted by which taps belong to the same surface: the depth of
// each tap comes from the frame buffer, so a car's contact cannot bleed onto the
// road behind it.
float4 PSBlur(VSOut i) : SV_Target
{
	// Distances in metres, not the buffer's non-linear depth: two taps belong to
	// the same surface when they are centimetres apart in the world.
	float centre = projection.z*projection.w /
	               max(projection.w - aoSecond.SampleLevel(aoSample, i.uv, 0)*
	                   (projection.w - projection.z), 1e-6);
	float total = 0.0;
	float weight = 0.0;
	[unroll] for(int y = -2; y <= 2; y++)
		[unroll] for(int x = -2; x <= 2; x++){
			float2 uv = i.uv + float2(x, y)*texel.xy;
			float depth = projection.z*projection.w /
			              max(projection.w - aoSecond.SampleLevel(
			                      aoSample, uv, 0)*(projection.w - projection.z),
			                  1e-6);
			float w = saturate(1.0 - abs(depth - centre)*params.y);
			total += aoSrc.SampleLevel(aoSample, uv, 0).r*w;
			weight += w;
		}
	return float4(total/max(weight, 1e-4), 0.0, 0.0, 1.0);
}

// The contact term as a black quad whose alpha is how much of the frame the
// occlusion takes away; the blend does the multiply.
float4 PSComposite(VSOut i) : SV_Target
{
	float ao = aoSrc.SampleLevel(aoSample, i.uv, 0).r;
	return float4(0.0, 0.0, 0.0, saturate(params.w*(1.0 - ao)));
}
)";

struct AoState
{
	ID3D12Resource *raw[2];	// contact, sky
	ID3D12Resource *blurred[2];
	int32 width, height;
	uint32 rawSrv[2], blurredSrv[2];
	int32 rawState[2], blurredState[2];
	D3D12_CPU_DESCRIPTOR_HANDLE rawRTV[2], blurredRTV[2];
	ID3D12DescriptorHeap *rtvHeap;
	ID3D12RootSignature *root;
	ID3D12PipelineState *hemi, *blur, *composite;
	ID3D12Resource *constants;
	uint8 *constantsPtr;
	D3D12_GPU_VIRTUAL_ADDRESS constantsGpu;
	bool32 enabled;
	bool32 pending;
	bool32 ready;
	// The frame depth as this pass reads it. A slot of its own, rewritten each
	// frame: the pass is the only reader that depends on the depth being right,
	// and a shared slot that something else has re-pointed reads as zero depth,
	// which is full occlusion on every pixel - a frame that is uniformly dark.
	uint32 depthSrv;
	float strength, radius, skyRadius, skyStrength;
	int32 samples;
};
static AoState ao;

// CoralAO's kernel and noise, generated with its own generator and seed so the
// two backends tap the same directions in the same order.
static void
aoBuildKernel(float *out)
{
	uint32 seed = 0x9e3779b9;
	struct Rnd {
		uint32 *s;
		float next()
		{
			*s = *s*1664525u + 1013904223u;
			return (float)((*s >> 8) & 0xFFFFFF)/16777215.0f;
		}
	} rnd = { &seed };

	for(int32 i = 0; i < 32; i++){
		float x = rnd.next()*2.0f - 1.0f;
		float y = rnd.next()*2.0f - 1.0f;
		float z = rnd.next();
		float len = sqrtf(x*x + y*y + z*z);
		if(len < 1e-3f){
			x = 0.0f;
			y = 0.0f;
			z = 1.0f;
			len = 1.0f;
		}
		float spread = 0.2f + 0.8f*((float)i/32.0f);
		float length = 0.4f + 0.6f*rnd.next();
		out[i*4+0] = x/len*spread*length;
		out[i*4+1] = y/len*spread*length;
		out[i*4+2] = z/len*spread*length;
		out[i*4+3] = 0.0f;
	}
	for(int32 i = 0; i < 16; i++){
		out[128+i*4+0] = rnd.next();
		out[128+i*4+1] = rnd.next();
		out[128+i*4+2] = rnd.next();
		out[128+i*4+3] = 1.0f;
	}
}

void
aoSetParams(float strength, float radius, float skyRadius, int32 samples,
            float skyStrength)
{
	ao.strength = strength;
	ao.radius = radius;
	ao.skyRadius = skyRadius;
	ao.samples = samples;
	ao.skyStrength = skyStrength;
	ao.enabled = strength > 0.0f && samples > 0 ? 1 : 0;
	// The settings are only valid for the frame that published them: the pass is
	// part of Coral's frame, so a Coral-off frame must never run it on the last
	// strengths Coral left behind.
	ao.pending = 1;
}

bool32
aoHasSky(void)
{
	return ao.ready && ao.skyStrength > 0.0f ? 1 : 0;
}

uint32
aoSkySrv(void)
{
	return aoHasSky() ? ao.blurredSrv[1] : 0xFFFFFFFF;
}

static bool32
aoCreateTarget(int32 slot, bool32 blurred, ID3D12Resource **out)
{
	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	desc.Width = ao.width;
	desc.Height = ao.height;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.Format = DXGI_FORMAT_R16_FLOAT;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
	desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
	D3D12_CLEAR_VALUE clear;
	memset(&clear, 0, sizeof(clear));
	clear.Format = DXGI_FORMAT_R16_FLOAT;
	clear.Color[0] = 1.0f;
	clear.Color[3] = 1.0f;
	if(FAILED(d12.dev->CreateCommittedResource(
	           &heap, D3D12_HEAP_FLAG_NONE, &desc,
	           D3D12_RESOURCE_STATE_RENDER_TARGET, &clear, IID_PPV_ARGS(out))))
		return 0;
	D3D12_CPU_DESCRIPTOR_HANDLE rtv;
	rtv.ptr = ao.rtvHeap->GetCPUDescriptorHandleForHeapStart().ptr +
	          (SIZE_T)(slot*2 + (blurred ? 1 : 0)) *
	          d12.dev->GetDescriptorHandleIncrementSize(
	              D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
	(blurred ? ao.blurredRTV[slot] : ao.rawRTV[slot]) = rtv;
	d12.dev->CreateRenderTargetView(*out, nil, rtv);

	uint32 *srv = blurred ? &ao.blurredSrv[slot] : &ao.rawSrv[slot];
	if(*srv == 0xFFFFFFFF)
		*srv = allocSrvSlot();
	D3D12_SHADER_RESOURCE_VIEW_DESC view;
	memset(&view, 0, sizeof(view));
	view.Format = DXGI_FORMAT_R16_FLOAT;
	view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	view.Texture2D.MipLevels = 1;
	d12.dev->CreateShaderResourceView(*out, &view, srvCpu(*srv));
	return 1;
}

static void
aoReleaseTargets(void)
{
	for(int32 i = 0; i < 2; i++){
		if(ao.raw[i]){ ao.raw[i]->Release(); ao.raw[i] = nil; }
		if(ao.blurred[i]){ ao.blurred[i]->Release(); ao.blurred[i] = nil; }
	}
	ao.width = ao.height = 0;
	ao.ready = 0;
}

static bool32
aoEnsureTargets(void)
{
	int32 w = d12.width/2 > 0 ? d12.width/2 : 1;
	int32 h = d12.height/2 > 0 ? d12.height/2 : 1;
	if(ao.width == w && ao.height == h && ao.raw[0])
		return 1;
	aoReleaseTargets();
	if(ao.rtvHeap == nil){
		D3D12_DESCRIPTOR_HEAP_DESC desc;
		memset(&desc, 0, sizeof(desc));
		desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
		desc.NumDescriptors = 4;
		if(FAILED(d12.dev->CreateDescriptorHeap(&desc,
		                                        IID_PPV_ARGS(&ao.rtvHeap))))
			return 0;
	}
	ao.width = w;
	ao.height = h;
	for(int32 i = 0; i < 2; i++){
		ao.rawState[i] = ao.blurredState[i] =
			(int32)D3D12_RESOURCE_STATE_RENDER_TARGET;
		if(!aoCreateTarget(i, 0, &ao.raw[i]))
			return 0;
		if(!aoCreateTarget(i, 1, &ao.blurred[i]))
			return 0;
	}
	ao.ready = 1;
	return 1;
}

static bool32
aoCreatePipeline(void)
{
	if(ao.composite)
		return 1;

	D3D12_ROOT_PARAMETER params[4];
	memset(params, 0, sizeof(params));
	params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	params[0].Constants.ShaderRegister = 0;
	params[0].Constants.Num32BitValues = 12;
	params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
	params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
	params[1].Descriptor.ShaderRegister = 1;
	params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

	D3D12_DESCRIPTOR_RANGE ranges[2];
	memset(ranges, 0, sizeof(ranges));
	for(int32 i = 0; i < 2; i++){
		ranges[i].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
		ranges[i].NumDescriptors = 1;
		ranges[i].BaseShaderRegister = i;
		ranges[i].OffsetInDescriptorsFromTableStart = 0;
		params[2+i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		params[2+i].DescriptorTable.NumDescriptorRanges = 1;
		params[2+i].DescriptorTable.pDescriptorRanges = &ranges[i];
		params[2+i].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
	}

	D3D12_STATIC_SAMPLER_DESC samplers[2];
	memset(samplers, 0, sizeof(samplers));
	samplers[0].Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
	samplers[0].AddressU = samplers[0].AddressV = samplers[0].AddressW =
		D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
	samplers[0].ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
	samplers[0].MaxLOD = D3D12_FLOAT32_MAX;
	samplers[0].ShaderRegister = 0;
	samplers[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
	samplers[1] = samplers[0];
	samplers[1].ShaderRegister = 1;

	D3D12_ROOT_SIGNATURE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.NumParameters = 4;
	desc.pParameters = params;
	desc.NumStaticSamplers = 2;
	desc.pStaticSamplers = samplers;
	desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
	ID3DBlob *sig = nil;
	if(FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1,
	                                      &sig, nil)))
		return 0;
	HRESULT hr = d12.dev->CreateRootSignature(0, sig->GetBufferPointer(),
	                                          sig->GetBufferSize(),
	                                          IID_PPV_ARGS(&ao.root));
	sig->Release();
	if(FAILED(hr))
		return 0;

	ID3DBlob *vs = nil, *ps = nil;
	if(!compile(aoSource, "coralAO.hlsl", "VSMain", "vs_5_1", &vs))
		return 0;
	if(!compile(aoSource, "coralAO.hlsl", "PSAO", "ps_5_1", &ps)){
		vs->Release();
		return 0;
	}

	struct { const char *entry; DXGI_FORMAT format; bool32 blend;
	         ID3D12PipelineState **out; } states[3] = {
		{ "PSAO", DXGI_FORMAT_R16_FLOAT, 0, &ao.hemi },
		{ "PSBlur", DXGI_FORMAT_R16_FLOAT, 0, &ao.blur },
		{ "PSComposite", DXGI_FORMAT_R16G16B16A16_FLOAT, 1, &ao.composite },
	};
	for(int32 i = 0; i < 3; i++){
		ID3DBlob *entry = i == 0 ? ps : nil;
		if(i != 0 &&
		   !compile(aoSource, "coralAO.hlsl", states[i].entry, "ps_5_1", &entry)){
			vs->Release();
			ps->Release();
			return 0;
		}
		D3D12_GRAPHICS_PIPELINE_STATE_DESC pso;
		memset(&pso, 0, sizeof(pso));
		pso.pRootSignature = ao.root;
		pso.VS.pShaderBytecode = vs->GetBufferPointer();
		pso.VS.BytecodeLength = vs->GetBufferSize();
		pso.PS.pShaderBytecode = entry->GetBufferPointer();
		pso.PS.BytecodeLength = entry->GetBufferSize();
		pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
		pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
		pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
		pso.RasterizerState.DepthClipEnable = FALSE;
		pso.DepthStencilState.DepthEnable = FALSE;
		pso.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
		pso.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
		if(states[i].blend){
			pso.BlendState.RenderTarget[0].BlendEnable = TRUE;
			pso.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
			pso.BlendState.RenderTarget[0].DestBlend =
				D3D12_BLEND_INV_SRC_ALPHA;
		}else
			pso.BlendState.RenderTarget[0].BlendEnable = FALSE;
		pso.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
		pso.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
		pso.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ONE;
		pso.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
		pso.BlendState.RenderTarget[0].RenderTargetWriteMask =
			D3D12_COLOR_WRITE_ENABLE_ALL;
		pso.SampleMask = UINT_MAX;
		pso.NumRenderTargets = 1;
		pso.RTVFormats[0] = states[i].format;
		pso.SampleDesc.Count = 1;
		if(FAILED(d12.dev->CreateGraphicsPipelineState(
		           &pso, IID_PPV_ARGS(states[i].out)))){
			if(i != 0)
				entry->Release();
			vs->Release();
			ps->Release();
			return 0;
		}
		if(i != 0)
			entry->Release();
	}
	vs->Release();
	ps->Release();

	// One constant buffer for the kernel and the noise tile: they are generated
	// here, with CoralAO's own generator, so the pattern matches Direct3D 9.
	ao.constants = createUploadRing(1024, &ao.constantsPtr);
	if(ao.constants == nil)
		return 0;
	ao.constantsGpu = ao.constants->GetGPUVirtualAddress();
	aoBuildKernel((float*)ao.constantsPtr);
	return 1;
}

static void
aoBarrier(ID3D12Resource *resource, int32 *state, D3D12_RESOURCE_STATES after)
{
	if(*state == (int32)after)
		return;
	D3D12_RESOURCE_BARRIER b;
	memset(&b, 0, sizeof(b));
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = resource;
	b.Transition.Subresource = 0;
	b.Transition.StateBefore = (D3D12_RESOURCE_STATES)*state;
	b.Transition.StateAfter = after;
	d12.list->ResourceBarrier(1, &b);
	*state = (int32)after;
}

static void
aoDraw(ID3D12PipelineState *pso, D3D12_CPU_DESCRIPTOR_HANDLE target,
       int32 width, int32 height, const float *params, uint32 src,
       uint32 second)
{
	d12.list->OMSetRenderTargets(1, &target, FALSE, nil);
	D3D12_VIEWPORT vp;
	vp.TopLeftX = 0.0f;
	vp.TopLeftY = 0.0f;
	vp.Width = (float)width;
	vp.Height = (float)height;
	vp.MinDepth = 0.0f;
	vp.MaxDepth = 1.0f;
	d12.list->RSSetViewports(1, &vp);
	D3D12_RECT sc;
	sc.left = 0;
	sc.top = 0;
	sc.right = width;
	sc.bottom = height;
	d12.list->RSSetScissorRects(1, &sc);
	d12.list->SetGraphicsRootSignature(ao.root);
	d12.list->SetPipelineState(pso);
	d12.list->SetGraphicsRoot32BitConstants(0, 12, params, 0);
	d12.list->SetGraphicsRootConstantBufferView(1, ao.constantsGpu);
	d12.list->SetGraphicsRootDescriptorTable(2, srvGpu(src));
	d12.list->SetGraphicsRootDescriptorTable(3, srvGpu(second));
	d12.list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	d12.list->DrawInstanced(3, 1, 0, 0);
	drawCalls++;
}

// The two hemisphere passes and their blurs. Called from the device at the end
// of the frame, after the scene and before the HDR resolve, because that is when
// the frame depth is complete and the resolve has not happened yet.
void
aoRun(void)
{
	if(!d12.real || !d12.frameOpen || !ao.enabled)
		return;
	// One shot per published setting: if Coral stops drawing its frame, the pass
	// stops with it, rather than repeating the last frame's occlusion.
	if(!ao.pending)
		return;
	ao.pending = 0;
	if(d12.depth == nil || d12.depthSrv == 0xFFFFFFFF)
		return;
	if(!aoEnsureTargets() || !aoCreatePipeline())
		return;

	Camera *cam = (Camera*)engine->currentCamera;
	if(cam == nil)
		return;

	{
		// Which camera the pass is reading its projection from, said once a
		// second: the AO pass interprets the frame depth with it, and a pass
		// that runs at the wrong moment reads another camera's frustum.
		static uint32 lastLog;
		uint32 now = (uint32)GetTickCount64();
		if(now - lastLog > 1000){
			lastLog = now;
			printf("d3d12 ao: cam win %.4f %.4f near %.3f far %.3f "
			       "strength %.2f samples %d\n", cam->viewWindow.x,
			       cam->viewWindow.y, cam->nearPlane, cam->farPlane,
			       ao.strength, ao.samples);
		}
	}

	// Depth target -> texture for the pass, and back to a target afterwards.
	if(d12.depthState != (int32)D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE){
		D3D12_RESOURCE_BARRIER b;
		memset(&b, 0, sizeof(b));
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition.pResource = d12.depth;
		b.Transition.Subresource = 0;
		b.Transition.StateBefore =
			(D3D12_RESOURCE_STATES)d12.depthState;
		b.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
		d12.list->ResourceBarrier(1, &b);
		d12.depthState = (int32)D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	}

	float px = 1.0f/(float)ao.width;
	float py = 1.0f/(float)ao.height;
	uint32 white = whiteSrvSlot();
	float nearPlane = cam->nearPlane;
	float farPlane = cam->farPlane;

	// The pass's own descriptor for the frame depth, rewritten here. A shared
	// slot that another pass re-points reads as zero depth, and zero depth is
	// the near plane everywhere: every sample is "behind" the surface, the term
	// is zero on every pixel, and the composite takes 55% out of the frame with
	// no shape to it.
	if(ao.depthSrv == 0xFFFFFFFF)
		ao.depthSrv = allocSrvSlot();
	{
		D3D12_SHADER_RESOURCE_VIEW_DESC srv;
		memset(&srv, 0, sizeof(srv));
		srv.Format = DXGI_FORMAT_R32_FLOAT;
		srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		srv.Texture2D.MipLevels = 1;
		d12.dev->CreateShaderResourceView(d12.depth, &srv,
		                                  srvCpu(ao.depthSrv));
	}

	float hemisphere[12] = { cam->viewWindow.x, cam->viewWindow.y, nearPlane,
	                         farPlane, ao.skyRadius, 0.02f*ao.skyRadius + 0.01f,
	                         (float)ao.samples, ao.skyStrength, px, py,
	                         (float)ao.width, (float)ao.height };
	float contact[12] = { cam->viewWindow.x, cam->viewWindow.y, nearPlane,
	                      farPlane, ao.radius, 0.02f*ao.radius + 0.01f,
	                      (float)ao.samples, ao.strength, px, py,
	                      (float)ao.width, (float)ao.height };

	// The sky term first: it is the one the lighting reads next frame.
	if(ao.skyStrength > 0.0f){
		aoBarrier(ao.raw[1], &ao.rawState[1],
		          D3D12_RESOURCE_STATE_RENDER_TARGET);
		aoDraw(ao.hemi, ao.rawRTV[1], ao.width, ao.height, hemisphere,
		       ao.depthSrv, white);
		aoBarrier(ao.raw[1], &ao.rawState[1],
		          D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
	}
	aoBarrier(ao.raw[0], &ao.rawState[0],
	          D3D12_RESOURCE_STATE_RENDER_TARGET);
	aoDraw(ao.hemi, ao.rawRTV[0], ao.width, ao.height, contact, ao.depthSrv,
	       white);
	aoBarrier(ao.raw[0], &ao.rawState[0],
	          D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

	// Which target each blur writes, and the depth tolerance in 1/metres.
	float blurSky[12];
	memcpy(blurSky, hemisphere, sizeof(blurSky));
	blurSky[4] = 1.0f;	// x: unused, kept uniform
	blurSky[5] = 1.0f/2.0f;	// sky: taps two metres apart still average
	if(ao.skyStrength > 0.0f){
		aoDraw(ao.blur, ao.blurredRTV[1], ao.width, ao.height, blurSky,
		       ao.rawSrv[1], ao.depthSrv);
	}
	float blurContact[12];
	memcpy(blurContact, contact, sizeof(blurContact));
	blurContact[4] = 1.0f;
	blurContact[5] = 1.0f/0.15f;	// contact: fifteen centimetres
	aoBarrier(ao.blurred[0], &ao.blurredState[0],
	          D3D12_RESOURCE_STATE_RENDER_TARGET);
	aoDraw(ao.blur, ao.blurredRTV[0], ao.width, ao.height, blurContact,
	       ao.rawSrv[0], ao.depthSrv);
	aoBarrier(ao.blurred[0], &ao.blurredState[0],
	          D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

	// The composite used to multiply the whole frame by the blurred result here.
	// With the visibility wired into the shading (SkyVisibility feeds env, per
	// surface, through t7), a full-screen composite would apply the term a second
	// time - the same mistake as an HDR frame tone-mapped twice. The blurred
	// result is only a texture now, and the shaded pass owns the term.

}

// --- open/close ------------------------------------------------------------

// Reads the shadow map back once, at device close, and reports what is in it:
// the range of stored depths and how many texels hold a caster. An empty map
// and a map full of casters read the same in a screenshot; this is the number
// that tells them apart.
static void
shadowDump(void)
{
	if(!d12.real || d12.shadowMap == nil || d12.shadowResolution <= 0 ||
	   d12.queue == nil || d12.dev == nil)
		return;
	flushGpu();

	int32 res = d12.shadowResolution;
	uint64 bytes = (uint64)res*res*4;

	ID3D12Resource *readback = nil;
	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_READBACK;
	D3D12_RESOURCE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	desc.Width = bytes;
	desc.Height = 1;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	if(FAILED(d12.dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE,
	                                           &desc,
	                                           D3D12_RESOURCE_STATE_COPY_DEST,
	                                           nil, IID_PPV_ARGS(&readback))))
		return;

	ID3D12CommandAllocator *alloc = nil;
	ID3D12GraphicsCommandList *list = nil;
	if(FAILED(d12.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                          IID_PPV_ARGS(&alloc))) ||
	   FAILED(d12.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                     alloc, nil, IID_PPV_ARGS(&list)))){
		if(alloc)
			alloc->Release();
		readback->Release();
		return;
	}

	D3D12_RESOURCE_BARRIER b;
	memset(&b, 0, sizeof(b));
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = d12.shadowMap;
	b.Transition.Subresource = 0;
	b.Transition.StateBefore =
		(D3D12_RESOURCE_STATES)d12.shadowState;
	b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
	list->ResourceBarrier(1, &b);

	D3D12_TEXTURE_COPY_LOCATION dst;
	memset(&dst, 0, sizeof(dst));
	dst.pResource = readback;
	dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	dst.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32_FLOAT;
	dst.PlacedFootprint.Footprint.Width = res;
	dst.PlacedFootprint.Footprint.Height = res;
	dst.PlacedFootprint.Footprint.Depth = 1;
	dst.PlacedFootprint.Footprint.RowPitch = res*4;
	D3D12_TEXTURE_COPY_LOCATION src;
	memset(&src, 0, sizeof(src));
	src.pResource = d12.shadowMap;
	src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	src.SubresourceIndex = 0;
	list->CopyTextureRegion(&dst, 0, 0, 0, &src, nil);

	b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
	b.Transition.StateAfter = (D3D12_RESOURCE_STATES)d12.shadowState;
	list->ResourceBarrier(1, &b);
	list->Close();
	ID3D12CommandList *lists[1] = { list };
	d12.queue->ExecuteCommandLists(1, lists);
	d12.fenceCounter++;
	d12.queue->Signal(d12.fence, d12.fenceCounter);
	if(d12.fence->GetCompletedValue() < d12.fenceCounter){
		d12.fence->SetEventOnCompletion(d12.fenceCounter, d12.fenceEvent);
		WaitForSingleObject(d12.fenceEvent, 8000);
	}

	FILE *f = fopen("d3d12-device.txt", "a");
	if(f){
		float lo = 2.0f, hi = -1.0f;
		uint32 casters = 0, nan = 0;
		float *pixels = nil;
		if(SUCCEEDED(readback->Map(0, nil, (void**)&pixels))){
			uint32 buckets[10];
			memset(buckets, 0, sizeof(buckets));
			for(int32 i = 0; i < res*res; i++){
				float d = pixels[i];
				if(!(d == d)){
					nan++;
					continue;
				}
				if(d < lo) lo = d;
				if(d > hi) hi = d;
				if(d < 0.9999f) casters++;
				int32 b = (int32)(d*10.0f);
				if(b < 0) b = 0;
				if(b > 9) b = 9;
				buckets[b]++;
			}
			float centre = pixels[(res/2)*res + res/2];
			fprintf(f, "shadow map: %dx%d, depth %.4f..%.4f, casters %.1f%%, "
			        "centre %.4f, deciles %u %u %u %u %u %u %u %u %u %u, nan %u\n",
			        res, res, lo, hi, 100.0f*casters/(float)(res*res), centre,
			        buckets[0], buckets[1], buckets[2], buckets[3], buckets[4],
			        buckets[5], buckets[6], buckets[7], buckets[8], buckets[9],
			        nan);

			// The map itself, so it can be looked at instead of argued about:
			// a PGM, dark where the map holds a near surface and white where it
			// is empty. A caster in the road, the world mirrored, the box's
			// edge cutting something - each is one look.
			{
				FILE *m = fopen("shadowmap.pgm", "wb");
				if(m != nil){
					fprintf(m, "P5\n%d %d\n255\n", res, res);
					for(int32 i = 0; i < res*res; i++){
						float d = pixels[i];
						int32 g = d >= 0.9999f ? 255 :
						          (int32)(d*255.0f + 0.5f);
						if(g < 0) g = 0;
						if(g > 255) g = 255;
						fputc(g, m);
					}
					fclose(m);
				}
			}

			// The compare itself, on a grid across the open road, printed in
			// the same units the shader uses: the receiver's depth from the
			// rows, the depth the map holds at the texel it samples, the bias
			// in metres that was taken off, and the factor the pair produces.
			// One of the three outcomes names the cause: the two depths on
			// different scales (the clip-space mapping), the map holding
			// something nearer than the road (the depth pass writing the wrong
			// geometry or the clear value), or the bias eating the difference
			// (a texel size published an order of magnitude too large).
			if(shadowProbeHave){
				const float *r = shadowRowsSrc;
				float spanX = sqrtf(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
				float spanY = sqrtf(r[4]*r[4] + r[5]*r[5] + r[6]*r[6]);
				float depth = 1.0f / sqrtf(r[8]*r[8] + r[9]*r[9] +
				                           r[10]*r[10]);
				float at[3] = { r[8]*depth, r[9]*depth, r[10]*depth };
				float texelWorld = (1.0f/spanX)/(float)res;
				float boxWidth = 1.0f/spanX;
				float cosSun = -at[2];
				if(cosSun < 0.0f) cosSun = 0.0f;
				if(cosSun > 1.0f) cosSun = 1.0f;
				float slope = texelWorld/(cosSun > 0.1f ? cosSun : 0.1f);
				if(slope > 2.0f*texelWorld) slope = 2.0f*texelWorld;
				float biasMetres = 0.02f + slope;
				(void)boxWidth;
				fprintf(f, "shadow probe grid: depth scale %.1f m, texel %.4f m, "
				        "N.L %.3f, bias %.4f m (%.6f d)\n",
				        depth, texelWorld, cosSun, biasMetres,
				        biasMetres/depth);
				for(int32 gy = 0; gy < 6; gy++){
					for(int32 gx = 0; gx < 8; gx++){
						float px = shadowProbeCentre[0] + (gx-3.5f)*4.0f;
						float py = shadowProbeCentre[1] + (gy-2.5f)*4.0f;
						float pz = shadowProbeCentre[2];
						float u = r[0]*px + r[1]*py + r[2]*pz + r[3];
						float v = r[4]*px + r[5]*py + r[6]*pz + r[7];
						float d = r[8]*px + r[9]*py + r[10]*pz + r[11];
						int32 tx = (int32)(u*(float)res);
						int32 ty = (int32)(v*(float)res);
						if(u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f ||
						   tx < 0 || tx >= res || ty < 0 || ty >= res){
							fprintf(f, "  grid %d %d: outside the map\n", gx, gy);
							continue;
						}
						float stored = pixels[ty*res + tx];
						float factor = (d - biasMetres/depth) > stored ?
						               0.0f : 1.0f;
						fprintf(f, "  grid %d %d: %7.2f %7.2f %7.2f  "
						        "u %.4f v %.4f  d_recv %.5f  d_map %.5f  "
						        "gap %.5f  factor %.0f\n",
						        gx, gy, px, py, pz, u, v, d, stored,
						        d - stored, factor);
					}
				}
			}
			readback->Unmap(0, nil);
		}
		fclose(f);
	}

	list->Release();
	alloc->Release();
	readback->Release();
}

// The AO inputs and result as numbers, read once at close: what the contact
// term actually holds, and what the frame's depth held. A composite that reads
// zero depth occludes the whole frame, and that is a different defect from an
// AO term that is right and blended the wrong way.
static void
aoDump(void)
{
	if(!d12.real || ao.blurred[0] == nil || ao.width <= 0 || ao.height <= 0 ||
	   d12.queue == nil || d12.dev == nil)
		return;
	flushGpu();

	int32 w = ao.width, h = ao.height;
	uint64 bytes = (uint64)w*h*2 + 4096;
	ID3D12Resource *readback = nil;
	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_READBACK;
	D3D12_RESOURCE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	desc.Width = bytes;
	desc.Height = 1;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	if(FAILED(d12.dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE,
	                                           &desc, D3D12_RESOURCE_STATE_COPY_DEST,
	                                           nil, IID_PPV_ARGS(&readback))))
		return;

	ID3D12CommandAllocator *alloc = nil;
	ID3D12GraphicsCommandList *list = nil;
	if(FAILED(d12.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                          IID_PPV_ARGS(&alloc))) ||
	   FAILED(d12.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                     alloc, nil, IID_PPV_ARGS(&list)))){
		if(alloc)
			alloc->Release();
		readback->Release();
		return;
	}

	D3D12_RESOURCE_BARRIER b;
	memset(&b, 0, sizeof(b));
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = ao.blurred[0];
	b.Transition.Subresource = 0;
	b.Transition.StateBefore = (D3D12_RESOURCE_STATES)ao.blurredState[0];
	b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
	list->ResourceBarrier(1, &b);

	D3D12_TEXTURE_COPY_LOCATION dst;
	memset(&dst, 0, sizeof(dst));
	dst.pResource = readback;
	dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	dst.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R16_FLOAT;
	dst.PlacedFootprint.Footprint.Width = w;
	dst.PlacedFootprint.Footprint.Height = h;
	dst.PlacedFootprint.Footprint.Depth = 1;
	dst.PlacedFootprint.Footprint.RowPitch = w*2;
	D3D12_TEXTURE_COPY_LOCATION src;
	memset(&src, 0, sizeof(src));
	src.pResource = ao.blurred[0];
	src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	src.SubresourceIndex = 0;
	list->CopyTextureRegion(&dst, 0, 0, 0, &src, nil);

	b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
	b.Transition.StateAfter = (D3D12_RESOURCE_STATES)ao.blurredState[0];
	list->ResourceBarrier(1, &b);

	list->Close();
	ID3D12CommandList *lists[1] = { list };
	d12.queue->ExecuteCommandLists(1, lists);
	d12.fenceCounter++;
	d12.queue->Signal(d12.fence, d12.fenceCounter);
	if(d12.fence->GetCompletedValue() < d12.fenceCounter){
		d12.fence->SetEventOnCompletion(d12.fenceCounter, d12.fenceEvent);
		WaitForSingleObject(d12.fenceEvent, 8000);
	}

	FILE *f = fopen("d3d12-device.txt", "a");
	if(f){
		uint16 *pixels = nil;
		if(SUCCEEDED(readback->Map(0, nil, (void**)&pixels))){
			uint32 dec[10];
			memset(dec, 0, sizeof(dec));
			float lo = 2.0f, hi = -1.0f;
			double sum = 0.0;
			for(int32 i = 0; i < w*h; i++){
				float v = halfToFloat(pixels[i]);
				if(v < lo) lo = v;
				if(v > hi) hi = v;
				sum += v;
				int32 d = (int32)(v*10.0f);
				if(d < 0) d = 0;
				if(d > 9) d = 9;
				dec[d]++;
			}
			fprintf(f, "ao term: %dx%d, %.3f..%.3f, mean %.3f, deciles",
			        w, h, lo, hi, (float)(sum/(double)(w*h)));
			for(int32 i = 0; i < 10; i++)
				fprintf(f, " %u", dec[i]);
			fprintf(f, "\n");
			readback->Unmap(0, nil);
		}
		fclose(f);
	}
	list->Release();
	alloc->Release();
	readback->Release();
}

void
coralOpen(void)
{
	shadowSrv = 0xFFFFFFFF;
	frameUploaded = 0;
	frameAddress = 0;
	havePendingFrame = 0;
	for(int32 i = 0; i < OBJTEX_COUNT; i++)
		textureSlots[i] = 0;
	memset(&hdr, 0, sizeof(hdr));
	hdr.sceneSrv = 0xFFFFFFFF;
	hdr.bloomSrv[0] = hdr.bloomSrv[1] = 0xFFFFFFFF;
	// The AO targets' descriptor slots start unallocated. Zero is a real slot -
	// the frame depth's, which the device allocated first - and an unallocated
	// AO target that believes it owns slot zero overwrites the depth descriptor,
	// so the pass samples its own black target as depth and occludes every pixel.
	ao.rawSrv[0] = ao.rawSrv[1] = 0xFFFFFFFF;
	ao.blurredSrv[0] = ao.blurredSrv[1] = 0xFFFFFFFF;
	ao.depthSrv = 0xFFFFFFFF;
}

void
coralClose(void)
{
	shadowDump();
	hdrDump();
	aoDump();
	if(d12.coralPSO){ d12.coralPSO->Release(); d12.coralPSO = nil; }
	if(d12.coralPSOAdd){ d12.coralPSOAdd->Release(); d12.coralPSOAdd = nil; }
	if(d12.coralPSOAlphaNoZ){
		d12.coralPSOAlphaNoZ->Release();
		d12.coralPSOAlphaNoZ = nil;
	}
	if(d12.coralPSOAddNoZ){
		d12.coralPSOAddNoZ->Release();
		d12.coralPSOAddNoZ = nil;
	}
	if(d12.coralRoot){ d12.coralRoot->Release(); d12.coralRoot = nil; }
	if(d12.shadowPSO){ d12.shadowPSO->Release(); d12.shadowPSO = nil; }
	if(d12.shadowRoot){ d12.shadowRoot->Release(); d12.shadowRoot = nil; }
	if(d12.shadowMap){ d12.shadowMap->Release(); d12.shadowMap = nil; }
	if(shadowSrv != 0xFFFFFFFF){
		freeSrvSlot(shadowSrv);
		shadowSrv = 0xFFFFFFFF;
	}
	if(d12.skyPSO){ d12.skyPSO->Release(); d12.skyPSO = nil; }
	if(d12.skyRoot){ d12.skyRoot->Release(); d12.skyRoot = nil; }
	d12.coralReady = 0;
	d12.shadowReady = 0;
	hdrReleaseTargets();
	if(hdr.bright){ hdr.bright->Release(); hdr.bright = nil; }
	if(hdr.blur){ hdr.blur->Release(); hdr.blur = nil; }
	if(hdr.tone){ hdr.tone->Release(); hdr.tone = nil; }
	if(hdr.root){ hdr.root->Release(); hdr.root = nil; }
	if(hdr.rtvHeap){ hdr.rtvHeap->Release(); hdr.rtvHeap = nil; }
	if(hdr.sceneSrv != 0xFFFFFFFF){
		freeSrvSlot(hdr.sceneSrv);
		hdr.sceneSrv = 0xFFFFFFFF;
	}
	for(int32 i = 0; i < 2; i++)
		if(hdr.bloomSrv[i] != 0xFFFFFFFF){
			freeSrvSlot(hdr.bloomSrv[i]);
			hdr.bloomSrv[i] = 0xFFFFFFFF;
		}
}

}
}

#endif	// RW_D3D12
