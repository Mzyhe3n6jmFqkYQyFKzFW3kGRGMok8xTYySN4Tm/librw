// The immediate-mode path: one pipeline, one texture slot, one vertex ring.
//
// The shaders are compiled from source at device init with D3DCompile, so the
// build needs no extra step and the source sits next to the code that binds it.
// The vertex transform is the same arithmetic the Direct3D 9 shader does, so a
// sprite lands on the same pixels: the screen position is scaled into clip
// space and then unprojected by the reciprocal camera depth in w.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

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

static const char *im2dSource =
"cbuffer Im2D : register(b0)\n"
"{\n"
"	float4 xform;		// xy scale, zw offset\n"
"	float4 fogColor;\n"
"	float4 fogData;		// start, end, range, disable\n"
"	float4 alphaParams;	// func, ref, 0, 0\n"
"	float4 useTex;		// 1 when a texture is bound\n"
"};\n"
"\n"
"struct VSIn\n"
"{\n"
"	float4 pos : POSITION;\n"
"	float4 color : COLOR0;\n"
"	float2 uv : TEXCOORD0;\n"
"};\n"
"\n"
"struct VSOut\n"
"{\n"
"	float4 pos : SV_Position;\n"
"	float4 color : COLOR0;\n"
"	float2 uv : TEXCOORD0;\n"
"	float fog : TEXCOORD1;\n"
"};\n"
"\n"
"VSOut VSMain(VSIn input)\n"
"{\n"
"	VSOut o;\n"
"	float4 p = input.pos;\n"
"	p.xy = p.xy * xform.xy + xform.zw;\n"
"	o.fog = clamp((p.w - fogData.y) * fogData.z, fogData.w, 1.0);\n"
"	p.xyz *= p.w;\n"
"	o.pos = p;\n"
"	o.color = input.color;\n"
"	o.uv = input.uv;\n"
"	return o;\n"
"}\n"
"\n"
"Texture2D tex0 : register(t0);\n"
"SamplerState samp0 : register(s0);\n"
"\n"
"float4 PSMain(VSOut input) : SV_Target\n"
"{\n"
"	float4 color = input.color;\n"
"	if(useTex.x > 0.5)\n"
"		color *= tex0.Sample(samp0, input.uv);\n"
"	color.rgb = lerp(fogColor.rgb, color.rgb, input.fog);\n"
"	if(alphaParams.x > 0.5)\n"
"	{\n"
"		if(alphaParams.x < 1.5)\n"
"		{\n"
"			if(color.a < alphaParams.y)\n"
"				discard;\n"
"		}\n"
"		else\n"
"		{\n"
"			if(color.a >= alphaParams.y)\n"
"				discard;\n"
"		}\n"
"	}\n"
"	return color;\n"
"}\n";

static uint32 whiteSlot;

static bool32
compileShader(const char *entry, const char *target, ID3DBlob **blob)
{
	ID3DBlob *errors = nil;
	UINT flags = D3DCOMPILE_ENABLE_STRICTNESS;
#ifdef _DEBUG
	flags |= D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION;
#endif
	HRESULT hr = D3DCompile(im2dSource, strlen(im2dSource), "im2d.hlsl", nil, nil,
	                        entry, target, flags, 0, blob, &errors);
	if(FAILED(hr)){
		printf("d3d12: %s failed to compile: %s\n", entry,
		       errors ? (const char*)errors->GetBufferPointer() : "(no message)");
		if(errors)
			errors->Release();
		return 0;
	}
	if(errors)
		errors->Release();
	return 1;
}

bool32
createRootSignature(bool32 clamp, ID3D12RootSignature **out)
{
	// Three root parameters, shared by the 2D and the object pipelines: the 2D
	// constant block, the texture table, and the object block. A shader reads
	// the one it was written for and ignores the other.
	D3D12_ROOT_PARAMETER params[4];
	memset(params, 0, sizeof(params));

	params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	params[0].Constants.ShaderRegister = 0;
	params[0].Constants.RegisterSpace = 0;
	params[0].Constants.Num32BitValues = 20;
	params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

	D3D12_DESCRIPTOR_RANGE range;
	memset(&range, 0, sizeof(range));
	range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
	range.NumDescriptors = 1;
	range.BaseShaderRegister = 0;	// t0
	range.RegisterSpace = 0;
	range.OffsetInDescriptorsFromTableStart = 0;

	params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	params[1].DescriptorTable.NumDescriptorRanges = 1;
	params[1].DescriptorTable.pDescriptorRanges = &range;
	params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

	params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	params[2].Constants.ShaderRegister = 1;
	params[2].Constants.RegisterSpace = 0;
	params[2].Constants.Num32BitValues = 36;
	params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

	// b2: the object pipeline's light block - the atomic's matrices, the
	// world's ambient and the lights that reach it. Per atomic, from the frame's
	// constant ring; the 2D pipeline never reads it.
	params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
	params[3].Descriptor.ShaderRegister = 2;
	params[3].Descriptor.RegisterSpace = 0;
	params[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

	D3D12_STATIC_SAMPLER_DESC sampler;
	memset(&sampler, 0, sizeof(sampler));
	sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
	// The HUD draws sprites, which clamp at the edge; the world tiles its
	// textures, so the two pipelines get the sampler each one needs.
	sampler.AddressU = clamp ? D3D12_TEXTURE_ADDRESS_MODE_CLAMP
	                         : D3D12_TEXTURE_ADDRESS_MODE_WRAP;
	sampler.AddressV = sampler.AddressU;
	sampler.AddressW = sampler.AddressU;
	sampler.MipLODBias = 0.0f;
	sampler.MaxAnisotropy = 1;
	sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
	sampler.BorderColor = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK;
	sampler.MinLOD = 0.0f;
	sampler.MaxLOD = D3D12_FLOAT32_MAX;
	sampler.ShaderRegister = 0;
	sampler.RegisterSpace = 0;
	sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

	D3D12_ROOT_SIGNATURE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.NumParameters = 4;
	desc.pParameters = params;
	desc.NumStaticSamplers = 1;
	desc.pStaticSamplers = &sampler;
	desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;

	ID3DBlob *sig = nil, *errors = nil;
	HRESULT hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1,
	                                         &sig, &errors);
	if(FAILED(hr)){
		printf("d3d12: root signature serialization failed: %s\n",
		       errors ? (const char*)errors->GetBufferPointer() : "(no message)");
		if(errors)
			errors->Release();
		return 0;
	}
	hr = d12.dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(),
	                                  IID_PPV_ARGS(out));
	sig->Release();
	return SUCCEEDED(hr);
}

// The 2D path's pipeline is its state. Direct3D 12 bakes the blend factors and
// the depth test and write into the pipeline state, so the handful of
// combinations a frame asks for is a handful of states, keyed on exactly what
// the engine asked. Two of those combinations are not decoration.
//
// The radar's disc is cut by an Im2D draw with SRCBLEND ZERO, DESTBLEND ONE and
// the depth write on: no colour is written, the four corners get the near
// depth, and the map tiles drawn after it are tested against that. With no
// depth on this path the mask did nothing and the map bled out of the ring as a
// square. A wrong compare shows it too: less-or-equal keeps the ring and cuts
// the tiles (the mask is at NearScreenZ, the tiles at NearScreenZ + 0.0001f, the
// ring at NearScreenZ), a strict test cuts the ring as well, and no depth at all
// leaves the square.
//
// ZERO/SRC_COLOR is the multiply Neo's reflection compositing asks for.
struct Im2DKey
{
	uint32 topology;	// D3D12_PRIMITIVE_TOPOLOGY_TYPE
	uint32 srcBlend;
	uint32 dstBlend;
	uint32 zTest;
	uint32 zWrite;
	uint32 ldr;	// the display target, not the float scene target
};

enum { IM2D_PIPE_MAX = 48 };

static Im2DKey im2dKeys[IM2D_PIPE_MAX];
static ID3D12PipelineState *im2dPipes[IM2D_PIPE_MAX];
static uint32 im2dPipeCount;
static ID3DBlob *im2dVSBlob;
static ID3DBlob *im2dPSBlob;

// The engine's blend enum is mapped exactly as the Direct3D 9 backend maps it,
// entry for entry, because a value that means one thing there must mean the
// same thing here.
static D3D12_BLEND
blendFor(int32 blend)
{
	static const D3D12_BLEND map[] = {
		D3D12_BLEND_ZERO,	// actually invalid
		D3D12_BLEND_ZERO,
		D3D12_BLEND_ONE,
		D3D12_BLEND_SRC_COLOR,
		D3D12_BLEND_INV_SRC_COLOR,
		D3D12_BLEND_SRC_ALPHA,
		D3D12_BLEND_INV_SRC_ALPHA,
		D3D12_BLEND_DEST_ALPHA,
		D3D12_BLEND_INV_DEST_ALPHA,
		D3D12_BLEND_DEST_COLOR,
		D3D12_BLEND_INV_DEST_COLOR,
		D3D12_BLEND_SRC_ALPHA_SAT
	};
	if(blend < 0 || blend >= (int32)nelem(map))
		return D3D12_BLEND_SRC_ALPHA;
	return map[blend];
}

// The alpha slot accepts no colour-operating factor (CreateBlendState rejects
// SRC_COLOR, INV_SRC_COLOR, DEST_COLOR and INV_DEST_COLOR there), so a factor
// that is about colour is given its alpha counterpart. The 2D draws that use
// those are colour composites - Neo's multiply - where the alpha channel is not
// part of the picture.
static D3D12_BLEND
blendForAlpha(int32 blend)
{
	switch(blend){
	case BLENDSRCCOLOR: return D3D12_BLEND_SRC_ALPHA;
	case BLENDINVSRCCOLOR: return D3D12_BLEND_INV_SRC_ALPHA;
	case BLENDDESTCOLOR: return D3D12_BLEND_DEST_ALPHA;
	case BLENDINVDESTCOLOR: return D3D12_BLEND_INV_DEST_ALPHA;
	}
	return blendFor(blend);
}

static D3D12_PRIMITIVE_TOPOLOGY_TYPE
topologyTypeFor(D3D12_PRIMITIVE_TOPOLOGY topology)
{
	switch(topology){
	case D3D_PRIMITIVE_TOPOLOGY_LINELIST:
	case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP:
		return D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
	case D3D_PRIMITIVE_TOPOLOGY_POINTLIST:
		return D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
	default:
		return D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	}
}

static bool32
createPipelineFor(const Im2DKey *key)
{
	if(im2dVSBlob == nil || im2dPSBlob == nil)
		return 0;

	D3D12_INPUT_ELEMENT_DESC layout[3] = {
		{ "POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0,
		  (UINT)offsetof(Im2DVertex, x), D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "COLOR", 0, DXGI_FORMAT_B8G8R8A8_UNORM, 0,
		  (UINT)offsetof(Im2DVertex, color), D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0,
		  (UINT)offsetof(Im2DVertex, u), D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
	};

	D3D12_GRAPHICS_PIPELINE_STATE_DESC pso;
	memset(&pso, 0, sizeof(pso));
	pso.pRootSignature = d12.im2dRoot;
	pso.VS.pShaderBytecode = im2dVSBlob->GetBufferPointer();
	pso.VS.BytecodeLength = im2dVSBlob->GetBufferSize();
	pso.PS.pShaderBytecode = im2dPSBlob->GetBufferPointer();
	pso.PS.BytecodeLength = im2dPSBlob->GetBufferSize();
	pso.InputLayout.pInputElementDescs = layout;
	pso.InputLayout.NumElements = 3;
	pso.PrimitiveTopologyType =
		(D3D12_PRIMITIVE_TOPOLOGY_TYPE)key->topology;

	pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	pso.RasterizerState.FrontCounterClockwise = FALSE;
	pso.RasterizerState.DepthBias = D3D12_DEFAULT_DEPTH_BIAS;
	pso.RasterizerState.DepthBiasClamp = D3D12_DEFAULT_DEPTH_BIAS_CLAMP;
	pso.RasterizerState.SlopeScaledDepthBias = D3D12_DEFAULT_SLOPE_SCALED_DEPTH_BIAS;
	pso.RasterizerState.DepthClipEnable = TRUE;
	pso.RasterizerState.MultisampleEnable = FALSE;
	pso.RasterizerState.AntialiasedLineEnable = FALSE;

	D3D12_BLEND src = blendFor((int32)key->srcBlend);
	D3D12_BLEND dst = blendFor((int32)key->dstBlend);
	pso.BlendState.RenderTarget[0].BlendEnable = TRUE;
	pso.BlendState.RenderTarget[0].LogicOpEnable = FALSE;
	pso.BlendState.RenderTarget[0].SrcBlend = src;
	pso.BlendState.RenderTarget[0].DestBlend = dst;
	pso.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
	// Alpha follows the colour pair, as it does on Direct3D 9 where one pair
	// drives both unless separate alpha blending is asked for. ZERO/ONE is
	// therefore "no colour and no alpha", which is what makes the radar's mask
	// a depth-only draw.
	pso.BlendState.RenderTarget[0].SrcBlendAlpha =
		blendForAlpha((int32)key->srcBlend);
	pso.BlendState.RenderTarget[0].DestBlendAlpha =
		blendForAlpha((int32)key->dstBlend);
	pso.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
	pso.BlendState.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_NOOP;
	pso.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;

	// A depth write needs the test enabled, which is what Direct3D 9 does too:
	// its device switches ZENABLE on and the function to ALWAYS when a caller
	// asks to write depth without testing. The test is less-or-equal, as there.
	pso.DepthStencilState.DepthEnable = (key->zTest || key->zWrite) ? TRUE : FALSE;
	pso.DepthStencilState.DepthWriteMask = key->zWrite ?
		D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
	pso.DepthStencilState.DepthFunc = key->zTest ?
		D3D12_COMPARISON_FUNC_LESS_EQUAL : D3D12_COMPARISON_FUNC_ALWAYS;
	pso.DepthStencilState.StencilEnable = FALSE;

	pso.SampleMask = UINT_MAX;
	pso.NumRenderTargets = 1;
	// The 2D path draws into the float scene target until the resolve and onto
	// the display target after it (the HUD is drawn after the resolve), so the
	// format is part of the key.
	pso.RTVFormats[0] = key->ldr ? DXGI_FORMAT_B8G8R8A8_UNORM :
	                               DXGI_FORMAT_R16G16B16A16_FLOAT;
	pso.DSVFormat = DXGI_FORMAT_D32_FLOAT;
	pso.SampleDesc.Count = 1;

	ID3D12PipelineState *pipeline = nil;
	HRESULT hr = d12.dev->CreateGraphicsPipelineState(&pso,
	                                                  IID_PPV_ARGS(&pipeline));
	if(FAILED(hr)){
		printf("d3d12: im2d pipeline failed: 0x%08x "
		       "(topology %u blend %u/%u ztest %u zwrite %u ldr %u)\n",
		       (unsigned)hr, key->topology, key->srcBlend, key->dstBlend,
		       key->zTest, key->zWrite, key->ldr);
		return 0;
	}
	im2dKeys[im2dPipeCount] = *key;
	im2dPipes[im2dPipeCount] = pipeline;
	im2dPipeCount++;
	// One line per state the engine actually asks for, so "the radar is square"
	// is answered by which pipeline the mask draw got.
	printf("d3d12 im2d: pipeline topology %u blend %u/%u ztest %u zwrite %u "
	       "target %s\n", key->topology, key->srcBlend, key->dstBlend,
	       key->zTest, key->zWrite, key->ldr ? "display" : "scene");
	return 1;
}

static ID3D12PipelineState*
pipelineFor(D3D_PRIMITIVE_TOPOLOGY topology, int32 srcBlend, int32 dstBlend,
            bool32 zTest, bool32 zWrite, bool32 ldr)
{
	Im2DKey key;
	memset(&key, 0, sizeof(key));
	key.topology = (uint32)topologyTypeFor(topology);
	key.srcBlend = (uint32)srcBlend;
	key.dstBlend = (uint32)dstBlend;
	key.zTest = zTest ? 1 : 0;
	key.zWrite = zWrite ? 1 : 0;
	key.ldr = ldr ? 1 : 0;

	for(uint32 i = 0; i < im2dPipeCount; i++)
		if(im2dKeys[i].topology == key.topology &&
		   im2dKeys[i].srcBlend == key.srcBlend &&
		   im2dKeys[i].dstBlend == key.dstBlend &&
		   im2dKeys[i].zTest == key.zTest &&
		   im2dKeys[i].zWrite == key.zWrite &&
		   im2dKeys[i].ldr == key.ldr)
			return im2dPipes[i];

	if(im2dPipeCount >= IM2D_PIPE_MAX){
		static bool32 said;
		if(!said){
			said = 1;
			printf("d3d12: the 2D pipeline cache is full (%d)\n",
			       IM2D_PIPE_MAX);
		}
		return nil;
	}
	if(!createPipelineFor(&key))
		return nil;
	return im2dPipes[im2dPipeCount-1];
}

ID3D12Resource*
createUploadRing(uint64 size, uint8 **mapped)
{
	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_UPLOAD;

	D3D12_RESOURCE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	desc.Width = size;
	desc.Height = 1;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

	ID3D12Resource *res = nil;
	HRESULT hr = d12.dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
	                                           D3D12_RESOURCE_STATE_GENERIC_READ, nil,
	                                           IID_PPV_ARGS(&res));
	if(FAILED(hr)){
		FILE *f = fopen("d3d12-device.txt", "a");
		if(f){
			fprintf(f, "createUploadRing %llu bytes failed: 0x%08x reason 0x%08x\n",
			        (unsigned long long)size, (unsigned)hr,
			        (unsigned)d12.dev->GetDeviceRemovedReason());
			fclose(f);
		}
		return nil;
	}
	if(FAILED(res->Map(0, nil, (void**)mapped))){
		FILE *f = fopen("d3d12-device.txt", "a");
		if(f){
			fprintf(f, "createUploadRing %llu bytes map failed\n",
			        (unsigned long long)size);
			fclose(f);
		}
	}
	return res;
}

// Copies vertex data into the frame's ring and returns where it landed. One
// ring serves Im2D, Im3D and the object pipeline.
//
// Each in-flight frame writes its own region of the ring. There are two frames
// in flight and everything a frame records holds an offset into this ring, so a
// single region beginning again at zero would put this frame's vertices - a
// skinned ped's deformed ones above all - under the previous frame's draws,
// which still hold their offsets and are still executing. That is a picture
// whose models jump between frames, and it is invisible in a still world: a
// static geometry writes the same bytes to the same offsets every frame, so
// only something that changes shows it. The region for this frame is free
// because beginFrameFor waited for this backbuffer slot's fence.
void
uploadVerticesRing(const void *vertices, int32 numVertices, uint32 stride,
                   uint32 *offset)
{
	uint64 bytes = (uint64)numVertices*stride;
	bytes = (bytes + 15) & ~15ULL;
	uint64 capacity = VERTEX_RING_SIZE / NUM_BUFFERS;
	uint64 base = (uint64)d12.backbufferIndex * capacity;
	if(d12.vertexUsed + bytes > capacity){
		// Wrapping inside a frame would put a draw's own vertices under a draw
		// recorded earlier in the same list, so this is said once and the
		// region is reused from its start rather than pretending it is fine.
		static bool32 said;
		if(!said){
			said = 1;
			printf("d3d12: a frame's vertex region is full (%llu bytes); "
			       "its vertices are reused\n",
			       (unsigned long long)capacity);
		}
		d12.vertexUsed = 0;
		d12.ringWraps++;
	}
	*offset = (uint32)(base + d12.vertexUsed);
	if(d12.frameOpen && d12.vertexPtr){
		memcpy(d12.vertexPtr + *offset, vertices, (size_t)numVertices*stride);
		d12.vertexUsed += bytes;
		if(d12.vertexUsed > d12.vertexPeak)
			d12.vertexPeak = d12.vertexUsed;
	}
}

// A block of the frame's constant ring: 256-byte aligned, as a constant buffer
// view requires. It is split per in-flight frame for the same reason the vertex
// ring is: the other slot's draws are still reading their own constants while
// this frame is recorded, and sharing one region made an object jump with the
// next frame's transform.
bool32
allocConstants(uint32 size, void **cpu, D3D12_GPU_VIRTUAL_ADDRESS *gpu)
{
	uint64 bytes = (uint64)((size + 255) & ~255u);
	uint64 capacity = CONST_RING_SIZE / NUM_BUFFERS;
	uint64 base = (uint64)d12.backbufferIndex * capacity;
	if(d12.constUsed + bytes > capacity){
		static bool32 said;
		if(!said){
			said = 1;
			printf("d3d12: a frame's constant region is full (%llu bytes); "
			       "its blocks are reused\n",
			       (unsigned long long)capacity);
		}
		d12.constUsed = 0;
	}
	if(!d12.frameOpen || d12.constPtr == nil)
		return 0;
	*cpu = d12.constPtr + base + d12.constUsed;
	*gpu = d12.constRing->GetGPUVirtualAddress() + base + d12.constUsed;
	d12.constUsed += bytes;
	return 1;
}

static bool32
createWhiteTexture(void)
{
	if(d12.whiteTexture)
		return 1;

	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;

	D3D12_RESOURCE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	desc.Width = 1;
	desc.Height = 1;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

	ID3D12Resource *tex = nil;
	if(FAILED(d12.dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
	                                           D3D12_RESOURCE_STATE_COPY_DEST, nil,
	                                           IID_PPV_ARGS(&tex))))
		return 0;

	RasterExt tmp;
	memset(&tmp, 0, sizeof(tmp));
	tmp.texture = tex;
	tmp.numLevels = 1;
	tmp.bpp = 4;
	tmp.dxgiFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
	tmp.resourceState = (int32)D3D12_RESOURCE_STATE_COPY_DEST;
	uint8 white[4] = { 255, 255, 255, 255 };
	if(!uploadTexture(&tmp, 0, white, 4)){
		tex->Release();
		return 0;
	}
	waitForUploads();

	d12.whiteTexture = tex;
	whiteSlot = allocSrvSlot();

	D3D12_SHADER_RESOURCE_VIEW_DESC srv;
	memset(&srv, 0, sizeof(srv));
	srv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
	srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	srv.Texture2D.MostDetailedMip = 0;
	srv.Texture2D.MipLevels = 1;
	d12.dev->CreateShaderResourceView(tex, &srv, srvCpu(whiteSlot));
	return 1;
}

uint32
whiteSrvSlot(void)
{
	if(whiteSlot == 0xFFFFFFFF)
		createWhiteTexture();
	return whiteSlot != 0xFFFFFFFF ? whiteSlot : 0;
}

// The white texture itself, for a root descriptor: a root SRV carries a GPU
// address, not a descriptor slot.
ID3D12Resource *
whiteTextureResource(void)
{
	if(whiteSlot == 0xFFFFFFFF)
		createWhiteTexture();
	return d12.whiteTexture;
}

bool32
im2dOpen(void)
{
	if(!d12.real)
		return 1;	// the counted path has nothing to create
	if(!createRootSignature(1, &d12.im2dRoot))
		return 0;
	if(!compileShader("VSMain", "vs_5_1", &im2dVSBlob))
		return 0;
	if(!compileShader("PSMain", "ps_5_1", &im2dPSBlob)){
		im2dVSBlob->Release();
		im2dVSBlob = nil;
		return 0;
	}
	im2dPipeCount = 0;
	// The states a frame actually asks for, built here so the first radar or the
	// first faded sprite does not compile a pipeline mid-frame: replace
	// (ONE/ZERO), source alpha over inverse, additive, the depth-tested variant
	// the radar's tiles use, the radar's depth-only mask (ZERO/ONE, no test but
	// the write on) and the multiply Neo's reflection mask asks for
	// (ZERO/SRC_COLOR) - each for the three topology classes.
	static const int32 states[][4] = {
		{ BLENDONE, BLENDZERO, 0, 0 },
		{ BLENDSRCALPHA, BLENDINVSRCALPHA, 0, 0 },
		{ BLENDONE, BLENDONE, 0, 0 },
		{ BLENDSRCALPHA, BLENDINVSRCALPHA, 1, 0 },
		{ BLENDZERO, BLENDONE, 0, 1 },
		{ BLENDZERO, BLENDSRCCOLOR, 0, 0 },
	};
	static const D3D_PRIMITIVE_TOPOLOGY topologies[3] = {
		D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
		D3D_PRIMITIVE_TOPOLOGY_LINELIST,
		D3D_PRIMITIVE_TOPOLOGY_POINTLIST,
	};
	// Both targets: the float scene target before the resolve and the display
	// target after it, because the HUD is drawn after the resolve.
	for(uint32 ldr = 0; ldr < 2; ldr++)
		for(uint32 t = 0; t < nelem(topologies); t++)
			for(uint32 s = 0; s < nelem(states); s++)
				if(pipelineFor(topologies[t], states[s][0],
				               states[s][1], states[s][2], states[s][3],
				               ldr) == nil)
					return 0;
	d12.im2dReady = 1;
	d12.vertexRing = createUploadRing(VERTEX_RING_SIZE, &d12.vertexPtr);
	if(d12.vertexRing == nil)
		return 0;
	d12.constRing = createUploadRing(CONST_RING_SIZE, &d12.constPtr);
	if(d12.constRing == nil)
		return 0;
	// The white texture is created on the first draw that needs it, not here:
	// DEVICEINIT runs before the driver plugins are constructed, and that is
	// where the raster entry points come from.
	whiteSlot = 0xFFFFFFFF;
	return 1;
}

void
im2dClose(void)
{
	if(d12.vertexRing){ d12.vertexRing->Release(); d12.vertexRing = nil; }
	if(d12.constRing){ d12.constRing->Release(); d12.constRing = nil; }
	if(d12.whiteTexture){ d12.whiteTexture->Release(); d12.whiteTexture = nil; }
	for(uint32 i = 0; i < im2dPipeCount; i++){
		if(im2dPipes[i]){
			im2dPipes[i]->Release();
			im2dPipes[i] = nil;
		}
	}
	im2dPipeCount = 0;
	d12.im2dReady = 0;
	if(im2dVSBlob){ im2dVSBlob->Release(); im2dVSBlob = nil; }
	if(im2dPSBlob){ im2dPSBlob->Release(); im2dPSBlob = nil; }
	if(d12.im2dRoot){ d12.im2dRoot->Release(); d12.im2dRoot = nil; }
}

static D3D12_PRIMITIVE_TOPOLOGY
topologyFor(PrimitiveType type, bool32 indexed)
{
	switch(type){
	case PRIMTYPELINELIST: return D3D_PRIMITIVE_TOPOLOGY_LINELIST;
	case PRIMTYPEPOLYLINE: return D3D_PRIMITIVE_TOPOLOGY_LINESTRIP;
	case PRIMTYPETRILIST: return D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
	case PRIMTYPETRISTRIP: return D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
	case PRIMTYPETRIFAN: return D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;	// expanded below
	case PRIMTYPEPOINTLIST: return D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
	}
	(void)indexed;
	return D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
}

static void
setConstants(void)
{
	Camera *cam = (Camera*)engine->currentCamera;
	float32 w = 640.0f, h = 480.0f;
	if(cam && cam->frameBuffer && cam->frameBuffer->width > 0 &&
	   cam->frameBuffer->height > 0){
		w = (float32)cam->frameBuffer->width;
		h = (float32)cam->frameBuffer->height;
	}

	float c[20];
	c[0] = 2.0f/w;
	c[1] = -2.0f/h;
	c[2] = -1.0f;
	c[3] = 1.0f;

	RGBA fog = stateCache.fogColor;
	c[4] = fog.red/255.0f;
	c[5] = fog.green/255.0f;
	c[6] = fog.blue/255.0f;
	c[7] = 1.0f;

	float32 fogStart = 0.0f;
	float32 fogEnd = 0.0f;
	if(cam){
		fogStart = cam->fogPlane;
		fogEnd = cam->farPlane;
	}
	float32 range = 0.0f;
	if(fogStart != fogEnd)
		range = 1.0f/(fogStart - fogEnd);
	c[8] = fogStart;
	c[9] = fogEnd;
	c[10] = range;
	c[11] = stateCache.fogEnable ? 0.0f : 1.0f;

	c[12] = (float32)stateCache.alphaTestFunc;
	c[13] = (float32)stateCache.alphaTestRef/255.0f;
	c[14] = 0.0f;
	c[15] = 0.0f;

	Raster *tex = stateCache.texture;
	c[16] = tex ? 1.0f : 0.0f;
	c[17] = 0.0f;
	c[18] = 0.0f;
	c[19] = 0.0f;

	d12.list->SetGraphicsRoot32BitConstants(0, 20, c, 0);
}

static uint32
uploadVertices(const Im2DVertex *vertices, int32 numVertices)
{
	uint32 offset = 0;
	uploadVerticesRing(vertices, numVertices, sizeof(Im2DVertex), &offset);
	return offset;
}

// Direct3D 12 has no triangle fan topology, so a fan is expanded into the
// triangle list it stands for. Nothing in the phase 1 path uses it, but a
// silent wrong picture is worse than the copy.
static int32
expandFan(const Im2DVertex *vertices, int32 numVertices, Im2DVertex *out, int32 outMax)
{
	if(numVertices < 3)
		return 0;
	int32 n = 0;
	for(int32 i = 1; i < numVertices-1 && n+3 <= outMax; i++){
		out[n++] = vertices[0];
		out[n++] = vertices[i];
		out[n++] = vertices[i+1];
	}
	return n;
}

void
im2dDraw(PrimitiveType primType, const void *vertices, int32 numVertices,
         const uint16 *indices, int32 numIndices)
{
	if(!d12.real || vertices == nil || numVertices <= 0)
		return;
	if(!d12.im2dReady || im2dPipeCount == 0)
		return;
	if(!d12.frameOpen)
		beginFrame();
	if(!d12.frameOpen)
		return;

	// Indexed draws are resolved into a plain vertex list here rather than
	// through an index buffer. The 2D path draws a handful of vertices per
	// call, and one vertex stream is one less thing that can be mis-set.
	static Im2DVertex expandbuf[(MAX_IM2D_VERTICES-2)*3];
	if(indices && numIndices > 0){
		if(numIndices > (int32)nelem(expandbuf))
			return;
		const Im2DVertex *src = (const Im2DVertex*)vertices;
		for(int32 i = 0; i < numIndices; i++)
			expandbuf[i] = src[indices[i]];
		vertices = expandbuf;
		numVertices = numIndices;
		indices = nil;
		numIndices = 0;
	}
	if(primType == PRIMTYPETRIFAN){
		numVertices = expandFan((const Im2DVertex*)vertices, numVertices, expandbuf,
		                        nelem(expandbuf));
		vertices = expandbuf;
		if(numVertices < 3)
			return;
	}
	if(numVertices > MAX_IM2D_VERTICES){
		// A single call larger than the ring would be a silent overwrite.
		return;
	}

	// Upload first: the ring may have to flush and start a new list, and a new
	// list has no pipeline state bound.
	uint32 offset = uploadVertices((const Im2DVertex*)vertices, numVertices);
	if(!d12.frameOpen)
		return;

	// The pipeline is the engine's actual state, not a choice between two
	// blends: the radar's mask (ZERO/ONE, depth write, no test) and the tiles
	// drawn against it (depth test on) are two of the combinations this needs.
	D3D_PRIMITIVE_TOPOLOGY topo = topologyFor(primType, 0);
	// After the resolve the frame's target is the display buffer; before it the
	// float scene target. The formats differ, so it is part of the key.
	bool32 ldr = d12.sceneRTV.ptr == d12.currentRTV.ptr;
	ID3D12PipelineState *pso = pipelineFor(topo, stateCache.srcBlend,
	                                       stateCache.destBlend,
	                                       stateCache.zTest != 0,
	                                       stateCache.zWrite != 0, ldr);
	if(pso == nil)
		return;
	d12.list->SetPipelineState(pso);
	d12.list->SetGraphicsRootSignature(d12.im2dRoot);
	setConstants();

	uint32 srv = whiteSlot;
	if(srv == 0xFFFFFFFF){
		if(!createWhiteTexture())
			return;
		srv = whiteSlot;
	}
	Raster *tex = stateCache.texture;
	if(tex && tex->type != Raster::CAMERA){
		RasterExt *ext = getRasterExt(tex);
		if(ext && ext->srv != 0xFFFFFFFF)
			srv = ext->srv;
	}
	d12.list->SetGraphicsRootDescriptorTable(1, srvGpu(srv));

	D3D12_VERTEX_BUFFER_VIEW vb;
	vb.BufferLocation = d12.vertexRing->GetGPUVirtualAddress() + offset;
	vb.SizeInBytes = numVertices*sizeof(Im2DVertex);
	vb.StrideInBytes = sizeof(Im2DVertex);
	d12.list->IASetVertexBuffers(0, 1, &vb);
	d12.list->IASetPrimitiveTopology(topo);

	int32 count = numVertices;
	switch(primType){
	case PRIMTYPEPOINTLIST: count = numVertices; break;
	case PRIMTYPELINELIST: count = numVertices/2*2; break;
	case PRIMTYPEPOLYLINE: count = numVertices; break;
	case PRIMTYPETRILIST: count = numVertices/3*3; break;
	case PRIMTYPETRISTRIP: count = numVertices; break;
	default: count = numVertices/3*3; break;
	}
	d12.list->DrawInstanced(count, 1, 0, 0);
}

}
}
#endif	// RW_D3D12
