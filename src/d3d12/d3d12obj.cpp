// The object side of the backend: Im3D and the default geometry pipeline.
//
// Both draw through one vertex layout, and it is the Direct3D 9 one: an Im3D
// vertex is a float3 position, a float3 normal, a packed colour and a float2
// texture coordinate, 36 bytes. The map's geometry is converted into exactly
// that at instance time, so a batch costs one draw and no per-frame conversion.
//
// The vertex shader takes a combined world*view*proj matrix in root constants
// and multiplies it the way the Direct3D 9 shader does (mul(matrix, vector),
// with the matrix uploaded row-major and read column-major, which is the same
// product). The pixel shader is vertex colour times texture, with the same fog
// the Direct3D 9 default shader applies and an alpha test, because the map has
// cut-outs. Lighting is not here yet: surfaces are their prelight and their
// texture, which is what "position + colour" means in this phase.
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
#include "../rwanim.h"
#include "../rwplugins.h"

#include "rwd3d12.h"

#ifdef RW_D3D12

#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>

#include "d3d12impl.h"

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace d3d12 {

uint64 drawCalls;
uint64 drawnTriangles;

enum { MAX_IM3D_VERTICES = 10000 };

static const char *objSource =
"cbuffer Object : register(b1)\n"
"{\n"
"	float4x4 transform;	// world * view * proj, row-major floats\n"
"	float4 matColour;\n"
"	float4 alphaParams;	// alpha func, ref, use texture, 0\n"
"	float4 fogColor;\n"
"	float4 fogData;		// start, end, range, disable\n"
"	float4 surface;		// ambient, specular, diffuse, 0\n"
"};\n"
"\n"
"// The light record the Direct3D 9 and GL3 shaders share: colour and radius,\n"
"// position and -cos(angle), direction and falloff clamp. Only the directional\n"
"// entries are filled here so far; the layout is theirs so that points and\n"
"// spots are a fill, not a rewrite.\n"
"struct LightVS\n"
"{\n"
"	float4 color;\n"
"	float4 position;\n"
"	float4 direction;\n"
"};\n"
"\n"
"cbuffer Lights : register(b2)\n"
"{\n"
"	float4x4 world;\n"
"	float4x4 normalMat;\n"
"	float4 ambient;\n"
"	float4 lightCounts;	// x: directionals\n"
"	LightVS lights[8];\n"
"};\n"
"\n"
"struct VSIn\n"
"{\n"
"	float3 pos : POSITION;\n"
"	float3 normal : NORMAL;\n"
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
"VSOut VSMain(VSIn i)\n"
"{\n"
"	VSOut o;\n"
"	float4 p = mul(transform, float4(i.pos, 1.0));\n"
"	o.pos = p;\n"
"\n"
"	// The Direct3D 9 default vertex shader, term for term: the prelight, the\n"
"	// ambient scaled by the surface's ambient, then each directional light's\n"
"	// N.L scaled by the surface's diffuse, clamped before the material colour.\n"
"	float3 N = normalize(mul(normalMat, float4(i.normal, 0.0)).xyz);\n"
"	float3 c = i.color.rgb + ambient.rgb*surface.x;\n"
"	[loop] for(int l = 0; l < (int)lightCounts.x; l++)\n"
"		c += max(0.0, dot(N, -lights[l].direction.xyz))*\n"
"		     lights[l].color.rgb*surface.y;\n"
"	o.color = float4(saturate(c)*matColour.rgb, i.color.a*matColour.a);\n"
"\n"
"	o.uv = i.uv;\n"
"	o.fog = clamp((p.w - fogData.y) * fogData.z, fogData.w, 1.0);\n"
"	return o;\n"
"}\n"
"\n"
"Texture2D tex0 : register(t0);\n"
"SamplerState samp0 : register(s0);\n"
"\n"
"float4 PSMain(VSOut i) : SV_Target\n"
"{\n"
"	float4 c = i.color;\n"
"	if(alphaParams.z > 0.5)\n"
"		c *= tex0.Sample(samp0, i.uv);\n"
"	c.rgb = lerp(fogColor.rgb, c.rgb, i.fog);\n"
"	if(alphaParams.x > 0.5)\n"
"	{\n"
"		if(alphaParams.x < 1.5)\n"
"		{\n"
"			if(c.a < alphaParams.y)\n"
"				discard;\n"
"		}\n"
"		else\n"
"		{\n"
"			if(c.a >= alphaParams.y)\n"
"				discard;\n"
"		}\n"
"	}\n"
"	return c;\n"
"}\n";

static bool32
compileShader(const char *entry, const char *target, ID3DBlob **blob)
{
	ID3DBlob *errors = nil;
	UINT flags = D3DCOMPILE_ENABLE_STRICTNESS;
#ifdef _DEBUG
	flags |= D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION;
#endif
	HRESULT hr = D3DCompile(objSource, strlen(objSource), "object.hlsl", nil, nil,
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

// --- pipeline ------------------------------------------------------------

static bool32
createObjectPipeline(void)
{
	if(!createRootSignature(0, &d12.objRoot))
		return 0;

	ID3DBlob *vs = nil, *ps = nil;
	if(!compileShader("VSMain", "vs_5_1", &vs))
		return 0;
	if(!compileShader("PSMain", "ps_5_1", &ps)){
		vs->Release();
		return 0;
	}

	D3D12_INPUT_ELEMENT_DESC layout[4] = {
		{ "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0,
		  (UINT)offsetof(Im3DVertex, position), D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0,
		  (UINT)offsetof(Im3DVertex, normal), D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "COLOR", 0, DXGI_FORMAT_B8G8R8A8_UNORM, 0,
		  (UINT)offsetof(Im3DVertex, color), D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
		{ "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0,
		  (UINT)offsetof(Im3DVertex, u), D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
	};

	// One pipeline state per topology group and per blend/depth-write class. A
	// state names the group it draws, and Im3D asks for lines and points as
	// well as triangles; a single triangle state used for a line batch is a
	// validation error and nothing on screen. The blend classes are the corona
	// state's (one over one, no depth write) and the world's (source alpha over
	// inverse, writing depth): the state cache says which a draw is.
	struct { D3D12_PRIMITIVE_TOPOLOGY_TYPE type; bool32 additive;
	         bool32 depthWrite; ID3D12PipelineState **out; } states[] = {
		{ D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, 0, 1, &d12.objPSO },
		{ D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, 0, 1, &d12.objPSOLine },
		{ D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, 0, 1, &d12.objPSOPoint },
		{ D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, 0, 0, &d12.objPSONoZ },
		{ D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, 0, 0, &d12.objPSOLineNoZ },
		{ D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, 0, 0, &d12.objPSOPointNoZ },
		{ D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, 1, 1, &d12.objPSOAdd },
		{ D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, 1, 1, &d12.objPSOLineAdd },
		{ D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, 1, 1, &d12.objPSOPointAdd },
		{ D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, 1, 0, &d12.objPSOAddNoZ },
		{ D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, 1, 0, &d12.objPSOLineAddNoZ },
		{ D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, 1, 0, &d12.objPSOPointAddNoZ },
	};

	for(int i = 0; i < (int)nelem(states); i++){
		D3D12_GRAPHICS_PIPELINE_STATE_DESC pso;
		memset(&pso, 0, sizeof(pso));
		pso.pRootSignature = d12.objRoot;
		pso.VS.pShaderBytecode = vs->GetBufferPointer();
		pso.VS.BytecodeLength = vs->GetBufferSize();
		pso.PS.pShaderBytecode = ps->GetBufferPointer();
		pso.PS.BytecodeLength = ps->GetBufferSize();
		pso.InputLayout.pInputElementDescs = layout;
		pso.InputLayout.NumElements = 4;
		pso.PrimitiveTopologyType = states[i].type;

		pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
		// The map's winding is the Direct3D 9 one, and the matrices are the
		// same, so back face culling would be right; it is left off for now
		// because a wrong winding would silently delete half a street.
		pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
		pso.RasterizerState.FrontCounterClockwise = FALSE;
		pso.RasterizerState.DepthBias = D3D12_DEFAULT_DEPTH_BIAS;
		pso.RasterizerState.DepthBiasClamp = D3D12_DEFAULT_DEPTH_BIAS_CLAMP;
		pso.RasterizerState.SlopeScaledDepthBias = D3D12_DEFAULT_SLOPE_SCALED_DEPTH_BIAS;
		pso.RasterizerState.DepthClipEnable = TRUE;
		pso.RasterizerState.MultisampleEnable = FALSE;
		pso.RasterizerState.AntialiasedLineEnable = FALSE;

		pso.BlendState.RenderTarget[0].BlendEnable = TRUE;
		if(states[i].additive){
			pso.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
			pso.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_ONE;
			pso.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
			pso.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ONE;
		}else{
			pso.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
			pso.BlendState.RenderTarget[0].DestBlend =
				D3D12_BLEND_INV_SRC_ALPHA;
			pso.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
			pso.BlendState.RenderTarget[0].DestBlendAlpha =
				D3D12_BLEND_INV_SRC_ALPHA;
		}
		pso.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
		pso.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
		pso.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;

		pso.DepthStencilState.DepthEnable = TRUE;
		pso.DepthStencilState.DepthWriteMask = states[i].depthWrite
			? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
		pso.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
		pso.DepthStencilState.StencilEnable = FALSE;

		pso.SampleMask = UINT_MAX;
		pso.NumRenderTargets = 1;
		pso.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
		pso.DSVFormat = DXGI_FORMAT_D32_FLOAT;
		pso.SampleDesc.Count = 1;

		HRESULT hr = d12.dev->CreateGraphicsPipelineState(&pso, IID_PPV_ARGS(states[i].out));
		if(FAILED(hr)){
			printf("d3d12: object pipeline creation failed: 0x%08x\n", (unsigned)hr);
			vs->Release();
			ps->Release();
			return 0;
		}
	}
	vs->Release();
	ps->Release();
	return 1;
}

// --- state and draws -----------------------------------------------------

struct ObjectConstants
{
	float transform[16];
	float matColour[4];
	float alphaParams[4];
	float fogColor[4];
	float fogData[4];
	float surface[4];
};

// The per-atomic light block: the atomic's matrices, the world's ambient, and
// the directional lights that reach it. Matches `cbuffer Lights` exactly.
struct LightVS
{
	float color[4];
	float position[4];
	float direction[4];
};

struct LightBlock
{
	float world[16];
	float normal[16];
	float ambient[4];
	float counts[4];
	LightVS lights[8];
};

// A permanent, always valid block. The object shader reads the light buffer for
// every draw, including the Im3D ones that happen before a frame is open, and a
// constant buffer view at a zero address is a fault on the GPU, not a blank
// pixel. This one is uploaded once and holds identity matrices, black ambient
// and no lights, which lights nothing and leaves the frame as it was.
static ID3D12Resource *lightFallback;
static D3D12_GPU_VIRTUAL_ADDRESS lightFallbackGpu;

static bool32
createLightFallback(void)
{
	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_UPLOAD;
	D3D12_RESOURCE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	desc.Width = sizeof(LightBlock) > 256 ? sizeof(LightBlock) : 256;
	desc.Height = 1;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	if(FAILED(d12.dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE,
	                                           &desc,
	                                           D3D12_RESOURCE_STATE_GENERIC_READ,
	                                           nil,
	                                           IID_PPV_ARGS(&lightFallback))))
		return 0;

	void *p;
	if(FAILED(lightFallback->Map(0, nil, &p)))
		return 0;
	memset(p, 0, (size_t)desc.Width);
	float *f = (float*)p;
	f[0] = 1.0f; f[5] = 1.0f; f[10] = 1.0f; f[15] = 1.0f;	// world
	f[16] = 1.0f; f[21] = 1.0f; f[26] = 1.0f; f[31] = 1.0f;	// normal
	f[32] = 0.0f; f[33] = 0.0f; f[34] = 0.0f; f[35] = 1.0f;	// ambient
	// f[36..39] stays zero: no lights, so the shader adds nothing.
	lightFallback->Unmap(0, nil);
	lightFallbackGpu = lightFallback->GetGPUVirtualAddress();
	return 1;
}

static D3D12_GPU_VIRTUAL_ADDRESS
uploadLightBlock(const RawMatrix *world, const RGBAf *ambient,
                 Light **directionals, int32 numDirectionals)
{
	void *cpu;
	D3D12_GPU_VIRTUAL_ADDRESS gpu;
	if(!allocConstants(sizeof(LightBlock), &cpu, &gpu))
		return 0;
	LightBlock *b = (LightBlock*)cpu;
	memcpy(b->world, world, sizeof(b->world));
	// The Direct3D 9 shader lights with the world matrix itself: for a rotation
	// and a uniform scale that is the right normal matrix once normalised, and
	// it is what the other two backends feed their shaders.
	memcpy(b->normal, world, sizeof(b->world));
	b->ambient[0] = ambient->red;
	b->ambient[1] = ambient->green;
	b->ambient[2] = ambient->blue;
	b->ambient[3] = 1.0f;
	b->counts[0] = (float)numDirectionals;
	b->counts[1] = 0.0f;
	b->counts[2] = 0.0f;
	b->counts[3] = 0.0f;

	for(int32 i = 0; i < numDirectionals && i < 8; i++){
		Light *l = directionals[i];
		b->lights[i].color[0] = l->color.red;
		b->lights[i].color[1] = l->color.green;
		b->lights[i].color[2] = l->color.blue;
		b->lights[i].color[3] = 0.0f;
		b->lights[i].position[0] = 0.0f;
		b->lights[i].position[1] = 0.0f;
		b->lights[i].position[2] = 0.0f;
		b->lights[i].position[3] = 1.0f;
		V3d at = l->getFrame()->getLTM()->at;
		b->lights[i].direction[0] = at.x;
		b->lights[i].direction[1] = at.y;
		b->lights[i].direction[2] = at.z;
		b->lights[i].direction[3] = 0.0f;
	}
	return gpu;
}

static void
fillConstants(ObjectConstants *c, const float *combined, RGBA colour,
              bool32 textured, const SurfaceProperties *props)
{
	memcpy(c->transform, combined, sizeof(c->transform));

	c->matColour[0] = colour.red/255.0f;
	c->matColour[1] = colour.green/255.0f;
	c->matColour[2] = colour.blue/255.0f;
	c->matColour[3] = colour.alpha/255.0f;

	c->alphaParams[0] = (float)stateCache.alphaTestFunc;
	c->alphaParams[1] = stateCache.alphaTestRef/255.0f;
	c->alphaParams[2] = textured ? 1.0f : 0.0f;
	c->alphaParams[3] = 0.0f;

	// The material's own surface response. A material without one leaves the
	// frame exactly as it was before lighting existed: ambient 0, diffuse 0.
	if(props){
		c->surface[0] = props->ambient;
		c->surface[1] = props->specular;
		c->surface[2] = props->diffuse;
		c->surface[3] = 0.0f;
	}else{
		c->surface[0] = 0.0f;
		c->surface[1] = 0.0f;
		c->surface[2] = 0.0f;
		c->surface[3] = 0.0f;
	}

	RGBA fog = stateCache.fogColor;
	c->fogColor[0] = fog.red/255.0f;
	c->fogColor[1] = fog.green/255.0f;
	c->fogColor[2] = fog.blue/255.0f;
	c->fogColor[3] = 1.0f;

	Camera *cam = (Camera*)engine->currentCamera;
	float32 start = 0.0f, end = 0.0f;
	if(cam){
		start = cam->fogPlane;
		end = cam->farPlane;
	}
	c->fogData[0] = start;
	c->fogData[1] = end;
	c->fogData[2] = start != end ? 1.0f/(start - end) : 0.0f;
	c->fogData[3] = stateCache.fogEnable ? 0.0f : 1.0f;
}

static void
bindObject(const float *combined, RGBA colour, Raster *texture,
           const SurfaceProperties *props, D3D12_GPU_VIRTUAL_ADDRESS lights)
{
	d12.list->SetGraphicsRootSignature(d12.objRoot);

	RasterExt *ext = nil;
	if(texture && texture->platform == PLATFORM_D3D12)
		ext = getRasterExt(texture);
	uint32 srv;
	bool32 textured = false;
	if(ext && ext->srv != 0xFFFFFFFF){
		srv = ext->srv;
		textured = true;
	}else
		srv = whiteSrvSlot();
	d12.list->SetGraphicsRootDescriptorTable(1, srvGpu(srv));

	ObjectConstants constants;
	fillConstants(&constants, combined, colour, textured, props);
	d12.list->SetGraphicsRoot32BitConstants(2, 36, &constants, 0);
	d12.list->SetGraphicsRootConstantBufferView(
		3, lights != 0 ? lights : lightFallbackGpu);
}

// A block with no lights, for the pipelines that are not lit geometry: the
// shader then outputs exactly the prelight and the material colour, which is
// what the object shader did before lighting existed.
static D3D12_GPU_VIRTUAL_ADDRESS
uploadUnlitBlock(void)
{
	RawMatrix identity;
	identity.right.x = 1.0f; identity.right.y = 0.0f; identity.right.z = 0.0f; identity.rightw = 0.0f;
	identity.up.x = 0.0f; identity.up.y = 1.0f; identity.up.z = 0.0f; identity.upw = 0.0f;
	identity.at.x = 0.0f; identity.at.y = 0.0f; identity.at.z = 1.0f; identity.atw = 0.0f;
	identity.pos.x = 0.0f; identity.pos.y = 0.0f; identity.pos.z = 0.0f; identity.posw = 1.0f;
	static const RGBAf black = { 0.0f, 0.0f, 0.0f, 1.0f };
	D3D12_GPU_VIRTUAL_ADDRESS gpu =
		uploadLightBlock(&identity, &black, nil, 0);
	return gpu != 0 ? gpu : lightFallbackGpu;
}

// One draw from a run of vertices already in the ring.
static void
drawRingBatch(uint32 offset, int32 numVertices, PrimitiveType primType)
{
	D3D12_VERTEX_BUFFER_VIEW vb;
	vb.BufferLocation = d12.vertexRing->GetGPUVirtualAddress() + offset;
	vb.SizeInBytes = numVertices*sizeof(Im3DVertex);
	vb.StrideInBytes = sizeof(Im3DVertex);
	d12.list->IASetVertexBuffers(0, 1, &vb);

	D3D12_PRIMITIVE_TOPOLOGY topo;
	int32 count;
	int32 group;	// 0 triangle, 1 line, 2 point
	switch(primType){
	case PRIMTYPELINELIST:
		topo = D3D_PRIMITIVE_TOPOLOGY_LINELIST;
		count = numVertices/2*2;
		group = 1;
		break;
	case PRIMTYPEPOLYLINE:
		topo = D3D_PRIMITIVE_TOPOLOGY_LINESTRIP;
		count = numVertices;
		group = 1;
		break;
	case PRIMTYPETRISTRIP:
		topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
		count = numVertices;
		group = 0;
		if(count >= 3)
			drawnTriangles += count-2;
		break;
	case PRIMTYPEPOINTLIST:
		topo = D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
		count = numVertices;
		group = 2;
		break;
	case PRIMTYPETRILIST:
	default:
		topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
		count = numVertices/3*3;
		group = 0;
		drawnTriangles += count/3;
		break;
	}
	// The blend and the depth write are the engine's own state, not a property
	// of Im3D: a corona asks for one over one with no depth write, a marker for
	// source alpha and depth.
	bool32 additive = stateCache.srcBlend == BLENDONE &&
	                  stateCache.destBlend == BLENDONE;
	bool32 depthWrite = stateCache.zWrite != 0;
	ID3D12PipelineState *state;
	if(group == 1)
		state = additive
			? (depthWrite ? d12.objPSOLineAdd : d12.objPSOLineAddNoZ)
			: (depthWrite ? d12.objPSOLine : d12.objPSOLineNoZ);
	else if(group == 2)
		state = additive
			? (depthWrite ? d12.objPSOPointAdd : d12.objPSOPointAddNoZ)
			: (depthWrite ? d12.objPSOPoint : d12.objPSOPointNoZ);
	else
		state = additive
			? (depthWrite ? d12.objPSOAdd : d12.objPSOAddNoZ)
			: (depthWrite ? d12.objPSO : d12.objPSONoZ);
	d12.list->SetPipelineState(state);
	d12.list->IASetPrimitiveTopology(topo);
	d12.list->DrawInstanced(count, 1, 0, 0);
	drawCalls++;
}

// --- Im3D ----------------------------------------------------------------

// The transformed vertices are kept on the CPU as well as in the ring: an
// indexed or fan draw has to rearrange them, and reading them back out of the
// ring would break if another draw forced the ring to wrap in between.
static Im3DVertex im3dVertices[MAX_IM3D_VERTICES];
static int32 im3dNumVertices;
static uint32 im3dOffset;
static float im3dMatrix[16];
static bool32 im3dValid;

void
im3dTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags)
{
	im3dValid = 0;
	(void)flags;	// lighting and vertex layout flags are not used yet
	if(!d12.real || vertices == nil || numVertices <= 0 || !d12.objPSO)
		return;
	if(numVertices > MAX_IM3D_VERTICES)
		return;
	if(!d12.frameOpen)
		beginFrame();
	if(!d12.frameOpen)
		return;

	memcpy(im3dVertices, vertices, (size_t)numVertices*sizeof(Im3DVertex));
	uploadVerticesRing(im3dVertices, numVertices, sizeof(Im3DVertex), &im3dOffset);
	if(!d12.frameOpen)
		return;

	Camera *cam = (Camera*)engine->currentCamera;
	RawMatrix m, view, combined;
	if(world)
		convMatrix(&m, world);
	else
		RawMatrix::setIdentity(&m);
	if(cam){
		RawMatrix::mult(&view, &m, &cam->devView);
		RawMatrix::mult(&combined, &view, &cam->devProj);
	}else
		combined = m;
	memcpy(im3dMatrix, &combined, sizeof(im3dMatrix));

	im3dNumVertices = numVertices;
	im3dValid = 1;
}

static Im3DVertex im3dExpanded[(MAX_IM3D_VERTICES-2)*3];

void
im3dRenderPrimitive(PrimitiveType primType)
{
	if(!im3dValid)
		return;
	RGBA white = makeRGBA(255, 255, 255, 255);
	bindObject(im3dMatrix, white, stateCache.texture, nil, uploadUnlitBlock());

	if(primType == PRIMTYPETRIFAN){
		// Direct3D 12 has no fan topology.
		int32 n = 0;
		for(int32 i = 1; i < im3dNumVertices-1; i++){
			im3dExpanded[n++] = im3dVertices[0];
			im3dExpanded[n++] = im3dVertices[i];
			im3dExpanded[n++] = im3dVertices[i+1];
		}
		uint32 off = 0;
		uploadVerticesRing(im3dExpanded, n, sizeof(Im3DVertex), &off);
		drawRingBatch(off, n, PRIMTYPETRILIST);
		return;
	}
	drawRingBatch(im3dOffset, im3dNumVertices, primType);
}

void
im3dRenderIndexedPrimitive(PrimitiveType primType, void *indices, int32 numIndices)
{
	if(!im3dValid || indices == nil || numIndices <= 0)
		return;
	if(numIndices > (int32)nelem(im3dExpanded))
		return;
	uint16 *idx = (uint16*)indices;
	int32 n = numIndices;
	for(int32 i = 0; i < numIndices; i++)
		im3dExpanded[i] = im3dVertices[idx[i]];

	RGBA white = makeRGBA(255, 255, 255, 255);
	bindObject(im3dMatrix, white, stateCache.texture, nil, uploadUnlitBlock());

	uint32 off = 0;
	uploadVerticesRing(im3dExpanded, n, sizeof(Im3DVertex), &off);
	drawRingBatch(off, n, primType);
}

void
im3dEnd(void)
{
	im3dValid = 0;
}

// --- the default geometry pipeline ---------------------------------------

// One pass over the geometry, at instance time: positions, normals, prelight
// colour and the first texture coordinate go into the Im3DVertex layout. This
// runs once per geometry, and again only when the geometry's own data changed;
// a frame costs draws and no conversion.
static void
fillVertices(Geometry *geo, InstanceDataHeader *header)
{
	uint8 *mapped = nil;
	D3D12_RANGE range = { 0, 0 };
	header->vertexBuffer->Map(0, &range, (void**)&mapped);
	if(mapped == nil)
		return;

	int32 n = (int32)header->totalNumVertex;
	V3d *verts = geo->morphTargets[0].vertices;
	V3d *normals = (geo->flags & Geometry::NORMALS) ? geo->morphTargets[0].normals : nil;
	TexCoords *uv = geo->numTexCoordSets > 0 ? geo->texCoords[0] : nil;

	for(int32 i = 0; i < n; i++){
		Im3DVertex *v = (Im3DVertex*)(mapped + (size_t)i*sizeof(Im3DVertex));
		v->position = verts[i];
		if(normals)
			v->normal = normals[i];
		else
			v->normal.set(0.0f, 0.0f, 0.0f);
		if((geo->flags & Geometry::PRELIT) && geo->colors)
			v->setColor(geo->colors[i].red, geo->colors[i].green,
			            geo->colors[i].blue, geo->colors[i].alpha);
		else
			v->setColor(255, 255, 255, 255);
		v->u = uv ? uv[i].u : 0.0f;
		v->v = uv ? uv[i].v : 0.0f;
	}
	header->vertexBuffer->Unmap(0, nil);
}
static void
buildMeshes(Geometry *geo, InstanceDataHeader *header)
{
	MeshHeader *meshh = geo->meshHeader;
	header->serialNumber = meshh->serialNum;
	header->numMeshes = meshh->numMeshes;
	header->strip = meshh->flags == MeshHeader::TRISTRIP;
	header->totalNumVertex = geo->numVertices;
	header->totalNumIndex = meshh->totalIndices;
	header->stride = sizeof(Im3DVertex);
	header->meshes = rwNewT(InstanceMesh, header->numMeshes, memHint(MEMDUR_EVENT, ID_GEOMETRY));

	uint64 ibytes = (uint64)header->totalNumIndex*2;
	ibytes = (ibytes + 15) & ~15ULL;
	uint8 *indexMapped = nil;
	header->indexBuffer = createUploadRing(ibytes > 0 ? ibytes : 16, &indexMapped);
	uint16 *indices = (uint16*)indexMapped;

	InstanceMesh *inst = header->meshes;
	Mesh *mesh = meshh->getMeshes();
	uint32 startIndex = 0;
	for(uint32 i = 0; i < header->numMeshes; i++, mesh++, inst++){
		findMinVertAndNumVertices(mesh->indices, mesh->numIndices,
		                          &inst->minVert, (int32*)&inst->numVertices);
		inst->startIndex = startIndex;
		inst->numIndices = mesh->numIndices;
		inst->material = mesh->material;
		inst->vertexAlpha = 0;
		for(uint32 j = 0; j < mesh->numIndices; j++){
			uint16 index = mesh->indices[j];
			indices[startIndex+j] = index - inst->minVert;
			if((geo->flags & Geometry::PRELIT) && geo->colors &&
			   geo->colors[index].alpha != 255)
				inst->vertexAlpha = 1;
		}
		startIndex += inst->numIndices;
	}

	uint64 vbytes = (uint64)header->totalNumVertex*header->stride;
	vbytes = (vbytes + 15) & ~15ULL;
	uint8 *vertexMapped = nil;
	header->vertexBuffer = createUploadRing(vbytes > 0 ? vbytes : 16, &vertexMapped);
}

void
defaultInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance)
{
	if(!reinstance)
		buildMeshes(geo, header);
	if(header->vertexBuffer == nil)
		return;
	fillVertices(geo, header);
}

void
defaultUninstanceCB(Geometry *geo, InstanceDataHeader *header)
{
	if(header->vertexBuffer){
		header->vertexBuffer->Release();
		header->vertexBuffer = nil;
	}
	if(header->indexBuffer){
		header->indexBuffer->Release();
		header->indexBuffer = nil;
	}
	if(header->meshes){
		rwFree(header->meshes);
		header->meshes = nil;
	}
	(void)geo;
}

// The per-atomic state of the default object pass: the combined transform and
// the block of lights, both decided once and then used by every mesh. They live
// here between defaultBeginAtomic and the draws, because the skinned path draws
// its meshes from the ring through the same pass.
static float defaultTransform[16];
static D3D12_GPU_VIRTUAL_ADDRESS defaultLights;

bool32
defaultBeginAtomic(Atomic *atomic, InstanceDataHeader *header)
{
	(void)header;
	Camera *cam = (Camera*)engine->currentCamera;
	if(cam == nil)
		return 0;

	RawMatrix world, worldview, combined;
	convMatrix(&world, atomic->getFrame()->getLTM());
	RawMatrix::mult(&worldview, &world, &cam->devView);
	RawMatrix::mult(&combined, &worldview, &cam->devProj);
	memcpy(defaultTransform, &combined, sizeof(defaultTransform));

	// The world's lights for this atomic, asked for exactly the way the other
	// two backends ask: one enumerate call, ambient added up out of it, the
	// directional lights that reach this atomic. A geometry without the light
	// flag gets an empty set, which is what the Direct3D 9 shader is given for
	// the same geometry.
	WorldLights lightData;
	Light *directionals[8];
	Light *locals[8];
	lightData.directionals = directionals;
	lightData.numDirectionals = 8;
	lightData.locals = locals;
	lightData.numLocals = 8;
	lightData.numAmbients = 0;
	lightData.ambient.red = 0.0f;
	lightData.ambient.green = 0.0f;
	lightData.ambient.blue = 0.0f;
	lightData.ambient.alpha = 1.0f;
	// Nothing is lit unless the enumeration below fills these in: uploading an
	// empty slot with the initial count still set would read eight pointers off
	// the stack and call them lights.
	lightData.numDirectionals = 0;
	lightData.numLocals = 0;
	if((atomic->geometry->flags & Geometry::LIGHT) && engine->currentWorld){
		lightData.numDirectionals = 8;
		lightData.numLocals = 8;
		((World*)engine->currentWorld)->enumerateLights(atomic, &lightData);
	}
	// A way to draw the frame with the lights off from the same build: the
	// lighting port is measurable only as a delta, and a delta needs both
	// halves from one binary.
	if(getenv("REVC_D3D12_NOLIGHT") != nil){
		lightData.numDirectionals = 0;
		lightData.numLocals = 0;
		lightData.ambient.red = 0.0f;
		lightData.ambient.green = 0.0f;
		lightData.ambient.blue = 0.0f;
	}

	defaultLights = uploadLightBlock(
		&world, &lightData.ambient, directionals, lightData.numDirectionals);
	if(defaultLights == 0)
		defaultLights = lightFallbackGpu;
	return 1;
}

void
defaultDrawMeshAt(InstanceDataHeader *header, InstanceMesh *mesh,
                  uint32 ringOffset)
{
	// This pipeline is compiled for the float scene target; drawing it once the
	// resolve has taken the frame back to the UNORM backbuffer is a dropped draw
	// and a missing object, so the frame's accounting sees it.
	hdrNoteSceneDraw();
	NoteDefaultDraw();
	Material *m = mesh->material;
	if(m == nil)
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

	D3D12_INDEX_BUFFER_VIEW ib;
	ib.BufferLocation = header->indexBuffer->GetGPUVirtualAddress();
	ib.SizeInBytes = header->totalNumIndex*2;
	ib.Format = DXGI_FORMAT_R16_UINT;

	d12.list->SetPipelineState(d12.objPSO);
	bindObject(defaultTransform, m->color,
	           m->texture ? m->texture->raster : nil,
	           &m->surfaceProps, defaultLights);
	d12.list->IASetVertexBuffers(0, 1, &vb);
	d12.list->IASetIndexBuffer(&ib);
	d12.list->IASetPrimitiveTopology(header->strip ?
		D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP :
		D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	// The indices were rebased on the mesh's first vertex when the geometry
	// was converted, so the draw has to put that vertex back: BaseVertex is
	// the offset the subtraction removed. Without it every mesh whose range
	// does not start at zero reads another mesh's vertices, and the model
	// comes out as triangles strung between parts of itself. A ring draw has
	// its vertices starting at zero, so it needs no base.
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
defaultRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	if(!defaultBeginAtomic(atomic, header))
		return;

	InstanceMesh *inst = header->meshes;
	for(uint32 i = 0; i < header->numMeshes; i++, inst++)
		defaultDrawMeshAt(header, inst, NO_RING_OFFSET);
}


// --- ObjPipeline ---------------------------------------------------------

static void
pipeInstance(ObjPipeline *pipe, Atomic *atomic)
{
	Geometry *geo = atomic->geometry;
	if(geo->flags & Geometry::NATIVE)
		return;

	InstanceDataHeader *header = (InstanceDataHeader*)geo->instData;
	if(header && header->serialNumber != geo->meshHeader->serialNum){
		// The mesh changed under us; throw the instance data away and build it
		// again.
		pipe->uninstanceCB(geo, header);
		rwFree(header);
		geo->instData = nil;
		header = nil;
	}
	if(geo->instData == nil){
		header = rwNewT(InstanceDataHeader, 1, memHint(MEMDUR_EVENT, ID_GEOMETRY));
		header->platform = PLATFORM_D3D12;
		geo->instData = header;
		pipe->instanceCB(geo, header, 0);
	}else if(geo->lockedSinceInst){
		pipe->instanceCB(geo, (InstanceDataHeader*)geo->instData, 1);
	}
	geo->lockedSinceInst = 0;
}

static void
pipeUninstance(ObjPipeline *pipe, Atomic *atomic)
{
	Geometry *geo = atomic->geometry;
	if((geo->flags & Geometry::NATIVE) == 0)
		return;
	if(geo->instData){
		pipe->uninstanceCB(geo, (InstanceDataHeader*)geo->instData);
		rwFree(geo->instData);
		geo->instData = nil;
	}
	geo->flags &= ~Geometry::NATIVE;
}

static void
pipeRender(ObjPipeline *pipe, Atomic *atomic)
{
	// Rendering an atomic implies having instance data for its geometry; the
	// Direct3D 9 wrapper does the same, so a caller that only renders (the
	// game's entity render) still gets a vertex buffer.
	pipeInstance(pipe, atomic);
	InstanceDataHeader *header = (InstanceDataHeader*)atomic->geometry->instData;
	if(header == nil || header->platform != PLATFORM_D3D12)
		return;
	if(!d12.frameOpen)
		beginFrame();
	if(!d12.frameOpen)
		return;
	pipe->renderCB(atomic, header);
}

static void
trampolineInstance(rw::ObjPipeline *pipe, Atomic *atomic)
{
	pipeInstance((ObjPipeline*)pipe, atomic);
}

static void
trampolineUninstance(rw::ObjPipeline *pipe, Atomic *atomic)
{
	pipeUninstance((ObjPipeline*)pipe, atomic);
}

static void
trampolineRender(rw::ObjPipeline *pipe, Atomic *atomic)
{
	pipeRender((ObjPipeline*)pipe, atomic);
}

void
ObjPipeline::init(void)
{
	this->rw::ObjPipeline::init(PLATFORM_D3D12);
	this->instanceCB = nil;
	this->uninstanceCB = nil;
	this->renderCB = nil;
}

static ObjPipeline *pipes[32];
static int32 pipeCount;

ObjPipeline*
ObjPipeline::create(void)
{
	ObjPipeline *pipe = rwNewT(ObjPipeline, 1, MEMDUR_GLOBAL);
	pipe->init();
	pipe->impl.instance = trampolineInstance;
	pipe->impl.uninstance = trampolineUninstance;
	pipe->impl.render = trampolineRender;
	// Remember the pipelines this backend made: the shadow pass gathers every
	// caster the game knows about, and a caster on another pipeline (a skinned
	// ped keeps the stock skin pipe, which has its own instance data) must not be
	// read through this backend's header layout.
	if(pipeCount < (int32)nelem(pipes)){
		pipes[pipeCount++] = pipe;
	}
	return pipe;
}

bool32
isObjectPipeline(rw::Pipeline *pipe)
{
	for(int32 i = 0; i < pipeCount; i++)
		if(pipes[i] == pipe)
			return 1;
	return 0;
}

ObjPipeline*
makeDefaultPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = defaultRenderCB;
	return pipe;
}

// --- MatFX ---------------------------------------------------------------
//
// MatFX::enableEffects points an atomic at matFXGlobals.pipelines[platform]. A
// platform that registers nothing leaves the dummy pipeline in that slot, and
// the dummy draws nothing at all - which is a whole vehicle body missing, not a
// shading difference. Registering the object pipeline is the whole of the
// first half: the atomic is drawn with its own texture and the world's lights.
// The environment map is the second half and is not sampled yet.
rw::ObjPipeline*
makeMatFXPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = defaultRenderCB;
	pipe->pluginID = ID_MATFX;
	pipe->pluginData = 0;
	return pipe;
}

static void*
matfxOpen(void *o, int32, int32)
{
	matFXGlobals.pipelines[PLATFORM_D3D12] = makeMatFXPipeline();
	return o;
}

static void*
matfxClose(void *o, int32, int32)
{
	rw::ObjPipeline *pipe = matFXGlobals.pipelines[PLATFORM_D3D12];
	if(pipe != nil && pipe != matFXGlobals.dummypipe){
		pipe->destroy();
		matFXGlobals.pipelines[PLATFORM_D3D12] = nil;
	}
	return o;
}

void
initMatFX(void)
{
	Driver::registerPlugin(PLATFORM_D3D12, 0, ID_MATFX, matfxOpen,
	                       matfxClose);
}

bool32
objOpen(void)
{
	if(!d12.real)
		return 1;
	coralOpen();
	if(!createObjectPipeline())
		return 0;
	return createLightFallback();
}

void
objClose(void)
{
	if(d12.objPSO){ d12.objPSO->Release(); d12.objPSO = nil; }
	if(d12.objPSOLine){ d12.objPSOLine->Release(); d12.objPSOLine = nil; }
	if(d12.objPSOPoint){ d12.objPSOPoint->Release(); d12.objPSOPoint = nil; }
	if(d12.objPSONoZ){ d12.objPSONoZ->Release(); d12.objPSONoZ = nil; }
	if(d12.objPSOLineNoZ){ d12.objPSOLineNoZ->Release(); d12.objPSOLineNoZ = nil; }
	if(d12.objPSOPointNoZ){ d12.objPSOPointNoZ->Release(); d12.objPSOPointNoZ = nil; }
	if(d12.objPSOAdd){ d12.objPSOAdd->Release(); d12.objPSOAdd = nil; }
	if(d12.objPSOLineAdd){ d12.objPSOLineAdd->Release(); d12.objPSOLineAdd = nil; }
	if(d12.objPSOPointAdd){ d12.objPSOPointAdd->Release(); d12.objPSOPointAdd = nil; }
	if(d12.objPSOAddNoZ){ d12.objPSOAddNoZ->Release(); d12.objPSOAddNoZ = nil; }
	if(d12.objPSOLineAddNoZ){
		d12.objPSOLineAddNoZ->Release();
		d12.objPSOLineAddNoZ = nil;
	}
	if(d12.objPSOPointAddNoZ){
		d12.objPSOPointAddNoZ->Release();
		d12.objPSOPointAddNoZ = nil;
	}
	coralClose();
	if(d12.objRoot){ d12.objRoot->Release(); d12.objRoot = nil; }
	if(lightFallback){
		lightFallback->Release();
		lightFallback = nil;
		lightFallbackGpu = 0;
	}
}

}
}

#endif	// RW_D3D12
