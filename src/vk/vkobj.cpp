// The object side of the backend: Im3D and the default geometry pipeline.
//
// Both draw through one vertex layout, and it is the Direct3D 9 one: an Im3D
// vertex is a float3 position, a float3 normal, a packed colour and a float2
// texture coordinate, 36 bytes. The map's geometry is converted into exactly
// that at instance time, so a batch costs one draw and no per-frame conversion.
//
// The shape is the Direct3D 12 object pass (d3d12/d3d12obj.cpp) ported to
// Vulkan: the same combined world*view*proj matrix, the same mesh ranges with
// the same rebased indices, the same alpha test and fog. What changes is that
// Vulkan has no dynamic state for the things this pipeline needs on 1.0 - the
// topology, the blend, the depth and the cull are all part of the pipeline - so
// there is a small cache keyed by exactly those, and a frame that draws a
// hundred meshes with four state combinations creates four pipelines.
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

#include "rwvulkan.h"

#define PLUGIN_ID ID_DRIVER

#ifdef RW_VULKAN

#include "vkimpl.h"

namespace rw {
namespace vulkan {

#include "shaders/obj/obj_vs.inc"
#include "shaders/obj/obj_ps.inc"
#include "shaders/obj/stock_vs.inc"
#include "shaders/obj/stock_ps.inc"
#include "shaders/obj/neo_vs.inc"
#include "shaders/obj/neo_ps.inc"

enum { MAX_IM3D_VERTICES = 10000 };
enum { OBJ_PIPE_MAX = 96 };

// The engine's own lighting record: `standardConstants.h`'s registers as one
// block, in the order stock.hlsl declares. The field order and the padding are
// the contract; StockConstantsMatches checks the size against the shader's
// block (64 + 64 + 64 + 6*16 + 8*48 + 2*16 = 704).
struct StockConstants
{
	float combinedMat[16];
	float worldMat[16];
	float normalMat[16];
	float matCol[4];
	float surfProps[4];
	float fogData[4];
	float ambientLight[4];
	float lightCounts[4];
	float firstLight[4];
	struct
	{
		float color[4];
		float position[4];
		float direction[4];
	} lights[8];
	float fogColour[4];
	float alphaParams[4];
};

enum { STOCK_CONSTANTS_SIZE = 704 };

static VkShaderModule objVS;
static VkShaderModule objPS;
static VkShaderModule stockVS;
static VkShaderModule stockPS;
static VkShaderModule neoVS;
static VkShaderModule neoPS;

void
neoProgram(VkShaderModule *vs, VkShaderModule *ps)
{
	*vs = neoVS;
	*ps = neoPS;
}

// The state a pipeline is built for. Vulkan 1.0 has no dynamic topology, no
// dynamic blend and no dynamic depth state, so these six numbers *are* the
// pipeline, and the cache is what keeps a frame from creating one per mesh.
struct PipeKey
{
	uint32 topology;
	uint32 srcBlend;
	uint32 dstBlend;
	uint32 zWrite;
	uint32 zTest;
	uint32 cull;
};

struct PipeEntry
{
	PipeKey key;
	VkPipeline pipeline;		// the window's pass and a camera texture's
	// The same state for Coral's float scene pass. Vulkan calls the two passes
	// incompatible - their colour attachments have different formats - so a
	// pipeline built for one cannot be bound in the other, and this second entry
	// is created the first time a draw needs it rather than at start-up: a run
	// with [Coral] Hdr = 0 never pays for it.
	VkPipeline scenePipeline;
};

static PipeEntry pipes[NUM_OBJ_PROGRAMS][OBJ_PIPE_MAX];
static uint32 numPipes[NUM_OBJ_PROGRAMS];

// --- buffers -------------------------------------------------------------

static bool32
createBuffer(uint64 size, VkBufferUsageFlags usage, VkBuffer *buffer,
             VkDeviceMemory *memory, uint8 **mapped)
{
	VkBufferCreateInfo info;
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	info.size = size > 0 ? size : 16;
	info.usage = usage;
	info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	if(vkCreateBuffer(vk.dev, &info, nil, buffer) != VK_SUCCESS)
		return 0;
	VkMemoryRequirements req;
	vkGetBufferMemoryRequirements(vk.dev, *buffer, &req);
	VkMemoryAllocateInfo alloc;
	memset(&alloc, 0, sizeof(alloc));
	alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	alloc.allocationSize = req.size;
	uint32 type = findMemoryType(req.memoryTypeBits,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	alloc.memoryTypeIndex = type;
	if(type == 0xFFFFFFFF || vkAllocateMemory(vk.dev, &alloc, nil, memory) != VK_SUCCESS){
		vkDestroyBuffer(vk.dev, *buffer, nil);
		*buffer = VK_NULL_HANDLE;
		return 0;
	}
	vkBindBufferMemory(vk.dev, *buffer, *memory, 0);
	if(mapped && vkMapMemory(vk.dev, *memory, 0, info.size, 0, (void**)mapped) != VK_SUCCESS)
		return 0;
	return 1;
}

// --- pipelines -----------------------------------------------------------

VkBlendFactor
blendFactor(uint32 rw)
{
	switch(rw){
	case BLENDZERO: return VK_BLEND_FACTOR_ZERO;
	case BLENDONE: return VK_BLEND_FACTOR_ONE;
	case BLENDSRCCOLOR: return VK_BLEND_FACTOR_SRC_COLOR;
	case BLENDINVSRCCOLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
	case BLENDSRCALPHA: return VK_BLEND_FACTOR_SRC_ALPHA;
	case BLENDINVSRCALPHA: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
	case BLENDDESTALPHA: return VK_BLEND_FACTOR_DST_ALPHA;
	case BLENDINVDESTALPHA: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
	}
	return VK_BLEND_FACTOR_ONE;
}

static VkCullModeFlags
cullMode(uint32 rw)
{
	// The world is wound for Direct3D's counter-clockwise front face, and
	// Vulkan's clip space has y down, which reverses what the rasteriser sees:
	// the front face is clockwise here. Culling the back face is then still
	// culling the back face.
	switch(rw){
	case CULLBACK: return VK_CULL_MODE_BACK_BIT;
	case CULLFRONT: return VK_CULL_MODE_FRONT_BIT;
	}
	return VK_CULL_MODE_NONE;
}

static VkPipeline
createObjectPipeline(const PipeKey *key, ObjProgram program, VkRenderPass pass)
{
	VkShaderModule vs = objVS;
	VkShaderModule ps = objPS;
	const char *vsEntry = "VSMain";
	const char *psEntry = "PSMain";
	if(program == PROGRAM_STOCK){
		vs = stockVS;
		ps = stockPS;
	}else if(program == PROGRAM_MATFX){
		// The effect's programs are compiled from their own source and carry
		// their own entry points; asking for "VSMain" here is a pipeline that
		// fails with "entry point not found" and a mesh that is simply absent.
		matfxProgram(&vs, &ps);
		vsEntry = "VSMatFX";
		psEntry = "PSMatFX";
	}else if(program == PROGRAM_NEO){
		neoProgram(&vs, &ps);
		vsEntry = "VSNeo";
		psEntry = "PSNeo";
	}
	if(vs == VK_NULL_HANDLE || ps == VK_NULL_HANDLE)
		return VK_NULL_HANDLE;

	VkPipelineShaderStageCreateInfo stages[2];
	memset(stages, 0, sizeof(stages));
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = vs;
	stages[0].pName = vsEntry;
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = ps;
	stages[1].pName = psEntry;

	VkVertexInputBindingDescription binding;
	binding.binding = 0;
	binding.stride = sizeof(Im3DVertex);
	binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

	VkVertexInputAttributeDescription attributes[4];
	memset(attributes, 0, sizeof(attributes));
	uint32 numAttributes = 0;
	attributes[numAttributes].location = 0;
	attributes[numAttributes].binding = 0;
	attributes[numAttributes].format = VK_FORMAT_R32G32B32_SFLOAT;
	attributes[numAttributes].offset = (uint32)offsetof(Im3DVertex, position);
	numAttributes++;
	if(program != PROGRAM_OBJ){
		// The engine's lighting model reads the normal; the flat Im3D shader
		// does not, and a pipeline that declares an input its shader ignores is
		// a validation warning per pipeline.
		attributes[numAttributes].location = 1;
		attributes[numAttributes].binding = 0;
		attributes[numAttributes].format = VK_FORMAT_R32G32B32_SFLOAT;
		attributes[numAttributes].offset = (uint32)offsetof(Im3DVertex, normal);
		numAttributes++;
	}
	attributes[numAttributes].location = 2;
	attributes[numAttributes].binding = 0;
	attributes[numAttributes].format = VK_FORMAT_B8G8R8A8_UNORM;
	attributes[numAttributes].offset = (uint32)offsetof(Im3DVertex, color);
	numAttributes++;
	attributes[numAttributes].location = 3;
	attributes[numAttributes].binding = 0;
	attributes[numAttributes].format = VK_FORMAT_R32G32_SFLOAT;
	attributes[numAttributes].offset = (uint32)offsetof(Im3DVertex, u);
	numAttributes++;

	VkPipelineVertexInputStateCreateInfo vertexInput;
	memset(&vertexInput, 0, sizeof(vertexInput));
	vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vertexInput.vertexBindingDescriptionCount = 1;
	vertexInput.pVertexBindingDescriptions = &binding;
	vertexInput.vertexAttributeDescriptionCount = numAttributes;
	vertexInput.pVertexAttributeDescriptions = attributes;

	VkPipelineInputAssemblyStateCreateInfo assembly;
	memset(&assembly, 0, sizeof(assembly));
	assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	assembly.topology = (VkPrimitiveTopology)key->topology;
	assembly.primitiveRestartEnable = VK_FALSE;

	VkPipelineViewportStateCreateInfo viewport;
	memset(&viewport, 0, sizeof(viewport));
	viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	viewport.viewportCount = 1;
	viewport.scissorCount = 1;

	VkPipelineRasterizationStateCreateInfo raster;
	memset(&raster, 0, sizeof(raster));
	raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	raster.polygonMode = VK_POLYGON_MODE_FILL;
	raster.cullMode = cullMode(key->cull);
	raster.frontFace = VK_FRONT_FACE_CLOCKWISE;
	raster.lineWidth = 1.0f;
	raster.depthClampEnable = VK_FALSE;
	raster.rasterizerDiscardEnable = VK_FALSE;
	raster.depthBiasEnable = VK_FALSE;

	VkPipelineMultisampleStateCreateInfo multisample;
	memset(&multisample, 0, sizeof(multisample));
	multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	multisample.sampleShadingEnable = VK_FALSE;

	VkPipelineDepthStencilStateCreateInfo depth;
	memset(&depth, 0, sizeof(depth));
	depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	depth.depthTestEnable = key->zTest ? VK_TRUE : VK_FALSE;
	depth.depthWriteEnable = key->zWrite ? VK_TRUE : VK_FALSE;
	// The Direct3D 12 object pass compares less-or-equal; the engine's own
	// depth test is what the state cache says, and the comparison the map was
	// drawn with on Direct3D 9 is the same one.
	depth.depthCompareOp = key->zTest ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_ALWAYS;
	depth.stencilTestEnable = VK_FALSE;

	VkPipelineColorBlendAttachmentState blend;
	memset(&blend, 0, sizeof(blend));
	blend.blendEnable = VK_TRUE;
	blend.srcColorBlendFactor = blendFactor(key->srcBlend);
	blend.dstColorBlendFactor = blendFactor(key->dstBlend);
	blend.colorBlendOp = VK_BLEND_OP_ADD;
	blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
	blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
	blend.alphaBlendOp = VK_BLEND_OP_ADD;
	blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT|VK_COLOR_COMPONENT_G_BIT|
	                       VK_COLOR_COMPONENT_B_BIT|VK_COLOR_COMPONENT_A_BIT;

	VkPipelineColorBlendStateCreateInfo colourBlend;
	memset(&colourBlend, 0, sizeof(colourBlend));
	colourBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
	colourBlend.attachmentCount = 1;
	colourBlend.pAttachments = &blend;

	VkDynamicState dynamic[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	VkPipelineDynamicStateCreateInfo dynamicInfo;
	memset(&dynamicInfo, 0, sizeof(dynamicInfo));
	dynamicInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dynamicInfo.dynamicStateCount = 2;
	dynamicInfo.pDynamicStates = dynamic;

	VkGraphicsPipelineCreateInfo info;
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	info.stageCount = 2;
	info.pStages = stages;
	info.pVertexInputState = &vertexInput;
	info.pInputAssemblyState = &assembly;
	info.pViewportState = &viewport;
	info.pRasterizationState = &raster;
	info.pMultisampleState = &multisample;
	info.pDepthStencilState = &depth;
	info.pColorBlendState = &colourBlend;
	info.pDynamicState = &dynamicInfo;
	info.layout = vk.pipeLayout;
	info.renderPass = pass;
	info.subpass = 0;

	VkPipeline pipeline = VK_NULL_HANDLE;
	VkResult r = vkCreateGraphicsPipelines(vk.dev, VK_NULL_HANDLE, 1, &info, nil, &pipeline);
	if(r != VK_SUCCESS){
		logLine("object pipeline creation failed: %d (program %d topology %u blend %u/%u z %u/%u cull %u)\n",
		        (int)r, (int)program, key->topology, key->srcBlend, key->dstBlend,
		        key->zWrite, key->zTest, key->cull);
		return VK_NULL_HANDLE;
	}
	return pipeline;
}

static VkPipeline
pipelineFor(uint32 topology, ObjProgram program)
{
	// The state comes from the cache the engine fills, with the two fields the
	// reference backend pins: no culling (the map was proven with it off, and a
	// winding mistake is invisible that way) and depth test on. The blend and
	// the depth write are the engine's: a shadow quad is source-alpha over
	// inverse and writes no depth, and drawing it opaque is what turns the
	// street's shadows into black holes. The effect pins its own source blend
	// before it asks, because its pixel half premultiplies both passes.
	PipeKey key;
	key.topology = topology;
	key.srcBlend = (uint32)stateCache.srcBlend;
	key.dstBlend = (uint32)stateCache.destBlend;
	key.zWrite = stateCache.zWrite != 0;
	key.zTest = 1;
	key.cull = CULLNONE;

	PipeEntry *cache = pipes[program];
	uint32 *count = &numPipes[program];
	// Which of the two passes this draw lands in. The scene pass is Coral's
	// float target; everything else - the window, the HUD, a camera texture's
	// reflection - is the swap chain's format.
	bool32 scene = vk.passScene != 0;

	for(uint32 i = 0; i < *count; i++)
		if(cache[i].key.topology == key.topology &&
		   cache[i].key.srcBlend == key.srcBlend &&
		   cache[i].key.dstBlend == key.dstBlend &&
		   cache[i].key.zWrite == key.zWrite &&
		   cache[i].key.zTest == key.zTest &&
		   cache[i].key.cull == key.cull){
			VkPipeline &slot = scene ? cache[i].scenePipeline : cache[i].pipeline;
			if(slot == VK_NULL_HANDLE)
				slot = createObjectPipeline(&key, program,
				                            scene ? vk.scenePass : vk.renderPass);
			return slot;
		}

	if(*count >= OBJ_PIPE_MAX){
		static bool32 said;
		if(!said){
			said = 1;
			logLine("object pipeline cache is full (%d) for program %d; later states reuse the first\n",
			        OBJ_PIPE_MAX, (int)program);
		}
		return scene ? cache[0].scenePipeline : cache[0].pipeline;
	}
	VkPipeline pipeline = createObjectPipeline(&key, program,
	                                           scene ? vk.scenePass : vk.renderPass);
	if(pipeline == VK_NULL_HANDLE)
		return VK_NULL_HANDLE;
	cache[*count].key = key;
	cache[*count].pipeline = scene ? VK_NULL_HANDLE : pipeline;
	cache[*count].scenePipeline = scene ? pipeline : VK_NULL_HANDLE;
	(*count)++;
	return pipeline;
}

// --- constants -----------------------------------------------------------

struct ObjectConstants
{
	float transform[16];
	float matColour[4];
	float alphaParams[4];
	float fogColor[4];
	float fogData[4];
};

static void
fillConstants(ObjectConstants *c, const float *combined, RGBA colour, bool32 textured)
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

// One draw's state: the pipeline for the current cache, the combined matrix and
// material, and the texture. Every entry point that draws geometry comes
// through here, so Im3D and the map cannot disagree about what a draw means.
static bool32
bindObject(const float *combined, RGBA colour, Raster *texture, uint32 topology)
{
	VkPipeline pipeline = pipelineFor(topology, PROGRAM_OBJ);
	if(pipeline == VK_NULL_HANDLE)
		return 0;
	vkCmdBindPipeline(vk.cmd[vk.frame], VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	bool32 textured = texture != nil && texture->type != Raster::CAMERA &&
	                  getRasterExt(texture) != nil &&
	                  getRasterExt(texture)->view != VK_NULL_HANDLE;

	ObjectConstants c;
	fillConstants(&c, combined, colour, textured);

	uint8 *cpu;
	uint32 offset[2];
	offset[0] = vkAllocConstants(sizeof(c), &cpu);
	memcpy(cpu, &c, sizeof(c));
	MatFXConstants *effect;
	offset[1] = vkAllocMatFXConstants(&effect);

	VkDescriptorSet textureSet = textureSetFor(texture, nil);
	if(textureSet == VK_NULL_HANDLE)
		return 0;
	VkDescriptorSet sets[3] = { vk.paramsSet, textureSet, samplerSetForState() };
	vkCmdBindDescriptorSets(vk.cmd[vk.frame], VK_PIPELINE_BIND_POINT_GRAPHICS,
	                        vk.pipeLayout, 0, 3, sets, 2, offset);
	return 1;
}

// --- the stock (lit) object pass -----------------------------------------

// The part of the record that does not change per mesh: the matrices, the
// ambient, the frame's lights and the fog. Filled once per atomic, and shared
// with the material effect, whose program reads the same block.
static StockConstants stockBase;

// Eight of each, the way `WorldLights` is written by enumerateLights and read
// by the Direct3D 9 uploader.
void
stockBeginAtomic(Atomic *atomic, const RawMatrix *world, const float *combined, Camera *cam)
{
	memset(&stockBase, 0, sizeof(stockBase));
	memcpy(stockBase.combinedMat, combined, sizeof(stockBase.combinedMat));
	memcpy(stockBase.worldMat, world, sizeof(stockBase.worldMat));
	// The normal matrix is the world matrix: the Direct3D 9 uploader notes the
	// same TODO about the inverse transpose, and matching it is what keeps the
	// two pictures comparable.
	memcpy(stockBase.normalMat, world, sizeof(stockBase.normalMat));

	float32 start = 0.0f, end = 0.0f;
	if(cam){
		start = cam->fogPlane;
		end = cam->farPlane;
	}
	stockBase.fogData[0] = start;
	stockBase.fogData[1] = end;
	stockBase.fogData[2] = start != end ? 1.0f/(start - end) : 0.0f;
	stockBase.fogData[3] = stateCache.fogEnable ? 0.0f : 1.0f;

	RGBA fog = stateCache.fogColor;
	stockBase.fogColour[0] = fog.red/255.0f;
	stockBase.fogColour[1] = fog.green/255.0f;
	stockBase.fogColour[2] = fog.blue/255.0f;
	stockBase.fogColour[3] = 1.0f;

	// A geometry that is lit asks the world for its lights; one that is not
	// (an unlit prop, an effect) gets a black ambient and no lights, which is
	// what Direct3D 9 does for the same atomic.
	if((atomic->geometry->flags & Geometry::LIGHT) == 0 ||
	   engine->currentWorld == nil)
		return;

	WorldLights lightData;
	Light *directionals[8];
	Light *locals[8];
	lightData.directionals = directionals;
	lightData.numDirectionals = 8;
	lightData.locals = locals;
	lightData.numLocals = 8;
	((World*)engine->currentWorld)->enumerateLights(atomic, &lightData);

	stockBase.ambientLight[0] = lightData.ambient.red;
	stockBase.ambientLight[1] = lightData.ambient.green;
	stockBase.ambientLight[2] = lightData.ambient.blue;
	stockBase.ambientLight[3] = lightData.ambient.alpha;

	int32 numDir = lightData.numDirectionals;
	if(numDir > 8)
		numDir = 8;
	for(int32 i = 0; i < numDir; i++){
		Light *l = lightData.directionals[i];
		V3d at = l->getFrame()->getLTM()->at;
		stockBase.lights[i].color[0] = l->color.red;
		stockBase.lights[i].color[1] = l->color.green;
		stockBase.lights[i].color[2] = l->color.blue;
		stockBase.lights[i].direction[0] = at.x;
		stockBase.lights[i].direction[1] = at.y;
		stockBase.lights[i].direction[2] = at.z;
	}

	int32 numPoint = 0, numSpot = 0;
	int32 numLocals = lightData.numLocals;
	if(numLocals > 8)
		numLocals = 8;
	for(int32 i = 0; i < numLocals; i++){
		Light *l = lightData.locals[i];
		V3d pos = l->getFrame()->getLTM()->pos;
		int32 slot;
		if(l->getType() == Light::POINT){
			slot = numDir + numPoint;
			numPoint++;
		}else if(l->getType() == Light::SPOT || l->getType() == Light::SOFTSPOT){
			slot = numDir + 8 + numSpot;
			numSpot++;
		}else
			continue;
		if(slot >= 8)
			continue;
		stockBase.lights[slot].color[0] = l->color.red;
		stockBase.lights[slot].color[1] = l->color.green;
		stockBase.lights[slot].color[2] = l->color.blue;
		stockBase.lights[slot].color[3] = l->radius;
		stockBase.lights[slot].position[0] = pos.x;
		stockBase.lights[slot].position[1] = pos.y;
		stockBase.lights[slot].position[2] = pos.z;
		if(l->getType() == Light::POINT){
			stockBase.lights[slot].direction[3] = 0.0f;
		}else{
			V3d at = l->getFrame()->getLTM()->at;
			stockBase.lights[slot].direction[0] = at.x;
			stockBase.lights[slot].direction[1] = at.y;
			stockBase.lights[slot].direction[2] = at.z;
			stockBase.lights[slot].position[3] = l->minusCosAngle;
			// the lower bound of the falloff: 0 for a soft spot, 1 for a hard one
			stockBase.lights[slot].direction[3] =
				l->getType() == Light::SOFTSPOT ? 0.0f : 1.0f;
		}
	}

	stockBase.lightCounts[0] = (float)numDir;
	stockBase.lightCounts[1] = (float)numPoint;
	stockBase.lightCounts[2] = (float)numSpot;
	// The pack keeps directionals then points then spots, so the point range
	// starts after the directionals and the spot range after eight point slots:
	// the shader reads the three indices, not the layout.
	stockBase.firstLight[0] = 0.0f;
	stockBase.firstLight[1] = (float)numDir;
	stockBase.firstLight[2] = (float)(numDir + 8);

	// One line, once, so a frame that comes out the wrong colour can be read
	// from numbers instead of guessed at: what the ambient, the first
	// directional and the counts actually are.
	static int32 reported;
	if(reported < 2 && numDir > 0){
		reported++;
		logLine("stock lighting: amb %.2f %.2f %.2f, dir %d/pt %d/sp %d, "
		        "dir0 colour %.2f %.2f %.2f at %.2f %.2f %.2f\n",
		        stockBase.ambientLight[0], stockBase.ambientLight[1],
		        stockBase.ambientLight[2], numDir, numPoint, numSpot,
		        stockBase.lights[0].color[0], stockBase.lights[0].color[1],
		        stockBase.lights[0].color[2],
		        stockBase.lights[0].direction[0], stockBase.lights[0].direction[1],
		        stockBase.lights[0].direction[2]);
	}
}

// One mesh's state: the program, the block built from `stockBase` and this
// material, the two textures and, for the material effect, its own constants.
// `effects` may be nil; `env` is the second texture and may be nil as well.
bool32
stockBindMesh(Material *m, Raster *texture, Raster *env,
              const MatFXConstants *effects, uint32 topology, ObjProgram program)
{
	VkPipeline pipeline = pipelineFor(topology, program);
	if(pipeline == VK_NULL_HANDLE)
		return 0;
	vkCmdBindPipeline(vk.cmd[vk.frame], VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	bool32 textured = texture != nil && texture->type != Raster::CAMERA &&
	                  getRasterExt(texture) != nil &&
	                  getRasterExt(texture)->view != VK_NULL_HANDLE;

	StockConstants c = stockBase;
	if(m){
		c.matCol[0] = m->color.red/255.0f;
		c.matCol[1] = m->color.green/255.0f;
		c.matCol[2] = m->color.blue/255.0f;
		c.matCol[3] = m->color.alpha/255.0f;
		c.surfProps[0] = m->surfaceProps.ambient;
		c.surfProps[1] = m->surfaceProps.specular;
		c.surfProps[2] = m->surfaceProps.diffuse;
	}else{
		c.matCol[0] = c.matCol[1] = c.matCol[2] = c.matCol[3] = 1.0f;
		c.surfProps[0] = c.surfProps[1] = c.surfProps[2] = 1.0f;
	}
	c.alphaParams[0] = (float)stateCache.alphaTestFunc;
	c.alphaParams[1] = stateCache.alphaTestRef/255.0f;
	c.alphaParams[2] = textured ? 1.0f : 0.0f;
	c.alphaParams[3] = 0.0f;

	uint8 *cpu;
	uint32 offset[2];
	offset[0] = vkAllocConstants(sizeof(c), &cpu);
	memcpy(cpu, &c, sizeof(c));
	MatFXConstants *effect;
	offset[1] = vkAllocMatFXConstants(&effect);
	if(effects)
		memcpy(effect, effects, sizeof(*effect));

	VkDescriptorSet textureSet = textureSetFor(texture, env);
	if(textureSet == VK_NULL_HANDLE)
		return 0;
	VkDescriptorSet sets[3] = { vk.paramsSet, textureSet, samplerSetForState() };
	vkCmdBindDescriptorSets(vk.cmd[vk.frame], VK_PIPELINE_BIND_POINT_GRAPHICS,
	                        vk.pipeLayout, 0, 3, sets, 2, offset);
	return 1;
}

// --- Im3D ----------------------------------------------------------------

static Im3DVertex im3dVertices[MAX_IM3D_VERTICES];
static Im3DVertex im3dExpanded[(MAX_IM3D_VERTICES-2)*3];
static int32 im3dNumVertices;
static uint32 im3dOffset;
static float im3dMatrix[16];
static bool32 im3dValid;
static bool32 im3dCaster; // this draw's vertices are in the caster ring

// The shadow caster pass's switch: its vertices go to a ring of their own, which
// nothing else writes, because the map is recorded into the frame's command
// buffer and read at present - long after the world's draws have reused the
// frame's 2 MB vertex region. With both sharing it, the map was drawn from the
// scene's vertices and read as a lid over the street.
void
casterVertexPass(bool32 on)
{
	vk.casterVertexPass = on ? 1 : 0;
}

// The colour pass's alpha test, and the mask's mip level, at runtime: one launch
// can then photograph the same fronds every way, which is the only comparison
// that isolates the test from the scene.
static bool32 coralAlphaCutOn = 1;

void
objSetAlphaCut(bool32 on)
{
	coralAlphaCutOn = on ? 1 : 0;
}

bool32
objAlphaCutEnabled(void) { return coralAlphaCutOn; }

// Whether a cut-out reads its mask at mip 0. On is the fix; off is the test that
// reproduces the fringe a minified mask makes, so the two can be photographed at
// one pose.
bool32 coralAlphaMipsOn = 1;

void
objSetAlphaMips(bool32 on)
{
	coralAlphaMipsOn = on ? 1 : 0;
}

bool32
objAlphaMipsEnabled(void) { return coralAlphaMipsOn; }

uint64
casterRingBytes(void) { return vk.casterRing.used; }

uint64
casterRingCapacity(void) { return vk.casterRing.size; }

uint64
casterRingOverflows(void) { return vk.casterRingOverflows; }

void
windowExtent(uint32 *width, uint32 *height)
{
	if(width) *width = vk.extent.width;
	if(height) *height = vk.extent.height;
}

void
frameStats(uint64 *passes, uint64 *presented, uint64 *withoutPass,
           uint64 *clearsAfterDraw)
{
	if(passes) *passes = vk.windowPasses;
	if(presented) *presented = framesPresented;
	if(withoutPass) *withoutPass = vk.framesWithoutPass;
	if(clearsAfterDraw) *clearsAfterDraw = vk.clearsAfterDraw;
}

void
objLogAlbedoBinding(const char *name, void *boundRaster, void *ownedRaster)
{
	Raster *bound = (Raster*)boundRaster;
	Raster *owned = (Raster*)ownedRaster;
	RasterExt *b = bound ? getRasterExt(bound) : nil;
	RasterExt *o = owned ? getRasterExt(owned) : nil;
	logLine("coral albedo binding: %s\n"
	        "  bound %p view %p image %p\n"
	        "  owned %p view %p image %p\n"
	        "  %s\n",
	        name ? name : "(none)",
	        (void*)bound, b ? (void*)b->view : nil, b ? (void*)b->image : nil,
	        (void*)owned, o ? (void*)o->view : nil, o ? (void*)o->image : nil,
	        boundRaster == ownedRaster ? "SAME - the override is not bound"
	                                   : (b && o && b->view == o->view)
	                                     ? "override bound, SAME VIEW - alias of the "
	                                       "material's own raster"
	                                     : "override bound, different view");
}

void
textureStats(uint64 *textured, uint64 *untextured, uint32 *albedoNil)
{
	if(textured) *textured = vk.texturedMeshes;
	if(untextured) *untextured = vk.untexturedMeshes;
	if(albedoNil) *albedoNil = vk.albedoNilThisFrame;
}

static uint64
ringUpload(const void *data, uint64 bytes)
{
	bytes = (bytes + 15) & ~15ULL;
	if(vk.casterVertexPass){
		// One region for the whole frame: the far and the near map are both
		// recorded before the frame is submitted, so neither may reset it.
		if(vk.casterRing.used + bytes > vk.casterRing.size){
			vk.casterRingOverflows++;
			vk.casterRing.used = 0;
			static bool32 said;
			if(!said){
				said = 1;
				logLine("vulkan: the caster ring is full (%llu bytes); the map's "
				        "vertices are reused and its picture is not the gather's\n",
				        (unsigned long long)vk.casterRing.size);
			}
		}
		uint64 offset = vk.casterRing.used;
		memcpy(vk.casterRing.ptr + offset, data, (size_t)bytes);
		vk.casterRing.used += bytes;
		return offset;
	}
	// Each in-flight frame writes its own region of the ring. A single region
	// beginning again at zero would put this frame's skinned vertices under the
	// previous frame's draws, which still hold their offsets - and that is the
	// jump: a ped drawn with the next frame's pose, or with another ped's.
	uint64 capacity = vk.vertexRing.size / NUM_BUFFERS;
	uint64 base = (uint64)vk.frame * capacity;
	if(vk.vertexRing.used + bytes > capacity){
		vk.vertexRingResets++;
		static bool32 said;
		if(!said){
			said = 1;
			logLine("vulkan: a frame's vertex region is full (%llu bytes); its vertices are reused\n",
			        (unsigned long long)capacity);
		}
		vk.vertexRing.used = 0;
	}
	uint64 offset = base + vk.vertexRing.used;
	memcpy(vk.vertexRing.ptr + offset, data, (size_t)bytes);
	vk.vertexRing.used += bytes;
	return offset;
}

// A block of the vertex ring for a draw whose vertices the CPU built: the
// skinned mesh in vkskin.cpp uploads here instead of being instanced.
uint64
vertexRingUpload(const void *data, uint64 bytes)
{
	return ringUpload(data, bytes);
}

static VkPrimitiveTopology
topologyOf(PrimitiveType primType)
{
	switch(primType){
	case PRIMTYPELINELIST: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
	case PRIMTYPEPOLYLINE: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
	case PRIMTYPETRISTRIP: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
	case PRIMTYPETRIFAN: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
	case PRIMTYPEPOINTLIST: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
	}
	return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

static int32
vertexCountFor(PrimitiveType primType, int32 numVertices)
{
	switch(primType){
	case PRIMTYPELINELIST: return numVertices/2*2;
	case PRIMTYPETRILIST: return numVertices/3*3;
	}
	return numVertices;
}

// A run of vertices already in the ring, drawn with the current cache state.
static void
drawRingBatch(uint32 offset, int32 numVertices, PrimitiveType primType)
{
	if(numVertices <= 0)
		return;
	RGBA white = makeRGBA(255, 255, 255, 255);
	if(!bindObject(im3dMatrix, white, stateCache.texture, topologyOf(primType)))
		return;

	VkDeviceSize byteOffset = offset;
	VkBuffer ring = im3dCaster ? vk.casterRing.buffer : vk.vertexRing.buffer;
	vkCmdBindVertexBuffers(vk.cmd[vk.frame], 0, 1, &ring, &byteOffset);
	int32 count = vertexCountFor(primType, numVertices);
	if(count <= 0)
		return;
	vkCmdDraw(vk.cmd[vk.frame], count, 1, 0, 0);
	drawCalls++;
	if(primType == PRIMTYPETRILIST)
		drawnTriangles += count/3;
	else if(primType == PRIMTYPETRISTRIP || primType == PRIMTYPETRIFAN)
		drawnTriangles += count >= 3 ? count-2 : 0;
}

void
im3dTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags)
{
	im3dValid = 0;
	(void)flags;	// lighting and vertex layout flags are not used yet
	if(!vk.real || vertices == nil || numVertices <= 0 ||
	   numPipes[PROGRAM_OBJ] == 0 && objVS == VK_NULL_HANDLE)
		return;
	if(numVertices > MAX_IM3D_VERTICES)
		return;
	if(!vk.frameOpen)
		beginFrame();
	if(!vk.frameOpen)
		return;
	ensurePassOpen();
	if(!vk.passOpen)
		return;

	im3dCaster = vk.casterVertexPass;
	memcpy(im3dVertices, vertices, (size_t)numVertices*sizeof(Im3DVertex));
	im3dOffset = (uint32)ringUpload(im3dVertices, (uint64)numVertices*sizeof(Im3DVertex));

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

void
im3dRenderPrimitive(PrimitiveType primType)
{
	if(!im3dValid)
		return;
	if(primType == PRIMTYPETRIFAN){
		// Vulkan has a fan topology, so the triangle list the Direct3D 12 path
		// expands here is not needed; the fan is drawn as a fan.
		drawRingBatch(im3dOffset, im3dNumVertices, primType);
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
	// The identity index sequence is the common case for a batch that was built
	// in order (the caster pass builds exactly that). Expanding and re-uploading
	// it copies the vertices a second time and, in a frame whose batches are
	// large, doubles the ring the pass needs for no change in the draw.
	bool32 identity = 1;
	for(int32 i = 0; i < numIndices; i++)
		if(idx[i] != (uint16)i) {
			identity = 0;
			break;
		}
	if(identity) {
		drawRingBatch(im3dOffset, numIndices, primType);
		return;
	}
	for(int32 i = 0; i < numIndices; i++)
		im3dExpanded[i] = im3dVertices[idx[i]];
	uint32 offset = (uint32)ringUpload(im3dExpanded,
	                                   (uint64)numIndices*sizeof(Im3DVertex));
	drawRingBatch(offset, numIndices, primType);
}

void
im3dEnd(void)
{
	im3dValid = 0;
}

// --- the default geometry pipeline ---------------------------------------

static void
fillVertices(Geometry *geo, InstanceDataHeader *header)
{
	uint8 *mapped = nil;
	if(vkMapMemory(vk.dev, (VkDeviceMemory)header->vertexMemory, 0, VK_WHOLE_SIZE,
	               0, (void**)&mapped) != VK_SUCCESS)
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
	vkUnmapMemory(vk.dev, (VkDeviceMemory)header->vertexMemory);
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
	header->meshes = rwNewT(InstanceMesh, header->numMeshes,
	                        memHint(MEMDUR_EVENT, ID_GEOMETRY));

	uint64 ibytes = (uint64)header->totalNumIndex*2;
	uint8 *indexMapped = nil;
	if(!createBuffer(ibytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	                 (VkBuffer*)&header->indexBuffer,
	                 (VkDeviceMemory*)&header->indexMemory, &indexMapped))
		return;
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
	vkUnmapMemory(vk.dev, (VkDeviceMemory)header->indexMemory);

	uint64 vbytes = (uint64)header->totalNumVertex*header->stride;
	if(!createBuffer(vbytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                 (VkBuffer*)&header->vertexBuffer,
	                 (VkDeviceMemory*)&header->vertexMemory, nil))
		return;
}

void
defaultInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance)
{
	if(!vk.real)
		return;
	if(!reinstance)
		buildMeshes(geo, header);
	if(header->vertexBuffer == VK_NULL_HANDLE)
		return;
	fillVertices(geo, header);
}

void
defaultUninstanceCB(Geometry *geo, InstanceDataHeader *header)
{
	(void)geo;
	if(header->vertexBuffer != VK_NULL_HANDLE){
		if(vk.real)
			vkDeviceWaitIdle(vk.dev);
		vkDestroyBuffer(vk.dev, (VkBuffer)header->vertexBuffer, nil);
		header->vertexBuffer = VK_NULL_HANDLE;
	}
	if(header->vertexMemory != VK_NULL_HANDLE){
		vkFreeMemory(vk.dev, (VkDeviceMemory)header->vertexMemory, nil);
		header->vertexMemory = VK_NULL_HANDLE;
	}
	if(header->indexBuffer != VK_NULL_HANDLE){
		vkDestroyBuffer(vk.dev, (VkBuffer)header->indexBuffer, nil);
		header->indexBuffer = VK_NULL_HANDLE;
	}
	if(header->indexMemory != VK_NULL_HANDLE){
		vkFreeMemory(vk.dev, (VkDeviceMemory)header->indexMemory, nil);
		header->indexMemory = VK_NULL_HANDLE;
	}
	if(header->meshes){
		rwFree(header->meshes);
		header->meshes = nil;
	}
}

void
defaultRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	Camera *cam = (Camera*)engine->currentCamera;
	if(cam == nil || !vk.real)
		return;
	if(!vk.frameOpen)
		beginFrame();
	if(!vk.frameOpen)
		return;
	ensurePassOpen();
	if(!vk.passOpen)
		return;

	RawMatrix world, worldview, combined;
	convMatrix(&world, atomic->getFrame()->getLTM());
	RawMatrix::mult(&worldview, &world, &cam->devView);
	RawMatrix::mult(&combined, &worldview, &cam->devProj);
	const float *combinedf = (const float*)&combined;

	stockBeginAtomic(atomic, &world, combinedf, cam);

	VkDeviceSize vertexOffset = 0;
	VkBuffer vertexBuffer = (VkBuffer)header->vertexBuffer;
	vkCmdBindVertexBuffers(vk.cmd[vk.frame], 0, 1, &vertexBuffer, &vertexOffset);
	vkCmdBindIndexBuffer(vk.cmd[vk.frame], (VkBuffer)header->indexBuffer, 0,
	                     VK_INDEX_TYPE_UINT16);

	VkPrimitiveTopology topology = header->strip ?
		VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP :
		VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

	InstanceMesh *inst = header->meshes;
	for(uint32 i = 0; i < header->numMeshes; i++, inst++){
		Material *m = inst->material;
		if(m == nil)
			continue;
		Raster *raster = m->texture ? m->texture->raster : nil;
		if(!stockBindMesh(m, raster, nil, nil, topology, PROGRAM_STOCK))
			continue;
		// The indices were rebased on the mesh's first vertex at instance time,
		// so the draw puts that vertex back: without it every mesh whose range
		// does not start at zero reads another mesh's vertices and the model
		// comes out as triangles strung between parts of itself.
		vkCmdDrawIndexed(vk.cmd[vk.frame], inst->numIndices, 1, inst->startIndex,
		                 inst->minVert, 0);
		drawCalls++;
		if(header->strip){
			if(inst->numIndices >= 3)
				drawnTriangles += inst->numIndices-2;
		}else
			drawnTriangles += inst->numIndices/3;
	}
}

// --- pipeline object -----------------------------------------------------

// The trampolines the base class calls: instance data for a geometry, and a
// render for one atomic. A caller that only renders still gets a vertex buffer,
// the way the Direct3D 9 wrapper does.
static void
pipeInstance(ObjPipeline *pipe, Atomic *atomic)
{
	Geometry *geo = atomic->geometry;
	if(geo == nil)
		return;
	// Already instanced: the geometry carries data for this pipeline.
	if(geo->flags & Geometry::NATIVE)
		return;

	InstanceDataHeader *header = (InstanceDataHeader*)geo->instData;
	if(header && header->platform != PLATFORM_VULKAN){
		// Data from another backend: it is not ours to read.
		pipe->uninstanceCB(geo, header);
		rwFree(header);
		geo->instData = nil;
		header = nil;
	}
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
		memset(header, 0, sizeof(*header));
		header->platform = PLATFORM_VULKAN;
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
	pipeInstance(pipe, atomic);
	InstanceDataHeader *header = (InstanceDataHeader*)atomic->geometry->instData;
	if(header == nil || header->platform != PLATFORM_VULKAN)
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
	this->rw::ObjPipeline::init(PLATFORM_VULKAN);
	this->instanceCB = nil;
	this->uninstanceCB = nil;
	this->renderCB = nil;
}

ObjPipeline*
ObjPipeline::create(void)
{
	ObjPipeline *pipeline = rwNewT(ObjPipeline, 1,
	                               memHint(MEMDUR_GLOBAL, ID_GEOMETRY));
	pipeline->init();
	pipeline->impl.instance = trampolineInstance;
	pipeline->impl.uninstance = trampolineUninstance;
	pipeline->impl.render = trampolineRender;
	return pipeline;
}

ObjPipeline*
makeDefaultPipeline(void)
{
	ObjPipeline *pipeline = ObjPipeline::create();
	pipeline->instanceCB = defaultInstanceCB;
	pipeline->uninstanceCB = defaultUninstanceCB;
	pipeline->renderCB = defaultRenderCB;
	return pipeline;
}

// --- lifetime ------------------------------------------------------------

bool32
objOpen(void)
{
	if(!vk.real)
		return 1;

	VkShaderModuleCreateInfo info;
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	info.codeSize = obj_vs_spirv_size;
	info.pCode = obj_vs_spirv;
	if(vkCreateShaderModule(vk.dev, &info, nil, &objVS) != VK_SUCCESS)
		return 0;
	info.codeSize = obj_ps_spirv_size;
	info.pCode = obj_ps_spirv;
	if(vkCreateShaderModule(vk.dev, &info, nil, &objPS) != VK_SUCCESS)
		return 0;

	info.codeSize = stock_vs_spirv_size;
	info.pCode = stock_vs_spirv;
	if(vkCreateShaderModule(vk.dev, &info, nil, &stockVS) != VK_SUCCESS)
		return 0;
	info.codeSize = stock_ps_spirv_size;
	info.pCode = stock_ps_spirv;
	if(vkCreateShaderModule(vk.dev, &info, nil, &stockPS) != VK_SUCCESS)
		return 0;

	info.codeSize = neo_vs_spirv_size;
	info.pCode = neo_vs_spirv;
	if(vkCreateShaderModule(vk.dev, &info, nil, &neoVS) != VK_SUCCESS)
		return 0;
	info.codeSize = neo_ps_spirv_size;
	info.pCode = neo_ps_spirv;
	if(vkCreateShaderModule(vk.dev, &info, nil, &neoPS) != VK_SUCCESS)
		return 0;

	for(uint32 program = 0; program < NUM_OBJ_PROGRAMS; program++)
		numPipes[program] = 0;
	objWarmPipelines(PROGRAM_OBJ);
	objWarmPipelines(PROGRAM_STOCK);
	objWarmPipelines(PROGRAM_NEO);
	// The material effect's program belongs to vkmatfx.cpp, which may open
	// before or after this: warm it only once its modules are there.
	VkShaderModule matfxvs, matfxps;
	matfxProgram(&matfxvs, &matfxps);
	if(matfxvs != VK_NULL_HANDLE && matfxps != VK_NULL_HANDLE)
		objWarmPipelines(PROGRAM_MATFX);

	logLine("object pass ready: %u pipelines (Im3D), %u (stock), %u (matfx), %u (neo)\n",
	        numPipes[PROGRAM_OBJ], numPipes[PROGRAM_STOCK],
	        numPipes[PROGRAM_MATFX], numPipes[PROGRAM_NEO]);
	return 1;
}

void
objWarmPipelines(ObjProgram program)
{
	// The two states every frame reaches: opaque geometry (depth test and write,
	// no blend) and a cut-out that blends. Creating them here means the first
	// map frame does not stall on a pipeline compile.
	uint32 savedSrc = stateCache.srcBlend, savedDst = stateCache.destBlend;
	uint32 savedZWrite = stateCache.zWrite, savedZTest = stateCache.zTest;
	uint32 savedCull = stateCache.cullMode;

	stateCache.srcBlend = BLENDONE;
	stateCache.destBlend = BLENDZERO;
	stateCache.zWrite = 1;
	stateCache.zTest = 1;
	stateCache.cullMode = CULLNONE;
	pipelineFor(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, program);
	pipelineFor(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, program);
	if(program == PROGRAM_OBJ)
		pipelineFor(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, program);

	stateCache.srcBlend = BLENDSRCALPHA;
	stateCache.destBlend = BLENDINVSRCALPHA;
	pipelineFor(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, program);
	pipelineFor(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, program);

	if(program == PROGRAM_MATFX || program == PROGRAM_NEO){
		// Both premultiply their passes and are drawn with a source blend of
		// one over inverse source alpha.
		stateCache.srcBlend = BLENDONE;
		pipelineFor(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, program);
		pipelineFor(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, program);
	}

	stateCache.srcBlend = savedSrc;
	stateCache.destBlend = savedDst;
	stateCache.zWrite = savedZWrite;
	stateCache.zTest = savedZTest;
	stateCache.cullMode = savedCull;
}

void
objClose(void)
{
	if(vk.dev == VK_NULL_HANDLE)
		return;
	for(uint32 program = 0; program < NUM_OBJ_PROGRAMS; program++){
		for(uint32 i = 0; i < numPipes[program]; i++){
			if(pipes[program][i].pipeline){
				vkDestroyPipeline(vk.dev, pipes[program][i].pipeline, nil);
				pipes[program][i].pipeline = VK_NULL_HANDLE;
			}
			if(pipes[program][i].scenePipeline){
				vkDestroyPipeline(vk.dev, pipes[program][i].scenePipeline, nil);
				pipes[program][i].scenePipeline = VK_NULL_HANDLE;
			}
		}
		numPipes[program] = 0;
	}
	if(objVS){ vkDestroyShaderModule(vk.dev, objVS, nil); objVS = VK_NULL_HANDLE; }
	if(objPS){ vkDestroyShaderModule(vk.dev, objPS, nil); objPS = VK_NULL_HANDLE; }
	if(neoVS){ vkDestroyShaderModule(vk.dev, neoVS, nil); neoVS = VK_NULL_HANDLE; }
	if(neoPS){ vkDestroyShaderModule(vk.dev, neoPS, nil); neoPS = VK_NULL_HANDLE; }
}

}
}
#endif	// RW_VULKAN
