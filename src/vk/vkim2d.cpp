// The immediate-mode path: one pipeline per topology, one texture, two rings.
//
// The shader is the same HLSL the Direct3D 12 backend compiles from a string,
// compiled to SPIR-V by dxc at build time (shaders/make_spirv.py) and loaded
// here as a word array, so the build needs no shader compiler and the vertex
// arithmetic is the same one Direct3D 9 does. What Vulkan changes is the shape
// of the submission: the topology is part of the pipeline (Vulkan 1.0 has no
// dynamic topology), the constants and the vertices come out of rings the CPU
// writes, and each draw takes a descriptor set of its own because the texture
// can change between draws and a set a recorded command buffer references must
// not be rewritten.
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

#ifdef RW_VULKAN

#include "vkimpl.h"

namespace rw {
namespace vulkan {

#include "shaders/obj/im2d_vs.inc"
#include "shaders/obj/im2d_ps.inc"

// The white texture every untextured draw binds.
static VkImageView whiteView;
static VkFormat builtFormat;
static bool32 builtValid;

// The 2D path's pipeline is its state: Vulkan 1.0 has no dynamic blend and no
// dynamic depth, so the blend factors, the depth test and the depth write are
// all part of the pipeline. A frame asks for a handful of combinations and the
// cache builds a handful of pipelines.
//
// Two of those combinations are not decoration. The radar's disc is cut by an
// Im2D draw with SRCBLEND ZERO, DESTBLEND ONE and the depth write on: no colour
// is written, the corners get the near depth, and the map tiles drawn after it
// are depth-tested against that. With no depth on this path the mask did
// nothing and the map bled out of the ring as a square.
struct Im2DKey
{
	uint32 topology;
	uint32 srcBlend;
	uint32 dstBlend;
	uint32 srcAlpha;
	uint32 dstAlpha;
	uint32 zTest;
	uint32 zWrite;
};

enum { IM2D_PIPE_MAX = 48 };

static Im2DKey pipeKeys[IM2D_PIPE_MAX];
static VkPipeline pipeCache[IM2D_PIPE_MAX];
// The same state for Coral's float scene pass, which Vulkan calls incompatible
// with the window's: its colour format is the float target. Built on demand, so
// a run whose [Coral] Hdr is off never creates one.
static VkPipeline pipeCacheScene[IM2D_PIPE_MAX];
static uint32 numIm2DPipes;

enum { NUM_TOPOLOGIES = 6 };

// The topologies the 2D path is asked for, in the order the key's topology
// field stores them.
static VkPrimitiveTopology topologyTable[NUM_TOPOLOGIES] = {
	VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
	VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
	VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
	VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
	VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
};

static VkBuffer
createHostBuffer(uint64 size, VkBufferUsageFlags usage, VkDeviceMemory *memory,
                 uint8 **mapped)
{
	VkBufferCreateInfo buf;
	memset(&buf, 0, sizeof(buf));
	buf.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	buf.size = size;
	buf.usage = usage;
	buf.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VkBuffer buffer;
	if(vkCreateBuffer(vk.dev, &buf, nil, &buffer) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	VkMemoryRequirements req;
	vkGetBufferMemoryRequirements(vk.dev, buffer, &req);
	VkMemoryAllocateInfo alloc;
	memset(&alloc, 0, sizeof(alloc));
	alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	alloc.allocationSize = req.size;
	uint32 type = findMemoryType(req.memoryTypeBits,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	alloc.memoryTypeIndex = type;
	if(type == 0xFFFFFFFF || vkAllocateMemory(vk.dev, &alloc, nil, memory) != VK_SUCCESS){
		vkDestroyBuffer(vk.dev, buffer, nil);
		return VK_NULL_HANDLE;
	}
	vkBindBufferMemory(vk.dev, buffer, *memory, 0);
	if(mapped && vkMapMemory(vk.dev, *memory, 0, size, 0, (void**)mapped) != VK_SUCCESS){
		vkDestroyBuffer(vk.dev, buffer, nil);
		vkFreeMemory(vk.dev, *memory, nil);
		*memory = VK_NULL_HANDLE;
		return VK_NULL_HANDLE;
	}
	return buffer;
}

static bool32
createSetLayouts(void)
{
	VkDescriptorSetLayoutBinding bindings[2];
	VkDescriptorSetLayoutCreateInfo info;

	// Set 0: the frame's constants, read with a dynamic offset out of a ring.
	// Two bindings, because the material effect's program reads the stock block
	// and its own: binding 0 is the draw's 704-byte block, binding 1 the
	// effect's 112. A draw that is not an effect still binds both descriptors;
	// its shader simply does not name the second one.
	memset(bindings, 0, sizeof(bindings));
	for(uint32 i = 0; i < 2; i++){
		bindings[i].binding = i;
		bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
		bindings[i].descriptorCount = 1;
		bindings[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT;
	}
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	info.bindingCount = 2;
	info.pBindings = bindings;
	if(vkCreateDescriptorSetLayout(vk.dev, &info, nil, &vk.setLayouts[DESC_SET_PARAMS]) != VK_SUCCESS)
		return 0;

	// Set 1: the draw's textures. Binding 0 is the diffuse texture every
	// program knows; binding 1 is the material effect's second one - the
	// environment map - and a draw that has none binds white there.
	memset(bindings, 0, sizeof(bindings));
	for(uint32 i = 0; i < 2; i++){
		bindings[i].binding = i;
		bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
		bindings[i].descriptorCount = 1;
		bindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	}
	info.bindingCount = 2;
	info.pBindings = bindings;
	if(vkCreateDescriptorSetLayout(vk.dev, &info, nil, &vk.setLayouts[DESC_SET_TEXTURES]) != VK_SUCCESS)
		return 0;

	// Set 2: the draw's sampler. One sampler serves both images: the effect
	// samples its environment map with the state the diffuse texture was drawn
	// with, the way Direct3D 9 leaves stage 1 at the engine's state.
	memset(bindings, 0, sizeof(bindings));
	bindings[0].binding = 0;
	bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
	bindings[0].descriptorCount = 1;
	bindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	info.bindingCount = 1;
	info.pBindings = bindings;
	if(vkCreateDescriptorSetLayout(vk.dev, &info, nil, &vk.setLayouts[DESC_SET_SAMPLERS]) != VK_SUCCESS)
		return 0;
	return 1;
}

static bool32
createSamplers(void)
{
	// The sampler table: point/linear x clamp/wrap.
	for(uint32 i = 0; i < NUM_SAMPLER_STATES; i++){
		bool32 wrap = (i & 2) != 0;
		bool32 linear = (i & 1) != 0;
		VkSamplerCreateInfo info;
		memset(&info, 0, sizeof(info));
		info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
		info.magFilter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
		info.minFilter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
		info.mipmapMode = linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
		info.addressModeU = wrap ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
		info.addressModeV = info.addressModeU;
		info.addressModeW = info.addressModeU;
		info.anisotropyEnable = VK_FALSE;
		info.maxAnisotropy = 1.0f;
		// Without this the sampler's LOD range is 0..0, which means the base
		// level is the only one it can ever read: every texture is sampled at
		// full resolution however far away and however grazing the angle, and
		// a wall at five metres turns into vertical streaks. The laziest
		// possible default, and the one a zeroed VkSamplerCreateInfo gives you.
		info.minLod = 0.0f;
		info.maxLod = VK_LOD_CLAMP_NONE;
		info.compareEnable = VK_FALSE;
		info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
		info.unnormalizedCoordinates = VK_FALSE;
		if(vkCreateSampler(vk.dev, &info, nil, &vk.samplers[i]) != VK_SUCCESS)
			return 0;
	}
	return 1;
}

static VkPipeline
createPipelineFor(const Im2DKey *key, VkRenderPass pass)
{
	VkPrimitiveTopology topology = topologyTable[key->topology];

	VkPipelineShaderStageCreateInfo stages[2];
	memset(stages, 0, sizeof(stages));
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = vk.im2dVS;
	stages[0].pName = "VSMain";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = vk.im2dPS;
	stages[1].pName = "PSMain";

	VkVertexInputBindingDescription binding;
	binding.binding = 0;
	binding.stride = sizeof(Im2DVertex);
	binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

	VkVertexInputAttributeDescription attributes[3];
	memset(attributes, 0, sizeof(attributes));
	attributes[0].location = 0;
	attributes[0].binding = 0;
	attributes[0].format = VK_FORMAT_R32G32B32A32_SFLOAT;
	attributes[0].offset = (uint32)offsetof(Im2DVertex, x);
	attributes[1].location = 1;
	attributes[1].binding = 0;
	attributes[1].format = VK_FORMAT_B8G8R8A8_UNORM;
	attributes[1].offset = (uint32)offsetof(Im2DVertex, color);
	attributes[2].location = 2;
	attributes[2].binding = 0;
	attributes[2].format = VK_FORMAT_R32G32_SFLOAT;
	attributes[2].offset = (uint32)offsetof(Im2DVertex, u);

	VkPipelineVertexInputStateCreateInfo vertexInput;
	memset(&vertexInput, 0, sizeof(vertexInput));
	vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vertexInput.vertexBindingDescriptionCount = 1;
	vertexInput.pVertexBindingDescriptions = &binding;
	vertexInput.vertexAttributeDescriptionCount = 3;
	vertexInput.pVertexAttributeDescriptions = attributes;

	VkPipelineInputAssemblyStateCreateInfo assembly;
	memset(&assembly, 0, sizeof(assembly));
	assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	assembly.topology = topology;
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
	raster.cullMode = VK_CULL_MODE_NONE;
	raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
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
	// A depth write needs the test enabled, which is what Direct3D 9 does too:
	// its device switches ZENABLE on and the function to ALWAYS when a caller
	// asks to write depth without testing (setDepthWrite in d3ddevice.cpp).
	// Without this the radar's mask - no test, write on - writes nothing, and
	// the map bleeds out of its ring as a square.
	depth.depthTestEnable = (key->zTest || key->zWrite) ? VK_TRUE : VK_FALSE;
	depth.depthWriteEnable = key->zWrite ? VK_TRUE : VK_FALSE;
	// The test is less-or-equal, as Direct3D 9's is, and the radar's disc shows
	// why: the mask is drawn at NearScreenZ and the map's tiles at
	// NearScreenZ + 0.0001f, so the tiles are rejected where the mask wrote
	// while the ring, drawn at NearScreenZ, is not. A stricter test cuts the
	// ring too.
	depth.depthCompareOp = key->zTest ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_ALWAYS;
	depth.stencilTestEnable = VK_FALSE;

	VkPipelineColorBlendAttachmentState blend;
	memset(&blend, 0, sizeof(blend));
	blend.blendEnable = VK_TRUE;
	blend.srcColorBlendFactor = blendFactor(key->srcBlend);
	blend.dstColorBlendFactor = blendFactor(key->dstBlend);
	// The alpha factors are in the key, not copied from the colour ones. Two
	// draws here are composites that must not touch the destination alpha: the
	// radar's depth-only disc (ZERO/ONE) and Neo's reflection mask multiply
	// (ZERO/SRC_COLOR), which keeps the alpha the reflection pass cleared with.
	blend.srcAlphaBlendFactor = blendFactor(key->srcAlpha);
	blend.dstAlphaBlendFactor = blendFactor(key->dstAlpha);
	blend.colorBlendOp = VK_BLEND_OP_ADD;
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
		printf("vulkan: pipeline creation failed for topology %d: %d\n",
		       (int)topology, (int)r);
		return VK_NULL_HANDLE;
	}
	return pipeline;
}

// The alpha factors a colour pair implies. Direct3D 9 drives both channels with
// the one pair, and a colour factor used on alpha means its alpha component - so
// ZERO/SRC_COLOR would multiply the destination alpha by the source's. The two
// composites in this path do not want that: the radar's disc writes depth and no
// colour, and Neo's reflection mask multiplies colour while leaving the
// reflection's alpha alone. Both are said here, once, so the key carries them.
static void
alphaFactorsFor(uint32 srcBlend, uint32 dstBlend, uint32 *srcAlpha, uint32 *dstAlpha)
{
	if(srcBlend == BLENDZERO && (dstBlend == BLENDSRCCOLOR || dstBlend == BLENDONE)){
		*srcAlpha = BLENDZERO;
		*dstAlpha = BLENDONE;
		return;
	}
	*srcAlpha = srcBlend;
	*dstAlpha = dstBlend;
}

static VkPipeline
pipelineFor(VkPrimitiveTopology topology, uint32 srcBlend, uint32 dstBlend,
            uint32 zTest, uint32 zWrite)
{
	Im2DKey key;
	key.topology = 0;
	for(uint32 i = 0; i < NUM_TOPOLOGIES; i++)
		if(topologyTable[i] == topology)
			key.topology = i;
	key.srcBlend = srcBlend;
	key.dstBlend = dstBlend;
	alphaFactorsFor(srcBlend, dstBlend, &key.srcAlpha, &key.dstAlpha);
	key.zTest = zTest ? 1 : 0;
	key.zWrite = zWrite ? 1 : 0;
	bool32 scene = vk.passScene != 0;

	for(uint32 i = 0; i < numIm2DPipes; i++)
		if(pipeKeys[i].topology == key.topology &&
		   pipeKeys[i].srcBlend == key.srcBlend &&
		   pipeKeys[i].dstBlend == key.dstBlend &&
		   pipeKeys[i].srcAlpha == key.srcAlpha &&
		   pipeKeys[i].dstAlpha == key.dstAlpha &&
		   pipeKeys[i].zTest == key.zTest &&
		   pipeKeys[i].zWrite == key.zWrite){
			VkPipeline &slot = scene ? pipeCacheScene[i] : pipeCache[i];
			if(slot == VK_NULL_HANDLE)
				slot = createPipelineFor(&key,
				                         scene ? vk.scenePass : vk.renderPass);
			return slot;
		}

	if(numIm2DPipes >= IM2D_PIPE_MAX){
		static bool32 said;
		if(!said){
			said = 1;
			printf("vulkan: the 2D pipeline cache is full (%d)\n", IM2D_PIPE_MAX);
		}
		return VK_NULL_HANDLE;
	}
	VkPipeline pipeline = createPipelineFor(&key,
	                                        scene ? vk.scenePass : vk.renderPass);
	if(pipeline == VK_NULL_HANDLE)
		return VK_NULL_HANDLE;
	pipeKeys[numIm2DPipes] = key;
	pipeCache[numIm2DPipes] = scene ? VK_NULL_HANDLE : pipeline;
	pipeCacheScene[numIm2DPipes] = scene ? pipeline : VK_NULL_HANDLE;
	numIm2DPipes++;
	return pipeline;
}

static bool32
createPipelines(void)
{
	if(vk.im2dVS == VK_NULL_HANDLE || vk.im2dPS == VK_NULL_HANDLE)
		return 0;
	numIm2DPipes = 0;
	// The states a frame actually asks for, built here so the first radar or
	// the first faded sprite does not compile a pipeline mid-frame: replace
	// (ONE/ZERO), source alpha over inverse, additive, the radar's depth-only
	// mask (ZERO/ONE, no depth test but the write on) and the multiply that
	// Neo's reflection mask uses (ZERO/SRC_COLOR).
	static const uint32 states[][4] = {
		{ BLENDONE, BLENDZERO, 0, 0 },
		{ BLENDSRCALPHA, BLENDINVSRCALPHA, 0, 0 },
		{ BLENDONE, BLENDONE, 0, 0 },
		{ BLENDSRCALPHA, BLENDINVSRCALPHA, 1, 0 },
		{ BLENDZERO, BLENDONE, 0, 1 },
		{ BLENDZERO, BLENDSRCCOLOR, 0, 0 },
	};
	for(uint32 i = 0; i < NUM_TOPOLOGIES; i++){
		// A point list needs the shader to write PointSize, and HLSL has no
		// such output: Vulkan reports it as a pipeline error, so the point
		// topology is left unbuilt rather than built wrongly. Nothing in the
		// 2D path draws points; the object pass has its own pipeline.
		if(topologyTable[i] == VK_PRIMITIVE_TOPOLOGY_POINT_LIST)
			continue;
		for(uint32 s = 0; s < nelem(states); s++)
			if(pipelineFor(topologyTable[i], states[s][0], states[s][1],
			               states[s][2], states[s][3]) == VK_NULL_HANDLE)
				return 0;
	}
	return 1;
}

static void
destroyPipelines(void)
{
	for(uint32 i = 0; i < numIm2DPipes; i++){
		if(pipeCache[i]){
			vkDestroyPipeline(vk.dev, pipeCache[i], nil);
			pipeCache[i] = VK_NULL_HANDLE;
		}
		if(pipeCacheScene[i]){
			vkDestroyPipeline(vk.dev, pipeCacheScene[i], nil);
			pipeCacheScene[i] = VK_NULL_HANDLE;
		}
	}
	numIm2DPipes = 0;
}

static bool32
createWhiteTexture(void)
{
	if(whiteView != VK_NULL_HANDLE)
		return 1;

	// A 1x1 white image: what Direct3D 9 returns for a stage with no texture,
	// and what a shader whose flags say "no map" samples and ignores.
	RasterExt tmp;
	memset(&tmp, 0, sizeof(tmp));
	tmp.width = 1;
	tmp.height = 1;
	tmp.bpp = 4;
	tmp.layout = VK_IMAGE_LAYOUT_UNDEFINED;
	if(!createImage(1, 1, VK_FORMAT_R8G8B8A8_UNORM, 1,
	                VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT,
	                &vk.whiteImage, &vk.whiteMemory))
		return 0;
	tmp.image = (VkHandle)vk.whiteImage;
	uint8 white[4] = { 255, 255, 255, 255 };
	if(!uploadTexture(&tmp, 0, white, 4)){
		vkDestroyImage(vk.dev, vk.whiteImage, nil);
		vkFreeMemory(vk.dev, vk.whiteMemory, nil);
		vk.whiteImage = VK_NULL_HANDLE;
		vk.whiteMemory = VK_NULL_HANDLE;
		return 0;
	}
	waitForUploads();
	whiteView = createView(vk.whiteImage, VK_FORMAT_R8G8B8A8_UNORM, 1,
	                       VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT);
	return whiteView != VK_NULL_HANDLE;
}

bool32
im2dOpen(void)
{
	if(!vk.real)
		return 1;	// the counted path has nothing to create

	VkShaderModuleCreateInfo moduleInfo;
	memset(&moduleInfo, 0, sizeof(moduleInfo));
	moduleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	moduleInfo.codeSize = im2d_vs_spirv_size;
	moduleInfo.pCode = im2d_vs_spirv;
	if(vkCreateShaderModule(vk.dev, &moduleInfo, nil, &vk.im2dVS) != VK_SUCCESS)
		return 0;
	moduleInfo.codeSize = im2d_ps_spirv_size;
	moduleInfo.pCode = im2d_ps_spirv;
	if(vkCreateShaderModule(vk.dev, &moduleInfo, nil, &vk.im2dPS) != VK_SUCCESS)
		return 0;

	if(!createSetLayouts())
		return 0;

	VkPipelineLayoutCreateInfo layoutInfo;
	memset(&layoutInfo, 0, sizeof(layoutInfo));
	layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	layoutInfo.setLayoutCount = 3;
	layoutInfo.pSetLayouts = vk.setLayouts;
	if(vkCreatePipelineLayout(vk.dev, &layoutInfo, nil, &vk.pipeLayout) != VK_SUCCESS)
		return 0;

	if(!createSamplers())
		return 0;

	vk.constRing.size = CONST_RING_SIZE;
	vk.constRing.buffer = createHostBuffer(CONST_RING_SIZE,
		VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &vk.constRing.memory, &vk.constRing.ptr);
	if(vk.constRing.buffer == VK_NULL_HANDLE)
		return 0;
	vk.vertexRing.size = VERTEX_RING_SIZE;
	vk.vertexRing.buffer = createHostBuffer(VERTEX_RING_SIZE,
		VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vk.vertexRing.memory, &vk.vertexRing.ptr);
	if(vk.vertexRing.buffer == VK_NULL_HANDLE)
		return 0;
	// The caster pass's own vertices: see CASTER_RING_SIZE. Same shape as the
	// frame ring, three times the room, and no other draw ever writes it.
	vk.casterRing.size = CASTER_RING_SIZE;
	vk.casterRing.buffer = createHostBuffer(CASTER_RING_SIZE,
		VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vk.casterRing.memory, &vk.casterRing.ptr);
	if(vk.casterRing.buffer == VK_NULL_HANDLE)
		return 0;
	vk.constRing.used = 0;
	vk.vertexRing.used = 0;
	vk.casterRing.used = 0;

	// The frame's parameters and the four samplers are written once and never
	// reset, so they live in a pool of their own.
	VkDescriptorPoolSize sizes[2];
	sizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
	sizes[0].descriptorCount = 2;	// the draw's block and the effect's
	sizes[1].type = VK_DESCRIPTOR_TYPE_SAMPLER;
	sizes[1].descriptorCount = NUM_SAMPLER_STATES;
	VkDescriptorPoolCreateInfo poolInfo;
	memset(&poolInfo, 0, sizeof(poolInfo));
	poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	poolInfo.maxSets = 1 + NUM_SAMPLER_STATES;
	poolInfo.poolSizeCount = 2;
	poolInfo.pPoolSizes = sizes;
	if(vkCreateDescriptorPool(vk.dev, &poolInfo, nil, &vk.staticPool) != VK_SUCCESS)
		return 0;

	VkDescriptorSetAllocateInfo allocInfo;
	memset(&allocInfo, 0, sizeof(allocInfo));
	allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	allocInfo.descriptorPool = vk.staticPool;
	allocInfo.descriptorSetCount = 1;
	allocInfo.pSetLayouts = &vk.setLayouts[DESC_SET_PARAMS];
	if(vkAllocateDescriptorSets(vk.dev, &allocInfo, &vk.paramsSet) != VK_SUCCESS)
		return 0;

	VkDescriptorBufferInfo bufferInfo[2];
	memset(bufferInfo, 0, sizeof(bufferInfo));
	bufferInfo[0].buffer = vk.constRing.buffer;
	bufferInfo[0].offset = 0;
	// One block's worth, and the block is the largest record a pass binds: the
	// stock object pass needs 704 bytes (matrices, lights, material, fog), and a
	// range smaller than the block leaves everything past it reading zeros -
	// which looks like "unlit and untextured", not like an error.
	bufferInfo[0].range = 768;
	// The effect's block is its own range, and it has to be as large as the
	// block (112 bytes) for the same reason.
	bufferInfo[1].buffer = vk.constRing.buffer;
	bufferInfo[1].offset = 0;
	bufferInfo[1].range = 256;
	VkWriteDescriptorSet write[2];
	memset(write, 0, sizeof(write));
	for(uint32 i = 0; i < 2; i++){
		write[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		write[i].dstSet = vk.paramsSet;
		write[i].dstBinding = i;
		write[i].descriptorCount = 1;
		write[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
		write[i].pBufferInfo = &bufferInfo[i];
	}
	vkUpdateDescriptorSets(vk.dev, 2, write, 0, nil);

	for(uint32 i = 0; i < NUM_SAMPLER_STATES; i++){
		VkDescriptorSetAllocateInfo samplerAlloc;
		memset(&samplerAlloc, 0, sizeof(samplerAlloc));
		samplerAlloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
		samplerAlloc.descriptorPool = vk.staticPool;
		samplerAlloc.descriptorSetCount = 1;
		samplerAlloc.pSetLayouts = &vk.setLayouts[DESC_SET_SAMPLERS];
		if(vkAllocateDescriptorSets(vk.dev, &samplerAlloc, &vk.samplerSets[i]) != VK_SUCCESS)
			return 0;
		VkDescriptorImageInfo imageInfo;
		memset(&imageInfo, 0, sizeof(imageInfo));
		imageInfo.sampler = vk.samplers[i];
		VkWriteDescriptorSet samplerWrite;
		memset(&samplerWrite, 0, sizeof(samplerWrite));
		samplerWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		samplerWrite.dstSet = vk.samplerSets[i];
		samplerWrite.dstBinding = 0;
		samplerWrite.descriptorCount = 1;
		samplerWrite.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
		samplerWrite.pImageInfo = &imageInfo;
		vkUpdateDescriptorSets(vk.dev, 1, &samplerWrite, 0, nil);
	}

	// One texture pool per in-flight frame: the sets a frame hands out are
	// reset when that frame's fence has passed, which is beginFrame's first
	// wait.
	for(uint32 i = 0; i < NUM_BUFFERS; i++){
		VkDescriptorPoolSize texSize;
		texSize.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
		texSize.descriptorCount = 2*MAX_DESC_SETS_PER_FRAME;
		VkDescriptorPoolCreateInfo texPool;
		memset(&texPool, 0, sizeof(texPool));
		texPool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
		texPool.maxSets = MAX_DESC_SETS_PER_FRAME;
		texPool.poolSizeCount = 1;
		texPool.pPoolSizes = &texSize;
		if(vkCreateDescriptorPool(vk.dev, &texPool, nil, &vk.framePool[i]) != VK_SUCCESS)
			return 0;
	}

	if(!createWhiteTexture())
		return 0;
	if(!createPipelines())
		return 0;
	builtFormat = vk.colourFormat;
	builtValid = VK_TRUE;
	return 1;
}

void
im2dClose(void)
{
	if(vk.dev == VK_NULL_HANDLE)
		return;
	vkDeviceWaitIdle(vk.dev);
	destroyPipelines();
	for(uint32 i = 0; i < NUM_BUFFERS; i++)
		if(vk.framePool[i]){ vkDestroyDescriptorPool(vk.dev, vk.framePool[i], nil); vk.framePool[i] = VK_NULL_HANDLE; }
	if(vk.staticPool){ vkDestroyDescriptorPool(vk.dev, vk.staticPool, nil); vk.staticPool = VK_NULL_HANDLE; }
	if(whiteView){ vkDestroyImageView(vk.dev, whiteView, nil); whiteView = VK_NULL_HANDLE; }
	if(vk.whiteImage){ vkDestroyImage(vk.dev, vk.whiteImage, nil); vk.whiteImage = VK_NULL_HANDLE; }
	if(vk.whiteMemory){ vkFreeMemory(vk.dev, vk.whiteMemory, nil); vk.whiteMemory = VK_NULL_HANDLE; }
	if(vk.im2dVS){ vkDestroyShaderModule(vk.dev, vk.im2dVS, nil); vk.im2dVS = VK_NULL_HANDLE; }
	if(vk.im2dPS){ vkDestroyShaderModule(vk.dev, vk.im2dPS, nil); vk.im2dPS = VK_NULL_HANDLE; }
	if(vk.pipeLayout){ vkDestroyPipelineLayout(vk.dev, vk.pipeLayout, nil); vk.pipeLayout = VK_NULL_HANDLE; }
	for(uint32 i = 0; i < 3; i++)
		if(vk.setLayouts[i]){ vkDestroyDescriptorSetLayout(vk.dev, vk.setLayouts[i], nil); vk.setLayouts[i] = VK_NULL_HANDLE; }
	for(uint32 i = 0; i < NUM_SAMPLER_STATES; i++)
		if(vk.samplers[i]){ vkDestroySampler(vk.dev, vk.samplers[i], nil); vk.samplers[i] = VK_NULL_HANDLE; }
	if(vk.constRing.buffer){ vkDestroyBuffer(vk.dev, vk.constRing.buffer, nil); vk.constRing.buffer = VK_NULL_HANDLE; }
	if(vk.constRing.memory){ vkFreeMemory(vk.dev, vk.constRing.memory, nil); vk.constRing.memory = VK_NULL_HANDLE; }
	if(vk.vertexRing.buffer){ vkDestroyBuffer(vk.dev, vk.vertexRing.buffer, nil); vk.vertexRing.buffer = VK_NULL_HANDLE; }
	if(vk.vertexRing.memory){ vkFreeMemory(vk.dev, vk.vertexRing.memory, nil); vk.vertexRing.memory = VK_NULL_HANDLE; }
	if(vk.casterRing.buffer){ vkDestroyBuffer(vk.dev, vk.casterRing.buffer, nil); vk.casterRing.buffer = VK_NULL_HANDLE; }
	if(vk.casterRing.memory){ vkFreeMemory(vk.dev, vk.casterRing.memory, nil); vk.casterRing.memory = VK_NULL_HANDLE; }
	builtValid = VK_FALSE;
}

void
im2dNewFrame(void)
{
	vk.constRing.used = 0;
	vk.vertexRing.used = 0;
	vk.casterRing.used = 0;
	// The pool for this in-flight slot: the fence that guarded it has passed,
	// so the sets it handed out two frames ago are free again.
	if(vk.framePool[vk.frame])
		vkResetDescriptorPool(vk.dev, vk.framePool[vk.frame], 0);
}

// A block of the constant ring, 256-byte aligned as a dynamic offset expects.
static uint32
allocConstants(uint32 size, uint8 **cpu)
{
	uint64 bytes = (uint64)((size + 255) & ~255u);
	// The ring is split into one region per in-flight frame. A frame's blocks
	// must not land where the previous frame's draws are still reading them
	// from: the fence that passed when this frame began is two frames old, so
	// its own region is free while the other slot's is still in flight. Sharing
	// one region between the two made an object drawn with the next frame's
	// constants - which reads as models jumping.
	uint64 capacity = vk.constRing.size / NUM_BUFFERS;
	uint64 base = (uint64)vk.frame * capacity;
	if(vk.constRing.used + bytes > capacity){
		vk.constRingResets++;
		static bool32 said;
		if(!said){
			said = 1;
			logLine("vulkan: a frame's constant region is full (%llu bytes); its blocks are reused\n",
			        (unsigned long long)capacity);
		}
		vk.constRing.used = 0;
	}
	uint32 offset = (uint32)(base + vk.constRing.used);
	*cpu = vk.constRing.ptr + offset;
	vk.constRing.used += bytes;
	return offset;
}

uint32
vkAllocConstants(uint32 size, uint8 **cpu)
{
	return allocConstants(size, cpu);
}

uint32
vkAllocMatFXConstants(MatFXConstants **block)
{
	uint8 *cpu;
	uint32 offset = allocConstants(MATFX_CONSTANTS_SIZE, &cpu);
	memset(cpu, 0, MATFX_CONSTANTS_SIZE);
	*block = (MatFXConstants*)cpu;
	return offset;
}

// The two dynamic offsets a draw binds: the draw's block, and the material
// effect's - which is a zeroed block unless the draw is an effect.
static void
setConstants(uint32 *offsets)
{
	Camera *cam = (Camera*)engine->currentCamera;
	float32 w = 640.0f, h = 480.0f;
	if(cam && cam->frameBuffer && cam->frameBuffer->width > 0 &&
	   cam->frameBuffer->height > 0){
		w = (float32)cam->frameBuffer->width;
		h = (float32)cam->frameBuffer->height;
	}

	float c[20];
	// Screen space to clip space. X is the Direct3D 9 arithmetic unchanged -
	// sx * 2/w - 1 - but Y is not: Direct3D's clip space has +y up, Vulkan's
	// has +y down, so a screen row 0 is clip y = -1 here and 1 there. The
	// texture coordinates are left alone: v = 0 is the top row of the data and
	// the top row of the image, which is what both APIs sample.
	c[0] = 2.0f/w;
	c[1] = 2.0f/h;
	c[2] = -1.0f;
	c[3] = -1.0f;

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

	uint8 *cpu;
	offsets[0] = allocConstants(80, &cpu);
	memcpy(cpu, c, 80);

	MatFXConstants *effect;
	offsets[1] = vkAllocMatFXConstants(&effect);
}

// Which of the four samplers the state cache asks for: point/linear x
// clamp/wrap.
static uint32
samplerStateOf(void)
{
	// librw's Texture::Addressing is WRAP = 1, MIRROR = 2, CLAMP = 3, BORDER = 4,
	// and the engine leaves a texture at WRAP unless it says otherwise. Comparing
	// against 1 therefore read WRAP as clamp: every tiling surface - a wall with
	// a texture coordinate from -4 to 4, a road along its length - had its edge
	// texels smeared across it, while anything whose coordinates happened to sit
	// inside 0..1 looked perfect. That is the whole city looking out of focus
	// with the cars and the HUD crisp.
	bool32 clampU = stateCache.textureAddressU == Texture::CLAMP ||
	                stateCache.textureAddressU == Texture::BORDER;
	bool32 clampV = stateCache.textureAddressV == Texture::CLAMP ||
	                stateCache.textureAddressV == Texture::BORDER;
	bool32 wrap = !clampU || !clampV;
	// Texture::NEAREST is 1, so "any filter set" is not "linear": a texture that
	// asked for point sampling was magified with bilinear filtering and a
	// 128-pixel reflection turned into a smooth blur. Only the LINEAR family is
	// linear; NEAREST and MIPNEAREST are point.
	int32 f = stateCache.textureFilter;
	bool32 linear = f == Texture::LINEAR || f == Texture::MIPLINEAR ||
	                f == Texture::LINEARMIPNEAREST ||
	                f == Texture::LINEARMIPLINEAR;
	return (wrap ? 2u : 0u) | (linear ? 1u : 0u);
}

VkDescriptorSet
samplerSetForState(void)
{
	return vk.samplerSets[samplerStateOf()];
}

// The view one slot of a draw samples, put into the read layout here if it is
// not already in it. Both slots come through this, so a texture cannot be
// sampled undefined by one after the other path fixed it.
static VkImageView
sampleView(Raster *tex)
{
	if(tex && tex->type != Raster::CAMERA){
		RasterExt *ext = getRasterExt(tex);
		if(ext && ext->view){
			if(ext->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL){
				transitionImage(vk.cmd[vk.frame], (VkImage)ext->image,
				                (VkImageLayout)ext->layout,
				                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
				ext->layout = (int32)VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			}
			return (VkImageView)ext->view;
		}
	}
	return whiteView;
}

// One draw's textures: a set from the frame's pool, with both images in the
// layout the descriptor promises. Both paths come through here, so a texture is
// transitioned in one place. `env` is the material effect's second image, and a
// draw that has none gets white, which multiplies the effect away.
VkDescriptorSet
textureSetFor(Raster *tex, Raster *env)
{
	VkImageView views[2];
	views[0] = sampleView(tex);
	views[1] = sampleView(env);
	if(views[0] == VK_NULL_HANDLE || views[1] == VK_NULL_HANDLE)
		return VK_NULL_HANDLE;

	VkDescriptorSetAllocateInfo allocInfo;
	memset(&allocInfo, 0, sizeof(allocInfo));
	allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	allocInfo.descriptorPool = vk.framePool[vk.frame];
	allocInfo.descriptorSetCount = 1;
	allocInfo.pSetLayouts = &vk.setLayouts[DESC_SET_TEXTURES];
	VkDescriptorSet set;
	if(vkAllocateDescriptorSets(vk.dev, &allocInfo, &set) != VK_SUCCESS){
		vk.textureSetFailures++;
		static bool32 said;
		if(!said){
			said = 1;
			printf("vulkan: out of per-frame descriptor sets (%d)\n",
			       MAX_DESC_SETS_PER_FRAME);
		}
		return VK_NULL_HANDLE;
	}
	vk.textureSetsThisFrame++;

	VkDescriptorImageInfo imageInfo[2];
	VkWriteDescriptorSet write[2];
	memset(imageInfo, 0, sizeof(imageInfo));
	memset(write, 0, sizeof(write));
	for(uint32 i = 0; i < 2; i++){
		imageInfo[i].imageView = views[i];
		imageInfo[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		write[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		write[i].dstSet = set;
		write[i].dstBinding = i;
		write[i].descriptorCount = 1;
		write[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
		write[i].pImageInfo = &imageInfo[i];
	}
	vkUpdateDescriptorSets(vk.dev, 2, write, 0, nil);
	return set;
}

static uint32
topologyOf(PrimitiveType primType)
{
	switch(primType){
	case PRIMTYPETRISTRIP: return 1;
	case PRIMTYPETRIFAN: return 2;
	case PRIMTYPELINELIST: return 3;
	case PRIMTYPEPOLYLINE: return 4;
	case PRIMTYPEPOINTLIST: return 5;
	default: return 0;
	}
}

void
im2dDraw(PrimitiveType primType, const void *vertices, int32 numVertices,
         const uint16 *indices, int32 numIndices)
{
	if(!vk.real || vertices == nil || numVertices <= 0)
		return;
	if(vk.pipeLayout == VK_NULL_HANDLE)
		return;

	if(builtValid && builtFormat != vk.colourFormat){
		// The surface format changed under the pipelines; they were built for
		// the old pass and are useless now.
		destroyPipelines();
		builtValid = VK_FALSE;
	}
	if(!builtValid){
		if(!createPipelines())
			return;
		builtFormat = vk.colourFormat;
		builtValid = VK_TRUE;
	}

	beginFrame();
	if(!vk.frameOpen)
		return;
	ensurePassOpen();
	if(!vk.passOpen)
		return;

	// Indexed draws are resolved into a plain vertex list: the 2D path draws a
	// handful of vertices per call, and one vertex stream is one less thing
	// that can be mis-set.
	static Im2DVertex expandbuf[(MAX_IM2D_VERTICES-2)*3];
	if(indices && numIndices > 0){
		if(numIndices > (int32)nelem(expandbuf))
			return;
		const Im2DVertex *src = (const Im2DVertex*)vertices;
		for(int32 i = 0; i < numIndices; i++)
			expandbuf[i] = src[indices[i]];
		vertices = expandbuf;
		numVertices = numIndices;
	}
	if(numVertices > MAX_IM2D_VERTICES)
		return;

	uint64 bytes = (uint64)numVertices*sizeof(Im2DVertex);
	bytes = (bytes + 15) & ~15ULL;
	// One region of the vertex ring per in-flight frame, for the same reason the
	// constants have one: the other slot's draws are still reading their own
	// region when this frame is recorded.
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
	uint64 vertexOffset = base + vk.vertexRing.used;
	memcpy(vk.vertexRing.ptr + vertexOffset, vertices, (size_t)numVertices*sizeof(Im2DVertex));
	vk.vertexRing.used += bytes;

	uint32 constOffset[2];
	setConstants(constOffset);

	uint32 topology = topologyOf(primType);
	VkPipeline pipeline = pipelineFor(topologyTable[topology],
	                                  (uint32)stateCache.srcBlend,
	                                  (uint32)stateCache.destBlend,
	                                  stateCache.zTest != 0,
	                                  stateCache.zWrite != 0);
	if(pipeline == VK_NULL_HANDLE)
		return;

	vkCmdBindPipeline(vk.cmd[vk.frame], VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	VkDeviceSize offset = vertexOffset;
	vkCmdBindVertexBuffers(vk.cmd[vk.frame], 0, 1, &vk.vertexRing.buffer, &offset);

	// The texture's set, written for this draw out of the frame's pool.
	VkDescriptorSet textureSet = textureSetFor(stateCache.texture, nil);
	if(textureSet == VK_NULL_HANDLE)
		return;

	VkDescriptorSet sets[3] = { vk.paramsSet, textureSet, samplerSetForState() };
	vkCmdBindDescriptorSets(vk.cmd[vk.frame], VK_PIPELINE_BIND_POINT_GRAPHICS,
	                        vk.pipeLayout, 0, 3, sets, 2, constOffset);

	int32 count = numVertices;
	switch(primType){
	case PRIMTYPELINELIST: count = numVertices/2*2; break;
	case PRIMTYPETRILIST: count = numVertices/3*3; break;
	default: break;
	}
	if(count <= 0)
		return;
	vkCmdDraw(vk.cmd[vk.frame], count, 1, 0, 0);
	drawCalls++;
	switch(topology){
	case 3:	// line list
	case 4:	// line strip
		break;
	case 5:	// point list
		break;
	default:
		drawnTriangles += (uint64)(count/3);
		break;
	}
}

}
}
#endif	// RW_VULKAN
