// The shaded object pass: Coral's half of the device.
//
// The game's Coral side (extras/coral_vulkan.cpp) owns the model: which light
// this hour has, what a material's texture means, how a shadow lands. This file
// is the device half, and the shader is the Direct3D 12 backend's, generated
// into coral.hlsl by make_coral.py - so the terms are the same terms rather
// than a second look at them.
//
// What is Vulkan's own here: three descriptor sets (object/frame/material, the
// textures, the samplers), three blocks out of the frame's constant ring bound
// with dynamic offsets, and a pipeline per blend and depth-write combination.
//
// The sun shadow map is not rendered yet. The shader takes a shadow strength in
// shadowDirection.w and returns 1.0 - lit - when it is zero, so this pass runs
// with shadows off and a 1x1 depth texture bound, and the map's own pass lands
// next without touching the model.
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

#include "shaders/obj/coral_vs.inc"
#include "shaders/obj/coral_ps.inc"

enum { CORAL_PIPE_MAX = 16 };

// The cut-out mask's mip level, owned by vkobj.cpp (the runtime switch).
extern bool32 coralAlphaMipsOn;

static VkShaderModule coralVS;
static VkShaderModule coralPS;
static VkDescriptorSetLayout coralSetLayouts[3];
static VkPipelineLayout coralLayout;
static VkDescriptorPool coralPool;
static VkDescriptorSet coralParams;
static VkDescriptorSet coralSamplerSets[2];
static VkImage whiteImage;
static VkDeviceMemory whiteMemory;
static VkImageView whiteView;
static VkImage dummyDepth;
static VkDeviceMemory dummyDepthMemory;
static VkImageView dummyDepthView;
static VkSampler pointSampler;

// The three records a draw reads, alive until objEndAtomic.
static ObjFrameLighting frameLighting;
static bool32 frameLightingSet;
static ObjMaterial material;
static Raster *textures[OBJTEX_COUNT];
// The sun shadow map: a camera texture whose depth attachment the light pass
// wrote. Nil until CoralShadow has rendered one, and the shader's strength is
// zero until it says it has.
static Raster *shadowMapRaster;
static VkImageView depthMapView;

// The atomic being drawn: its transform and its world matrix, and the alpha
// test this draw carries, cbuffer b0. The test is Vulkan's own line in the
// shader (see make_coral.py): a material whose raster carries an alpha channel
// is discarded below 0x80 and drawn with blending off and depth write on, which
// is what a leaf card needs - the transparent texels of a frond must not be
// blended over the sky (the hard dark outline) and must not write depth over the
// wall behind them.
struct CoralObject
{
	float transform[16];
	float world[16];
	float alphaParams[4];
};

static bool32 atomicOpen;
static CoralObject objectConstants;

struct CoralPipe
{
	uint32 srcBlend;
	uint32 dstBlend;
	uint32 zWrite;
	uint32 topology;	// list or strip: the map is drawn both ways
	uint32 alphaCut;	// a leaf card: discard below the reference, no blend
	VkPipeline pipeline;		// the window's pass and a camera texture's
	// The same state for Coral's float scene pass. The shaded pass draws the
	// world into the HDR target, and Vulkan calls a pass whose colour format
	// differs incompatible, so this is a second pipeline rather than a second
	// draw: built on demand, never for a run with [Coral] Hdr = 0.
	VkPipeline scenePipeline;
};

static CoralPipe coralPipes[CORAL_PIPE_MAX];
static uint32 numCoralPipes;

// --- binding -------------------------------------------------------------

static VkBlendFactor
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

// A Coral creation path that fails says so once, by name. A failed pipeline
// object used for draws is silent: the world simply is not in the frame, and
// the frame still presents with sky, water and HUD. The Direct3D 12 line spent
// an evening on exactly that shape (a shader that failed to compile at runtime),
// and the only defence that generalises is a line per step that can fail.
static uint64 coralRefusals;

static void
coralFailed(const char *step, int32 result)
{
	static const char *said;
	if(said == step)
		return;
	said = step;
	logLine("coral open failed at %s (%d): every Coral draw is refused until it "
	        "is fixed\n", step, result);
}

static void
coralRefuse(const char *why)
{
	static const char *said;
	coralRefusals++;
	if(said == why)
		return;
	said = why;
	logLine("coral draw refused: %s (the world is drawn by nobody)\n", why);
}

uint64 coralRefusedDraws(void) { return coralRefusals; }

static VkPipeline
createCoralPipeline(uint32 srcBlend, uint32 dstBlend, uint32 zWrite, uint32 topology,
                    uint32 alphaCut, VkRenderPass pass)
{
	VkPipelineShaderStageCreateInfo stages[2];
	memset(stages, 0, sizeof(stages));
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = coralVS;
	stages[0].pName = "VSMain";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = coralPS;
	stages[1].pName = "PSMain";

	VkVertexInputBindingDescription binding;
	binding.binding = 0;
	binding.stride = sizeof(Im3DVertex);
	binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

	// The normal is in the stream and the shaded shader reads it: this is the
	// pipeline that gives the normal its meaning.
	VkVertexInputAttributeDescription attributes[4];
	memset(attributes, 0, sizeof(attributes));
	attributes[0].location = 0;
	attributes[0].binding = 0;
	attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
	attributes[0].offset = (uint32)offsetof(Im3DVertex, position);
	attributes[1].location = 1;
	attributes[1].binding = 0;
	attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
	attributes[1].offset = (uint32)offsetof(Im3DVertex, normal);
	attributes[2].location = 2;
	attributes[2].binding = 0;
	attributes[2].format = VK_FORMAT_B8G8R8A8_UNORM;
	attributes[2].offset = (uint32)offsetof(Im3DVertex, color);
	attributes[3].location = 3;
	attributes[3].binding = 0;
	attributes[3].format = VK_FORMAT_R32G32_SFLOAT;
	attributes[3].offset = (uint32)offsetof(Im3DVertex, u);

	VkPipelineVertexInputStateCreateInfo vertexInput;
	memset(&vertexInput, 0, sizeof(vertexInput));
	vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vertexInput.vertexBindingDescriptionCount = 1;
	vertexInput.pVertexBindingDescriptions = &binding;
	vertexInput.vertexAttributeDescriptionCount = 4;
	vertexInput.pVertexAttributeDescriptions = attributes;

	VkPipelineInputAssemblyStateCreateInfo assembly;
	memset(&assembly, 0, sizeof(assembly));
	assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	assembly.topology = topology ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
	                           : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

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
	raster.frontFace = VK_FRONT_FACE_CLOCKWISE;
	raster.lineWidth = 1.0f;

	VkPipelineMultisampleStateCreateInfo multisample;
	memset(&multisample, 0, sizeof(multisample));
	multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

	VkPipelineDepthStencilStateCreateInfo depth;
	memset(&depth, 0, sizeof(depth));
	depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	depth.depthTestEnable = VK_TRUE;
	// An alpha-tested draw writes depth whatever the state cache said: its
	// fragments are the material's own, and the texture around them is gone.
	depth.depthWriteEnable = (zWrite || alphaCut) ? VK_TRUE : VK_FALSE;
	depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
	depth.stencilTestEnable = VK_FALSE;

	VkPipelineColorBlendAttachmentState blend;
	memset(&blend, 0, sizeof(blend));
	// A cut-out is opaque where it survives the test: blending its fringe is
	// what darkens it against the sky.
	blend.blendEnable = alphaCut ? VK_FALSE : VK_TRUE;
	blend.srcColorBlendFactor = blendFactor(srcBlend);
	blend.dstColorBlendFactor = blendFactor(dstBlend);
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
	info.layout = coralLayout;
	info.renderPass = pass;
	info.subpass = 0;

	VkPipeline pipeline = VK_NULL_HANDLE;
	VkResult r = vkCreateGraphicsPipelines(vk.dev, VK_NULL_HANDLE, 1, &info, nil, &pipeline);
	if(r != VK_SUCCESS){
		logLine("coral pipeline creation failed: %d (blend %u/%u z %u)\n",
		        (int)r, srcBlend, dstBlend, zWrite);
		return VK_NULL_HANDLE;
	}
	return pipeline;
}

static VkPipeline
coralPipeline(uint32 topology, uint32 alphaCut)
{
	uint32 src = (uint32)stateCache.srcBlend;
	uint32 dst = (uint32)stateCache.destBlend;
	uint32 zWrite = stateCache.zWrite != 0;
	bool32 scene = vk.passScene != 0;
	for(uint32 i = 0; i < numCoralPipes; i++)
		if(coralPipes[i].srcBlend == src && coralPipes[i].dstBlend == dst &&
		   coralPipes[i].zWrite == zWrite && coralPipes[i].topology == topology &&
		   coralPipes[i].alphaCut == alphaCut){
			VkPipeline &slot = scene ? coralPipes[i].scenePipeline
			                         : coralPipes[i].pipeline;
			if(slot == VK_NULL_HANDLE){
				slot = createCoralPipeline(src, dst, zWrite, topology, alphaCut,
				                           scene ? vk.scenePass : vk.renderPass);
				if(slot == VK_NULL_HANDLE)
					coralRefuse("vkCreateGraphicsPipelines returned nothing");
			}
			return slot;
		}
	if(numCoralPipes >= CORAL_PIPE_MAX){
		// The table is full: this draw reuses another state's pipeline, which
		// is a wrong picture rather than a missing one, so it says so.
		coralRefuse("the pipeline table is full");
		return scene ? coralPipes[0].scenePipeline : coralPipes[0].pipeline;
	}
	VkPipeline pipeline = createCoralPipeline(src, dst, zWrite, topology, alphaCut,
	                                          scene ? vk.scenePass : vk.renderPass);
	if(pipeline == VK_NULL_HANDLE){
		coralRefuse("vkCreateGraphicsPipelines returned nothing");
		return VK_NULL_HANDLE;
	}
	coralPipes[numCoralPipes].srcBlend = src;
	coralPipes[numCoralPipes].dstBlend = dst;
	coralPipes[numCoralPipes].zWrite = zWrite;
	coralPipes[numCoralPipes].topology = topology;
	coralPipes[numCoralPipes].alphaCut = alphaCut;
	coralPipes[numCoralPipes].pipeline = scene ? VK_NULL_HANDLE : pipeline;
	coralPipes[numCoralPipes].scenePipeline = scene ? pipeline : VK_NULL_HANDLE;
	numCoralPipes++;
	return pipeline;
}

// --- the game's records --------------------------------------------------

void
objSetFrameLighting(const ObjFrameLighting *lighting)
{
	memcpy(&frameLighting, lighting, sizeof(frameLighting));
	// The fog is the frame's, not the game's record: the Direct3D 12 backend
	// fills these four from the camera the same way, and a record that leaves
	// them zero fogs every surface to black (the vertex shader's factor is
	// (w - end) * range, and both are zero).
	RGBA fog = stateCache.fogColor;
	frameLighting.fogColor[0] = fog.red/255.0f;
	frameLighting.fogColor[1] = fog.green/255.0f;
	frameLighting.fogColor[2] = fog.blue/255.0f;
	frameLighting.fogColor[3] = 1.0f;
	Camera *cam = (Camera*)engine->currentCamera;
	float32 start = 0.0f, end = 0.0f;
	if(cam){
		start = cam->fogPlane;
		end = cam->farPlane;
	}
	frameLighting.fogData[0] = start;
	frameLighting.fogData[1] = end;
	frameLighting.fogData[2] = start != end ? 1.0f/(start - end) : 0.0f;
	frameLighting.fogData[3] = stateCache.fogEnable ? 0.0f : 1.0f;
	frameLightingSet = 1;
}

void
objSetMaterial(const ObjMaterial *m)
{
	memcpy(&material, m, sizeof(material));
}

void
objSetTexture(int32 slot, Raster *raster)
{
	if(slot >= 0 && slot < OBJTEX_COUNT)
		textures[slot] = raster;
}

void
objSetShadowMap(Raster *cameraTexture)
{
	shadowMapRaster = cameraTexture;
}

// The alpha function and reference every draw after this one carries into the
// shader's per-draw constants (stateCache.alphaTestFunc / alphaTestRef, read in
// vkobj.cpp when the object block is filled). The shader discards below the
// reference, so a leaf quad contributes a leaf's silhouette to the shadow map.
void
objSetCasterAlpha(int32 func, uint32 ref)
{
	stateCache.alphaTestFunc = func;
	stateCache.alphaTestRef = ref;
}

bool32
objCasterHasAlpha(Raster *raster)
{
	if(raster == nil)
		return 0;
	RasterExt *ext = getRasterExt(raster);
	if(ext == nil)
		return 0;
	// A BC1 block always carries a one-bit mask, and 32-bit with alpha says so in
	// its format bits; together these are the textures the town's leaf cards use.
	// A texture encoded fully opaque reads alpha 1.0 and casts nothing extra.
	if((raster->format & 0xF00) == Raster::C8888)
		return 1;
	if(ext->format == VK_FORMAT_BC1_RGBA_UNORM_BLOCK ||
	   ext->format == VK_FORMAT_BC1_RGB_UNORM_BLOCK ||
	   ext->format == VK_FORMAT_BC1_RGBA_SRGB_BLOCK ||
	   ext->format == VK_FORMAT_BC1_RGB_SRGB_BLOCK)
		return 1;
	return ext->hasAlpha;
}

// --- drawing -------------------------------------------------------------

static VkImageView
viewOf(Raster *raster)
{
	if(raster == nil)
		return whiteView;
	RasterExt *ext = getRasterExt(raster);
	if(ext == nil || ext->view == nil)
		return whiteView;
	// The shaded pass samples materials, and a material's image is put into the
	// read layout by whoever needs it first.
	if(ext->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL){
		transitionImage(vk.cmd[vk.frame], (VkImage)ext->image,
		                (VkImageLayout)ext->layout,
		                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		ext->layout = (int32)VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	}
	return (VkImageView)ext->view;
}

static VkDescriptorSet
coralTextureSet(void)
{
	// The snapshot moves with the swap chain, so its view is read here, before
	// the descriptor that names it is written.
	depthMapView = (VkImageView)depthSnapshotView();
	if(depthMapView == VK_NULL_HANDLE){
		// A single line, once: an AO that is on in the file and reading the 1x1
		// dummy is indistinguishable from one that is off in a dark frame.
		static bool32 saidNoSnapshot;
		if(!saidNoSnapshot){
			saidNoSnapshot = 1;
			logLine("coral ao: no depth snapshot for this frame yet; the AO term reads 1.0\n");
		}
	}
	VkDescriptorSetAllocateInfo info;
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	info.descriptorPool = vk.framePool[vk.frame];
	info.descriptorSetCount = 1;
	info.pSetLayouts = &coralSetLayouts[DESC_SET_TEXTURES];
	VkDescriptorSet set;
	if(vkAllocateDescriptorSets(vk.dev, &info, &set) != VK_SUCCESS){
		// The pool is capped at MAX_DESC_SETS_PER_FRAME, and a frame that
		// reaches the cap stops drawing: the number has to say so, or a heavy
		// frame and a frame that ran out look the same from outside.
		vk.textureSetFailures++;
		return VK_NULL_HANDLE;
	}
	vk.textureSetsThisFrame++;

	VkDescriptorImageInfo images[8];
	VkWriteDescriptorSet writes[8];
	memset(images, 0, sizeof(images));
	memset(writes, 0, sizeof(writes));
	for(int i = 0; i < 6; i++){
		images[i].imageView = viewOf(textures[i]);
		images[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[i].dstSet = set;
		writes[i].dstBinding = (uint32)i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
		writes[i].pImageInfo = &images[i];
	}
	// The sun map's binding: the light camera's own depth attachment, which
	// this frame's pass wrote. Until there is one, a 1x1 depth that reads 1.0 -
	// and the shader's strength is zero anyway, so it never reads it.
	VkImageView shadowView = dummyDepthView;
	if(shadowMapRaster){
		RasterExt *sext = getRasterExt(shadowMapRaster);
		if(sext && sext->depthView)
			shadowView = (VkImageView)sext->depthView;
		// Which image the shaded pass is actually comparing against. Once a
		// second: a shadow map whose depth view is the dummy, an older camera's
		// or nil is a picture that cannot be explained from the map alone.
		static uint64 lastSaid;
		if(framesPresented != lastSaid){
			lastSaid = framesPresented;
			if(framesPresented % 60 == 0)
				logLine("coral shadow view: raster %p ext %d depthImage %p "
				        "depthView %p layout %d -> binding %p dummy %d\n",
				        (void*)shadowMapRaster, sext != nil ? 1 : 0,
				        sext ? (void*)sext->depthImage : nil,
				        sext ? (void*)sext->depthView : nil,
				        sext ? sext->depthLayout : -1, (void*)shadowView,
				        shadowView == dummyDepthView ? 1 : 0);
		}
	}
	images[6].imageView = shadowView;
	images[6].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	writes[6] = writes[0];
	writes[6].dstBinding = 6;
	writes[6].pImageInfo = &images[6];
	// Binding 7: the previous frame's window depth, Coral's ambient occlusion.
	images[7].imageView = depthMapView ? depthMapView : dummyDepthView;
	images[7].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	writes[7] = writes[0];
	writes[7].dstBinding = 7;
	writes[7].pImageInfo = &images[7];
	vkUpdateDescriptorSets(vk.dev, 8, writes, 0, nil);
	return set;
}

static bool32
bindCoral(uint32 topology, uint32 alphaCut)
{
	VkPipeline pipeline = coralPipeline(topology, alphaCut);
	if(pipeline == VK_NULL_HANDLE){
		coralRefuse("no pipeline for this blend and depth state");
		return 0;
	}
	if(!frameLightingSet){
		// A frame with no lighting record would read whatever was in the ring.
		static bool32 said;
		if(!said){
			said = 1;
			logLine("coral: no frame lighting was set; the shaded pass draws black\n");
		}
	}
	{
		// Once, the record the shader will read: a black Coral frame is either a
		// record of zeros or a shader that cannot use a good one, and this line
		// says which without another rebuild.
		static bool32 said;
		if(!said){
			said = 1;
			logLine("coral: record sun %.2f %.2f %.2f colour %.2f %.2f %.2f "
			        "sky %.2f %.2f %.2f ambient %.2f %.2f %.2f exposure %.2f "
			        "lights %g shadow %.2f\n",
			        frameLighting.sunDir[0], frameLighting.sunDir[1],
			        frameLighting.sunDir[2], frameLighting.sunColor[0],
			        frameLighting.sunColor[1], frameLighting.sunColor[2],
			        frameLighting.skyTop[0], frameLighting.skyTop[1],
			        frameLighting.skyTop[2], frameLighting.ambient[0],
			        frameLighting.ambient[1], frameLighting.ambient[2],
			        frameLighting.misc[0], frameLighting.lightParams[0],
			        frameLighting.shadowDirection[3]);
		}
	}

	// b0 object, b1 frame, b2 material: three blocks of the same ring, three
	// dynamic offsets.
	uint8 *cpu;
	uint32 objectOffset = vkAllocConstants(sizeof(objectConstants), &cpu);
	memcpy(cpu, &objectConstants, sizeof(objectConstants));
	uint32 frameOffset = vkAllocConstants(sizeof(frameLighting), &cpu);
	memcpy(cpu, &frameLighting, sizeof(frameLighting));
	uint32 materialOffset = vkAllocConstants(sizeof(material), &cpu);
	memcpy(cpu, &material, sizeof(material));

	VkDescriptorSet textureSet = coralTextureSet();
	if(textureSet == VK_NULL_HANDLE)
		return 0;

	VkDescriptorSet sets[3] = { coralParams, textureSet, coralSamplerSets[0] };
	uint32 offsets[3] = { objectOffset, frameOffset, materialOffset };
	vkCmdBindPipeline(vk.cmd[vk.frame], VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	vkCmdBindDescriptorSets(vk.cmd[vk.frame], VK_PIPELINE_BIND_POINT_GRAPHICS,
	                        coralLayout, 0, 3, sets, 3, offsets);
	return 1;
}

bool32
objBeginAtomic(Atomic *atomic)
{
	if(!vk.real || atomic == nil || atomic->geometry == nil)
		return 0;
	// The game's Coral start-up may have run before the device did; the shader
	// and the layouts are the device's, so the first atomic that arrives after
	// the device exists opens them.
	if(coralVS == VK_NULL_HANDLE)
		coralOpen();
	if(coralVS == VK_NULL_HANDLE)
		return 0;
	if(!vk.frameOpen)
		beginFrame();
	if(!vk.frameOpen)
		return 0;
	ensurePassOpen();
	if(!vk.passOpen)
		return 0;

	Camera *cam = (Camera*)engine->currentCamera;
	if(cam == nil)
		return 0;

	RawMatrix world, worldview, combined;
	convMatrix(&world, atomic->getFrame()->getLTM());
	RawMatrix::mult(&worldview, &world, &cam->devView);
	RawMatrix::mult(&combined, &worldview, &cam->devProj);
	memcpy(objectConstants.transform, &combined, sizeof(objectConstants.transform));
	memcpy(objectConstants.world, &world, sizeof(objectConstants.world));

	// A fresh material per atomic: the caller sets it after Begin and a stale
	// record is a surface lit as its neighbour.
	memset(&material, 0, sizeof(material));
	material.matColour[0] = material.matColour[1] = 1.0f;
	material.matColour[2] = material.matColour[3] = 1.0f;
	material.coralMat[0] = 0.0f;
	material.coralMat[1] = 1.0f;
	for(int i = 0; i < OBJTEX_COUNT; i++)
		textures[i] = nil;

	atomicOpen = 1;
	return 1;
}

void
objDrawMesh(InstanceDataHeader *header, InstanceMesh *mesh)
{
	if(!atomicOpen || header == nil || mesh == nil)
		return;
	// The alpha test this mesh carries: a material whose albedo raster has an
	// alpha channel is a cut-out. It is the same predicate the caster pass uses
	// (BC1 blocks always carry a one-bit mask; 32-bit with alpha says so), so the
	// leaf that casts a leaf's shadow is the leaf that is cut out here.
	Raster *albedo = textures[OBJTEX_ALBEDO];
	uint32 alphaCut = objAlphaCutEnabled() && albedo != nil &&
	                  objCasterHasAlpha(albedo) ? 1 : 0;
	objectConstants.alphaParams[0] = alphaCut ? 1.0f : 0.0f;
	objectConstants.alphaParams[1] = alphaCut ? 0x80 / 255.0f : 0.0f;
	// z: whether a cut-out reads its mask at level 0 (see make_coral.py). The
	// mips of a leaf mask are nearly all alpha 0.5 at 4x4, so an alpha test over
	// them turns a card into a uniform dark fringe at range, which is where the
	// user sees it; the switch exists so one launch can photograph both.
	objectConstants.alphaParams[2] = coralAlphaMipsOn ? 1.0f : 0.0f;
	objectConstants.alphaParams[3] = 0.0f;
	// The foliage diagnostic: the user's hard dark outline means either a mask
	// read at the wrong mip, a fringe drawn with blend instead of cut, or a
	// transparent rectangle drawn by a path that never had a cut. Which of those
	// it is depends on the *draw*, so every mesh whose texture name says foliage
	// (or whose raster carries alpha) says here which path it took and with what
	// state - once per raster, so a street of palms is a dozen lines and not a
	// thousand.
	if(albedo != nil && mesh->material != nil &&
	   mesh->material->texture != nil){
		Raster *r = albedo;
		static Raster *seen[128];
		static uint32 numSeen;
		uint32 i;
		for(i = 0; i < numSeen; i++)
			if(seen[i] == r)
				break;
		const char *name = mesh->material->texture->name;
		bool interesting = name != nil &&
		    (strstr(name, "veg") != nil || strstr(name, "palm") != nil ||
		     strstr(name, "plant") != nil || strstr(name, "leaf") != nil ||
		     strstr(name, "tree") != nil || strstr(name, "shad") != nil ||
		     strstr(name, "deco") != nil || strstr(name, "bill") != nil);
		bool hasAlpha = objCasterHasAlpha(r) != 0;
		if(i == numSeen && numSeen < 128 && (interesting || hasAlpha)){
			seen[numSeen++] = r;
			RasterExt *ext = getRasterExt(r);
			logLine("coral foliage %s: raster %p fmt 0x%03x vk %d hasAlpha %d | "
			        "cut %d blend %u/%u zwrite %d | world pipe\n",
			        name ? name : "(no name)", (void*)r,
			        (unsigned)r->format & 0xF00, ext ? ext->format : -1,
			        hasAlpha ? 1 : 0, (int32)alphaCut, stateCache.srcBlend,
			        stateCache.destBlend, stateCache.zWrite ? 1 : 0);
		}
	}
	// Which of the two paths this mesh took. A frame that went black but kept a
	// magenta quad is a frame whose textured meshes lost their view, so the
	// count has to be per frame and per kind.
	{
		RasterExt *aext = albedo != nil ? getRasterExt(albedo) : nil;
		if(aext != nil && aext->view != VK_NULL_HANDLE)
			vk.texturedMeshes++;
		else{
			vk.untexturedMeshes++;
			// The material's albedo has no view. Which of the three it is
			// decides the fix: a nil raster is a texture that never uploaded, a
			// nil ext is one that was released under a draw, and a nil view with
			// pixels is an image whose view was never made. The first three of a
			// frame are named, and the frame's count goes in the grab line.
			vk.albedoNilThisFrame++;
			if(vk.albedoNilNamed < 3){
				vk.albedoNilNamed++;
				logLine("coral albedo nil: raster %p format 0x%x %ux%u pixels %p "
				        "ext %p view %p\n", (void*)albedo,
				        albedo ? (unsigned)albedo->format & 0xF00 : 0u,
				        albedo ? (uint32)albedo->width : 0u,
				        albedo ? (uint32)albedo->height : 0u,
				        albedo ? (void*)albedo->pixels : nil,
				        (void*)aext,
				        (aext ? (void*)aext->view : nil));
			}
		}
	}
	if(!bindCoral(header->strip ? 1 : 0, alphaCut))
		return;

	VkDeviceSize vertexOffset = 0;
	VkBuffer vertexBuffer = (VkBuffer)header->vertexBuffer;
	VkBuffer indexBuffer = (VkBuffer)header->indexBuffer;
	vkCmdBindVertexBuffers(vk.cmd[vk.frame], 0, 1, &vertexBuffer, &vertexOffset);
	vkCmdBindIndexBuffer(vk.cmd[vk.frame], indexBuffer, 0, VK_INDEX_TYPE_UINT16);
	vkCmdDrawIndexed(vk.cmd[vk.frame], mesh->numIndices, 1, mesh->startIndex,
	                 mesh->minVert, 0);
	drawCalls++;
	if(header->strip){
		if(mesh->numIndices >= 3)
			drawnTriangles += mesh->numIndices-2;
	}else
		drawnTriangles += mesh->numIndices/3;
}

void
objEndAtomic(void)
{
	atomicOpen = 0;
}

// --- lifetime ------------------------------------------------------------

static bool32
createDummyTextures(void)
{
	// A white texel for the maps a material does not have, and a depth of 1.0
	// for the sun map until the pass that fills it exists.
	if(!createImage(1, 1, VK_FORMAT_R8G8B8A8_UNORM, 1,
	                VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT,
	                &whiteImage, &whiteMemory))
		return 0;
	RasterExt tmp;
	memset(&tmp, 0, sizeof(tmp));
	tmp.width = 1;
	tmp.height = 1;
	tmp.bpp = 4;
	tmp.layout = VK_IMAGE_LAYOUT_UNDEFINED;
	tmp.image = (VkHandle)whiteImage;
	uint8 white[4] = { 255, 255, 255, 255 };
	if(!uploadTexture(&tmp, 0, white, 4))
		return 0;
	waitForUploads();
	whiteView = createView(whiteImage, VK_FORMAT_R8G8B8A8_UNORM, 1,
	                       VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT);

	if(!createImage(1, 1, VK_FORMAT_R32_SFLOAT, 1,
	                VK_IMAGE_USAGE_SAMPLED_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT,
	                &dummyDepth, &dummyDepthMemory))
		return 0;
	RasterExt depth;
	memset(&depth, 0, sizeof(depth));
	depth.width = 1;
	depth.height = 1;
	depth.bpp = 4;
	depth.layout = VK_IMAGE_LAYOUT_UNDEFINED;
	depth.image = (VkHandle)dummyDepth;
	float farValue = 1.0f;
	if(!uploadTexture(&depth, 0, &farValue, 4))
		return 0;
	waitForUploads();
	dummyDepthView = createView(dummyDepth, VK_FORMAT_R32_SFLOAT, 1,
	                            VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT);
	return whiteView != VK_NULL_HANDLE && dummyDepthView != VK_NULL_HANDLE;
}

void
coralOpen(void)
{
	if(!vk.real)
		return;

	VkShaderModuleCreateInfo info;
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	info.codeSize = coral_vs_spirv_size;
	info.pCode = coral_vs_spirv;
	VkResult r = vkCreateShaderModule(vk.dev, &info, nil, &coralVS);
	if(r != VK_SUCCESS){ coralFailed("the vertex shader module", (int32)r); return; }
	info.codeSize = coral_ps_spirv_size;
	info.pCode = coral_ps_spirv;
	r = vkCreateShaderModule(vk.dev, &info, nil, &coralPS);
	if(r != VK_SUCCESS){ coralFailed("the fragment shader module", (int32)r); return; }

	// Set 0: the three records, each a dynamic-offset block of the ring.
	VkDescriptorSetLayoutBinding bindings[3];
	memset(bindings, 0, sizeof(bindings));
	for(uint32 i = 0; i < 3; i++){
		bindings[i].binding = i;
		bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
		bindings[i].descriptorCount = 1;
		bindings[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT;
	}
	VkDescriptorSetLayoutCreateInfo layoutInfo;
	memset(&layoutInfo, 0, sizeof(layoutInfo));
	layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	layoutInfo.bindingCount = 3;
	layoutInfo.pBindings = bindings;
	r = vkCreateDescriptorSetLayout(vk.dev, &layoutInfo, nil,
	                                &coralSetLayouts[DESC_SET_PARAMS]);
	if(r != VK_SUCCESS){ coralFailed("the record set layout", (int32)r); return; }

	// Set 1: the six material maps and the sun map.
	VkDescriptorSetLayoutBinding texBindings[8];
	memset(texBindings, 0, sizeof(texBindings));
	for(uint32 i = 0; i < 8; i++){
		texBindings[i].binding = i;
		texBindings[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
		texBindings[i].descriptorCount = 1;
		texBindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	}
	layoutInfo.bindingCount = 8;
	layoutInfo.pBindings = texBindings;
	r = vkCreateDescriptorSetLayout(vk.dev, &layoutInfo, nil,
	                                &coralSetLayouts[DESC_SET_TEXTURES]);
	if(r != VK_SUCCESS){ coralFailed("the texture set layout", (int32)r); return; }

	// Set 2: the linear and the point sampler.
	VkDescriptorSetLayoutBinding sampBindings[2];
	memset(sampBindings, 0, sizeof(sampBindings));
	for(uint32 i = 0; i < 2; i++){
		sampBindings[i].binding = i;
		sampBindings[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
		sampBindings[i].descriptorCount = 1;
		sampBindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	}
	layoutInfo.bindingCount = 2;
	layoutInfo.pBindings = sampBindings;
	r = vkCreateDescriptorSetLayout(vk.dev, &layoutInfo, nil,
	                                &coralSetLayouts[DESC_SET_SAMPLERS]);
	if(r != VK_SUCCESS){ coralFailed("the sampler set layout", (int32)r); return; }

	VkPipelineLayoutCreateInfo pipeInfo;
	memset(&pipeInfo, 0, sizeof(pipeInfo));
	pipeInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	pipeInfo.setLayoutCount = 3;
	pipeInfo.pSetLayouts = coralSetLayouts;
	r = vkCreatePipelineLayout(vk.dev, &pipeInfo, nil, &coralLayout);
	if(r != VK_SUCCESS){ coralFailed("the pipeline layout", (int32)r); return; }

	VkDescriptorPoolSize sizes[2];
	sizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
	sizes[0].descriptorCount = 3;
	sizes[1].type = VK_DESCRIPTOR_TYPE_SAMPLER;
	sizes[1].descriptorCount = 2;
	VkDescriptorPoolCreateInfo poolInfo;
	memset(&poolInfo, 0, sizeof(poolInfo));
	poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	poolInfo.maxSets = 2;
	poolInfo.poolSizeCount = 2;
	poolInfo.pPoolSizes = sizes;
	r = vkCreateDescriptorPool(vk.dev, &poolInfo, nil, &coralPool);
	if(r != VK_SUCCESS){ coralFailed("the descriptor pool", (int32)r); return; }

	VkDescriptorSetAllocateInfo alloc;
	memset(&alloc, 0, sizeof(alloc));
	alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	alloc.descriptorPool = coralPool;
	alloc.descriptorSetCount = 1;
	alloc.pSetLayouts = &coralSetLayouts[DESC_SET_PARAMS];
	r = vkAllocateDescriptorSets(vk.dev, &alloc, &coralParams);
	if(r != VK_SUCCESS){ coralFailed("the record descriptor set", (int32)r); return; }

	VkDescriptorBufferInfo blocks[3];
	memset(blocks, 0, sizeof(blocks));
	for(uint32 i = 0; i < 3; i++){
		blocks[i].buffer = vk.constRing.buffer;
		blocks[i].offset = 0;
		blocks[i].range = i == 1 ? sizeof(ObjFrameLighting) : 256;
	}
	VkWriteDescriptorSet writes[3];
	memset(writes, 0, sizeof(writes));
	for(uint32 i = 0; i < 3; i++){
		writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[i].dstSet = coralParams;
		writes[i].dstBinding = i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
		writes[i].pBufferInfo = &blocks[i];
	}
	vkUpdateDescriptorSets(vk.dev, 3, writes, 0, nil);

	VkSamplerCreateInfo sampInfo;
	memset(&sampInfo, 0, sizeof(sampInfo));
	sampInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
	sampInfo.magFilter = VK_FILTER_NEAREST;
	sampInfo.minFilter = VK_FILTER_NEAREST;
	sampInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
	sampInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	sampInfo.addressModeV = sampInfo.addressModeU;
	sampInfo.addressModeW = sampInfo.addressModeU;
	sampInfo.maxAnisotropy = 1.0f;
	vkCreateSampler(vk.dev, &sampInfo, nil, &pointSampler);

	for(uint32 i = 0; i < 1; i++){
		VkDescriptorSetAllocateInfo samplerAlloc;
		memset(&samplerAlloc, 0, sizeof(samplerAlloc));
		samplerAlloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
		samplerAlloc.descriptorPool = coralPool;
		samplerAlloc.descriptorSetCount = 1;
		samplerAlloc.pSetLayouts = &coralSetLayouts[DESC_SET_SAMPLERS];
		r = vkAllocateDescriptorSets(vk.dev, &samplerAlloc, &coralSamplerSets[0]);
		if(r != VK_SUCCESS){ coralFailed("the sampler descriptor set", (int32)r); return; }
		// Binding 0 is the linear sampler every map is read with; binding 1 the
		// point sampler the shadow ring reads its depth with. The maps are read
		// with WRAP: the city's textures tile - a wall's coordinate runs from 0
		// to 4, a road's along its length - and a clamp sampler turns everything
		// past 1 into the edge texel, which is the vertical smear this pass had.
		// vk.samplers[3] is linear + repeat, the engine's own choice for a tiling
		// texture.
		VkDescriptorImageInfo imageInfo[2];
		memset(imageInfo, 0, sizeof(imageInfo));
		imageInfo[0].sampler = vk.samplers[3];
		imageInfo[1].sampler = pointSampler;
		VkWriteDescriptorSet write[2];
		memset(write, 0, sizeof(write));
		for(uint32 b = 0; b < 2; b++){
			write[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			write[b].dstSet = coralSamplerSets[0];
			write[b].dstBinding = b;
			write[b].descriptorCount = 1;
			write[b].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
			write[b].pImageInfo = &imageInfo[b];
		}
		vkUpdateDescriptorSets(vk.dev, 2, write, 0, nil);
	}

	if(!createDummyTextures()){
		coralFailed("the dummy white and far-depth images", 0);
		return;
	}

	numCoralPipes = 0;
	logLine("coral pass ready\n");
}

void
coralClose(void)
{
	if(vk.dev == VK_NULL_HANDLE)
		return;
	for(uint32 i = 0; i < numCoralPipes; i++){
		if(coralPipes[i].pipeline){
			vkDestroyPipeline(vk.dev, coralPipes[i].pipeline, nil);
			coralPipes[i].pipeline = VK_NULL_HANDLE;
		}
		if(coralPipes[i].scenePipeline){
			vkDestroyPipeline(vk.dev, coralPipes[i].scenePipeline, nil);
			coralPipes[i].scenePipeline = VK_NULL_HANDLE;
		}
	}
	numCoralPipes = 0;
	if(whiteView){ vkDestroyImageView(vk.dev, whiteView, nil); whiteView = VK_NULL_HANDLE; }
	if(whiteImage){ vkDestroyImage(vk.dev, whiteImage, nil); whiteImage = VK_NULL_HANDLE; }
	if(whiteMemory){ vkFreeMemory(vk.dev, whiteMemory, nil); whiteMemory = VK_NULL_HANDLE; }
	if(dummyDepthView){ vkDestroyImageView(vk.dev, dummyDepthView, nil); dummyDepthView = VK_NULL_HANDLE; }
	if(dummyDepth){ vkDestroyImage(vk.dev, dummyDepth, nil); dummyDepth = VK_NULL_HANDLE; }
	if(dummyDepthMemory){ vkFreeMemory(vk.dev, dummyDepthMemory, nil); dummyDepthMemory = VK_NULL_HANDLE; }
	if(pointSampler){ vkDestroySampler(vk.dev, pointSampler, nil); pointSampler = VK_NULL_HANDLE; }
	if(coralPool){ vkDestroyDescriptorPool(vk.dev, coralPool, nil); coralPool = VK_NULL_HANDLE; }
	if(coralLayout){ vkDestroyPipelineLayout(vk.dev, coralLayout, nil); coralLayout = VK_NULL_HANDLE; }
	for(uint32 i = 0; i < 3; i++)
		if(coralSetLayouts[i]){
			vkDestroyDescriptorSetLayout(vk.dev, coralSetLayouts[i], nil);
			coralSetLayouts[i] = VK_NULL_HANDLE;
		}
	if(coralVS){ vkDestroyShaderModule(vk.dev, coralVS, nil); coralVS = VK_NULL_HANDLE; }
	if(coralPS){ vkDestroyShaderModule(vk.dev, coralPS, nil); coralPS = VK_NULL_HANDLE; }
}

}
}
#endif	// RW_VULKAN
