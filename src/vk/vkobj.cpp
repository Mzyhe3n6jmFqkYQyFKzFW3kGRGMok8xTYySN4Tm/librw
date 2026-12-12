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

enum { MAX_IM3D_VERTICES = 10000 };
enum { OBJ_PIPE_MAX = 96 };

static VkShaderModule objVS;
static VkShaderModule objPS;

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
	VkPipeline pipeline;
};

static PipeEntry pipes[OBJ_PIPE_MAX];
static uint32 numPipes;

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
createObjectPipeline(const PipeKey *key)
{
	VkPipelineShaderStageCreateInfo stages[2];
	memset(stages, 0, sizeof(stages));
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = objVS;
	stages[0].pName = "VSMain";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = objPS;
	stages[1].pName = "PSMain";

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
	// The normal is in the vertex stream but not in this shader yet: it arrives
	// with the shading pass, and a pipeline that declares an input the shader
	// does not read is a validation warning per pipeline. The data stays in the
	// buffer, so adding it back is one attribute description.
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
	info.renderPass = vk.renderPass;
	info.subpass = 0;

	VkPipeline pipeline = VK_NULL_HANDLE;
	VkResult r = vkCreateGraphicsPipelines(vk.dev, VK_NULL_HANDLE, 1, &info, nil, &pipeline);
	if(r != VK_SUCCESS){
		logLine("object pipeline creation failed: %d (topology %u blend %u/%u z %u/%u cull %u)\n",
		        (int)r, key->topology, key->srcBlend, key->dstBlend,
		        key->zWrite, key->zTest, key->cull);
		return VK_NULL_HANDLE;
	}
	return pipeline;
}

static VkPipeline
pipelineFor(uint32 topology)
{
	// The state comes from the cache the engine fills, with the two fields the
	// reference backend pins: no culling (the map was proven with it off, and a
	// winding mistake is invisible that way) and depth test on. The blend and
	// the depth write are the engine's: a shadow quad is source-alpha over
	// inverse and writes no depth, and drawing it opaque is what turns the
	// street's shadows into black holes.
	PipeKey key;
	key.topology = topology;
	key.srcBlend = (uint32)stateCache.srcBlend;
	key.dstBlend = (uint32)stateCache.destBlend;
	key.zWrite = stateCache.zWrite != 0;
	key.zTest = 1;
	key.cull = CULLNONE;

	for(uint32 i = 0; i < numPipes; i++)
		if(pipes[i].key.topology == key.topology &&
		   pipes[i].key.srcBlend == key.srcBlend &&
		   pipes[i].key.dstBlend == key.dstBlend &&
		   pipes[i].key.zWrite == key.zWrite &&
		   pipes[i].key.zTest == key.zTest &&
		   pipes[i].key.cull == key.cull)
			return pipes[i].pipeline;

	if(numPipes >= OBJ_PIPE_MAX){
		static bool32 said;
		if(!said){
			said = 1;
			logLine("object pipeline cache is full (%d); later states reuse the first\n",
			        OBJ_PIPE_MAX);
		}
		return pipes[0].pipeline;
	}
	VkPipeline pipeline = createObjectPipeline(&key);
	if(pipeline == VK_NULL_HANDLE)
		return VK_NULL_HANDLE;
	pipes[numPipes].key = key;
	pipes[numPipes].pipeline = pipeline;
	numPipes++;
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
	VkPipeline pipeline = pipelineFor(topology);
	if(pipeline == VK_NULL_HANDLE)
		return 0;
	vkCmdBindPipeline(vk.cmd[vk.frame], VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	bool32 textured = texture != nil && texture->type != Raster::CAMERA &&
	                  getRasterExt(texture) != nil &&
	                  getRasterExt(texture)->view != VK_NULL_HANDLE;

	ObjectConstants c;
	fillConstants(&c, combined, colour, textured);

	uint8 *cpu;
	uint32 offset = vkAllocConstants(sizeof(c), &cpu);
	memcpy(cpu, &c, sizeof(c));

	VkDescriptorSet textureSet = textureSetFor(texture);
	if(textureSet == VK_NULL_HANDLE)
		return 0;
	VkDescriptorSet sets[3] = { vk.paramsSet, textureSet, samplerSetForState() };
	vkCmdBindDescriptorSets(vk.cmd[vk.frame], VK_PIPELINE_BIND_POINT_GRAPHICS,
	                        vk.pipeLayout, 0, 3, sets, 1, &offset);
	return 1;
}

// --- Im3D ----------------------------------------------------------------

static Im3DVertex im3dVertices[MAX_IM3D_VERTICES];
static Im3DVertex im3dExpanded[(MAX_IM3D_VERTICES-2)*3];
static int32 im3dNumVertices;
static uint32 im3dOffset;
static float im3dMatrix[16];
static bool32 im3dValid;

static uint64
ringUpload(const void *data, uint64 bytes)
{
	bytes = (bytes + 15) & ~15ULL;
	if(vk.vertexRing.used + bytes > vk.vertexRing.size)
		vk.vertexRing.used = 0;
	uint64 offset = vk.vertexRing.used;
	memcpy(vk.vertexRing.ptr + offset, data, (size_t)bytes);
	vk.vertexRing.used += bytes;
	return offset;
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
	vkCmdBindVertexBuffers(vk.cmd[vk.frame], 0, 1, &vk.vertexRing.buffer, &byteOffset);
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
	if(!vk.real || vertices == nil || numVertices <= 0 || numPipes == 0 && objVS == VK_NULL_HANDLE)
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
		if(!bindObject(combinedf, m->color, raster, topology))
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

	numPipes = 0;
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
	pipelineFor(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
	pipelineFor(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
	pipelineFor(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN);

	stateCache.srcBlend = BLENDSRCALPHA;
	stateCache.destBlend = BLENDINVSRCALPHA;
	pipelineFor(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
	pipelineFor(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);

	stateCache.srcBlend = savedSrc;
	stateCache.destBlend = savedDst;
	stateCache.zWrite = savedZWrite;
	stateCache.zTest = savedZTest;
	stateCache.cullMode = savedCull;

	logLine("object pass ready: %u pipelines\n", numPipes);
	return 1;
}

void
objClose(void)
{
	if(vk.dev == VK_NULL_HANDLE)
		return;
	for(uint32 i = 0; i < numPipes; i++)
		if(pipes[i].pipeline){
			vkDestroyPipeline(vk.dev, pipes[i].pipeline, nil);
			pipes[i].pipeline = VK_NULL_HANDLE;
		}
	numPipes = 0;
	if(objVS){ vkDestroyShaderModule(vk.dev, objVS, nil); objVS = VK_NULL_HANDLE; }
	if(objPS){ vkDestroyShaderModule(vk.dev, objPS, nil); objPS = VK_NULL_HANDLE; }
}

}
}
#endif	// RW_VULKAN
