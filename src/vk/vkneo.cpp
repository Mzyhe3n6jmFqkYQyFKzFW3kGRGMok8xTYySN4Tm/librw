// Neo's vehicle pipe on Vulkan: the lit object pass with the frame's reflection.
//
// Neo renders the street around the player into a camera texture once a frame
// (NeoPipes::EnvMapRender) and every car body samples it with the reflection
// vector. This file is the draw side of that: a pipeline whose render callback
// walks the atomic's meshes like the material effect's does, but hands the
// program the camera texture the game registered instead of the material's own
// environment map.
//
// The raster comes from the game because the backend cannot make one: it is
// Neo's camera texture, owned and rendered by the game side. When it is nil -
// Neo selected on a backend without the reflection, or teardown - the program
// still draws and its environment sample is the white texture, which makes the
// reflection term zero: a plain lit car rather than a missing one.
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

#include "rwvulkan.h"

#ifdef RW_VULKAN

#include "vkimpl.h"

namespace rw {
namespace vulkan {

// The reflection the game has rendered for this frame. It is a camera texture;
// nothing here creates or destroys it.
static Raster *reflectionRaster;

void
setNeoReflection(Raster *raster)
{
	reflectionRaster = raster;
}

// The three numbers the Direct3D 9 vehicle pipe keeps in the tweak table. They
// are its defaults: hundreds of values that only a table can improve, and a
// backend that invented its own would be a second tuning for the same car.
static const float NEO_FRESNEL = 0.4f;
static const float NEO_SPECULARITY = 1.0f;
static const float NEO_POWER = 18.0f;

static void
neoRenderCB(Atomic *atomic, InstanceDataHeader *header)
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
	stockBeginAtomic(atomic, &world, (const float*)&combined, cam);

	NeoConstants c;
	memset(&c, 0, sizeof(c));
	V3d eye = cam->getFrame()->getLTM()->pos;
	c.eyePos[0] = eye.x;
	c.eyePos[1] = eye.y;
	c.eyePos[2] = eye.z;
	c.eyePos[3] = 1.0f;
	c.reflProps[0] = NEO_FRESNEL;
	c.reflProps[1] = NEO_SPECULARITY;
	c.reflProps[2] = NEO_POWER;
	c.reflProps[3] = 0.0f;

	// A geometry without normals has no reflection vector and no highlight.
	bool32 normals = (atomic->geometry->flags & Geometry::NORMALS) != 0;

	VkDeviceSize vertexOffset = 0;
	VkBuffer vertexBuffer = (VkBuffer)header->vertexBuffer;
	vkCmdBindVertexBuffers(vk.cmd[vk.frame], 0, 1, &vertexBuffer, &vertexOffset);
	vkCmdBindIndexBuffer(vk.cmd[vk.frame], (VkBuffer)header->indexBuffer, 0,
	                     VK_INDEX_TYPE_UINT16);

	uint32 topology = header->strip ?
		VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP :
		VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

	// The premultiplied output, as the Direct3D 9 pipe draws it: a source blend
	// of one over inverse source alpha. The engine's own source blend is put
	// back afterwards, because the next plain mesh asks the state cache for its
	// pipeline and a stale blend here would build it in the wrong state.
	int32 savedSrc = stateCache.srcBlend;
	stateCache.srcBlend = BLENDONE;

	// The reflection is a 128-pixel camera texture and asks for LINEAR. The one
	// sampler follows the state cache, which for an untextured car panel is
	// whatever the last mesh set - often point - so the reflection would be
	// sampled as 128 blocks. Linear is what the texture asked for.
	int32 savedFilter = stateCache.textureFilter;
	stateCache.textureFilter = Texture::LINEAR;

	InstanceMesh *inst = header->meshes;
	for(uint32 i = 0; i < header->numMeshes; i++, inst++){
		Material *m = inst->material;
		if(m == nil)
			continue;
		Raster *raster = m->texture ? m->texture->raster : nil;
		Raster *env = normals ? reflectionRaster : nil;
		if(!stockBindMesh(m, raster, env, (const MatFXConstants*)&c, topology,
		                  PROGRAM_NEO))
			continue;
		vkCmdDrawIndexed(vk.cmd[vk.frame], inst->numIndices, 1, inst->startIndex,
		                 inst->minVert, 0);
		drawCalls++;
		if(header->strip){
			if(inst->numIndices >= 3)
				drawnTriangles += inst->numIndices-2;
		}else
			drawnTriangles += inst->numIndices/3;
	}

	stateCache.srcBlend = savedSrc;
	stateCache.textureFilter = savedFilter;
}

ObjPipeline*
makeNeoVehiclePipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = neoRenderCB;
	pipe->pluginID = ID_MATFX;
	pipe->pluginData = 0;
	return pipe;
}

}
}
#endif	// RW_VULKAN
