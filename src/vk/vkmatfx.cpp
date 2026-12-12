// The material effect's environment map on Vulkan's object pass.
//
// Every backend fills its own slot of `matFXGlobals.pipelines[]` and the engine
// puts an atomic on that pipeline through MatFX::enableEffects. Vulkan never
// filled its slot, so a material with an effect reached the plugin's dummy
// pipeline, whose callbacks are nil: the atomic was not drawn at all, and a car
// body disappeared while its four wheels - which are not effects - stayed.
//
// The pipeline below is the reference backend's (d3d::matfxRenderCB_Shader):
// one draw per mesh, with the meshes that are not effects drawn by the stock
// program from the same callback. That second half is not an optimisation - the
// slot decides which atomics come through here at all, so a callback that only
// knew effects would draw none of the plain meshes of an effected atomic.
//
// The effect itself is src/d3d/shaders/matfx_env_VS.hlsl and matfx_env_PS.hlsl
// in vk/shaders/matfx.hlsl: the same lighting as the stock program, the
// reflection coordinate from the world normal, and Direct3D 9's two passes
// summed in one program.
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
// vkimpl.h opens the namespaces itself, so it cannot be included inside them.
#include "vkimpl.h"
#endif

namespace rw {
namespace vulkan {

#ifdef RW_VULKAN

#include "shaders/obj/matfx_vs.inc"
#include "shaders/obj/matfx_ps.inc"

static VkShaderModule matfxVS;
static VkShaderModule matfxPS;

void
matfxProgram(VkShaderModule *vs, VkShaderModule *ps)
{
	*vs = matfxVS;
	*ps = matfxPS;
}

// The reflection coordinate: the inverse of the effect's frame with its
// position removed, times normal2texcoord. The frame is the identity frame the
// engine hands every vehicle material (unless the effect names one), and the
// camera's own when the effect names none.
//
// normal2texcoord maps a normal in -1..1 to a texture coordinate in 0..1 and
// turns v over: the sky is looked up by which way the surface faces. FlipU
// mirrors u, which the PS2 path does and the PC path does not; it is the same
// switch the reference backend reads.
static const RawMatrix normal2texcoord = {
	{ 0.5f,  0.0f, 0.0f }, 0.0f,
	{ 0.0f, -0.5f, 0.0f }, 0.0f,
	{ 0.0f,  0.0f, 1.0f }, 0.0f,
	{ 0.5f,  0.5f, 0.0f }, 1.0f
};

static void
fillEnvConstants(MatFXConstants *c, Material *m, MatFX::Env *env)
{
	Frame *frame = env->frame;
	if(frame == nil)
		frame = engine->currentCamera->getFrame();

	Matrix invMat;
	RawMatrix invMtx, envMtx, n2t = normal2texcoord;
	Matrix::invert(&invMat, frame->getLTM());
	convMatrix(&invMtx, &invMat);
	invMtx.pos.set(0.0f, 0.0f, 0.0f);
	float uscale = fabsf(n2t.right.x);
	n2t.right.x = MatFX::envMapFlipU ? -uscale : uscale;
	// RawMatrix::mult is dst = src2*src1, so the inverse is applied first.
	RawMatrix::mult(&envMtx, &invMtx, &n2t);
	memcpy(c->texMat, &envMtx, sizeof(c->texMat));

	// This clamps the vertex colour before the reflection takes it. With the
	// light applied the clamp is zero, so the reflection carries the lit colour
	// and dims in the shade; without it the clamp is one, and the term is the
	// effect's own colour - the PC default.
	float clamp = MatFX::envMapApplyLight ? 0.0f : 1.0f;
	c->colorClamp[0] = c->colorClamp[1] = c->colorClamp[2] = c->colorClamp[3] = clamp;

	RGBAf envcol;
	convColor(&envcol, MatFX::envMapUseMatColor ? &m->color : &MatFX::envMapColor);
	c->envColor[0] = envcol.red;
	c->envColor[1] = envcol.green;
	c->envColor[2] = envcol.blue;
	c->envColor[3] = envcol.alpha;

	c->fxparams[0] = env->coefficient;
	c->fxparams[1] = env->fbAlpha ? 0.0f : 1.0f;
	c->fxparams[2] = 0.0f;
	c->fxparams[3] = 0.0f;
}

static void
matfxRenderCB(Atomic *atomic, InstanceDataHeader *header)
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

	// The reflection coordinate is made from the normal, so a geometry without
	// normals has no effect to draw and takes the plain path, as it does in the
	// reference backend.
	bool32 normals = (atomic->geometry->flags & Geometry::NORMALS) != 0;

	VkDeviceSize vertexOffset = 0;
	VkBuffer vertexBuffer = (VkBuffer)header->vertexBuffer;
	vkCmdBindVertexBuffers(vk.cmd[vk.frame], 0, 1, &vertexBuffer, &vertexOffset);
	vkCmdBindIndexBuffer(vk.cmd[vk.frame], (VkBuffer)header->indexBuffer, 0,
	                     VK_INDEX_TYPE_UINT16);

	uint32 topology = header->strip ?
		VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP :
		VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

	InstanceMesh *inst = header->meshes;
	// The environment map is a 128-pixel picture and it asks for LINEAR
	// (EnvMapTex->setFilter). The one sampler this backend binds follows the
	// state cache, which for an untextured car panel is whatever the last mesh
	// set - often point - so the reflection would be sampled as 128 blocks.
	// Linear for the effect's draw is what the texture asked for; the engine's
	// value is put back afterwards with the blend below.
	int32 savedFilter = stateCache.textureFilter;
	stateCache.textureFilter = Texture::LINEAR;
	for(uint32 i = 0; i < header->numMeshes; i++, inst++){
		Material *m = inst->material;
		if(m == nil)
			continue;
		Raster *raster = m->texture ? m->texture->raster : nil;

		MatFX *matfx = MatFX::get(m);
		MatFX::Env *env = nil;
		if(normals && matfx && matfx->type == MatFX::ENVMAP){
			MatFX::Env *e = &matfx->fx[0].env;
			// No texture, or a coefficient of zero, means the plain material.
			if(e->tex && e->tex->raster && e->coefficient != 0.0f)
				env = e;
		}

		if(env){
			MatFXConstants c;
			memset(&c, 0, sizeof(c));
			fillEnvConstants(&c, m, env);
			// The pixel half premultiplies both of its passes so that the
			// second one can be added: the source blend is one while this
			// program is bound. The engine's value is put back afterwards -
			// the next plain mesh asks the cache for its own pipeline, and a
			// stale blend here would build it in the wrong state.
			int32 savedSrc = stateCache.srcBlend;
			stateCache.srcBlend = BLENDONE;
			bool32 bound = stockBindMesh(m, raster, env->tex->raster, &c,
			                             topology, PROGRAM_MATFX);
			stateCache.srcBlend = savedSrc;
			if(!bound)
				continue;
		}else if(!stockBindMesh(m, raster, nil, nil, topology, PROGRAM_STOCK))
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
	stateCache.textureFilter = savedFilter;
}

static ObjPipeline *
makeMatFXPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = matfxRenderCB;
	pipe->pluginID = ID_MATFX;
	pipe->pluginData = 0;
	return pipe;
}

static void*
matfxOpen(void *o, int32, int32)
{
	matFXGlobals.pipelines[PLATFORM_VULKAN] = makeMatFXPipeline();

	if(vk.dev != VK_NULL_HANDLE){
		VkShaderModuleCreateInfo info;
		memset(&info, 0, sizeof(info));
		info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
		info.codeSize = matfx_vs_spirv_size;
		info.pCode = matfx_vs_spirv;
		if(vkCreateShaderModule(vk.dev, &info, nil, &matfxVS) != VK_SUCCESS)
			logLine("matfx: the vertex program did not load\n");
		info.codeSize = matfx_ps_spirv_size;
		info.pCode = matfx_ps_spirv;
		if(vkCreateShaderModule(vk.dev, &info, nil, &matfxPS) != VK_SUCCESS)
			logLine("matfx: the pixel program did not load\n");
		// Which of this and the object pass opens first is the plugin order's
		// business, so both try to build the pipelines and the cache decides.
		if(matfxVS != VK_NULL_HANDLE && matfxPS != VK_NULL_HANDLE)
			objWarmPipelines(PROGRAM_MATFX);
	}
	return o;
}

static void*
matfxClose(void *o, int32, int32)
{
	ObjPipeline *pipe = (ObjPipeline*)matFXGlobals.pipelines[PLATFORM_VULKAN];
	if(pipe && pipe != (ObjPipeline*)matFXGlobals.dummypipe)
		pipe->destroy();
	matFXGlobals.pipelines[PLATFORM_VULKAN] = nil;

	if(vk.dev != VK_NULL_HANDLE){
		if(matfxVS){ vkDestroyShaderModule(vk.dev, matfxVS, nil); matfxVS = VK_NULL_HANDLE; }
		if(matfxPS){ vkDestroyShaderModule(vk.dev, matfxPS, nil); matfxPS = VK_NULL_HANDLE; }
	}
	return o;
}

void
initMatFX(void)
{
	Driver::registerPlugin(PLATFORM_VULKAN, 0, ID_MATFX, matfxOpen, matfxClose);
}

#else	// !RW_VULKAN

// A build without Vulkan has no slot to fill: the plugin's dummy pipeline stays
// where it is and the engine falls back to it.
void initMatFX(void) {}

#endif	// RW_VULKAN

}
}
