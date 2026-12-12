// Skin on Vulkan's object pass.
//
// Every backend fills its own slot of skinGlobals.pipelines[] and the engine
// puts a skinned atomic on it (Skin::setPipeline). Vulkan never filled its
// slot, so a ped - which is a skinned atomic - reached the plugin's dummy
// pipeline and was not drawn at all: the coverage line said "peds 1994
// (0 shaded)" and the street had nobody in it.
//
// The Direct3D 9 half does this on the GPU: a second vertex layout with the
// weights and the bone indices, and the bone matrices in a palette of vertex
// constants. This one does the same arithmetic on the CPU and uploads the
// result in the stock vertex layout, which means a ped is lit, textured and
// blended by exactly the program the world is - the reference's own lighting,
// already proven against Direct3D 9 - and there is no second pipeline state to
// keep in step. The palette is composed the way d3d9skin.cpp composes it, so
// the two backends deform a mesh the same way.
//
// The cost is a vertex transform per ped per frame. That is the honest trade
// for now: a GPU palette wants a second vertex layout and a second program, and
// the picture does not depend on which side of the bus the multiply happens.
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

enum { MAX_SKIN_BONES = 64 };
enum { MAX_SKIN_VERTICES = 16384 };

// One mesh's worth of skinned vertices, in the layout the stock program reads.
static Im3DVertex skinScratch[MAX_SKIN_VERTICES];
static bool32 skinSaid;

static void
skinRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	Geometry *geo = atomic->geometry;
	Skin *skin = Skin::get(geo);
	HAnimHierarchy *hier = Skin::getHierarchy(atomic);

	// Nothing to deform with: the rest pose is what should be drawn.
	if(skin == nil || hier == nil || skin->numBones <= 0 ||
	   skin->numBones > MAX_SKIN_BONES){
		defaultRenderCB(atomic, header);
		return;
	}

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

	// The palette, composed exactly as the reference backend composes it
	// (d3dskin's uploadSkinMatrices): bone transform into the atomic's own
	// space, then the inverse bind matrix. The reference transposes only
	// because its constants are read column-major by the shader; here the
	// matrices are used directly.
	Matrix palette[MAX_SKIN_BONES];
	{
		Matrix *invMats = (Matrix*)skin->inverseMatrices;
		if(hier->flags & HAnimHierarchy::LOCALSPACEMATRICES){
			for(int32 i = 0; i < skin->numBones; i++){
				invMats[i].flags = 0;
				Matrix::mult(&palette[i], &invMats[i], &hier->matrices[i]);
			}
		}else{
			Matrix invAtmMat;
			Matrix::invert(&invAtmMat, atomic->getFrame()->getLTM());
			for(int32 i = 0; i < skin->numBones; i++){
				Matrix tmp;
				invMats[i].flags = 0;
				Matrix::mult(&tmp, &hier->matrices[i], &invAtmMat);
				Matrix::mult(&palette[i], &invMats[i], &tmp);
			}
		}
	}

	V3d *verts = geo->morphTargets[0].vertices;
	V3d *normals = (geo->flags & Geometry::NORMALS) ?
		geo->morphTargets[0].normals : nil;
	TexCoords *uv = geo->numTexCoordSets > 0 ? geo->texCoords[0] : nil;
	bool32 prelit = (geo->flags & Geometry::PRELIT) && geo->colors;

	VkPrimitiveTopology topology = header->strip ?
		VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP :
		VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

	InstanceMesh *inst = header->meshes;
	for(uint32 m = 0; m < header->numMeshes; m++, inst++){
		Material *mat = inst->material;
		if(mat == nil)
			continue;
		uint32 n = inst->numVertices;
		if(n == 0 || n > MAX_SKIN_VERTICES){
			if(!skinSaid){
				skinSaid = 1;
				logLine("skin: a mesh of %u vertices does not fit the scratch buffer (%d)\n",
				        n, MAX_SKIN_VERTICES);
			}
			continue;
		}

		// The mesh's own vertices, each one weighted across its bones.
		for(uint32 i = 0; i < n; i++){
			uint32 vi = inst->minVert + i;
			V3d p = verts[vi];
			V3d nn;
			if(normals)
				nn = normals[vi];
			else
				nn.set(0.0f, 0.0f, 0.0f);

			float32 px = 0.0f, py = 0.0f, pz = 0.0f;
			float32 nx = 0.0f, ny = 0.0f, nz = 0.0f;
			for(int32 k = 0; k < 4; k++){
				float32 w = skin->weights[vi*4 + k];
				if(w == 0.0f)
					continue;
				int32 b = skin->indices[vi*4 + k];
				if(b < 0 || b >= skin->numBones)
					continue;
				V3d tp;
				V3d::transformPoints(&tp, &p, 1, &palette[b]);
				px += tp.x*w;
				py += tp.y*w;
				pz += tp.z*w;
				if(normals){
					V3d tn;
					V3d::transformVectors(&tn, &nn, 1, &palette[b]);
					nx += tn.x*w;
					ny += tn.y*w;
					nz += tn.z*w;
				}
			}

			Im3DVertex *v = &skinScratch[i];
			v->position.set(px, py, pz);
			v->normal.set(nx, ny, nz);
			if(prelit)
				v->setColor(geo->colors[vi].red, geo->colors[vi].green,
				            geo->colors[vi].blue, geo->colors[vi].alpha);
			else
				v->setColor(255, 255, 255, 255);
			v->u = uv ? uv[vi].u : 0.0f;
			v->v = uv ? uv[vi].v : 0.0f;
		}

		uint64 offset = vertexRingUpload(skinScratch,
		                                 (uint64)n*sizeof(Im3DVertex));
		Raster *raster = mat->texture ? mat->texture->raster : nil;
		if(!stockBindMesh(mat, raster, nil, nil, (uint32)topology, PROGRAM_STOCK))
			continue;

		vkCmdBindVertexBuffers(vk.cmd[vk.frame], 0, 1, &vk.vertexRing.buffer,
		                       &offset);
		vkCmdBindIndexBuffer(vk.cmd[vk.frame], (VkBuffer)header->indexBuffer, 0,
		                     VK_INDEX_TYPE_UINT16);
		// The indices were rebased on the mesh's first vertex at instance time
		// and the scratch buffer starts at that vertex, so the base is zero.
		vkCmdDrawIndexed(vk.cmd[vk.frame], inst->numIndices, 1, inst->startIndex,
		                 0, 0);
		drawCalls++;
		if(header->strip){
			if(inst->numIndices >= 3)
				drawnTriangles += inst->numIndices-2;
		}else
			drawnTriangles += inst->numIndices/3;
	}
}

static ObjPipeline *
makeSkinPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = skinRenderCB;
	pipe->pluginID = ID_SKIN;
	pipe->pluginData = 0;
	return pipe;
}

static void*
skinOpen(void *o, int32, int32)
{
	skinGlobals.pipelines[PLATFORM_VULKAN] = makeSkinPipeline();
	return o;
}

static void*
skinClose(void *o, int32, int32)
{
	ObjPipeline *pipe = (ObjPipeline*)skinGlobals.pipelines[PLATFORM_VULKAN];
	if(pipe && pipe != (ObjPipeline*)skinGlobals.dummypipe)
		pipe->destroy();
	skinGlobals.pipelines[PLATFORM_VULKAN] = nil;
	return o;
}

void
initSkin(void)
{
	Driver::registerPlugin(PLATFORM_VULKAN, 0, ID_SKIN, skinOpen, skinClose);
}

#else	// !RW_VULKAN

// A build without Vulkan has no slot to fill: the plugin's dummy pipeline stays
// where it is and a skinned atomic falls back to the default one.
void initSkin(void) {}

#endif	// RW_VULKAN

}
}
