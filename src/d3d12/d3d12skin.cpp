// Skin on the object pass.
//
// Every backend fills its own slot of skinGlobals.pipelines[] and the engine
// puts a skinned atomic there (Skin::setPipeline). This backend never filled
// its own, so a skinned ped - a skinned atomic - reached the plugin's dummy
// pipeline and was not drawn at all: the street had nobody in it, and the
// coverage line could only be honest by counting him as unshaded.
//
// Direct3D 9 deforms on the GPU: a second vertex layout with the weights and
// the bone indices, and the bone matrices in a palette of vertex constants.
// This one does the same arithmetic on the CPU and uploads the result in the
// stock vertex layout, which means a ped is lit, textured and blended by
// exactly the program the world is - the reference's own lighting, already
// proven against Direct3D 9 - and there is no second pipeline state to keep in
// step. The palette is composed the way d3d9skin.cpp composes it, so the two
// backends bend a mesh the same way; only the side of the bus differs.
//
// The hierarchy is read on every draw, so the pose is the frame's: a walking
// ped moves instead of standing in bind pose. The cost is one vertex transform
// per skinned mesh per frame, and that is the honest trade for now: a GPU
// palette wants a second vertex layout and a second program, and the picture
// does not depend on where the multiply happens.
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

#include "d3d12impl.h"

namespace rw {
namespace d3d12 {

enum { MAX_SKIN_BONES = 64 };
enum { MAX_SKIN_VERTICES = 16384 };

// One mesh's worth of deformed vertices, in the layout the stock object program
// reads. Static because the upload copies out of it at once; a mesh larger than
// this is skipped and said so once, not drawn with a cut-off.
static Im3DVertex skinScratch[MAX_SKIN_VERTICES];
// One atomic's palette and the data the deform needs, kept between
// skinBeginAtomic and the mesh uploads.
static Matrix skinPalette[MAX_SKIN_BONES];
static Geometry *skinGeometry;
static Skin *skinData;
static int32 skinBones;
static bool32 skinReady;
static bool32 skinSaid;

bool32
skinBeginAtomic(Atomic *atomic, InstanceDataHeader *header)
{
	(void)header;
	skinReady = 0;
	skinGeometry = nil;
	skinData = nil;
	skinBones = 0;
	if(atomic == nil || atomic->geometry == nil)
		return 0;
	Geometry *geo = atomic->geometry;
	Skin *skin = Skin::get(geo);
	HAnimHierarchy *hier = Skin::getHierarchy(atomic);
	if(skin == nil || hier == nil || skin->numBones <= 0 ||
	   skin->numBones > MAX_SKIN_BONES)
		return 0;
	skinGeometry = geo;
	skinData = skin;
	skinBones = skin->numBones;

	// The palette, composed exactly as the reference composes it
	// (d3d9skin.cpp's uploadSkinMatrices): a bone's transform brought into the
	// atomic's own space, then the inverse bind matrix. The reference
	// transposes only because its constants are read column-major by the
	// shader; here the matrices are used directly.
	Matrix *invMats = (Matrix*)skin->inverseMatrices;
	if(hier->flags & HAnimHierarchy::LOCALSPACEMATRICES){
		for(int32 i = 0; i < skin->numBones; i++){
			invMats[i].flags = 0;
			Matrix::mult(&skinPalette[i], &invMats[i], &hier->matrices[i]);
		}
	}else{
		Matrix invAtmMat;
		Matrix::invert(&invAtmMat, atomic->getFrame()->getLTM());
		for(int32 i = 0; i < skin->numBones; i++){
			Matrix tmp;
			invMats[i].flags = 0;
			Matrix::mult(&tmp, &hier->matrices[i], &invAtmMat);
			Matrix::mult(&skinPalette[i], &invMats[i], &tmp);
		}
	}
	skinReady = 1;
	return 1;
}

bool32
skinUploadMesh(InstanceMesh *mesh, uint32 *ringOffset)
{
	if(!skinReady || mesh == nil || ringOffset == nil || skinData == nil)
		return 0;
	uint32 n = mesh->numVertices;
	if(n == 0)
		return 0;
	if(n > MAX_SKIN_VERTICES ||
	   (uint64)mesh->minVert + n > (uint64)skinGeometry->numVertices){
		if(!skinSaid){
			skinSaid = 1;
			printf("d3d12 skin: a mesh of %u vertices at %u does not fit the "
			       "scratch buffer (%d)\n", n, mesh->minVert,
			       MAX_SKIN_VERTICES);
		}
		return 0;
	}

	Geometry *geo = skinGeometry;
	V3d *verts = geo->morphTargets[0].vertices;
	V3d *normals = (geo->flags & Geometry::NORMALS) ?
		geo->morphTargets[0].normals : nil;
	TexCoords *uv = geo->numTexCoordSets > 0 ? geo->texCoords[0] : nil;
	bool32 prelit = (geo->flags & Geometry::PRELIT) && geo->colors;

	// The mesh's own vertices, each weighted across its bones. A vertex with no
	// weight at all is left at the origin, which is what the hierarchy not
	// being live would draw anyway.
	for(uint32 i = 0; i < n; i++){
		uint32 vi = mesh->minVert + i;
		V3d p = verts[vi];
		V3d nn;
		if(normals)
			nn = normals[vi];
		else
			nn.set(0.0f, 0.0f, 0.0f);

		float32 px = 0.0f, py = 0.0f, pz = 0.0f;
		float32 nx = 0.0f, ny = 0.0f, nz = 0.0f;
		for(int32 k = 0; k < 4; k++){
			float32 w = skinData->weights[vi*4 + k];
			if(w == 0.0f)
				continue;
			int32 b = skinData->indices[vi*4 + k];
			if(b < 0 || b >= skinBones)
				continue;
			V3d tp;
			V3d::transformPoints(&tp, &p, 1, &skinPalette[b]);
			px += tp.x*w;
			py += tp.y*w;
			pz += tp.z*w;
			if(normals){
				V3d tn;
				V3d::transformVectors(&tn, &nn, 1, &skinPalette[b]);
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

	uploadVerticesRing(skinScratch, (int32)n, sizeof(Im3DVertex), ringOffset);
	return 1;
}

void
skinRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	// No skin and no hierarchy: the rest pose is what should be drawn, and the
	// geometry's own vertex buffer already carries it.
	if(!skinBeginAtomic(atomic, header)){
		defaultRenderCB(atomic, header);
		return;
	}
	if(!defaultBeginAtomic(atomic, header))
		return;

	InstanceMesh *inst = header->meshes;
	for(uint32 i = 0; i < header->numMeshes; i++, inst++){
		if(inst->material == nil)
			continue;
		uint32 offset;
		if(!skinUploadMesh(inst, &offset))
			continue;
		defaultDrawMeshAt(header, inst, offset);
	}
}

static ObjPipeline*
makeSkinPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = skinRenderCB;
	pipe->pluginID = ID_SKIN;
	pipe->pluginData = 1;
	return pipe;
}

static void*
skinOpen(void *o, int32, int32)
{
	skinGlobals.pipelines[PLATFORM_D3D12] = makeSkinPipeline();
	return o;
}

static void*
skinClose(void *o, int32, int32)
{
	ObjPipeline *pipe = (ObjPipeline*)skinGlobals.pipelines[PLATFORM_D3D12];
	if(pipe != nil && pipe != (ObjPipeline*)skinGlobals.dummypipe)
		pipe->destroy();
	skinGlobals.pipelines[PLATFORM_D3D12] = nil;
	return o;
}

void
initSkin(void)
{
	Driver::registerPlugin(PLATFORM_D3D12, 0, ID_SKIN, skinOpen, skinClose);
}

}
}

#else	// !RW_D3D12

namespace rw {
namespace d3d12 {

// A build without Direct3D 12 has no slot to fill: the plugin's dummy pipeline
// stays where it is and a skinned atomic falls back to whatever the default
// pipeline does.
void initSkin(void) {}

}
}

#endif	// RW_D3D12
