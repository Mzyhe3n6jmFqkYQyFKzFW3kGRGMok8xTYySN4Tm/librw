// The object side of the backend: Im3D and the object pipeline.
//
// Neither exists yet. The 2D layer is what this file's first rung needs, and
// the object path - the interleaved vertex stream, the instance data header,
// the per-mesh draws - arrives with the map, not with the menu. The entries are
// here rather than nil because the engine's Device struct always has them, and
// a backend that answers a call with nothing is easier to read in the log than
// one that crashes on a null pointer.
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

bool32
objOpen(void)
{
	// Nothing to create until the object pass exists.
	return 1;
}

void
objClose(void)
{
}

void
im3dTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags)
{
	(void)vertices;
	(void)numVertices;
	(void)world;
	(void)flags;
}

void
im3dRenderPrimitive(PrimitiveType primType)
{
	(void)primType;
}

void
im3dRenderIndexedPrimitive(PrimitiveType primType, void *indices, int32 numIndices)
{
	(void)primType;
	(void)indices;
	(void)numIndices;
}

void
im3dEnd(void)
{
}

}
}
#endif	// RW_VULKAN
