// Registration and lifetime of the Direct3D 12 driver plugin.
//
// The engine finds the platform, constructs its Driver and gets the raster
// entry points below installed, exactly as it does for Direct3D 9 and GL3. The
// default pipeline stays the engine's dummy on purpose: object rendering is not
// part of this phase, and a dummy pipeline draws nothing instead of faulting.
//
// Every platform the library supports compiles this file, because the engine
// calls registerPlatformPlugins from its own init on all of them. Only a build
// with RW_D3D12 has a platform to register.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#include "../rwbase.h"
#include "../rwplg.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"

#include "rwd3d12.h"

#ifdef RW_D3D12

#include "d3d12impl.h"

namespace rw {
namespace d3d12 {

static void*
driverOpen(void *o, int32, int32)
{
	Driver *driver = engine->driver[PLATFORM_D3D12];

	// The object pipeline is real now: geometries instance into a vertex and
	// index buffer once, and every frame is draws.
	driver->defaultPipeline = makeDefaultPipeline();
	driver->rasterNativeOffset    = rasterNativeOffset;
	driver->rasterCreate          = rasterCreate;
	driver->rasterLock            = rasterLock;
	driver->rasterUnlock          = rasterUnlock;
	driver->rasterNumLevels       = rasterNumLevels;
	driver->imageFindRasterFormat = imageFindRasterFormat;
	driver->rasterFromImage       = rasterFromImage;
	driver->rasterToImage         = rasterToImage;

	defaultStateCache();
	return o;
}

static void*
driverClose(void *o, int32, int32)
{
	return o;
}

void
registerPlatformPlugins(void)
{
	Driver::registerPlugin(PLATFORM_D3D12, 0, PLATFORM_D3D12,
	                       driverOpen, driverClose);
	registerNativeRaster();
}

}
}

#else

namespace rw {
namespace d3d12 {

void
registerPlatformPlugins(void)
{
}

}
}

#endif	// RW_D3D12
