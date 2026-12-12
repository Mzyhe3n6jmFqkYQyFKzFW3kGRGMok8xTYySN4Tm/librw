// Registration and lifetime of the Vulkan driver plugin.
//
// The engine finds the platform, constructs its Driver and gets the raster
// entry points below installed, exactly as it does for Direct3D 9, GL3 and
// Direct3D 12. Every platform the library supports compiles this file, because
// the engine calls registerPlatformPlugins from its own init on all of them;
// only a build with RW_VULKAN has a platform to register.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#include "../rwbase.h"
#include "../rwplg.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"

#include "rwvulkan.h"

#ifdef RW_VULKAN

#include "vkimpl.h"

namespace rw {
namespace vulkan {

static void*
driverOpen(void *o, int32, int32)
{
	Driver *driver = engine->driver[PLATFORM_VULKAN];

	// The object pipeline is real: geometries instance into a vertex and index
	// buffer once, and every frame is draws.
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
	Driver::registerPlugin(PLATFORM_VULKAN, 0, PLATFORM_VULKAN,
	                       driverOpen, driverClose);
	registerNativeRaster();
}

}
}

#else

namespace rw {
namespace vulkan {

void
registerPlatformPlugins(void)
{
}

}
}

#endif	// RW_VULKAN
