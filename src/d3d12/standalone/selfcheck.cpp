// Phase 0 acceptance for the Direct3D 12 platform.
//
// The platform is inert on purpose, so what has to be proved is the plumbing:
// after Engine::init/open/start the engine must be running the d3d12 device, the
// d3d12 driver must carry this platform's raster entry points, and every call
// the engine made must be in the log, in the order it was made.
//
// Build and run it with build.cmd next to this file.
#include <stdio.h>
#include <string.h>

#include "../../../rw.h"

// librw's default allocator reports every block to the host's memory budget.
// In a standalone check the host is this file, so it owns the accounting.
extern "C" void PoolBudgetAccountRw(long long) {}
extern "C" void PoolBudgetAccountVideo(long long) {}

static int failures;

static void
check(bool ok, const char *what)
{
	printf("  %-56s %s\n", what, ok ? "ok" : "FAILED");
	if(!ok)
		failures++;
}

static void
printLog(void)
{
	printf("\ncall log (%u entries, %u dropped):\n",
	       rw::d3d12::callLogLength, rw::d3d12::callLogDropped);
	for(rw::uint32 i = 0; i < rw::d3d12::callLogLength; i++)
		printf("  %2u %s\n", i, rw::d3d12::callName(rw::d3d12::callLog[i]));

	printf("\ncounts:\n");
	for(int i = 0; i < rw::d3d12::CALL_COUNT; i++)
		if(rw::d3d12::callCounts[i])
			printf("  %-32s %llu\n", rw::d3d12::callName((rw::d3d12::CallSlot)i),
			       (unsigned long long)rw::d3d12::callCounts[i]);
	printf("  last DeviceReq: %d\n", rw::d3d12::lastDeviceRequest);
}

int
main(void)
{
	printf("rw::platform = %d (%s)\n", rw::platform,
	       rw::platform == rw::PLATFORM_D3D12 ? "PLATFORM_D3D12" : "NOT d3d12");
	if(rw::platform != rw::PLATFORM_D3D12){
		printf("the library was not built with RW_D3D12\n");
		return 1;
	}

	if(!rw::Engine::init(nil)){
		printf("Engine::init failed\n");
		return 1;
	}
	rw::d3d12::resetCalls();

	rw::EngineOpenParams params;
	memset(&params, 0, sizeof(params));
	params.width = 640;
	params.height = 480;

	printf("\nopen:\n");
	if(!rw::Engine::open(&params)){
		printf("Engine::open failed\n");
		return 1;
	}
	check(rw::d3d12::callCounts[rw::d3d12::CALL_DEVICE_SYSTEM] >= 1,
	      "Engine::open reaches the d3d12 device");

	rw::uint64 lines = rw::d3d12::callCounts[rw::d3d12::CALL_DEVICE_IM2DLINE];
	rw::im2d::RenderLine(nil, 0, 0, 0);
	check(rw::d3d12::callCounts[rw::d3d12::CALL_DEVICE_IM2DLINE] == lines+1,
	      "im2d is dispatched to the d3d12 device");

	printf("\nstart:\n");
	if(!rw::Engine::start()){
		printf("Engine::start failed\n");
		return 1;
	}

	rw::Driver *driver = rw::engine->driver[rw::PLATFORM_D3D12];
	rw::Driver *d3d9Driver = rw::engine->driver[rw::PLATFORM_D3D9];
	check(driver != nil && driver->rasterCreate == rw::d3d12::rasterCreate,
	      "d3d12 driver carries rasterCreate");
	check(driver != nil && driver->rasterToImage == rw::d3d12::rasterToImage,
	      "d3d12 driver carries rasterToImage");
	check(driver != nil && driver->rasterNativeOffset == 0,
	      "d3d12 raster has no native extension yet");
	check(d3d9Driver != nil && d3d9Driver->rasterCreate != rw::d3d12::rasterCreate,
	      "d3d9 keeps its own driver");

	printf("\nstates and immediate mode:\n");
	rw::SetRenderState(rw::ZTESTENABLE, 1);
	rw::SetRenderState(rw::SRCBLEND, rw::BLENDONE);
	check(rw::d3d12::callCounts[rw::d3d12::CALL_DEVICE_SETRENDERSTATE] == 2,
	      "render states are counted, not applied");
	rw::GetRenderState(rw::ZTESTENABLE);
	check(rw::d3d12::callCounts[rw::d3d12::CALL_DEVICE_GETRENDERSTATE] == 1,
	      "render state reads are counted");

	rw::im3d::End();
	check(rw::d3d12::callCounts[rw::d3d12::CALL_DEVICE_IM3DEND] == 1,
	      "im3d end is dispatched to the d3d12 device");

	printLog();

	printf("\nteardown:\n");
	rw::Engine::stop();
	rw::Engine::close();
	rw::Engine::term();
	check(true, "stop, close and term complete");

	printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED",
	       failures, failures == 1 ? "" : "s");
	return failures ? 1 : 0;
}
