// The Direct3D 12 device: adapter, device, queue, swap chain and the fence
// loop that presents a frame.
//
// The shape of a frame here is the shape Direct3D 12 insists on, not the one
// Direct3D 9 allowed. The game's own camera clear arrives before it starts a
// camera update, so clearing opens the frame's command list; the first command
// after that is the clear, and whatever draws next lands in the same list.
// Present closes and executes it and signals the fence for the back buffer it
// used, and the next frame on that buffer waits for that fence and nothing
// else.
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

#include "rwd3d12.h"

#ifdef RW_D3D12

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <d3dcompiler.h>

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3dcompiler.lib")

#include "d3d12impl.h"

namespace rw {
namespace d3d12 {

DeviceState d12;
StateCache stateCache;

uint64 callCounts[CALL_COUNT];
CallSlot callLog[CALL_LOG_MAX];
uint32 callLogLength;
uint32 callLogDropped;
int32 lastDeviceRequest = -1;

DeviceInfo deviceInfo;
uint64 framesPresented;
uint64 fenceWaits;
uint64 validationErrors;
uint64 validationWarnings;
double lastFrameMs;

// Upload staging buffers and other one-frame resources wait here until the
// fence of the frame they belong to has passed.
enum { PENDING_RELEASE_MAX = 256 };
static ID3D12Resource *pendingRelease[NUM_BUFFERS][PENDING_RELEASE_MAX];
static uint32 pendingReleaseCount[NUM_BUFFERS];

static ID3D12InfoQueue *infoQueue;

// --- video modes -----------------------------------------------------------
//
// The game picks its mode by walking this list (see psSelectDevice in the
// platform layer): entry 0 is the desktop as a windowed mode, the rest are the
// display's own modes with the exclusive flag. Direct3D 12 has no exclusive
// mode, so a fullscreen choice is presented as a borderless window of that
// size - but the list and the numbers it reports are the same ones Direct3D 9
// gives, because the game sizes its window and its camera from them.
enum { MAX_VIDEO_MODES = 128 };
struct VideoModeEntry
{
	int32 width, height;
	uint32 flags;
};
static VideoModeEntry videoModes[MAX_VIDEO_MODES];
static int32 numVideoModes;
static int32 currentVideoMode;

static void
addVideoMode(int32 width, int32 height, uint32 flags)
{
	if(width <= 0 || height <= 0)
		return;
	for(int32 i = 0; i < numVideoModes; i++)
		if(videoModes[i].width == width &&
		   videoModes[i].height == height &&
		   videoModes[i].flags == flags)
			return;	// the refresh rate is not part of a mode's identity here
	// A size is one entry. Entry 0 is the window itself, so the desktop's
	// size is already there and a second row for it would be the same choice
	// twice - the game's menu lists every entry, and two identical rows read
	// as a bug.
	if(flags != 0 && numVideoModes > 0 &&
	   videoModes[0].width == width && videoModes[0].height == height)
		return;
	if(numVideoModes >= MAX_VIDEO_MODES)
		return;

	// Sorted by size, keeping entry 0 (the windowed one) where it is: the game
	// looks for "the largest mode that is not larger than what was asked for",
	// which only means something on an ordered list.
	int32 at = numVideoModes;
	while(at > 1 && (videoModes[at-1].width > width ||
	                 (videoModes[at-1].width == width &&
	                  videoModes[at-1].height > height))){
		videoModes[at] = videoModes[at-1];
		at--;
	}
	videoModes[at].width = width;
	videoModes[at].height = height;
	videoModes[at].flags = flags;
	numVideoModes++;
}

static void
buildVideoModeList(void *window)
{
	numVideoModes = 0;
	currentVideoMode = 0;

	int32 desktopW = GetSystemMetrics(SM_CXSCREEN);
	int32 desktopH = GetSystemMetrics(SM_CYSCREEN);

	// The desktop, for the windowed entry: the monitor's own rectangle. The
	// window is what "windowed" means, so its monitor is the one to ask, and
	// this needs no DXGI output at all.
	HMONITOR target = MonitorFromWindow(window != nil ? (HWND)window : nil,
	                                    MONITOR_DEFAULTTOPRIMARY);
	if(target != nil){
		MONITORINFO info;
		memset(&info, 0, sizeof(info));
		info.cbSize = sizeof(info);
		if(GetMonitorInfoA(target, &info)){
			int32 w = info.rcMonitor.right - info.rcMonitor.left;
			int32 h = info.rcMonitor.bottom - info.rcMonitor.top;
			if(w > 0 && h > 0){
				desktopW = w;
				desktopH = h;
			}
		}
	}

	// A windowed frame is the desktop's size on every other backend, so the
	// windowed entry reports it too. A pair of runs is only comparable when
	// both halves come out the same size.
	videoModes[0].width = desktopW;
	videoModes[0].height = desktopH;
	videoModes[0].flags = 0;
	numVideoModes = 1;

	// The desktop's own size is also selectable as a "fullscreen" mode. It has
	// to be added explicitly: the display's mode list is not guaranteed to
	// contain the resolution it is currently running at (this machine's
	// synthetic display offers 1920x1440 and 3840x2160 but not its own
	// 2560x1440), and a mode missing from the list is a mode the game can never
	// ask for - it then picks the largest one that fits and sizes its window
	// from that instead.
	addVideoMode(desktopW, desktopH, VIDEOMODEEXCLUSIVE);

	// Every output of every adapter contributes modes. On this machine the
	// window's monitor does not expose 2560x1440 and the display the game
	// presents on is not on the adapter the device was created from, so any
	// per-monitor or per-adapter list silently removed the mode the game was
	// asking for. A mode missing from the list is a mode the game can never
	// select, and then it sizes its window from what is left.
	for(UINT a = 0; ; a++){
		IDXGIAdapter1 *listAdapter = nil;
		if(d12.factory->EnumAdapters1(a, &listAdapter) != S_OK ||
		   listAdapter == nil)
			break;
		for(UINT i = 0; ; i++){
			IDXGIOutput *out = nil;
			if(listAdapter->EnumOutputs(i, &out) != S_OK || out == nil)
				break;
			UINT count = 0;
			if(SUCCEEDED(out->GetDisplayModeList(DXGI_FORMAT_B8G8R8A8_UNORM,
			                                     0, &count, nil)) && count > 0){
				DXGI_MODE_DESC *list = (DXGI_MODE_DESC*)malloc(
					sizeof(DXGI_MODE_DESC)*count);
				if(list != nil){
					if(SUCCEEDED(out->GetDisplayModeList(
					       DXGI_FORMAT_B8G8R8A8_UNORM, 0, &count, list)))
						for(UINT m = 0; m < count; m++)
							addVideoMode((int32)list[m].Width,
							             (int32)list[m].Height,
							             VIDEOMODEEXCLUSIVE);
					free(list);
				}
			}
			out->Release();
		}
		listAdapter->Release();
	}

	if(numVideoModes == 1)
		addVideoMode(640, 480, VIDEOMODEEXCLUSIVE);	// a display with no list
	FILE *f = fopen("d3d12-device.txt", "a");
	if(f){
		fprintf(f, "video modes: %d (%dx%d windowed, %d exclusive, largest %dx%d)\n",
		        numVideoModes, videoModes[0].width, videoModes[0].height,
		        numVideoModes - 1, videoModes[numVideoModes-1].width,
		        videoModes[numVideoModes-1].height);
		fprintf(f, "video mode list:");
		for(int32 i = 0; i < numVideoModes && i < 32; i++)
			fprintf(f, " %dx%d%s", videoModes[i].width, videoModes[i].height,
			        videoModes[i].flags ? "" : "w");
		fprintf(f, "\n");
		fclose(f);
	}
}

static double
nowMs(void)
{
	LARGE_INTEGER f, c;
	QueryPerformanceFrequency(&f);
	QueryPerformanceCounter(&c);
	return (double)c.QuadPart * 1000.0/(double)f.QuadPart;
}

void
recordCall(CallSlot slot)
{
	callCounts[slot]++;
	if(callLogLength < CALL_LOG_MAX)
		callLog[callLogLength++] = slot;
	else
		callLogDropped++;
}

void
resetCalls(void)
{
	memset(callCounts, 0, sizeof(callCounts));
	callLogLength = 0;
	callLogDropped = 0;
	lastDeviceRequest = -1;
}

const char*
callName(CallSlot slot)
{
	static const char *names[CALL_COUNT] = {
		"device.beginUpdate",
		"device.endUpdate",
		"device.clearCamera",
		"device.showRaster",
		"device.rasterRenderFast",
		"device.setRenderState",
		"device.getRenderState",
		"device.im2DRenderLine",
		"device.im2DRenderTriangle",
		"device.im2DRenderPrimitive",
		"device.im2DRenderIndexedPrimitive",
		"device.im3DTransform",
		"device.im3DRenderPrimitive",
		"device.im3DRenderIndexedPrimitive",
		"device.im3DEnd",
		"device.system",
		"raster.create",
		"raster.lock",
		"raster.unlock",
		"raster.numLevels",
		"raster.imageFindRasterFormat",
		"raster.fromImage",
		"raster.toImage"
	};
	if(slot < 0 || slot >= CALL_COUNT)
		return "?";
	return names[slot];
}

void
defaultStateCache(void)
{
	memset(&stateCache, 0, sizeof(stateCache));
	stateCache.textureAddressU = 1;	// rwTEXTUREADDRESSCLAMP
	stateCache.textureAddressV = 1;
	stateCache.textureFilter = 1;	// rwTEXTUREFILTERLINEAR
	stateCache.srcBlend = BLENDSRCALPHA;
	stateCache.destBlend = BLENDINVSRCALPHA;
	stateCache.zTest = 0;
	stateCache.zWrite = 0;
	stateCache.cullMode = CULLNONE;
	stateCache.alphaTestFunc = ALPHAALWAYS;
	stateCache.alphaTestRef = 0;
	stateCache.fogColor = makeRGBA(0, 0, 0, 0);
}

// --- descriptors ---------------------------------------------------------

D3D12_CPU_DESCRIPTOR_HANDLE
srvCpu(uint32 slot)
{
	D3D12_CPU_DESCRIPTOR_HANDLE h = d12.srvHeap->GetCPUDescriptorHandleForHeapStart();
	h.ptr += (SIZE_T)slot*d12.srvStride;
	return h;
}

D3D12_GPU_DESCRIPTOR_HANDLE
srvGpu(uint32 slot)
{
	D3D12_GPU_DESCRIPTOR_HANDLE h = d12.srvHeap->GetGPUDescriptorHandleForHeapStart();
	h.ptr += (UINT64)slot*d12.srvStride;
	return h;
}

uint32
allocSrvSlot(void)
{
	if(d12.srvFreeCount > 0)
		return d12.srvFree[--d12.srvFreeCount];
	if(d12.srvNext >= NUM_SRV_SLOTS){
		assert(0 && "d3d12: out of shader-visible descriptor slots");
		return 0;
	}
	return d12.srvNext++;
}

void
freeSrvSlot(uint32 slot)
{
	if(slot == 0xFFFFFFFF || slot >= NUM_SRV_SLOTS)
		return;
	assert(d12.srvFreeCount < NUM_SRV_SLOTS);
	d12.srvFree[d12.srvFreeCount++] = slot;
}

// --- device creation -----------------------------------------------------

static void
reportValidation(void)
{
	if(infoQueue){
		UINT64 n = infoQueue->GetNumStoredMessages();
		for(UINT64 i = 0; i < n; i++){
			SIZE_T len = 0;
			infoQueue->GetMessage(i, nil, &len);
			if(len == 0)
				continue;
			D3D12_MESSAGE *msg = (D3D12_MESSAGE*)malloc(len);
			if(infoQueue->GetMessage(i, msg, &len) == S_OK){
				if(msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR ||
				   msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION){
					validationErrors++;
					printf("d3d12 validation: %s\n", msg->pDescription);
					// The window owns stdout on this platform; keep the first
					// few messages somewhere a person can read them.
					static int logged;
					if(logged < 40){
						logged++;
						FILE *f = fopen("d3d12-device.txt", "a");
						if(f){
							fprintf(f, "validation (frame %u, scene %d): %s\n",
							        (unsigned)d12.frameSerial,
							        (int)hdrSceneIsOpen(), msg->pDescription);
							fclose(f);
						}
					}
				}else if(msg->Severity == D3D12_MESSAGE_SEVERITY_WARNING){
					validationWarnings++;
					printf("d3d12 validation warning: %s\n", msg->pDescription);
				}
			}
			free(msg);
		}
		infoQueue->ClearStoredMessages();
	}
}

void
d3d12ReportValidation(void)
{
	reportValidation();
}

static bool32
debugLayerRequested(void)
{
#ifdef _DEBUG
	return 1;
#else
	char value[16];
	if(GetEnvironmentVariableA("REVC_D3D12_DEBUG", value, sizeof(value)) == 0)
		return 0;
	return value[0] != '0' && value[0] != '\0';
#endif
}

static bool32
enableDebugLayer(void)
{
	ID3D12Debug *debug;
	if(FAILED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))))
		return 0;
	debug->EnableDebugLayer();
	debug->Release();
	return 1;
}

static IDXGIAdapter1*
pickAdapter(IDXGIFactory4 *factory)
{
	IDXGIFactory6 *factory6;
	if(SUCCEEDED(factory->QueryInterface(IID_PPV_ARGS(&factory6)))){
		IDXGIAdapter1 *adapter = nil;
		for(uint32 i = 0;
		    factory6->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
		                                         IID_PPV_ARGS(&adapter)) != DXGI_ERROR_NOT_FOUND;
		    i++){
			DXGI_ADAPTER_DESC1 desc;
			adapter->GetDesc1(&desc);
			if(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE){
				adapter->Release();
				continue;
			}
			factory6->Release();
			return adapter;
		}
		factory6->Release();
	}

	IDXGIAdapter1 *adapter;
	for(uint32 i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; i++){
		DXGI_ADAPTER_DESC1 desc;
		adapter->GetDesc1(&desc);
		if(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE){
			adapter->Release();
			continue;
		}
		return adapter;
	}
	return nil;
}

static void
releaseBackbuffers(void)
{
	for(int i = 0; i < NUM_BUFFERS; i++){
		if(d12.backbuffer[i]){
			d12.backbuffer[i]->Release();
			d12.backbuffer[i] = nil;
		}
	}
	if(d12.depth){
		d12.depth->Release();
		d12.depth = nil;
	}
	if(d12.depthSnapshot){
		d12.depthSnapshot->Release();
		d12.depthSnapshot = nil;
	}
}

static bool32
createSwapchain(void *window, int32 width, int32 height)
{
	IDXGISwapChain1 *swap1;
	DXGI_SWAP_CHAIN_DESC1 desc;
	memset(&desc, 0, sizeof(desc));
	desc.Width = width;
	desc.Height = height;
	desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
	desc.SampleDesc.Count = 1;
	desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
	desc.BufferCount = NUM_BUFFERS;
	desc.Scaling = DXGI_SCALING_STRETCH;
	desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
	desc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
	desc.Flags = 0;

	HRESULT hr = d12.factory->CreateSwapChainForHwnd(d12.queue, (HWND)window,
	                                                &desc, nil, nil, &swap1);
	if(FAILED(hr)){
		printf("d3d12: CreateSwapChainForHwnd failed: 0x%08x\n", (unsigned)hr);
		return 0;
	}
	d12.factory->MakeWindowAssociation((HWND)window, DXGI_MWA_NO_ALT_ENTER);

	hr = swap1->QueryInterface(IID_PPV_ARGS(&d12.swapchain));
	swap1->Release();
	if(FAILED(hr)){
		printf("d3d12: swap chain has no IDXGISwapChain3\n");
		return 0;
	}

	d12.width = width;
	d12.height = height;
	d12.window = window;
	return 1;
}

static bool32
createTargets(void)
{
	// RTV heap: two swap chain buffers, then camera textures as they appear.
	D3D12_DESCRIPTOR_HEAP_DESC rtvDesc;
	memset(&rtvDesc, 0, sizeof(rtvDesc));
	rtvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
	rtvDesc.NumDescriptors = NUM_BUFFERS + 256;
	if(FAILED(d12.dev->CreateDescriptorHeap(&rtvDesc, IID_PPV_ARGS(&d12.rtvHeap))))
		return 0;
	d12.rtvStride = d12.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

	for(int i = 0; i < NUM_BUFFERS; i++){
		HRESULT hr = d12.swapchain->GetBuffer(i, IID_PPV_ARGS(&d12.backbuffer[i]));
		if(FAILED(hr))
			return 0;
		d12.bufferState[i] = (int32)D3D12_RESOURCE_STATE_COMMON;
		D3D12_CPU_DESCRIPTOR_HANDLE h = d12.rtvHeap->GetCPUDescriptorHandleForHeapStart();
		h.ptr += (SIZE_T)i*d12.rtvStride;
		d12.dev->CreateRenderTargetView(d12.backbuffer[i], nil, h);
	}

	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC depth;
	memset(&depth, 0, sizeof(depth));
	depth.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	depth.Width = d12.width;
	depth.Height = d12.height;
	depth.DepthOrArraySize = 1;
	depth.MipLevels = 1;
	depth.Format = DXGI_FORMAT_R32_TYPELESS;
	depth.SampleDesc.Count = 1;
	depth.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
	depth.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

	D3D12_CLEAR_VALUE clear;
	memset(&clear, 0, sizeof(clear));
	clear.Format = DXGI_FORMAT_D32_FLOAT;
	clear.DepthStencil.Depth = 1.0f;

	HRESULT hr = d12.dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &depth,
	                                              D3D12_RESOURCE_STATE_DEPTH_WRITE,
	                                              &clear, IID_PPV_ARGS(&d12.depth));
	if(FAILED(hr))
		return 0;

	if(d12.dsvHeap == nil){
		D3D12_DESCRIPTOR_HEAP_DESC dsvDesc;
		memset(&dsvDesc, 0, sizeof(dsvDesc));
		dsvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
		// 0: the frame, 1: the sun shadow map.
		dsvDesc.NumDescriptors = 2;
		if(FAILED(d12.dev->CreateDescriptorHeap(&dsvDesc, IID_PPV_ARGS(&d12.dsvHeap))))
			return 0;
	}
	// The resource is typeless so the depth can also be read as a texture: the
	// AO pass needs this frame's own depth, and a depth view cannot be sampled.
	D3D12_DEPTH_STENCIL_VIEW_DESC dsvDesc;
	memset(&dsvDesc, 0, sizeof(dsvDesc));
	dsvDesc.Format = DXGI_FORMAT_D32_FLOAT;
	dsvDesc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
	d12.dev->CreateDepthStencilView(d12.depth, &dsvDesc,
	                                d12.dsvHeap->GetCPUDescriptorHandleForHeapStart());

	if(d12.depthSrv == 0xFFFFFFFF)
		d12.depthSrv = allocSrvSlot();
	D3D12_SHADER_RESOURCE_VIEW_DESC srv;
	memset(&srv, 0, sizeof(srv));
	srv.Format = DXGI_FORMAT_R32_FLOAT;
	srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	srv.Texture2D.MipLevels = 1;
	d12.dev->CreateShaderResourceView(d12.depth, &srv, srvCpu(d12.depthSrv));
	d12.depthState = (int32)D3D12_RESOURCE_STATE_DEPTH_WRITE;

	// The snapshot the shaded program samples: same size and format as the depth,
	// a plain texture with no depth view, so it can be a shader input while the
	// frame draws into the depth itself. No clear value: a committed resource
	// only carries one when it is a render target or a depth target.
	D3D12_RESOURCE_DESC snap = depth;
	snap.Flags = D3D12_RESOURCE_FLAG_NONE;
	hr = d12.dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &snap,
	                                      D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
	                                      nil, IID_PPV_ARGS(&d12.depthSnapshot));
	if(FAILED(hr))
		return 0;
	if(d12.depthSnapshotSrv == 0xFFFFFFFF)
		d12.depthSnapshotSrv = allocSrvSlot();
	d12.dev->CreateShaderResourceView(d12.depthSnapshot, &srv,
	                                  srvCpu(d12.depthSnapshotSrv));
	return 1;
}

/*
 * The two sizes a frame is presented from. The client area is what the
 * compositor shows; the swap chain is what the frame was drawn at. They agree
 * unless something moved the window after the swap chain was created, and then
 * the strip between them was never drawn.
 */
void
FrameClientSize(int32 *width, int32 *height)
{
	*width = 0;
	*height = 0;
	if(!d12.real || d12.window == nil)
		return;
	RECT client;
	if(GetClientRect((HWND)d12.window, &client)){
		*width = client.right - client.left;
		*height = client.bottom - client.top;
	}
}

void
FrameSwapchainSize(int32 *width, int32 *height)
{
	*width = 0;
	*height = 0;
	if(!d12.real || !d12.swapchainValid)
		return;
	*width = d12.width;
	*height = d12.height;
}

void
updateTargetSize(void)
{
	if(!d12.real || !d12.swapchainValid)
		return;
	int32 w = d12.width, h = d12.height;
	Camera *cam = (Camera*)engine->currentCamera;
	if(cam && cam->frameBuffer && cam->frameBuffer->width > 0 &&
	   cam->frameBuffer->height > 0 && cam->frameBuffer->type == Raster::CAMERA){
		w = cam->frameBuffer->width;
		h = cam->frameBuffer->height;
	}
	if(w <= 0 || h <= 0)
		return;
	if(w == d12.width && h == d12.height)
		return;

	{
		FILE *f = fopen("d3d12-device.txt", "a");
		if(f){
			fprintf(f, "resize %dx%d -> %dx%d\n", d12.width, d12.height, w, h);
			fclose(f);
		}
	}

	if(d12.frameOpen)
		flushGpu();
	releaseBackbuffers();
	HRESULT hr = d12.swapchain->ResizeBuffers(NUM_BUFFERS, w, h,
	                                          DXGI_FORMAT_B8G8R8A8_UNORM, 0);
	if(FAILED(hr)){
		onDeviceLost(hr);
		return;
	}
	d12.width = w;
	d12.height = h;
	createTargets();
}

void
onDeviceLost(HRESULT hr)
{
	HRESULT reason = d12.dev ? d12.dev->GetDeviceRemovedReason() : hr;
	FILE *f = fopen("d3d12-device.txt", "a");
	if(f){
		fprintf(f, "device lost: hr 0x%08x reason 0x%08x frame %llu size %dx%d\n",
		        (unsigned)hr, (unsigned)reason,
		        (unsigned long long)framesPresented, d12.width, d12.height);
		fclose(f);
	}
	deviceInfo.real = 0;
	d12.real = false;
	d12.swapchainValid = false;
}

// --- frame loop ----------------------------------------------------------

static void
waitForFence(uint64 value)
{
	if(value == 0 || d12.fence->GetCompletedValue() >= value)
		return;
	d12.fence->SetEventOnCompletion(value, d12.fenceEvent);
	DWORD waited = WaitForSingleObject(d12.fenceEvent, 8000);
	if(waited != WAIT_OBJECT_0){
		HRESULT reason = d12.dev ? d12.dev->GetDeviceRemovedReason() : E_FAIL;
		FILE *f = fopen("d3d12-device.txt", "a");
		if(f){
			fprintf(f, "fence %llu timeout, completed %llu, device reason 0x%08x\n",
			        (unsigned long long)value,
			        (unsigned long long)d12.fence->GetCompletedValue(),
			        (unsigned)reason);
			fclose(f);
		}
		onDeviceLost(reason);
		return;
	}
	fenceWaits++;
}

static void
beginFrameFor(void)
{
	if(!d12.real || !d12.swapchainValid)
		return;
	if(d12.frameOpen)
		return;

	// Texture writes recorded since the last frame go first, on the same
	// queue, so a texture loaded this frame is ready before it is sampled.
	flushUploads();

	updateTargetSize();
	if(!d12.swapchainValid)
		return;

	uint32 idx = d12.swapchain->GetCurrentBackBufferIndex();
	if(idx >= NUM_BUFFERS)
		idx = 0;
	waitForFence(d12.fenceValue[idx]);
	d12.backbufferIndex = idx;

	// The staging buffers of the frame that just finished are free now.
	for(uint32 i = 0; i < pendingReleaseCount[idx]; i++)
		pendingRelease[idx][i]->Release();
	pendingReleaseCount[idx] = 0;

	HRESULT hr = d12.allocator[idx]->Reset();
	if(FAILED(hr)){
		onDeviceLost(hr);
		return;
	}
	hr = d12.list->Reset(d12.allocator[idx], nil);
	if(FAILED(hr)){
		onDeviceLost(hr);
		return;
	}

	ID3D12DescriptorHeap *heaps[1] = { d12.srvHeap };
	d12.list->SetDescriptorHeaps(1, heaps);

	/*
	 * The occlusion the shaded program computes reads this frame's depth as a
	 * texture, and a resource cannot be a depth attachment and a shader input at
	 * the same time. So the depth is copied into the snapshot here, before
	 * anything draws: the object program reads the *previous* frame's depth,
	 * which is what a one-frame-late ambient occlusion has always been.
	 */
	if(d12.depth != nil && d12.depthSnapshot != nil){
		D3D12_RESOURCE_BARRIER b[2];
		memset(b, 0, sizeof(b));
		b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b[0].Transition.pResource = d12.depth;
		b[0].Transition.Subresource = 0;
		b[0].Transition.StateBefore = (D3D12_RESOURCE_STATES)d12.depthState;
		b[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
		b[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b[1].Transition.pResource = d12.depthSnapshot;
		b[1].Transition.Subresource = 0;
		b[1].Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
		b[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
		d12.list->ResourceBarrier(2, b);
		d12.list->CopyResource(d12.depthSnapshot, d12.depth);
		b[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
		b[0].Transition.StateAfter = (D3D12_RESOURCE_STATES)d12.depthState;
		b[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
		b[1].Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
		d12.list->ResourceBarrier(2, b);
	}

	// The buffer was shown, is new, or is in COMMON; either way it has to be a
	// render target before a clear or a draw touches it.
	if(d12.bufferState[idx] != (int32)D3D12_RESOURCE_STATE_RENDER_TARGET){
		D3D12_RESOURCE_BARRIER b;
		memset(&b, 0, sizeof(b));
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition.pResource = d12.backbuffer[idx];
		b.Transition.Subresource = 0;
		b.Transition.StateBefore = (D3D12_RESOURCE_STATES)d12.bufferState[idx];
		b.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
		d12.list->ResourceBarrier(1, &b);
		d12.bufferState[idx] = (int32)D3D12_RESOURCE_STATE_RENDER_TARGET;
	}

	D3D12_CPU_DESCRIPTOR_HANDLE rtv;
	rtv.ptr = d12.rtvHeap->GetCPUDescriptorHandleForHeapStart().ptr + (SIZE_T)idx*d12.rtvStride;
	d12.currentRTV = rtv;
	d12.sceneRTV = rtv;
	D3D12_CPU_DESCRIPTOR_HANDLE dsv = d12.dsvHeap->GetCPUDescriptorHandleForHeapStart();
	d12.list->OMSetRenderTargets(1, &rtv, FALSE, &dsv);

	D3D12_VIEWPORT vp;
	vp.TopLeftX = 0.0f;
	vp.TopLeftY = 0.0f;
	vp.Width = (float)d12.width;
	vp.Height = (float)d12.height;
	vp.MinDepth = 0.0f;
	vp.MaxDepth = 1.0f;
	d12.list->RSSetViewports(1, &vp);
	D3D12_RECT sc;
	sc.left = 0;
	sc.top = 0;
	sc.right = d12.width;
	sc.bottom = d12.height;
	d12.list->RSSetScissorRects(1, &sc);

	d12.vertexUsed = 0;
	d12.vertexPeak = 0;
	d12.constUsed = 0;
	d12.frameSerial++;
	d12.frameOpen = true;

	// The scene's own target: a floating point frame that the end of the frame
	// resolves onto the backbuffer, so the scene PSOs have one format and the
	// display encoding happens once, after everything is drawn.
	hdrFrameBegin();
}

void
beginFrame(void)
{
	if(!d12.real)
		return;
	beginFrameFor();
	d12.frameStart.QuadPart = 0;
	LARGE_INTEGER c;
	QueryPerformanceCounter(&c);
	d12.frameStart = c;
}

void
closeAndExecute(void)
{
	if(!d12.frameOpen)
		return;
	HRESULT hr = d12.list->Close();
	if(FAILED(hr)){
		onDeviceLost(hr);
		d12.frameOpen = false;
		return;
	}
	ID3D12CommandList *lists[1] = { d12.list };
	d12.queue->ExecuteCommandLists(1, lists);
	d12.frameOpen = false;
}

void
present(uint32 flags)
{
	if(!d12.real)
		return;
	if(d12.frameOpen && d12.swapchainValid){
		// Present is the one command that needs the buffer in PRESENT state,
		// and the transition has to be recorded before the list is closed.
		uint32 idx = d12.backbufferIndex;
		if(idx < NUM_BUFFERS &&
		   d12.bufferState[idx] != (int32)D3D12_RESOURCE_STATE_PRESENT){
			D3D12_RESOURCE_BARRIER b;
			memset(&b, 0, sizeof(b));
			b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
			b.Transition.pResource = d12.backbuffer[idx];
			b.Transition.Subresource = 0;
			b.Transition.StateBefore = D3D12_RESOURCE_STATES(d12.bufferState[idx]);
			b.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
			d12.list->ResourceBarrier(1, &b);
			d12.bufferState[idx] = (int32)D3D12_RESOURCE_STATE_PRESENT;
		}
	}
	closeAndExecute();
	if(!d12.swapchainValid)
		return;

	uint32 syncInterval = (flags & Raster::FLIPWAITVSYNCH) ? 1 : 0;
	HRESULT hr = d12.swapchain->Present(syncInterval, 0);
	if(FAILED(hr)){
		onDeviceLost(hr);
		return;
	}

	uint32 idx = d12.swapchain->GetCurrentBackBufferIndex();
	if(idx >= NUM_BUFFERS)
		idx = 0;
	d12.fenceCounter++;
	uint32 presented = d12.backbufferIndex;
	d12.fenceValue[presented] = d12.fenceCounter;
	d12.queue->Signal(d12.fence, d12.fenceCounter);

	framesPresented++;
	if(d12.frameStart.QuadPart){
		LARGE_INTEGER c, f;
		QueryPerformanceCounter(&c);
		QueryPerformanceFrequency(&f);
		lastFrameMs = (double)(c.QuadPart - d12.frameStart.QuadPart)*1000.0/(double)f.QuadPart;
	}
	reportValidation();
}

void
flushGpu(void)
{
	if(!d12.real)
		return;
	flushUploads();
	closeAndExecute();
	d12.fenceCounter++;
	d12.queue->Signal(d12.fence, d12.fenceCounter);
	waitForFence(d12.fenceCounter);
	for(int i = 0; i < NUM_BUFFERS; i++){
		for(uint32 j = 0; j < pendingReleaseCount[i]; j++)
			pendingRelease[i][j]->Release();
		pendingReleaseCount[i] = 0;
	}
}

void
deferRelease(ID3D12Resource *resource)
{
	if(resource == nil)
		return;
	uint32 slot = d12.backbufferIndex < NUM_BUFFERS ? d12.backbufferIndex : 0;
	if(pendingReleaseCount[slot] >= PENDING_RELEASE_MAX){
		flushGpu();
		slot = 0;
	}
	pendingRelease[slot][pendingReleaseCount[slot]++] = resource;
}

bool32
grabBackBuffer(uint8 *dst, int32 width, int32 height)
{
	if(!d12.real || !d12.swapchainValid || width <= 0 || height <= 0)
		return 0;
	ID3D12Resource *src = d12.backbuffer[d12.backbufferIndex];
	if(src == nil)
		return 0;

	flushGpu();

	D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout;
	UINT64 totalBytes = 0, rowSize = 0;
	UINT32 numRows = 0;
	D3D12_RESOURCE_DESC desc = src->GetDesc();
	d12.dev->GetCopyableFootprints(&desc, 0, 1, 0, &layout, &numRows, &rowSize, &totalBytes);
	if(totalBytes == 0)
		return 0;

	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_READBACK;
	D3D12_RESOURCE_DESC buf;
	memset(&buf, 0, sizeof(buf));
	buf.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	buf.Width = totalBytes;
	buf.Height = 1;
	buf.DepthOrArraySize = 1;
	buf.MipLevels = 1;
	buf.SampleDesc.Count = 1;
	buf.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

	ID3D12Resource *staging;
	if(FAILED(d12.dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buf,
	                                           D3D12_RESOURCE_STATE_COPY_DEST, nil,
	                                           IID_PPV_ARGS(&staging))))
		return 0;

	ID3D12CommandAllocator *alloc;
	ID3D12GraphicsCommandList *list;
	if(FAILED(d12.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                           IID_PPV_ARGS(&alloc)))){
		staging->Release();
		return 0;
	}
	if(FAILED(d12.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nil,
	                                     IID_PPV_ARGS(&list)))){
		alloc->Release();
		staging->Release();
		return 0;
	}

	D3D12_RESOURCE_BARRIER b;
	memset(&b, 0, sizeof(b));
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = src;
	b.Transition.Subresource = 0;
	b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
	b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
	list->ResourceBarrier(1, &b);

	D3D12_TEXTURE_COPY_LOCATION dstLoc;
	memset(&dstLoc, 0, sizeof(dstLoc));
	dstLoc.pResource = staging;
	dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	dstLoc.PlacedFootprint = layout;
	D3D12_TEXTURE_COPY_LOCATION srcLoc;
	memset(&srcLoc, 0, sizeof(srcLoc));
	srcLoc.pResource = src;
	srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	srcLoc.SubresourceIndex = 0;
	list->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nil);

	b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
	b.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
	list->ResourceBarrier(1, &b);

	list->Close();
	ID3D12CommandList *lists[1] = { list };
	d12.queue->ExecuteCommandLists(1, lists);
	d12.fenceCounter++;
	d12.queue->Signal(d12.fence, d12.fenceCounter);
	if(d12.fence->GetCompletedValue() < d12.fenceCounter){
		d12.fence->SetEventOnCompletion(d12.fenceCounter, d12.fenceEvent);
		WaitForSingleObject(d12.fenceEvent, INFINITE);
		fenceWaits++;
	}

	bool32 ok = 0;
	uint8 *mapped;
	if(SUCCEEDED(staging->Map(0, nil, (void**)&mapped))){
		uint32 rowBytes = (uint32)width*4;
		if(rowBytes > (uint32)rowSize)
			rowBytes = (uint32)rowSize;
		for(int32 y = 0; y < height && (UINT32)y < numRows; y++)
			memcpy(dst + (size_t)y*width*4, mapped + layout.Offset +
			       (uint64)y*layout.Footprint.RowPitch, rowBytes);
		staging->Unmap(0, nil);
		ok = 1;
	}
	list->Release();
	alloc->Release();
	staging->Release();
	return ok;
}

// --- device entries ------------------------------------------------------

static void
beginUpdate(Camera *cam)
{
	recordCall(CALL_DEVICE_BEGINUPDATE);
	beginFrame();
	if(!d12.real || cam == nil || cam->getFrame() == nil)
		return;

	// The view and projection matrices, derived exactly as the Direct3D 9
	// backend derives them: the engine's world is right handed and the D3D
	// view space left handed, so X is flipped. Every object draw multiplies
	// world by these two; keeping them identical to the Direct3D 9 values is
	// what makes the same geometry land in the same place.
	float view[16], proj[16];
	Matrix inv;
	Matrix::invert(&inv, cam->getFrame()->getLTM());
	view[0]  = -inv.right.x;
	view[1]  =  inv.right.y;
	view[2]  =  inv.right.z;
	view[3]  =  0.0f;
	view[4]  = -inv.up.x;
	view[5]  =  inv.up.y;
	view[6]  =  inv.up.z;
	view[7]  =  0.0f;
	view[8]  = -inv.at.x;
	view[9]  =  inv.at.y;
	view[10] =  inv.at.z;
	view[11] =  0.0f;
	view[12] = -inv.pos.x;
	view[13] =  inv.pos.y;
	view[14] =  inv.pos.z;
	view[15] =  1.0f;
	memcpy(&cam->devView, view, sizeof(RawMatrix));

	float32 invwx = 1.0f/cam->viewWindow.x;
	float32 invwy = 1.0f/cam->viewWindow.y;
	float32 invz = 1.0f/(cam->farPlane-cam->nearPlane);

	proj[0] = invwx;
	proj[1] = 0.0f;
	proj[2] = 0.0f;
	proj[3] = 0.0f;
	proj[4] = 0.0f;
	proj[5] = invwy;
	proj[6] = 0.0f;
	proj[7] = 0.0f;
	proj[8] = cam->viewOffset.x*invwx;
	proj[9] = cam->viewOffset.y*invwy;
	proj[12] = -proj[8];
	proj[13] = -proj[9];
	if(cam->projection == Camera::PERSPECTIVE){
		proj[10] = cam->farPlane*invz;
		proj[11] = 1.0f;
		proj[15] = 0.0f;
	}else{
		proj[10] = invz;
		proj[11] = 0.0f;
		proj[15] = 1.0f;
	}
	proj[14] = -cam->nearPlane*proj[10];
	memcpy(&cam->devProj, proj, sizeof(RawMatrix));
}

static void
endUpdate(Camera *)
{
	recordCall(CALL_DEVICE_ENDUPDATE);
	// The resolve of the frame's floating point target onto the backbuffer, and
	// the back buffer's trip to PRESENT. Both are recorded here because
	// endUpdate is the last chance to speak to the open list; Present itself
	// only presents.
	if(d12.real && d12.frameOpen)
		aoRun();
	if(d12.real && d12.frameOpen)
		hdrResolve();
	if(d12.real && d12.frameOpen && d12.swapchainValid){
		uint32 idx = d12.backbufferIndex;
		if(idx < NUM_BUFFERS &&
		   d12.bufferState[idx] != (int32)D3D12_RESOURCE_STATE_PRESENT){
			D3D12_RESOURCE_BARRIER b;
			memset(&b, 0, sizeof(b));
			b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
			b.Transition.pResource = d12.backbuffer[idx];
			b.Transition.Subresource = 0;
			b.Transition.StateBefore = D3D12_RESOURCE_STATES(d12.bufferState[idx]);
			b.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
			d12.list->ResourceBarrier(1, &b);
			d12.bufferState[idx] = (int32)D3D12_RESOURCE_STATE_PRESENT;
		}
	}
	closeAndExecute();
}

static void
clearCamera(Camera *cam, RGBA *col, uint32 mode)
{
	recordCall(CALL_DEVICE_CLEARCAMERA);
	if(!d12.real)
		return;

	beginFrame();
	if(!d12.frameOpen)
		return;

	// A camera that renders into its own texture gets its own target; the
	// window's camera uses the scene target, which is the backbuffer's unless a
	// floating point frame is running.
	D3D12_CPU_DESCRIPTOR_HANDLE rtv = d12.sceneRTV;
	bool onScreen = true;
	if(cam && cam->frameBuffer && cam->frameBuffer->type == Raster::CAMERATEXTURE){
		Raster *r = cam->frameBuffer;
		RasterExt *ext = getRasterExt(r);
		if(ext && ext->texture){
			rtv = ensureRasterRtv(r);
			onScreen = false;
			D3D12_VIEWPORT vp;
			vp.TopLeftX = 0.0f;
			vp.TopLeftY = 0.0f;
			vp.Width = (float)r->width;
			vp.Height = (float)r->height;
			vp.MinDepth = 0.0f;
			vp.MaxDepth = 1.0f;
			d12.list->RSSetViewports(1, &vp);
			d12.list->OMSetRenderTargets(1, &rtv, FALSE, nil);
		}
	}
	(void)onScreen;

	if(mode & Camera::CLEARIMAGE){
		// The clear value is the colour the camera was asked for, straight
		// through: the swap chain is UNORM, so no encode is involved.
		FLOAT c[4];
		c[0] = col->red/255.0f;
		c[1] = col->green/255.0f;
		c[2] = col->blue/255.0f;
		c[3] = col->alpha/255.0f;
		d12.list->ClearRenderTargetView(rtv, c, 0, nil);
	}
	if(mode & (Camera::CLEARZ|Camera::CLEARSTENCIL)){
		D3D12_CPU_DESCRIPTOR_HANDLE dsv =
			d12.dsvHeap->GetCPUDescriptorHandleForHeapStart();
		// The ambient occlusion pass reads this frame's depth as a texture and
		// hands it back, but a frame that skipped the pass must still not arrive
		// here with the buffer in a sampled state.
		if(d12.depth != nil &&
		   d12.depthState != (int32)D3D12_RESOURCE_STATE_DEPTH_WRITE){
			D3D12_RESOURCE_BARRIER b;
			memset(&b, 0, sizeof(b));
			b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
			b.Transition.pResource = d12.depth;
			b.Transition.Subresource = 0;
			b.Transition.StateBefore = (D3D12_RESOURCE_STATES)d12.depthState;
			b.Transition.StateAfter = D3D12_RESOURCE_STATE_DEPTH_WRITE;
			d12.list->ResourceBarrier(1, &b);
			d12.depthState = (int32)D3D12_RESOURCE_STATE_DEPTH_WRITE;
		}
		d12.list->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nil);
	}
}

static void
showRaster(Raster *, uint32 flags)
{
	recordCall(CALL_DEVICE_SHOWRASTER);
	present(flags);
}

static bool32
rasterRenderFast(Raster *, int32, int32)
{
	recordCall(CALL_DEVICE_RASTERRENDERFAST);
	// Blitting a raster to the screen is the one place a second pipeline
	// would be needed; nothing in the phase 1 path asks for it.
	return 0;
}

static void
setRenderState(int32 state, void *value)
{
	recordCall(CALL_DEVICE_SETRENDERSTATE);
	uint32 v = (uint32)(uintptr_t)value;
	switch(state){
	case TEXTURERASTER: stateCache.texture = (Raster*)value; break;
	case TEXTUREADDRESS: stateCache.textureAddressU = stateCache.textureAddressV = v; break;
	case TEXTUREADDRESSU: stateCache.textureAddressU = v; break;
	case TEXTUREADDRESSV: stateCache.textureAddressV = v; break;
	case TEXTUREFILTER: stateCache.textureFilter = v; break;
	case VERTEXALPHA: stateCache.vertexAlpha = v; break;
	case SRCBLEND: stateCache.srcBlend = v; break;
	case DESTBLEND: stateCache.destBlend = v; break;
	case ZTESTENABLE: stateCache.zTest = v; break;
	case ZWRITEENABLE: stateCache.zWrite = v; break;
	case FOGENABLE: stateCache.fogEnable = v; break;
	case FOGCOLOR:
		// The fog colour arrives packed the way RWRGBALONG packs it, not as a
		// pointer; the engine hands out the same packing when it is read back.
		stateCache.fogColor.red = v & 0xFF;
		stateCache.fogColor.green = (v >> 8) & 0xFF;
		stateCache.fogColor.blue = (v >> 16) & 0xFF;
		stateCache.fogColor.alpha = (v >> 24) & 0xFF;
		break;
	case CULLMODE: stateCache.cullMode = v; break;
	case ALPHATESTFUNC: stateCache.alphaTestFunc = v; break;
	case ALPHATESTREF: stateCache.alphaTestRef = (uint32)(uintptr_t)value; break;
	case STENCILENABLE: stateCache.stencilEnable = v; break;
	case STENCILFAIL: stateCache.stencilFail = v; break;
	case STENCILZFAIL: stateCache.stencilZFail = v; break;
	case STENCILPASS: stateCache.stencilPass = v; break;
	case STENCILFUNCTION: stateCache.stencilFunc = v; break;
	case STENCILFUNCTIONREF: stateCache.stencilRef = v; break;
	case STENCILFUNCTIONMASK: stateCache.stencilMask = v; break;
	case STENCILFUNCTIONWRITEMASK: stateCache.stencilWriteMask = v; break;
	case GSALPHATEST: stateCache.gsAlphaTest = v; break;
	case GSALPHATESTREF: stateCache.gsAlphaTestRef = v; break;
	}
}

static void*
getRenderState(int32 state)
{
	recordCall(CALL_DEVICE_GETRENDERSTATE);
	switch(state){
	case TEXTURERASTER: return stateCache.texture;
	case TEXTUREADDRESS: return (void*)(uintptr_t)stateCache.textureAddressU;
	case TEXTUREADDRESSU: return (void*)(uintptr_t)stateCache.textureAddressU;
	case TEXTUREADDRESSV: return (void*)(uintptr_t)stateCache.textureAddressV;
	case TEXTUREFILTER: return (void*)(uintptr_t)stateCache.textureFilter;
	case VERTEXALPHA: return (void*)(uintptr_t)stateCache.vertexAlpha;
	case SRCBLEND: return (void*)(uintptr_t)stateCache.srcBlend;
	case DESTBLEND: return (void*)(uintptr_t)stateCache.destBlend;
	case ZTESTENABLE: return (void*)(uintptr_t)stateCache.zTest;
	case ZWRITEENABLE: return (void*)(uintptr_t)stateCache.zWrite;
	case FOGENABLE: return (void*)(uintptr_t)stateCache.fogEnable;
	case FOGCOLOR: return (void*)(uintptr_t)(stateCache.fogColor.red |
	                                        stateCache.fogColor.green << 8 |
	                                        stateCache.fogColor.blue << 16 |
	                                        stateCache.fogColor.alpha << 24);
	case CULLMODE: return (void*)(uintptr_t)stateCache.cullMode;
	case ALPHATESTFUNC: return (void*)(uintptr_t)stateCache.alphaTestFunc;
	case ALPHATESTREF: return (void*)(uintptr_t)stateCache.alphaTestRef;
	case STENCILENABLE: return (void*)(uintptr_t)stateCache.stencilEnable;
	case STENCILFAIL: return (void*)(uintptr_t)stateCache.stencilFail;
	case STENCILZFAIL: return (void*)(uintptr_t)stateCache.stencilZFail;
	case STENCILPASS: return (void*)(uintptr_t)stateCache.stencilPass;
	case STENCILFUNCTION: return (void*)(uintptr_t)stateCache.stencilFunc;
	case STENCILFUNCTIONREF: return (void*)(uintptr_t)stateCache.stencilRef;
	case STENCILFUNCTIONMASK: return (void*)(uintptr_t)stateCache.stencilMask;
	case STENCILFUNCTIONWRITEMASK: return (void*)(uintptr_t)stateCache.stencilWriteMask;
	case GSALPHATEST: return (void*)(uintptr_t)stateCache.gsAlphaTest;
	case GSALPHATESTREF: return (void*)(uintptr_t)stateCache.gsAlphaTestRef;
	}
	return nil;
}

static void
im2DRenderLine(void *vertices, int32 numVertices, int32 vert1, int32 vert2)
{
	recordCall(CALL_DEVICE_IM2DLINE);
	Im2DVertex *verts = (Im2DVertex*)vertices;
	Im2DVertex tmp[2];
	tmp[0] = verts[vert1];
	tmp[1] = verts[vert2];
	im2dDraw(PRIMTYPELINELIST, tmp, 2, nil, 0);
}

static void
im2DRenderTriangle(void *vertices, int32 numVertices, int32 vert1, int32 vert2, int32 vert3)
{
	recordCall(CALL_DEVICE_IM2DTRIANGLE);
	Im2DVertex *verts = (Im2DVertex*)vertices;
	Im2DVertex tmp[3];
	tmp[0] = verts[vert1];
	tmp[1] = verts[vert2];
	tmp[2] = verts[vert3];
	im2dDraw(PRIMTYPETRILIST, tmp, 3, nil, 0);
}

static void
im2DRenderPrimitive(PrimitiveType primType, void *vertices, int32 numVertices)
{
	recordCall(CALL_DEVICE_IM2DPRIMITIVE);
	im2dDraw(primType, vertices, numVertices, nil, 0);
}

static void
im2DRenderIndexedPrimitive(PrimitiveType primType, void *vertices, int32 numVertices,
                           void *indices, int32 numIndices)
{
	recordCall(CALL_DEVICE_IM2DINDEXEDPRIMITIVE);
	im2dDraw(primType, vertices, numVertices, (const uint16*)indices, numIndices);
}

static void
im3DTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags)
{
	recordCall(CALL_DEVICE_IM3DTRANSFORM);
	im3dTransform(vertices, numVertices, world, flags);
}

static void
im3DRenderPrimitive(PrimitiveType primType)
{
	recordCall(CALL_DEVICE_IM3DPRIMITIVE);
	im3dRenderPrimitive(primType);
}

static void
im3DRenderIndexedPrimitive(PrimitiveType primType, void *indices, int32 numIndices)
{
	recordCall(CALL_DEVICE_IM3DINDEXEDPRIMITIVE);
	im3dRenderIndexedPrimitive(primType, indices, numIndices);
}

static void
im3DEnd(void)
{
	recordCall(CALL_DEVICE_IM3DEND);
	im3dEnd();
}

// --- lifetime ------------------------------------------------------------

static void
releaseAll(void)
{
	if(d12.real){
		waitForUploads();
		flushGpu();
		objClose();
		im2dClose();
		FILE *f = fopen("d3d12-device.txt", "a");
		if(f){
			fprintf(f, "closed after %llu frames, %llu fence waits, validation %llu errors %llu warnings, last frame %.2f ms, %llu draws, %llu triangles\n",
			        (unsigned long long)framesPresented,
			        (unsigned long long)fenceWaits,
			        (unsigned long long)validationErrors,
			        (unsigned long long)validationWarnings,
			        lastFrameMs,
			        (unsigned long long)drawCalls,
			        (unsigned long long)drawnTriangles);
			fclose(f);
		}
	}

	for(int i = 0; i < NUM_BUFFERS; i++)
		for(uint32 j = 0; j < pendingReleaseCount[i]; j++)
			pendingRelease[i][j]->Release();

	releaseBackbuffers();
	if(d12.rtvHeap){ d12.rtvHeap->Release(); d12.rtvHeap = nil; }
	if(d12.dsvHeap){ d12.dsvHeap->Release(); d12.dsvHeap = nil; }
	if(d12.srvHeap){ d12.srvHeap->Release(); d12.srvHeap = nil; }
	if(d12.samplerHeap){ d12.samplerHeap->Release(); d12.samplerHeap = nil; }
	if(d12.swapchain){ d12.swapchain->Release(); d12.swapchain = nil; }
	for(int i = 0; i < NUM_BUFFERS; i++)
		if(d12.allocator[i]){ d12.allocator[i]->Release(); d12.allocator[i] = nil; }
	if(d12.list){ d12.list->Release(); d12.list = nil; }
	if(d12.fence){ d12.fence->Release(); d12.fence = nil; }
	if(d12.fenceEvent){ CloseHandle(d12.fenceEvent); d12.fenceEvent = nil; }
	if(d12.queue){ d12.queue->Release(); d12.queue = nil; }
	if(infoQueue){ infoQueue->Release(); infoQueue = nil; }
	if(d12.dev){ d12.dev->Release(); d12.dev = nil; }
	if(d12.factory){ d12.factory->Release(); d12.factory = nil; }
	if(d12.srvFree){ free(d12.srvFree); d12.srvFree = nil; }
	d12.srvFreeCount = 0;
	d12.srvNext = 0;
	d12.real = false;
	d12.frameOpen = false;
	d12.swapchainValid = false;
	deviceInfo.real = 0;
}

static bool32
openDevice(void *window, int32 width, int32 height)
{
	FILE *log = fopen("d3d12-device.txt", "w");
	if(log){
		fprintf(log, "window %p size %dx%d\n", window, width, height);
		fclose(log);
	}
	uint32 factoryFlags = 0;
	if(debugLayerRequested()){
		if(enableDebugLayer()){
			factoryFlags |= DXGI_CREATE_FACTORY_DEBUG;
			deviceInfo.debugLayer = 1;
		}else
			printf("d3d12: debug layer not available, continuing without it\n");
	}

	HRESULT hr = CreateDXGIFactory2(factoryFlags, IID_PPV_ARGS(&d12.factory));
	if(FAILED(hr)){
		printf("d3d12: CreateDXGIFactory2 failed: 0x%08x\n", (unsigned)hr);
		return 0;
	}

	IDXGIAdapter1 *adapter = pickAdapter(d12.factory);
	if(adapter == nil){
		printf("d3d12: no hardware adapter\n");
		return 0;
	}
	buildVideoModeList(window);
	DXGI_ADAPTER_DESC1 desc;
	adapter->GetDesc1(&desc);
	WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, deviceInfo.adapter,
	                    sizeof(deviceInfo.adapter), nil, nil);
	deviceInfo.vendorId = (int32)desc.VendorId;
	deviceInfo.deviceId = (int32)desc.DeviceId;

	hr = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d12.dev));
	adapter->Release();
	if(FAILED(hr)){
		printf("d3d12: D3D12CreateDevice failed: 0x%08x\n", (unsigned)hr);
		return 0;
	}
	// A device created for 11_0 can run higher-level content too; the level
	// reported here is the one the shaders and the feature set were chosen
	// for, which is what the log needs to say.
	deviceInfo.featureLevel = 110;

	if(deviceInfo.debugLayer)
		d12.dev->QueryInterface(IID_PPV_ARGS(&infoQueue));

	D3D12_COMMAND_QUEUE_DESC qdesc;
	memset(&qdesc, 0, sizeof(qdesc));
	qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
	qdesc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
	hr = d12.dev->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&d12.queue));
	if(FAILED(hr))
		return 0;

	hr = d12.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&d12.fence));
	if(FAILED(hr))
		return 0;
	d12.fenceEvent = CreateEventW(nil, FALSE, FALSE, nil);
	if(d12.fenceEvent == nil)
		return 0;

	for(int i = 0; i < NUM_BUFFERS; i++){
		hr = d12.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
		                                     IID_PPV_ARGS(&d12.allocator[i]));
		if(FAILED(hr))
			return 0;
	}
	hr = d12.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                d12.allocator[0], nil, IID_PPV_ARGS(&d12.list));
	if(FAILED(hr))
		return 0;
	d12.list->Close();

	// Shader-visible descriptors: every texture gets one slot for its lifetime.
	D3D12_DESCRIPTOR_HEAP_DESC srvDesc;
	memset(&srvDesc, 0, sizeof(srvDesc));
	srvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
	srvDesc.NumDescriptors = NUM_SRV_SLOTS;
	srvDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
	if(FAILED(d12.dev->CreateDescriptorHeap(&srvDesc, IID_PPV_ARGS(&d12.srvHeap))))
		return 0;
	d12.srvStride = d12.dev->GetDescriptorHandleIncrementSize(
		D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	d12.srvFree = (uint32*)malloc(sizeof(uint32)*NUM_SRV_SLOTS);
	d12.srvNext = 0;
	d12.srvFreeCount = 0;
	d12.depthSrv = 0xFFFFFFFF;

	if(!createSwapchain(window, width, height))
		return 0;
	if(!createTargets())
		return 0;
	d12.swapchainValid = 1;

	deviceInfo.real = 1;
	d12.real = true;
	log = fopen("d3d12-device.txt", "a");
	if(log){
		fprintf(log, "adapter %s vendor 0x%04x device 0x%04x level %d debug %d\n",
		        deviceInfo.adapter, deviceInfo.vendorId, deviceInfo.deviceId,
		        deviceInfo.featureLevel, deviceInfo.debugLayer);
		fclose(log);
	}
	return 1;
}

static int
deviceSystem(DeviceReq req, void *arg, int32 n)
{
	recordCall(CALL_DEVICE_SYSTEM);
	lastDeviceRequest = (int32)req;

	switch(req){
	case DEVICEOPEN:
		if(arg){
			EngineOpenParams *params = (EngineOpenParams*)arg;
			int32 w = params->width > 0 ? params->width : 640;
			int32 h = params->height > 0 ? params->height : 480;
			if(!openDevice(params->window, w, h)){
				printf("d3d12: no usable device, the counted path takes over\n");
				releaseAll();
			}
		}
		return 1;

	case DEVICEINIT:
		if(d12.real && (!im2dOpen() || !objOpen()))
			return 0;
		return 1;

	case DEVICEFINALIZE:
		return 1;

	case DEVICETERM:
	case DEVICECLOSE:
		releaseAll();
		return 1;

	case DEVICEGETNUMSUBSYSTEMS:
		return 1;

	case DEVICEGETCURRENTSUBSYSTEM:
		return 0;

	case DEVICESETSUBSYSTEM:
		return n == 0;

	case DEVICEGETSUBSSYSTEMINFO:
		if(arg == nil)
			return 0;
		strncpy(((SubSystemInfo*)arg)->name,
		        deviceInfo.real ? deviceInfo.adapter : "Direct3D 12 (counted)",
		        sizeof(((SubSystemInfo*)arg)->name)-1);
		((SubSystemInfo*)arg)->name[sizeof(((SubSystemInfo*)arg)->name)-1] = '\0';
		return 1;

	case DEVICEGETNUMVIDEOMODES:
		return numVideoModes > 0 ? numVideoModes : 1;

	case DEVICEGETCURRENTVIDEOMODE:
		return currentVideoMode;

	case DEVICESETVIDEOMODE:
		if(numVideoModes > 0 && (n < 0 || n >= numVideoModes))
			return 0;
		if(numVideoModes > 0)
			currentVideoMode = n;
		return 1;

	case DEVICEGETVIDEOMODEINFO:
		if(arg == nil)
			return 0;
		if(numVideoModes > 0){
			if(n < 0 || n >= numVideoModes)
				return 0;
			((VideoMode*)arg)->width = videoModes[n].width;
			((VideoMode*)arg)->height = videoModes[n].height;
			((VideoMode*)arg)->depth = 32;
			((VideoMode*)arg)->flags = videoModes[n].flags;
		}else{
			// No device: the counted path still has to answer with something.
			((VideoMode*)arg)->width = d12.width > 0 ? d12.width : 640;
			((VideoMode*)arg)->height = d12.height > 0 ? d12.height : 480;
			((VideoMode*)arg)->depth = 32;
			((VideoMode*)arg)->flags = 0;
		}
		return 1;

	case DEVICEGETMAXMULTISAMPLINGLEVELS:
	case DEVICEGETMULTISAMPLINGLEVELS:
		return 1;

	case DEVICESETMULTISAMPLINGLEVELS:
		return n == 1;
	}

	return 0;
}

// The game asks for these through the immediate-mode API even when it only
// draws 2D; the values are the defaults the other backends use.
RGBA im3dMaterialColor = { 255, 255, 255, 255 };
SurfaceProperties im3dSurfaceProps = { 1.0f, 1.0f, 1.0f };

Device renderdevice = {
	0.0f, 1.0f,
	beginUpdate,
	endUpdate,
	clearCamera,
	showRaster,
	rasterRenderFast,
	setRenderState,
	getRenderState,
	im2DRenderLine,
	im2DRenderTriangle,
	im2DRenderPrimitive,
	im2DRenderIndexedPrimitive,
	im3DTransform,
	im3DRenderPrimitive,
	im3DRenderIndexedPrimitive,
	im3DEnd,
	deviceSystem
};

}
}
#endif	// RW_D3D12
