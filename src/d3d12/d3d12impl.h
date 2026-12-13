// Private to the Direct3D 12 backend: the device state every file in the
// backend needs, and the few helpers that are easier to share than to copy.
//
// The backend's sources are compiled on every platform the library supports,
// so everything here is behind RW_D3D12 and the Windows headers stay out of a
// build that has no Direct3D 12 to talk to.
#ifndef RW_D3D12IMPL_H
#define RW_D3D12IMPL_H

#ifdef RW_D3D12

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <d3dcompiler.h>

#include "rwd3d12.h"

namespace rw {
namespace d3d12 {

enum { NUM_BUFFERS = 2 };
enum { NUM_SRV_SLOTS = 8192 };
enum { VERTEX_RING_SIZE = 4*1024*1024 };
enum { CONST_RING_SIZE = 8*1024*1024 };
enum { MAX_IM2D_VERTICES = 10000 };
enum { MAX_IM2D_INDICES = 10000 };
enum { SHADOW_MAX_RESOLUTION = 4096 };

struct DeviceState
{
	bool real;
	bool frameOpen;
	bool swapchainValid;

	IDXGIFactory4 *factory;
	ID3D12Device *dev;
	ID3D12CommandQueue *queue;
	IDXGISwapChain3 *swapchain;

	ID3D12CommandAllocator *allocator[NUM_BUFFERS];
	ID3D12GraphicsCommandList *list;

	ID3D12Resource *backbuffer[NUM_BUFFERS];
	int32 bufferState[NUM_BUFFERS];
	ID3D12DescriptorHeap *rtvHeap;
	uint32 rtvStride;
	uint32 rtvNext;
	ID3D12Resource *depth;
	ID3D12DescriptorHeap *dsvHeap;
	// The frame's depth as a texture, for the AO pass, and the state it is in so
	// the transition back to a depth target is also tracked.
	uint32 depthSrv;
	int32 depthState;
	/*
	 * A copy of the frame's depth, taken at the start of the next frame.
	 *
	 * The shaded pass cannot sample the depth it is writing: a resource cannot be
	 * a depth attachment and a shader input at once. The occlusion the object
	 * program computes is a reading of the *previous* frame's depth, taken by
	 * copying the depth target into this texture before anything draws - which is
	 * what the other backend's full-resolution AO does, and the copy is what lets
	 * it live inside the shaded program instead of in a pass of its own.
	 */
	ID3D12Resource *depthSnapshot;
	uint32 depthSnapshotSrv;
	// The target the scene is drawing into. It is the backbuffer's RTV unless
	// CoralHDR is on, in which case it is the floating point scene target; the
	// shadow pass restores this one when it is done, not the backbuffer.
	D3D12_CPU_DESCRIPTOR_HANDLE sceneRTV;

	ID3D12Fence *fence;
	HANDLE fenceEvent;
	uint64 fenceValue[NUM_BUFFERS];
	uint64 fenceCounter;

	ID3D12DescriptorHeap *srvHeap;
	uint32 srvStride;
	uint32 srvNext;
	uint32 *srvFree;
	uint32 srvFreeCount;

	ID3D12DescriptorHeap *samplerHeap;

	ID3D12RootSignature *im2dRoot;
	// D3D12 bakes the blend factors and the depth test/write into the pipeline
	// state, so the 2D path keeps a cache keyed on exactly that; the count is
	// also the "is the 2D path open" flag.
	bool32 im2dReady;
	ID3D12RootSignature *objRoot;
	ID3D12PipelineState *objPSO;
	ID3D12PipelineState *objPSOLine;
	ID3D12PipelineState *objPSOPoint;
	// The same three, blending additively; a corona or a light flare is the
	// additive state, and the state cache says which one a draw is.
	ID3D12PipelineState *objPSOAdd;
	ID3D12PipelineState *objPSOLineAdd;
	ID3D12PipelineState *objPSOPointAdd;
	// The same three with depth writes off: additive geometry that sits in the
	// world (coronas, flares) must not occlude what is behind it.
	ID3D12PipelineState *objPSONoZ;
	ID3D12PipelineState *objPSOLineNoZ;
	ID3D12PipelineState *objPSOPointNoZ;
	ID3D12PipelineState *objPSOAddNoZ;
	ID3D12PipelineState *objPSOLineAddNoZ;
	ID3D12PipelineState *objPSOPointAddNoZ;
	ID3D12Resource *whiteTexture;

	// The shaded (Coral) object pass: its own root signature, one pipeline per
	// blend/depth-write combination, and the two records above.
	ID3D12RootSignature *coralRoot;
	ID3D12PipelineState *coralPSO;		// source alpha over inverse, writes depth
	ID3D12PipelineState *coralPSOAdd;	// one over one, writes depth
	ID3D12PipelineState *coralPSOAlphaNoZ;
	ID3D12PipelineState *coralPSOAddNoZ;
	bool32 coralReady;

	// The sun shadow map: a real depth target and the pipeline that fills it.
	ID3D12Resource *shadowMap;
	int32 shadowResolution;
	int32 shadowState;
	ID3D12PipelineState *shadowPSO;
	ID3D12RootSignature *shadowRoot;
	float shadowRows[12];
	bool32 shadowReady;

	// Coral's sky: one full-screen triangle.
	ID3D12RootSignature *skyRoot;
	ID3D12PipelineState *skyPSO;

	ID3D12Resource *vertexRing;
	uint8 *vertexPtr;
	uint64 vertexUsed;
	uint64 vertexPeak;    // the most this frame used, for the ring assertion
	uint32 ringWraps;     // times a frame's region ran out and restarted

	ID3D12Resource *constRing;
	uint8 *constPtr;
	uint64 constUsed;
	uint64 frameSerial;

	// Texture uploads are batched into their own command list and executed
	// just before the next frame: same queue, so the order holds, and no
	// per-texture wait while the game streams its TXDs in.
	ID3D12CommandAllocator *uploadAllocator;
	ID3D12GraphicsCommandList *uploadList;
	bool uploadOpen;
	uint64 uploadFence;
	ID3D12Resource *uploadStaging[512];
	uint32 uploadStagingCount;
	ID3D12Resource *uploadPending[512];
	uint32 uploadPendingCount;
	uint64 uploadPendingFence;

	int32 width;
	int32 height;
	// The window the swap chain belongs to. Kept so a shutter can read the
	// client area back: a client narrower than the swap chain presents an
	// undrawn strip, and the two sizes have to be comparable per frame.
	void *window;
	int32 backbufferIndex;
	LARGE_INTEGER frameStart;
	D3D12_CPU_DESCRIPTOR_HANDLE currentRTV;
};

extern DeviceState d12;

// The four render states the immediate-mode pipeline actually reads. Everything
// else is stored and returned, which is what a state cache is for.
struct StateCache
{
	Raster *texture;
	int32 textureAddressU;
	int32 textureAddressV;
	int32 textureFilter;
	int32 vertexAlpha;
	int32 srcBlend;
	int32 destBlend;
	int32 zTest;
	int32 zWrite;
	int32 fogEnable;
	RGBA fogColor;
	int32 cullMode;
	int32 alphaTestFunc;
	uint32 alphaTestRef;
	int32 stencilEnable;
	int32 stencilFail;
	int32 stencilZFail;
	int32 stencilPass;
	int32 stencilFunc;
	uint32 stencilRef;
	uint32 stencilMask;
	uint32 stencilWriteMask;
	int32 gsAlphaTest;
	uint32 gsAlphaTestRef;
};
extern StateCache stateCache;

void defaultStateCache(void);

// Frame handling. beginFrame opens a command list if none is open; present
// closes it, executes it and signals the fence for the buffer it used.
void beginFrame(void);
void closeAndExecute(void);
void present(uint32 flags);
void flushGpu(void);
void updateTargetSize(void);
void onDeviceLost(HRESULT hr);
void deferRelease(ID3D12Resource *resource);

// Descriptor slots. A slot is allocated once per texture and not recycled
// until the raster is destroyed.
uint32 allocSrvSlot(void);
void freeSrvSlot(uint32 slot);
D3D12_CPU_DESCRIPTOR_HANDLE srvCpu(uint32 slot);
D3D12_GPU_DESCRIPTOR_HANDLE srvGpu(uint32 slot);

// The render target view of a camera texture, allocated on first use.
D3D12_CPU_DESCRIPTOR_HANDLE ensureRasterRtv(Raster *raster);

// Copies the last presented back buffer into tightly packed BGRA rows
// (top-down). This is what a camera raster lock reads.
bool32 grabBackBuffer(uint8 *dst, int32 width, int32 height);

// Uploads texels into a subresource. Used by raster unlock and by the DXT
// conversion path. The copy is recorded on the upload batch, which runs on the
// same queue before the next frame.
bool32 uploadTexture(RasterExt *ext, int32 level, const void *data, uint32 size);

// Runs the batch and waits until the GPU has finished with it. Needed before a
// readback, or before tearing the device down.
void flushUploads(void);
void waitForUploads(void);

// Immediate mode.
bool32 im2dOpen(void);
void im2dClose(void);
void im2dDraw(PrimitiveType primType, const void *vertices, int32 numVertices,
	const uint16 *indices, int32 numIndices);
uint32 whiteSrvSlot(void);

// The shared object side: root signature with a wrapping sampler, one PSO with
// the Im3DVertex layout, Im3D and the default object pipeline.
bool32 objOpen(void);
void objClose(void);
bool32 createRootSignature(bool32 clamp, ID3D12RootSignature **out);
ID3D12Resource *createUploadRing(uint64 size, uint8 **mapped);
void uploadVerticesRing(const void *vertices, int32 numVertices, uint32 stride,
	uint32 *offset);
// A block of the frame's constant ring. 256-byte aligned, as D3D12 requires of
// a constant buffer view; the ring is reset with the frame's fence.
bool32 allocConstants(uint32 size, void **cpu, D3D12_GPU_VIRTUAL_ADDRESS *gpu);
// The white texture's resource, for a root descriptor that binds it.
ID3D12Resource *whiteTextureResource(void);

// The shaded object pass and the frame's own additions to it. coralOpen runs
// with the rest of the object pipeline, not at device creation: nothing here is
// needed until a frame has a camera.
void coralOpen(void);
void coralClose(void);
uint32 shadowSrvSlot(void);

// Coral's HDR frame: the scene goes into a floating point target and is
// resolved onto the backbuffer with an exposure, a tone curve and a bloom. The
// device binds the target at frame begin and resolves it just before present;
// the game only publishes the numbers through the public header.
// CoralAO's passes on the frame's own depth: parameters from the game, the
// hemisphere and the blurs in the backend, the composite before the HDR resolve.
void aoSetParams(float strength, float radius, float skyRadius, int32 samples,
	float skyStrength);
uint32 aoSkySrv(void);
void aoRun(void);

bool32 hdrFrameBegin(void);
void hdrResolve(void);
void im3dTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags);
void im3dRenderPrimitive(PrimitiveType primType);
void im3dRenderIndexedPrimitive(PrimitiveType primType, void *indices, int32 numIndices);
void im3dEnd(void);

}
}

#endif	// RW_D3D12

#endif
