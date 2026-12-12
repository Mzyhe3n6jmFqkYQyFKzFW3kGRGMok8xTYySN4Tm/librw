// Vulkan platform.
//
// The second tier-2 backend. Its shape is the Direct3D 12 one, deliberately:
// the same Device entries, the same raster extension, the same immediate-mode
// vertex types, the same call log. What differs is what Vulkan insists on -
// a surface, a swap chain the driver owns, image layouts, explicit barriers,
// descriptor sets - and that is what this directory's files own.
//
// Nothing here names a Vulkan type: handles are kept as 64-bit integers and
// the public header stays free of vulkan.h, so the game's front-end compiles
// against this the way it compiles against rwd3d12.h.
#ifndef RWVULKAN_H
#define RWVULKAN_H

namespace rw {

#ifdef RW_VULKAN
// The window belongs to the host; librw needs the handle and the size it
// should present at. The handle is void* so this header stays free of
// windows.h.
struct EngineOpenParams
{
	void *window;
	int32 width;
	int32 height;
	bool32 fullscreen;
};
#endif

namespace vulkan {

// Namespace of the Vulkan handle type: a Vulkan object is an opaque pointer to
// the driver's own struct, and keeping it as void* here is what keeps vulkan.h
// out of the game's translation units. VK_NULL_HANDLE is a null pointer, so the
// two are the same thing.
typedef void *VkHandle;

void registerPlatformPlugins(void);

// The material effect's pipeline for this platform, registered when the driver
// opens and put into matFXGlobals.pipelines[PLATFORM_VULKAN].
void initMatFX(void);
// The skin pipeline, in skinGlobals.pipelines[PLATFORM_VULKAN].
void initSkin(void);

extern Device renderdevice;

// What the device is, in the words of whatever adapter answered. The log line
// the host prints comes from here, so "which GPU, which API version, which
// surface format" is never a guess.
struct DeviceInfo
{
	char adapter[128];
	uint32 vendorId;
	uint32 deviceId;
	uint32 deviceType;	// VkPhysicalDeviceType
	uint32 apiVersion;	// the instance's, as the driver reports it
	uint32 driverVersion;
	uint32 surfaceFormat;	// VkFormat the swap chain was created with
	uint32 surfaceColourSpace;
	uint32 presentMode;	// VkPresentModeKHR
	uint32 imageCount;
	int32 width, height;
	void *window;		// the host's handle, kept for a resize with no camera
	bool32 real;		// a device, a swap chain and a surface exist
	bool32 validation;	// the Khronos validation layer is on
};
extern DeviceInfo deviceInfo;

// One per presented frame, and the fence waits that guarded it.
extern uint64 framesPresented;
extern uint64 fenceWaits;
extern double lastFrameMs;	// CPU time from beginFrame to present returning
extern uint64 validationErrors;
extern uint64 validationWarnings;

// Draw counters: one per vkCmdDraw the backend records, and the triangles it
// asked for. The host prints them, so a frame can be accounted for without a
// profiler.
extern uint64 drawCalls;
extern uint64 drawnTriangles;

// The immediate-mode vertex, in the layout the rest of librw fills in: a screen
// position with the camera depth in w, packed colour and one texture
// coordinate. charset.cpp builds text out of these, and the object pipeline
// fills the same struct, so one vertex layout serves both.
struct Im3DVertex
{
	V3d position;
	V3d normal;		// librw extension
	uint32 color;
	float32 u, v;

	void setX(float32 x) { this->position.x = x; }
	void setY(float32 y) { this->position.y = y; }
	void setZ(float32 z) { this->position.z = z; }
	void setNormalX(float32 x) { this->normal.x = x; }
	void setNormalY(float32 y) { this->normal.y = y; }
	void setNormalZ(float32 z) { this->normal.z = z; }
	void setColor(uint8 r, uint8 g, uint8 b, uint8 a)
	{
		this->color = ((uint32)a << 24) | ((uint32)r << 16) |
		              ((uint32)g << 8) | (uint32)b;
	}
	void setU(float32 u) { this->u = u; }
	void setV(float32 v) { this->v = v; }

	float getX(void) { return this->position.x; }
	float getY(void) { return this->position.y; }
	float getZ(void) { return this->position.z; }
	float getNormalX(void) { return this->normal.x; }
	float getNormalY(void) { return this->normal.y; }
	float getNormalZ(void) { return this->normal.z; }
	RGBA getColor(void)
	{
		return makeRGBA(this->color >> 16 & 0xFF, this->color >> 8 & 0xFF,
		                this->color & 0xFF, this->color >> 24 & 0xFF);
	}
	float getU(void) { return this->u; }
	float getV(void) { return this->v; }
};
extern RGBA im3dMaterialColor;
extern SurfaceProperties im3dSurfaceProps;

struct Im2DVertex
{
	float32 x, y, z, w;
	uint32 color;		// 0xAARRGGBB, as Direct3D 9 packs it
	float32 u, v;

	void setScreenX(float32 x) { this->x = x; }
	void setScreenY(float32 y) { this->y = y; }
	void setScreenZ(float32 z) { this->z = z; }
	void setCameraZ(float32 z) { this->w = z; }
	void setRecipCameraZ(float32 recipz) { this->w = 1.0f/recipz; }
	void setColor(uint8 r, uint8 g, uint8 b, uint8 a)
	{
		this->color = ((uint32)a << 24) | ((uint32)r << 16) |
		              ((uint32)g << 8) | (uint32)b;
	}
	// The reciprocal depth is already in w, so the coordinate is unprojected
	// in the vertex stage rather than here.
	void setU(float32 u, float32) { this->u = u; }
	void setV(float32 v, float32) { this->v = v; }

	float getScreenX(void) { return this->x; }
	float getScreenY(void) { return this->y; }
	float getScreenZ(void) { return this->z; }
	float getCameraZ(void) { return this->w; }
	float getRecipCameraZ(void) { return 1.0f/this->w; }
	RGBA getColor(void)
	{
		return makeRGBA(this->color >> 16 & 0xFF, this->color >> 8 & 0xFF,
		                this->color & 0xFF, this->color >> 24 & 0xFF);
	}
	float getU(void) { return this->u; }
	float getV(void) { return this->v; }
};

// One slot per entry a frame can reach: the device functions the engine calls
// directly, and the driver raster functions it calls through Raster. The log
// exists because a backend that presents nothing still has to answer "which
// call was last", and because the counted path is the fallback when no
// adapter can be opened.
enum CallSlot
{
	CALL_DEVICE_BEGINUPDATE,
	CALL_DEVICE_ENDUPDATE,
	CALL_DEVICE_CLEARCAMERA,
	CALL_DEVICE_SHOWRASTER,
	CALL_DEVICE_RASTERRENDERFAST,
	CALL_DEVICE_SETRENDERSTATE,
	CALL_DEVICE_GETRENDERSTATE,
	CALL_DEVICE_IM2DLINE,
	CALL_DEVICE_IM2DTRIANGLE,
	CALL_DEVICE_IM2DPRIMITIVE,
	CALL_DEVICE_IM2DINDEXEDPRIMITIVE,
	CALL_DEVICE_IM3DTRANSFORM,
	CALL_DEVICE_IM3DPRIMITIVE,
	CALL_DEVICE_IM3DINDEXEDPRIMITIVE,
	CALL_DEVICE_IM3DEND,
	CALL_DEVICE_SYSTEM,
	CALL_RASTER_CREATE,
	CALL_RASTER_LOCK,
	CALL_RASTER_UNLOCK,
	CALL_RASTER_NUMLEVELS,
	CALL_RASTER_IMAGEFINDRASTERFORMAT,
	CALL_RASTER_FROMIMAGE,
	CALL_RASTER_TOIMAGE,
	CALL_COUNT
};

enum { CALL_LOG_MAX = 128 };

extern uint64 callCounts[CALL_COUNT];
extern CallSlot callLog[CALL_LOG_MAX];
extern uint32 callLogLength;
extern uint32 callLogDropped;

// The last DeviceReq the engine handed to the device, so a log that only says
// "system" still says which request it was.
extern int32 lastDeviceRequest;

const char *callName(CallSlot slot);
void recordCall(CallSlot slot);
void resetCalls(void);

// The permanent part of a raster that lives on this platform: an image beside
// its view and its layout. Camera and zbuffer rasters are markers, because the
// swap chain owns those.
//
// `layout` is what the image is currently in; it is updated by every barrier
// this backend records, which is the only thing that keeps validation quiet.
struct RasterExt
{
	VkHandle image;
	VkHandle view;		// VkImageView
	VkHandle memory;	// VkDeviceMemory, when this backend allocated it
	int32 format;		// VkFormat
	int32 bpp;
	int32 layout;		// VkImageLayout
	int32 width, height;	// level 0's size, for a copy's extent
	bool32 hasAlpha;
	bool32 isCompressed;
	int32 numLevels;
	bool32 isTexture;	// allocated by this backend, destroyable
	bool32 isRenderTarget;	// has a framebuffer of its own
	// A camera texture is rendered into before it is sampled, so it owns a
	// framebuffer and a depth attachment beside its colour image. The
	// framebuffer is only valid for the render pass it was made from, and a
	// swap chain rebuild replaces those: `passGeneration` is the generation it
	// was built for, and a mismatch means it is rebuilt on next use.
	VkHandle framebuffer;
	VkHandle depthImage;
	VkHandle depthView;
	VkHandle depthMemory;
	uint32 passGeneration;
};
extern int32 rasterNativeOffset;

RasterExt *getRasterExt(Raster *raster);
void registerNativeRaster(void);

// Driver raster entry points.
Raster *rasterCreate(Raster *raster);
uint8 *rasterLock(Raster *raster, int32 level, int32 lockMode);
void rasterUnlock(Raster *raster, int32 level);
int32 rasterNumLevels(Raster *raster);
bool32 imageFindRasterFormat(Image *image, int32 type,
	int32 *width, int32 *height, int32 *depth, int32 *format);
bool32 rasterFromImage(Raster *raster, Image *image);
Image *rasterToImage(Raster *raster);

// DXT allocation is shared with the engine's platform conversion: a TXD is
// stored as Direct3D 9 native data, and the fast path copies blocks straight
// into a BC image instead of going through an Image.
void allocateDXT(Raster *raster, int32 dxt, int32 numLevels, bool32 hasAlpha);

// The per-geometry GPU data behind Geometry::instData: one vertex and one index
// buffer, and the mesh ranges inside them.
struct InstanceMesh
{
	uint32 startIndex;	// into the index buffer
	uint32 numIndices;
	uint32 minVert;		// the base vertex the indices were rebased on
	uint32 numVertices;
	int32 vertexAlpha;	// any vertex in the range has alpha below 255
	Material *material;
};

struct InstanceDataHeader : rw::InstanceDataHeader
{
	uint32 serialNumber;
	uint32 numMeshes;
	uint32 totalNumVertex;
	uint32 totalNumIndex;
	bool32 strip;		// triangle strip, otherwise triangle list
	uint32 stride;
	VkHandle vertexBuffer;
	VkHandle vertexMemory;
	VkHandle indexBuffer;
	VkHandle indexMemory;
	InstanceMesh *meshes;
};

// The object pipeline: one vertex layout for the world and for Im3D, because
// both fill the same Im3DVertex the Direct3D 9 path does.
class ObjPipeline : public rw::ObjPipeline
{
public:
	void init(void);
	static ObjPipeline *create(void);

	void (*instanceCB)(Geometry *geo, InstanceDataHeader *header, bool32 reinstance);
	void (*uninstanceCB)(Geometry *geo, InstanceDataHeader *header);
	void (*renderCB)(Atomic *atomic, InstanceDataHeader *header);
};

void defaultInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance);
void defaultUninstanceCB(Geometry *geo, InstanceDataHeader *header);
void defaultRenderCB(Atomic *atomic, InstanceDataHeader *header);
ObjPipeline *makeDefaultPipeline(void);

// The Neo vehicle pipe: an object pipeline that draws the engine's lit pass with
// the reflection this frame rendered. The game (NeoPipes) owns the pipeline and
// its lifetime, and hands it the camera texture to sample.
ObjPipeline *makeNeoVehiclePipeline(void);
void setNeoReflection(Raster *raster);

}	// namespace vulkan
}	// namespace rw

#endif	// RWVULKAN_H
