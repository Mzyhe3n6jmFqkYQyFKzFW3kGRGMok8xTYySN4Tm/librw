// Direct3D 12 platform.
//
// Phase 0 shipped an inert device that recorded every call so the plumbing
// could be proven without a GPU. Phase 1 puts a real device, queue, swap chain
// and fence loop behind the same Device struct. The call log is kept, because
// it still explains a frame when something looks wrong, and because the
// counted path is the fallback when no adapter can be opened.
#ifndef RWD3D12_H
#define RWD3D12_H

// The COM type is declared where Direct3D 12 declares it: global scope. The
// backend keeps resources behind a pointer so this header needs no d3d12.h.
struct ID3D12Resource;

namespace rw {

#ifdef RW_D3D12
// The window belongs to the host; librw only needs the handle and the size it
// should present at. The handle is void* so this header stays free of
// windows.h, which the Direct3D 12 headers bring in anyway when they are used.
struct EngineOpenParams
{
	void *window;
	int32 width;
	int32 height;
	bool32 fullscreen;
};
#endif

namespace d3d12 {

void registerPlatformPlugins(void);

extern Device renderdevice;

// What the device is, in the words of whatever adapter answered. The log line
// the host prints comes from here, so "which GPU" is never a guess.
struct DeviceInfo
{
	char adapter[128];
	int32 vendorId;
	int32 deviceId;
	int32 featureLevel;	// 110, 120, ... 0 when the counted fallback is running
	bool32 real;		// a device, queue and swap chain exist
	bool32 debugLayer;	// the D3D12 debug layer is on
};
extern DeviceInfo deviceInfo;

// One per presented frame, and the fence value that guarded it.
extern uint64 framesPresented;
extern uint64 fenceWaits;
extern double lastFrameMs;	// CPU time from beginFrame to Present returning
extern uint64 validationErrors;	// debug layer messages at error or corruption
extern uint64 validationWarnings;

// The immediate-mode vertex, in the layout the rest of librw fills in: a screen
// position with the camera depth in w, a packed colour and one texture
// coordinate. charset.cpp builds text out of these.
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
// directly, and the driver raster functions it calls through Raster.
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

// The permanent part of a raster that lives on this platform. A texture is a
// default-heap resource plus a slot in the shader-visible descriptor heap;
// camera and zbuffer rasters are markers, because the swap chain owns those.
struct RasterExt
{
	ID3D12Resource *texture;
	uint32 srv;		// index in the SRV heap, 0xFFFFFFFF when none
	int32 dxgiFormat;
	int32 bpp;
	bool32 hasAlpha;
	bool32 isCompressed;
	int32 numLevels;
	bool32 isTexture;	// allocated by this backend, destroyable
	int32 resourceState;	// D3D12_RESOURCE_STATES the texture is in
	uint64 rtv;		// D3D12_CPU_DESCRIPTOR_HANDLE.ptr for camera textures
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
// into a BC resource instead of going through an Image.
void allocateDXT(Raster *raster, int32 dxt, int32 numLevels, bool32 hasAlpha);

// Draw counters. One per DrawIndexedInstanced/DrawInstanced the backend makes,
// and the triangles it asked for; the host prints them so a frame can be
// accounted for without a profiler.
extern uint64 drawCalls;
extern uint64 drawnTriangles;

// The per-geometry GPU data behind Geometry::instData.
struct InstanceMesh
{
	uint32 startIndex;	// into the index buffer
	uint32 numIndices;
	uint32 minVert;		// base vertex of the mesh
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
	ID3D12Resource *vertexBuffer;
	ID3D12Resource *indexBuffer;
	InstanceMesh *meshes;
};

// The D3D12 object pipeline: one vertex layout for the world and for Im3D,
// because both fill the same Im3DVertex the Direct3D 9 path does.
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

// Draws one instance header with the world matrix, for the game's renderer.
void renderAtomic(Atomic *atomic);

}
}

#endif	// RWD3D12_H
