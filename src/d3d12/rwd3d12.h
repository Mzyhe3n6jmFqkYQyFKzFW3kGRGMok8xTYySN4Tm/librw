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
void initMatFX(void);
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
// Drains the debug layer's queue into the counters and the log. Called by the
// device at the end of a frame, and by the HDR resolve on either side of its own
// passes so a validation error can be attributed to the scene or to the resolve.
void d3d12ReportValidation(void);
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
bool32 isObjectPipeline(Pipeline *pipe);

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

// A ring offset that means "draw the geometry's own vertex buffer": a real ring
// offset of zero is a valid answer from skinUploadMesh, so zero cannot be the
// sentinel.
enum { NO_RING_OFFSET = 0xFFFFFFFF };

// The default object pass, split so a mesh whose vertices are somewhere other
// than the geometry's vertex buffer - the skinned path puts them in the frame's
// ring - is drawn by exactly the same program, lights and material as the rest
// of the geometry. begin once per atomic, draw each mesh, and pass NO_RING_OFFSET
// for a mesh that has not moved.
bool32 defaultBeginAtomic(Atomic *atomic, InstanceDataHeader *header);
void defaultDrawMeshAt(InstanceDataHeader *header, InstanceMesh *mesh,
	uint32 ringOffset);

// --- skinning -------------------------------------------------------------
//
// A skinned atomic carries weights and bone indices for a palette the Direct3D
// 9 backend applies in a vertex shader. This backend has no palette program: the
// mesh is deformed on the CPU and uploaded in the stock vertex layout, so a ped
// is lit, textured and blended by the very program the world is. The palette is
// composed the way d3d9skin.cpp composes it, so the two backends bend a mesh the
// same way; only the side of the bus the multiply happens on differs.
//
// skinBeginAtomic composes one atomic's palette; skinUploadMesh deforms one mesh
// and returns where its vertices are in the ring. False from either means there
// is nothing to deform and the caller draws the mesh as it stands.
bool32 skinBeginAtomic(Atomic *atomic, InstanceDataHeader *header);
bool32 skinUploadMesh(InstanceMesh *mesh, uint32 *ringOffset);
// The backend's own skinned callback: deform, then draw through the default
// object pass. Coral's side keeps its own callback and shades the same vertices.
void skinRenderCB(Atomic *atomic, InstanceDataHeader *header);
void initSkin(void);

// --- the shaded object pass ------------------------------------------------
//
// The lit pipeline the game's Coral side draws through. It is the same geometry
// as the default pipeline - the same instance data, the same Im3DVertex - and a
// different shader: one that takes the frame's sun, sky, shadow map and lamps
// and a material's mapping instead of the prelight. The game fills the records
// below from the values the Direct3D 9 Coral uploader writes to c40..c124, then
// draws one mesh at a time so a texture and a material can change between them.
//
// The records are written once a frame (frame lighting) and once a mesh
// (material), not once a draw call target: the backend copies each into the
// upload ring.

enum { CORAL_LIGHT_MAX = 16 };

// Everything one frame's shader reads. The layout is the shader's cbuffer b1,
// in this order: sunDir, sunColor, skyTop, skyHorizon, ground, ambient,
// ambientC0, ambientC1, eye, misc, occlusion, shadow rows/direction/texel/
// depth/bias, the near map's copies, the lights and their count, the fog.
struct ObjFrameLighting
{
	float sunDir[4];		// xyz: unit vector towards the sun
	float sunColor[4];		// rgb: sunlight, linear
	float skyTop[4];		// rgb: zenith radiance
	float skyHorizon[4];		// rgb: horizon radiance
	float ground[4];		// rgb: the sky's ground bounce
	float ambient[4];		// rgb: the hour's ambient
	float ambientC0[4];		// rgb: the ambient's constant band
	float ambientC1[4];		// rgb: the band that follows the normal's height
	float eye[4];			// xyz: the camera's position
	float misc[4];			// exposure, HDR target, daylight, debug view
	float occlusion[4];		// x: sky visibility strength (0 = off)
	float shadowRows[12];		// rows 0..2 of worldToShadow (u, v, depth)
	float shadowDirection[4];	// xyz: the way the sun travels, w: strength
	float shadowTexel[4];		// xy: 1/resolution, z: resolution, w: this frame's
	float shadowDepth[4];		// y: metres a stored depth of 1 covers, z: box width
	float shadowBias[4];		// x: constant metres, y: slope-scaled metres
	float nearRows[12];		// the near map's copies
	float nearTexel[4];
	float nearDepth[4];
	float nearBias[4];
	float lights[CORAL_LIGHT_MAX*16];	// four float4 per light
	float lightParams[4];		// x: count, y: gain
	float fogColor[4];		// the backend fills this and fogData from the frame
	float fogData[4];		// start, end, 1/(start-end), disable
};

// One material's shading record, the shader's cbuffer b2: c40..c59 of the
// Direct3D 9 pipeline, in the same order.
struct ObjMaterial
{
	float coralMat[4];		// metalness, roughness, lightmap strength, gloss strength
	float coralFlags[4];		// as the Direct3D 9 uploader writes them
	float matColour[4];
	float normal[4];		// has a map, strength, tiling u, tiling v
	float normalSize[4];		// map width, height, world projection, unused
	float maps[4];			// packed map, has ao, has roughness, has metalness
	float mapMisc[4];		// has emissive map, ao strength, unused, unused
	float emissionParams[4];	// emissive, strength, unused, unused
	float emissionColour[4];	// linear rgb, w unused
};

enum ObjTextureSlot
{
	OBJTEX_ALBEDO,
	OBJTEX_LIGHTMAP,
	OBJTEX_GLOSS,
	OBJTEX_NORMAL,
	OBJTEX_PACKED,
	OBJTEX_EMISSIVE,
	OBJTEX_COUNT
};

// The frame's lighting for the shaded pipeline. Cheap: the record is copied
// into the upload ring on the first shaded draw of the next frame.
void objSetFrameLighting(const ObjFrameLighting *lighting);

// One material: copies the record into the upload ring and binds it.
void objSetMaterial(const ObjMaterial *material);

// One texture slot. Nil binds white, which is what Direct3D 9 returns for a
// stage with no texture; a shader whose flags say "no map" never uses it.
void objSetTexture(int32 slot, Raster *raster);

// Starts a shaded atomic: binds the pipeline state for the current blend and
// depth-write states, the frame record, the transform and the shadow map.
// False when the atomic has no geometry to draw.
// The float scene target is open between hdrFrameBegin and hdrResolve. A scene
// draw issued outside it is drawn against the UNORM backbuffer with a float
// pipeline, and the debug layer drops it: a frame with no world. The backend
// counts those draws and says so once a second, so the condition is a number
// instead of a picture to be explained.
bool32 hdrSceneIsOpen(void);
void hdrNoteSceneDraw(void);
// Shaded atomics drawn this frame, and the last completed frame's count: zero is
// a frame without a world, which no mean can report. Both object paths count:
// Coral's shaded one and the default one, because the world can take either.
uint32 WorldDrawsThisFrame(void);
uint32 WorldDrawsLastFrame(void);
// The two sizes a frame is presented from: the window's client area and the
// swap chain. They are the same unless something moved the window after launch,
// and a client narrower than the swap chain presents an undrawn strip - the
// defect that reads as an empty frame. Both are 0 when there is no device.
void FrameClientSize(int32 *width, int32 *height);
void FrameSwapchainSize(int32 *width, int32 *height);
void NoteDefaultDraw(void);
// The frame's vertex-ring use, in bytes: peak of the frame and the per-frame
// capacity, and how many times a frame's region ran out and restarted. A ring
// that wraps inside a frame puts a draw's own vertices under a draw recorded
// earlier in the same list, which is a picture that is right in a still pose and
// wrong while moving, so the number is printed with the world's count.
uint32 VertexRingPeak(void);
uint32 VertexRingCapacity(void);
uint32 VertexRingWraps(void);

bool32 objBeginAtomic(Atomic *atomic);
void objDrawMesh(InstanceDataHeader *header, InstanceMesh *mesh);
// The same draw for a mesh whose vertices are in the frame's ring at
// `ringOffset`, which is where the skinned path leaves them. Must follow
// objBeginAtomic, exactly like objDrawMesh.
void objDrawMeshAt(InstanceDataHeader *header, InstanceMesh *mesh,
	uint32 ringOffset);
void objEndAtomic(void);

// --- the sun shadow map ----------------------------------------------------
//
// A real depth target, not the 16-bit depth packed into a colour raster the
// Direct3D 9 path needs. The caller owns the light: it hands over the rows it
// computed (the same worldToShadow the shader samples with), then every caster
// atomic, and the backend draws them depth-only into the map.
//
// shadowBegin ends the scene camera's command list and holds the device until
// shadowEnd; the frame's own render target is bound again by the next camera
// begin. `resolution` is square.
void shadowBegin(int32 resolution, const float rows[12]);
void shadowDrawAtomic(Atomic *atomic);
void shadowEnd(void);

// --- the sky ---------------------------------------------------------------
//
// One full-screen triangle painted from the hour's own colours, the sun and the
// camera's axes: Coral's sky, the same model the Direct3D 9 and GL shaders draw.
struct SkyRecord
{
	float sunDir[4];
	float sunCore[4];
	float sunCorona[4];
	float skyTop[4];
	float skyHorizon[4];
	float fog[4];
	float camRight[4];
	float camUp[4];
	float camAt[4];
	float viewWindow[4];	// x, y: half extents at z=1; z: indoor
	float skyParams[4];	// daylight, cloud cover, seconds, HDR target
	float misc[4];		// exposure, HDR target, unused, unused
};
void skyDraw(const SkyRecord *sky);

// --- ambient occlusion -----------------------------------------------------
//
// CoralAO's shape on the frame's own depth: the game publishes the settings,
// the backend runs the two hemispheres and their blurs at half resolution and
// composites the contact term before the HDR resolve. The sky term is read by
// the shaded pass on the next frame, as CoralAO does on Direct3D 9.
void aoSetParams(float strength, float radius, float skyRadius, int32 samples,
	float skyStrength);
// True when this frame has a sky visibility buffer for the shaded pass to read.
bool32 aoHasSky(void);

// --- Coral's HDR frame -----------------------------------------------------
//
// The scene is drawn into a floating point target and resolved onto the
// backbuffer at the end of the frame: exposure, Coral's tone curve, an optional
// quarter resolution bloom, and the display encoding the backbuffer expects.
// Begin after the camera update (that is the call that binds the frame's own
// target); end before the camera update ends. When no scene is open both calls
// do nothing.
bool32 hdrBeginScene(void);
void hdrEndScene(float exposure, float bloom, int32 toneMap,
	float reinhardWhite);
// True between the two calls, for a caller that wants to know where the frame
// is going.
bool32 hdrActive(void);

// Draws one instance header with the world matrix, for the game's renderer.
void renderAtomic(Atomic *atomic);

}
}

#endif	// RWD3D12_H
