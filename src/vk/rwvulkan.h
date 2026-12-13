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
// windows.h and Xlib.h.
//
// `display` is the native display the window was made on and `window` the
// native window handle. On Windows `display` is unused and `window` is the
// HWND; on X11 `display` is the Display* and `window` the Window id. A platform
// whose window system has no display handle (Wayland's surface is negotiated
// through wl_display and wl_surface) fills what it has and the backend's
// createSurface() arm reads what it needs.
struct EngineOpenParams
{
	void *display;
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
	void *display;		// the host's native display, X11: Display*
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
	int32 depthLayout;	// the depth image's layout, for sampling it as a map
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

// --- the shaded object pass ------------------------------------------------
//
// The lit pipeline Coral draws through. It is the same geometry as the default
// pipeline - the same instance data, the same Im3DVertex - and a different
// shader: one that takes the frame's sun, sky, shadow map and lamps and a
// material's mapping instead of the prelight. The records below are the
// Direct3D 12 backend's, field for field, because the game fills them from one
// place (extras/coral_*.cpp) and a second layout is a second set of bugs.

enum { CORAL_LIGHT_MAX = 16 };

// Everything one frame's shader reads: cbuffer b1.
struct ObjFrameLighting
{
	float sunDir[4];
	float sunColor[4];
	float skyTop[4];
	float skyHorizon[4];
	float ground[4];
	float ambient[4];
	float ambientC0[4];
	float ambientC1[4];
	float eye[4];
	float misc[4];			// exposure, HDR target, daylight, debug view
	float occlusion[4];		// x: sky visibility strength
	float shadowRows[12];		// rows 0..2 of worldToShadow
	float shadowDirection[4];
	float shadowTexel[4];
	float shadowDepth[4];
	float shadowBias[4];
	float nearRows[12];
	float nearTexel[4];
	float nearDepth[4];
	float nearBias[4];
	float lights[CORAL_LIGHT_MAX*16];
	float lightParams[4];
	float fogColor[4];
	float fogData[4];
};

// One material's shading record: cbuffer b2.
struct ObjMaterial
{
	float coralMat[4];		// metalness, roughness, lightmap strength, gloss
	float coralFlags[4];
	float matColour[4];
	float normal[4];		// has a map, strength, tiling u, tiling v
	float normalSize[4];
	float maps[4];
	float mapMisc[4];
	float emissionParams[4];
	float emissionColour[4];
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

// The shaded pass's lifetime: its shader, its layouts and its dummy textures.
// The game calls this from Coral::CreatePipes and the close from DestroyPipes.
void coralOpen(void);
void coralClose(void);

// How many draws the shaded pass has refused for want of a pipeline or a
// descriptor set. A nonzero count is a frame whose world is drawn by nobody,
// which otherwise only shows as a picture that is missing something.
uint64 coralRefusedDraws(void);

// The sun shadow map: a camera texture whose own depth attachment this frame's
// depth pass wrote. Nil means the map is off and the shader reads a 1.0 depth.
void objSetShadowMap(Raster *cameraTexture);

// The depth attachment of a camera texture, read back after the frame at named
// texture coordinates. The probe's colour copy and this image are two different
// resources carrying one map, and a shadow factor that disagrees with the
// picture is a question about which of the two the shader got.
void requestDepthSamples(Raster *cameraTexture, const float *uvs, int32 count,
                         const char *tag);

// The same attachment as a 16-bit PGM file: the whole image the shaded pass
// samples, so it can be looked at instead of summarised.
void requestDepthImage(Raster *cameraTexture, const char *path);

// The shadow caster pass's vertices go to a ring of their own. The map is
// recorded into the frame's command buffer and read when the frame is submitted,
// long after the world's draws have reused the frame's 2 MB vertex region; when
// both share it, the map is drawn from the scene's vertices and reads as a lid
// over the ground that no gather put there. `on` while the pass' batches are
// uploaded and drawn, off afterwards; the ring resets once a frame.
void casterVertexPass(bool32 on);
uint64 casterRingBytes(void);
uint64 casterRingCapacity(void);
uint64 casterRingOverflows(void);

// The swap chain's extent, for a caller that has to know whether the picture it
// is drawn into and the image it is presented in are the same size. A client area
// narrower than the swap chain leaves an undrawn strip - that is the user's
// "flicker", and it was a resize, not the renderer.
void windowExtent(uint32 *width, uint32 *height);

// Window passes opened, frames presented, and presents that opened no window
// pass this frame. A frame can open more than one pass (the reflection closes and
// reopens it), so passes may exceed frames; a present with none presents an image
// nobody wrote, which is a flat frame with no other trace. A frame with no draws
// at all (a loading screen) is one of these and is not a defect.
void frameStats(uint64 *passes, uint64 *presented, uint64 *withoutPass,
                uint64 *clearsAfterDraw);

// Meshes drawn this frame with an albedo view and without one. A frame whose
// world went black but kept a single magenta quad lost the textured path, and
// these two say whether the raster or its view was the one that went missing.
void textureStats(uint64 *textured, uint64 *untextured, uint32 *albedoNil);

// One line per material the first time it is drawn: the albedo raster the draw
// bound and the raster the material owns. The same pointer twice means the
// table's albedo override is loaded and never used.
void objLogAlbedoBinding(const char *name, void *bound, void *owned);

// The shaded pass's alpha test at runtime: a leaf card is discarded below 0x80
// with blending off and depth write on when this is on, and drawn the old way
// (blended over whatever is behind it) when it is off. One launch can then
// photograph the same fronds both ways, which is the only pair that separates
// the test from the scene.
void objSetAlphaCut(bool32 on);
bool32 objAlphaCutEnabled(void);

// Whether a cut-out reads its mask at mip level 0. A leaf mask minified to a 4x4
// mip is nearly all alpha 0.5, so an alpha test over it turns the whole card into
// a uniform dark fringe at range - the user's "hard black outline", seen at a
// distance. On is the fix; off reproduces it, so one launch photographs both.
void objSetAlphaMips(bool32 on);
bool32 objAlphaMipsEnabled(void);

// The alpha test a draw uses. The caster pass in CoralShadow draws a leaf
// billboard through this pipeline, and without a reference the whole quad casts
// a lid instead of a leaf, so the pass needs to say what the reference is.
// 0 as a function means no test at all. It is set here rather than from the game
// because the state's own identifiers (lnFUNC / lnREF / GSln / GSlnREF) live in
// this backend and nowhere else.
void objSetCasterAlpha(int32 func, uint32 ref);

// Whether a raster carries an alpha channel, from the backend's own record// (RasterExt::hasAlpha, set when the image was created, which is also the only
// answer for a compressed texture). The caster pass asks this instead of testing
// the public format, because a DXT texture's mask is not in its format bits.
bool32 objCasterHasAlpha(Raster *raster);

// The window depth snapshot Coral AO reads: copied after the world and before
// the 2D, because the object draws inside the pass whose depth is an attachment.
void captureDepthSnapshot(void);

// Four texels of a camera texture's depth attachment, read back on the GPU and
// printed: the centre and three others, with the clear value beside them. This
// is the only direct answer to "does the shadow map's depth attachment hold the
// casters, or the clear value" - the CPU probe reads the colour image, which is
// a different resource, and a frame with no shadow cannot tell the two apart.
// Debug only: it waits for the device once.
void requestDepthReadback(Raster *cameraTexture);

void objSetFrameLighting(const ObjFrameLighting *lighting);
void objSetMaterial(const ObjMaterial *material);
void objSetTexture(int32 slot, Raster *raster);
bool32 objBeginAtomic(Atomic *atomic);
void objDrawMesh(InstanceDataHeader *header, InstanceMesh *mesh);
void objEndAtomic(void);

// --- Coral's HDR frame -----------------------------------------------------
//
// The scene is drawn into a floating point target and resolved onto the swap
// chain image at the end of the world: exposure, Coral's tone curve and the
// display encoding. This is the Direct3D 12 pair (hdrBeginScene/hdrEndScene,
// d3d12/rwd3d12.h) with one difference that Vulkan insists on - the target is
// not bound at frame begin but when the game says the scene starts, because the
// frame's first pass is opened by whichever camera begins first.
//
// Between the two calls every draw that targets the window lands in a
// R16G16B16A16_SFLOAT image instead of the swap chain's, and the pass that
// holds it shares the window's own depth attachment. The call after
// hdrEndScene - the HUD, the radar, the fonts, the fade - draws into the swap
// chain image, which the resolve has just written, and is never curved.
struct HdrParams
{
	float exposure;		// the linear multiplier the resolve applies first
	float bloom;		// accepted and unused: no bloom pass on this backend
	int32 toneMap;		// 0 none, 1 ACES, 2 Reinhard (CoralHDR::TONEMAP_*)
	float white;		// the curve's white point
};

// Opens the float target for this frame. False when there is no device or the
// target could not be created, in which case the frame stays on the swap chain
// and the game's shaders must go on writing display values - that is what
// hdrAvailable answers.
bool32 hdrBeginScene(void);
// Closes the scene pass and resolves it onto the swap chain image with the
// numbers above, leaving the window pass to load what the resolve wrote. A
// frame that opened no scene pass resolves nothing.
void hdrEndScene(const HdrParams *params);
// True between the two calls.
bool32 hdrActive(void);
// Whether this backend can run a float frame: a device, a valid swap chain and
// a target that could be made. The game reports this beside its own setting so
// that a shader never writes linear values into an LDR image.
bool32 hdrAvailable(void);
// The frame size changed. The target is rebuilt with the swap chain, so this
// only marks the current one stale.
void hdrResize(void);

// The Neo vehicle pipe: an object pipeline that draws the engine's lit pass with
// the reflection this frame rendered. The game (NeoPipes) owns the pipeline and
// its lifetime, and hands it the camera texture to sample.
ObjPipeline *makeNeoVehiclePipeline(void);
void setNeoReflection(Raster *raster);

}	// namespace vulkan
}	// namespace rw

#endif	// RWVULKAN_H
