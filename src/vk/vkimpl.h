// Private to the Vulkan backend: the device state every file in the backend
// needs, and the few helpers that are easier to share than to copy.
//
// The backend's sources are compiled on every platform the library supports,
// so everything here is behind RW_VULKAN and vulkan.h stays out of a build
// that has no Vulkan to talk to.
#ifndef VKIMPL_H
#define VKIMPL_H

#ifdef RW_VULKAN

#ifdef RW_VULKAN_NO_SDK
#error "RW_VULKAN needs the Vulkan SDK: set VULKAN_SDK to its root, or pass --vulkandir=PATH, and regenerate the project files."
#endif

// The surface this backend presents to belongs to the platform, and the host
// owns the window either way: a plain HWND on Windows - Direct3D 9 only happens
// to be the API that created it - and on X11 a Display and the Window made on
// it. Both reach openDevice through EngineOpenParams, and the one place that
// turns them into a VkSurfaceKHR is createSurface() in vkdevice.cpp.
#ifdef _WIN32
#include <windows.h>
#define VK_USE_PLATFORM_WIN32_KHR
#else
#include <X11/Xlib.h>
#define VK_USE_PLATFORM_XLIB_KHR
#endif
#include <vulkan/vulkan.h>
#ifdef _WIN32
#include <vulkan/vulkan_win32.h>
#else
#include <vulkan/vulkan_xlib.h>
#endif

#include "rwvulkan.h"

namespace rw {
namespace vulkan {

enum { NUM_BUFFERS = 2 };
enum { MAX_SWAPCHAIN_IMAGES = 8 };
enum { VERTEX_RING_SIZE = 4*1024*1024 };
enum { CONST_RING_SIZE = 4*1024*1024 };
// The shadow caster pass builds up to MAX_PASS_VERTICES of the far map plus
// NEAR_MAX_VERTICES of the near one in a single frame - 180k vertices of 36
// bytes, 6.5 MB - and its draws are recorded into the frame's command buffer,
// which is only submitted at present. Sharing the 2 MB per-frame vertex region
// with the world's own draws means the map's offsets are overwritten by the
// scene before the frame is submitted, and the map is then drawn from the
// scene's vertices: a lid thirty metres over the ground that no gather put
// there. The caster pass gets a ring of its own, reset once a frame.
enum { CASTER_RING_SIZE = 12*1024*1024 };
enum { MAX_IM2D_VERTICES = 10000 };
enum { MAX_IM2D_INDICES = 10000 };

// The descriptor sets, one per kind of binding. A cbuffer at register(bN) in
// the shader source lands on set 0 binding N, a texture at register(tN,
// space1) on set 1 binding N, a sampler at register(sN, space2) on set 2
// binding N. The spaces are what keep the three from colliding, and they are
// the only thing about the shaders the C++ side has to remember.
enum
{
	DESC_SET_PARAMS = 0,	// the frame's constants: binding 0 the draw's block,
	                        // binding 1 the material effect's
	DESC_SET_TEXTURES = 1,	// the draw's texture
	DESC_SET_SAMPLERS = 2,	// one immutable set per sampler state

	NUM_SAMPLER_STATES = 4,	// clamp/wrap x point/linear
	// One set per drawn mesh, so a frame's need is its mesh count, not a taste:
	// the densest views of a rotating sweep ask for more than two thousand, and
	// a frame that runs out stops drawing - which presented as an empty image
	// about a third of the time it happened. Four times the old cap leaves the
	// sweep with headroom; the count is logged per frame so the ceiling is a
	// number and not a guess.
	MAX_DESC_SETS_PER_FRAME = 8192,
};

// The second dynamic block of the parameters set. The stock block at binding 0
// is 704 bytes and carries the whole lit object pass; the material effect puts
// what is only its own in a block of its own at binding 1, because a program
// that reads both - the environment map does - takes two dynamic offsets out
// of one set. The field order here is matfx.hlsl's cbuffer, field for field.
struct MatFXConstants
{
	float texMat[16];	// inverse camera (position zeroed) * normal2texcoord
	float colorClamp[4];	// zero when the light is applied, one when it is not
	float envColor[4];	// the material colour, or the effect's own
	float fxparams[4];	// x coefficient, y disable framebuffer alpha
};
enum { MATFX_CONSTANTS_SIZE = 112 };

// A mapped ring: host-visible memory the CPU writes and the GPU reads through
// one buffer. The frame resets the offset, and the fence for that frame is what
// says the GPU has finished with the previous contents.
struct Ring
{
	VkBuffer buffer;
	VkDeviceMemory memory;
	uint8 *ptr;
	uint64 size;
	uint64 used;
};

struct DeviceState
{
	bool real;
	bool frameOpen;		// a command buffer is recording
	bool passOpen;		// the render pass inside it is open
	bool recorded;		// the command buffer is closed and not yet submitted
	bool submitted;
	bool swapchainValid;
	// Which swap chain this frame is being drawn on. A frame that presents
	// nothing is either a frame that drew nothing or a frame drawn against a
	// target that was replaced underneath it, and the number says which.
	uint32 swapchainGeneration;

	VkInstance instance;
	VkDebugUtilsMessengerEXT messenger;
	VkSurfaceKHR surface;
	VkPhysicalDevice phys;
	VkDevice dev;
	uint32 queueFamily;
	VkQueue queue;
	uint32 apiVersion;

	VkSwapchainKHR swapchain;
	uint32 imageCount;
	VkImage images[MAX_SWAPCHAIN_IMAGES];
	VkImageView views[MAX_SWAPCHAIN_IMAGES];
	VkImageLayout imageLayout[MAX_SWAPCHAIN_IMAGES];
	VkImage depth[MAX_SWAPCHAIN_IMAGES];
	VkDeviceMemory depthMemory[MAX_SWAPCHAIN_IMAGES];
	VkImageView depthViews[MAX_SWAPCHAIN_IMAGES];
	VkFormat depthFormat;
	VkFormat colourFormat;
	VkColorSpaceKHR colourSpace;
	VkPresentModeKHR presentMode;
	VkExtent2D extent;

	VkRenderPass renderPass;	// the window opened for the first time: CLEAR
	// A frame that renders a camera texture has to close the window's pass and
	// reopen it afterwards, and PRESENT_SRC_KHR cannot be reopened: the reopen
	// is a second pass whose colour/depth attachments start where the first
	// left them. Same formats and same subpass as renderPass, so a pipeline
	// built for one is compatible with the other.
	VkRenderPass loadPass;
	// A camera texture's own pass: colour out in SHADER_READ_ONLY_OPTIMAL, so
	// the next draw can sample the reflection in the same command buffer.
	VkRenderPass offscreenPass;
	// Coral's HDR frame: the float scene pass, the same pass reopened after an
	// offscreen camera has closed it, and the resolve onto the swap chain. The
	// scene pass differs from the window's in its colour format only
	// (R16G16B16A16_SFLOAT), which is enough that a pipeline built for one is
	// not compatible with the other: every pipeline cache keeps a second entry
	// for these two.
	VkRenderPass scenePass;
	VkRenderPass sceneLoadPass;
	VkRenderPass resolvePass;
	uint32 passGeneration;	// bumps when the passes above are rebuilt
	VkFramebuffer framebuffers[MAX_SWAPCHAIN_IMAGES];
	VkFramebuffer loadFramebuffers[MAX_SWAPCHAIN_IMAGES];

	// Where the next pass draws. A camera whose raster is a camera texture
	// renders off-screen; every other camera, including the window's, renders
	// into the swap chain image.
	enum { TARGET_WINDOW, TARGET_OFFSCREEN };
	int32 target;
	Raster *targetRaster;	// the camera texture, when target is off-screen
	bool32 windowOpened;	// this swap image has had its clear this frame
	// The pass that is actually open.
	int32 passTarget;
	VkFramebuffer passFramebuffer;
	VkRenderPass passRenderPass;
	VkExtent2D passExtent;
	Raster *passRaster;

	// The previous frame's window depth, for Coral's AO. The copy happens after
	// the frame has been presented, in a submission of its own: the frame's own
	// command buffer never writes an image its draws read, and the copy reads a
	// depth that is finished rather than one being drawn into.
	VkImage depthSnap;
	VkDeviceMemory depthSnapMemory;
	VkImageView depthSnapView;
	VkExtent2D depthSnapExtent;
	VkImageLayout depthSnapLayout;
	// Which swap images have had a depth pass yet: the snapshot can only copy a
	// depth that exists.
	bool32 depthValid[MAX_SWAPCHAIN_IMAGES];
	bool32 depthSnapReady;
	// The copy's own fence. Its command buffer is allocated per copy from the
	// upload pool, so the only thing that has to be remembered is whether the
	// previous copy is still running.
	VkFence snapFence;
	VkCommandBuffer snapCmd;
	bool32 snapPending;

	VkCommandPool pool;
	VkCommandBuffer cmd[NUM_BUFFERS];
	VkFence inFlight[NUM_BUFFERS];
	VkSemaphore imageAvailable[NUM_BUFFERS];
	VkSemaphore renderFinished[MAX_SWAPCHAIN_IMAGES];

	uint32 frame;		// which in-flight slot is being recorded
	uint32 imageIndex;	// which swap chain image it is

	// The clear the frame asked for before the render pass began. Vulkan
	// clears through the pass's loadOp when the pass has not started, and
	// through vkCmdClearAttachments when it has, so the value has to survive
	// until either happens.
	bool haveClearColour;
	float clearColour[4];
	bool clearDepth;

	// Texture uploads are recorded on their own command buffer and executed
	// with a fence instead of a wait, so a TXD streaming in does not stall a
	// frame.
	VkCommandPool uploadPool;
	VkCommandBuffer uploadCmd;
	bool uploadOpen;
	bool uploadPending;	// submitted, and the fence has not been waited for
	VkFence uploadFence;
	// The staging buffers of the batch that just finished, remembered as plain
	// handles: the batch outlives the call that recorded it.
	VkBuffer pendingStaging[256];
	VkDeviceMemory pendingStagingMemory[256];
	uint32 pendingStagingCount;

	// Immediate mode.
	VkDescriptorSetLayout setLayouts[3];
	VkPipelineLayout pipeLayout;
	VkPipeline im2dPipe;
	VkPipeline im2dPipeAdd;
	VkRenderPass im2dPass;	// the pass the pipeline was built for
	VkShaderModule im2dVS;
	VkShaderModule im2dPS;
	VkImage whiteImage;
	VkDeviceMemory whiteMemory;
	VkSampler samplers[NUM_SAMPLER_STATES];
	VkDescriptorPool staticPool;	// the frame parameters and the four samplers
	VkDescriptorPool framePool[2];	// one per in-flight frame: a set a recorded
	                                // command buffer references must not be reset
	VkDescriptorSet paramsSet;
	VkDescriptorSet samplerSets[NUM_SAMPLER_STATES];

	Ring vertexRing;
	Ring constRing;
	// The shadow caster pass's own vertices, kept out of the frame's world ring
	// for the reason in the CASTER_RING_SIZE comment.
	Ring casterRing;
	bool32 casterVertexPass;
	uint64 casterRingOverflows;

	uint64 objDrawCalls;

	// Per-frame resource pressure, reset by beginFrame and printed with the
	// frame counter. Two intermittent defects - a ped's animation dropping out
	// and the radar's tiles vanishing - are consistent with a frame that ran out
	// of something late in its draw list, so the numbers that would say so are
	// kept rather than guessed at.
	// Window passes opened, against framesPresented: a frame that opened none
	// presents an image nobody wrote, which is a flat frame with no other trace.
	uint64 windowPasses;
	// Draw calls already recorded when this frame began, and the number of
	// windows passes that cleared the image after a draw had gone into it.
	// A frame whose clear lands after its scene draws is a flat frame that
	// *had* a pass, which is the other branch from "opened no pass".
	uint64 drawsAtFrameStart;
	// The swap-chain image the frame draws into, kept for the grab: a grab
	// that copies an image by position rather than by what the frame wrote
	// hands back a frame nobody drew, about once in a hundred.
	uint32 frameImage;
	// The image the window pass actually drew into, and how many command
	// buffers were submitted for the frame and for the grab: a grab that reads
	// an image the pass never drew is a pass opened before this frame acquired.
	uint32 passImage;
	uint64 frameSubmits;
	uint64 copySubmits;

	// --- Coral's HDR frame ------------------------------------------------
	// The scene colour is one image per in-flight slot, not one image: two
	// frames can be in flight, and a single image would be written by the frame
	// that is recording while the other frame's resolve still reads it. The
	// depth is *not* duplicated - the scene pass shares the window's per-swap-
	// image depth (vk.depth[imageIndex]), because the AO snapshot copy and the
	// 2D that follows the resolve both read the window's depth and would find a
	// private scene depth empty.
	VkImage sceneImage[NUM_BUFFERS];
	VkDeviceMemory sceneMemory[NUM_BUFFERS];
	VkImageView sceneView[NUM_BUFFERS];
	// The scene framebuffer pairs a slot's colour with one swap image's depth,
	// so there is one per pair; the resolve framebuffer is the swap image's
	// colour alone and its pass has no depth attachment at all.
	VkFramebuffer sceneFramebuffers[NUM_BUFFERS][MAX_SWAPCHAIN_IMAGES];
	VkFramebuffer resolveFramebuffers[MAX_SWAPCHAIN_IMAGES];
	VkExtent2D sceneExtent;
	uint32 sceneGeneration;	// the swap chain generation the images were made for
	bool32 sceneReady;	// the images exist and match sceneExtent
	bool32 sceneOpen;	// between hdrBeginScene and hdrEndScene
	bool32 sceneOpened;	// the scene pass has been opened this frame
	bool32 sceneBroken;	// a target could not be made: do not try again
	bool32 passScene;	// the open pass is a scene pass
	uint32 hdrFrames;	// frames that opened a scene target
	uint32 hdrResolves;	// frames that resolved one
	VkPipeline resolvePipeline;
	VkShaderModule resolveVS;
	VkShaderModule resolvePS;
	// Meshes drawn this frame with an albedo view and without one. A frame
	// whose world went black but kept one magenta quad lost the textured
	// path, and these two say whether the raster or its view was missing.
	uint64 texturedMeshes;
	uint64 untexturedMeshes;
	// Albedo rasters that had no view this frame, and how many of them have
	// been named: "the view is nil" has three causes with three different
	// fixes, so the first three say which one a flat frame hit.
	uint32 albedoNilThisFrame;
	uint32 albedoNilNamed;
	uint64 clearsAfterDraw;
	bool32 windowPassThisFrame;
	uint64 passesAtFrameStart;
	uint64 framesWithoutPass;
	uint32 textureSetsThisFrame;
	uint32 textureSetFailures;
	uint32 vertexRingResets;
	uint32 constRingResets;

	// When beginFrame started this frame, in nowMs()'s own milliseconds; zero
	// when no frame is running. The tick a platform counts in (QPC on Windows,
	// CLOCK_MONOTONIC here) stays inside nowMs, so nothing else has to know.
	double frameStart;
};

extern DeviceState vk;

// The backend's log: stdout plus vulkan-device.txt next to the executable,
// because the window owns stdout on this platform.
void logLine(const char *fmt, ...);

// The four render states the immediate-mode pipeline actually reads.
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

// Frame handling: beginFrame acquires an image and opens the command buffer;
// present closes the pass and the buffer, submits it and presents; flushGpu
// submits and waits but leaves the frame to be presented; discardFrame gives a
// half-recorded frame up, which is only safe when the swap chain goes too.
void beginFrame(void);
void present(uint32 flags);
void flushGpu(void);
void discardFrame(void);
void updateTargetSize(void);
void onDeviceLost(int32 result);

// The render pass for the swap chain image, opened on the first command that
// touches it. Every entry below that records a draw calls ensurePassOpen.
void ensurePassOpen(void);
void closePass(void);

// The window's depth, for a screen-space pass that reads it (Coral's AO). The
// pass that is open has to close first: a depth image cannot be an attachment
// and a sample in the same render pass. The caller reads windowDepthView()
// between these two calls and the depth goes back to an attachment after.
bool32 beginWindowDepthRead(void);
void endWindowDepthRead(void);
VkHandle windowDepthView(void);
// Copies the window's depth into the snapshot the shaded pass samples. Called
// after the world, before the 2D: the HUD writes near depth and would occlude
// everything it covers.
void captureDepthSnapshot(void);
VkHandle depthSnapshotView(void);

// Copies the image that was rendered into tightly packed BGRA rows (top-down),
// submitting first. This is what a camera raster lock reads.
bool32 grabBackBuffer(uint8 *dst, int32 width, int32 height);

// Image helpers shared with the raster and immediate-mode files.
bool32 createImage(uint32 width, uint32 height, VkFormat format, uint32 levels,
                   VkImageUsageFlags usage, VkImage *image, VkDeviceMemory *memory);
VkImageView createView(VkImage image, VkFormat format, uint32 levels,
                       VkImageViewType type, VkImageAspectFlags aspect);
uint32 findMemoryType(uint32 typeBits, VkMemoryPropertyFlags props);
void transitionImage(VkCommandBuffer cmd, VkImage image, VkImageLayout from,
                     VkImageLayout to);
VkFormat depthFormatFor(void);
int32 aspectFor(VkFormat format);

// Uploads texels into a level of an image through a staging buffer. Recorded on
// the upload batch.
bool32 uploadTexture(RasterExt *ext, int32 level, const void *data, uint32 size);
bool32 beginUploads(void);
void flushUploads(void);
void waitForUploads(void);

// Immediate mode.
bool32 im2dOpen(void);
void im2dClose(void);
void im2dDraw(PrimitiveType primType, const void *vertices, int32 numVertices,
              const uint16 *indices, int32 numIndices);
void im2dNewFrame(void);

// Im3D shares the object vertex layout and its own pipeline; it arrives with
// the object pass.
bool32 objOpen(void);
void objClose(void);
void im3dTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags);
void im3dRenderPrimitive(PrimitiveType primType);
void im3dRenderIndexedPrimitive(PrimitiveType primType, void *indices, int32 numIndices);
void im3dEnd(void);

// Which object program a pipeline draws with: the flat one Im3D uses, the
// engine's lit one, the material effect's environment map, and Neo's rendered
// reflection. They differ by program only - the vertex layout, the descriptor
// sets and the state cache are the same - which is why one cache key serves all
// four.
enum ObjProgram
{
	PROGRAM_OBJ = 0,
	PROGRAM_STOCK,
	PROGRAM_MATFX,
	PROGRAM_NEO,
	NUM_OBJ_PROGRAMS
};

// The two halves of an object draw, shared with vkmatfx.cpp: the per-atomic
// block that every mesh in it reuses, and the per-mesh bind. `effects` is the
// material effect's block and may be nil, `env` its second texture.
void stockBeginAtomic(Atomic *atomic, const RawMatrix *world,
                      const float *combined, Camera *cam);
bool32 stockBindMesh(Material *m, Raster *texture, Raster *env,
                     const MatFXConstants *effects, uint32 topology,
                     ObjProgram program);

// Builds the pipelines an object program reaches in the states a frame actually
// draws with, so the first frame that needs one does not compile it mid-frame.
void objWarmPipelines(ObjProgram program);

// A block of the vertex ring, 16-byte aligned, for a draw whose vertices the
// CPU built rather than instanced (the skinned mesh does this). The buffer is
// `vk.vertexRing`.
uint64 vertexRingUpload(const void *data, uint64 bytes);

// The engine's blend factor as Vulkan's. Shared by the object pass and the 2D
// path, because a factor that answers differently in two places is a picture
// that cannot be reasoned about.
VkBlendFactor blendFactor(uint32 rw);

// The material effect's shader modules, created by vkmatfx.cpp when the driver
// opens and read here when a pipeline for PROGRAM_MATFX is built. Either may be
// nil, which means the effect has no program yet.
void matfxProgram(VkShaderModule *vs, VkShaderModule *ps);

// The Neo vehicle program's shader modules, created with the object pass. The
// program samples a camera texture the game renders each frame; the raster it
// samples is set by the game (`rw::vulkan::setNeoReflection`) and may be nil,
// in which case the reflection is multiplied away.
void neoProgram(VkShaderModule *vs, VkShaderModule *ps);

// The second dynamic block for the Neo program: the camera position and the
// three numbers of the reflection's Fresnel and highlight.
struct NeoConstants
{
	float eyePos[4];
	float reflProps[4];	// x fresnel, y specularity, z power, w unused
	// The ring block is the material effect's 112 bytes; the pad keeps the copy
	// in stockBindMesh the same size as the block it writes into.
	float pad[20];
};
static_assert(sizeof(NeoConstants) == MATFX_CONSTANTS_SIZE,
              "the Neo block must fill the material effect's ring slot");

// A descriptor set for one draw's textures, written into the frame's pool. Nil
// when the pool is exhausted. Both images are put into the read layout here if
// they are not already, which is what keeps a texture that arrived mid-frame
// sampleable; `env` is the material effect's second image and may be nil.
VkDescriptorSet textureSetFor(Raster *tex, Raster *env);

// The sampler the state cache asks for: point/linear x clamp/wrap.
VkDescriptorSet samplerSetForState(void);

// A block of the frame's constant ring, 256-byte aligned as a dynamic offset
// requires. The block is the caller's to fill.
uint32 vkAllocConstants(uint32 size, uint8 **cpu);

// A block of the same ring for the draw's material-effect parameters, zeroed:
// a draw that is not an effect binds the descriptor too, because the set layout
// carries the binding whether or not the program reads it.
uint32 vkAllocMatFXConstants(MatFXConstants **block);

}	// namespace vulkan
}	// namespace rw

#endif	// RW_VULKAN

#endif	// VKIMPL_H
