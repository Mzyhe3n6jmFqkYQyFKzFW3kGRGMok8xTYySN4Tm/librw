// The Vulkan device: instance, adapter, device, surface, swap chain and the
// fence loop that presents a frame.
//
// The shape of a frame is the one Vulkan insists on, and it is not the Direct3D
// 12 shape even where the two look alike. A swap chain image belongs to the
// driver; it is acquired, rendered into through a render pass whose attachment
// carries the layout the image must be in when the frame is presented, and
// given back by a present that waits on a semaphore. Clearing is therefore not
// a command but a property of the pass: the pass is opened on the first command
// that touches the image, with the clear the camera asked for, and a second
// clear later in the same frame goes through vkCmdClearAttachments.
//
// Everything the log says - adapter, API version, surface format, present mode
// - is read back from the driver rather than assumed, because a backend that
// presents nothing has to say why.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <assert.h>

#include "../rwbase.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"

#include "rwvulkan.h"

#ifdef RW_VULKAN

#include "vkimpl.h"

namespace rw {
namespace vulkan {

DeviceState vk;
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
uint64 drawCalls;
uint64 drawnTriangles;
// Window passes opened, against framesPresented: a frame that opened none
// presents an image nobody wrote, which is a flat frame with no other trace.
uint64 windowPasses;

// The mode list the game's resolution menu reads. Vulkan has no exclusive mode,
// so every entry is a window size and the swap chain follows the window; the
// list exists because a list of one placeholder is a game that cannot be asked
// to run at anything but the size its window happened to be.
enum { MAX_VIDEO_MODES = 128 };
struct VideoModeEntry
{
	int32 width, height;
	uint32 flags;
};
static VideoModeEntry videoModes[MAX_VIDEO_MODES];
static int32 numVideoModes;
static int32 currentVideoMode;

static VkDebugUtilsMessengerEXT messenger;
static FILE *logFile;

// One place for the backend's log. The window owns stdout on this platform, so
// the interesting lines also go to a file next to the executable.
void
logLine(const char *fmt, ...)
{
	char buf[1024];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	printf("vulkan: %s", buf);
	if(logFile){
		fprintf(logFile, "%s", buf);
		fflush(logFile);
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
	stateCache.textureAddressU = 1;	// Texture::WRAP, which is what D3D9 starts at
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

// --- validation ----------------------------------------------------------

static VKAPI_ATTR VkBool32 VKAPI_CALL
debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
              VkDebugUtilsMessageTypeFlagsEXT,
              const VkDebugUtilsMessengerCallbackDataEXT *data, void *)
{
	if(severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT){
		validationErrors++;
		logLine("validation error: %s\n", data->pMessage);
	}else if(severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT){
		validationWarnings++;
		logLine("validation warning: %s\n", data->pMessage);
	}
	return VK_FALSE;
}

static bool32
validationRequested(void)
{
#ifdef _DEBUG
	const char *e = getenv("REVC_VULKAN_DEBUG");
	return e == nil || e[0] != '0';
#else
	const char *e = getenv("REVC_VULKAN_DEBUG");
	return e && e[0] != '0' && e[0] != '\0';
#endif
}

static bool32
layerAvailable(const char *name)
{
	uint32 count = 0;
	if(vkEnumerateInstanceLayerProperties(&count, nil) != VK_SUCCESS)
		return 0;
	VkLayerProperties *props = (VkLayerProperties*)malloc(sizeof(VkLayerProperties)*count);
	if(props == nil)
		return 0;
	vkEnumerateInstanceLayerProperties(&count, props);
	bool32 found = 0;
	for(uint32 i = 0; i < count; i++)
		if(strcmp(props[i].layerName, name) == 0)
			found = 1;
	free(props);
	return found;
}

// --- memory and images ---------------------------------------------------

uint32
findMemoryType(uint32 typeBits, VkMemoryPropertyFlags props)
{
	VkPhysicalDeviceMemoryProperties mem;
	vkGetPhysicalDeviceMemoryProperties(vk.phys, &mem);
	for(uint32 i = 0; i < mem.memoryTypeCount; i++)
		if((typeBits & (1u << i)) &&
		   (mem.memoryTypes[i].propertyFlags & props) == props)
			return i;
	return 0xFFFFFFFF;
}

int32
aspectFor(VkFormat format)
{
	switch(format){
	case VK_FORMAT_D16_UNORM:
	case VK_FORMAT_D32_SFLOAT:
		return VK_IMAGE_ASPECT_DEPTH_BIT;
	case VK_FORMAT_D24_UNORM_S8_UINT:
	case VK_FORMAT_D32_SFLOAT_S8_UINT:
		return VK_IMAGE_ASPECT_DEPTH_BIT|VK_IMAGE_ASPECT_STENCIL_BIT;
	}
	return VK_IMAGE_ASPECT_COLOR_BIT;
}

VkFormat
depthFormatFor(void)
{
	VkFormat wanted[3] = {
		VK_FORMAT_D32_SFLOAT,
		VK_FORMAT_D24_UNORM_S8_UINT,
		VK_FORMAT_D16_UNORM
	};
	for(int i = 0; i < 3; i++){
		VkFormatProperties props;
		vkGetPhysicalDeviceFormatProperties(vk.phys, wanted[i], &props);
		if(props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
			return wanted[i];
	}
	return VK_FORMAT_UNDEFINED;
}

bool32
createImage(uint32 width, uint32 height, VkFormat format, uint32 levels,
            VkImageUsageFlags usage, VkImage *image, VkDeviceMemory *memory)
{
	VkImageCreateInfo info;
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	info.imageType = VK_IMAGE_TYPE_2D;
	info.format = format;
	info.extent.width = width;
	info.extent.height = height;
	info.extent.depth = 1;
	info.mipLevels = levels;
	info.arrayLayers = 1;
	info.samples = VK_SAMPLE_COUNT_1_BIT;
	info.tiling = VK_IMAGE_TILING_OPTIMAL;
	info.usage = usage;
	info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

	if(vkCreateImage(vk.dev, &info, nil, image) != VK_SUCCESS){
		logLine("vkCreateImage %ux%u format %d failed\n", width, height, (int)format);
		return 0;
	}

	VkMemoryRequirements req;
	vkGetImageMemoryRequirements(vk.dev, *image, &req);
	VkMemoryAllocateInfo alloc;
	memset(&alloc, 0, sizeof(alloc));
	alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	alloc.allocationSize = req.size;
	uint32 type = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	if(type == 0xFFFFFFFF)
		type = findMemoryType(req.memoryTypeBits, 0);
	alloc.memoryTypeIndex = type;
	if(vkAllocateMemory(vk.dev, &alloc, nil, memory) != VK_SUCCESS){
		logLine("vkAllocateMemory for an image failed\n");
		vkDestroyImage(vk.dev, *image, nil);
		*image = VK_NULL_HANDLE;
		return 0;
	}
	vkBindImageMemory(vk.dev, *image, *memory, 0);
	return 1;
}

VkImageView
createView(VkImage image, VkFormat format, uint32 levels,
           VkImageViewType type, VkImageAspectFlags aspect)
{
	VkImageViewCreateInfo info;
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	info.image = image;
	info.viewType = type;
	info.format = format;
	info.subresourceRange.aspectMask = aspect;
	info.subresourceRange.baseMipLevel = 0;
	info.subresourceRange.levelCount = levels;
	info.subresourceRange.baseArrayLayer = 0;
	info.subresourceRange.layerCount = 1;
	VkImageView view = VK_NULL_HANDLE;
	if(vkCreateImageView(vk.dev, &info, nil, &view) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	return view;
}

void
transitionImage(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to)
{
	VkImageMemoryBarrier b;
	memset(&b, 0, sizeof(b));
	b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.oldLayout = from;
	b.newLayout = to;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = image;
	b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	b.subresourceRange.baseMipLevel = 0;
	b.subresourceRange.levelCount = 1;
	b.subresourceRange.baseArrayLayer = 0;
	b.subresourceRange.layerCount = 1;
	b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|
	                  VK_ACCESS_TRANSFER_WRITE_BIT|
	                  VK_ACCESS_SHADER_READ_BIT;
	b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|
	                  VK_ACCESS_TRANSFER_READ_BIT|
	                  VK_ACCESS_TRANSFER_WRITE_BIT|
	                  VK_ACCESS_SHADER_READ_BIT;
	vkCmdPipelineBarrier(cmd,
		VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT|
		VK_PIPELINE_STAGE_TRANSFER_BIT|
		VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT|
		VK_PIPELINE_STAGE_TRANSFER_BIT|
		VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		0, 0, nil, 0, nil, 1, &b);
}

// --- swap chain ----------------------------------------------------------

static void
destroySwapchain(void)
{
	if(vk.dev == nil)
		return;
	for(uint32 i = 0; i < vk.imageCount; i++){
		if(vk.framebuffers[i])
			vkDestroyFramebuffer(vk.dev, vk.framebuffers[i], nil);
		vk.framebuffers[i] = VK_NULL_HANDLE;
		if(vk.loadFramebuffers[i])
			vkDestroyFramebuffer(vk.dev, vk.loadFramebuffers[i], nil);
		vk.loadFramebuffers[i] = VK_NULL_HANDLE;
		if(vk.depthViews[i])
			vkDestroyImageView(vk.dev, vk.depthViews[i], nil);
		vk.depthViews[i] = VK_NULL_HANDLE;
		if(vk.depth[i])
			vkDestroyImage(vk.dev, vk.depth[i], nil);
		vk.depth[i] = VK_NULL_HANDLE;
		if(vk.depthMemory[i])
			vkFreeMemory(vk.dev, vk.depthMemory[i], nil);
		vk.depthMemory[i] = VK_NULL_HANDLE;
		if(vk.views[i])
			vkDestroyImageView(vk.dev, vk.views[i], nil);
		vk.views[i] = VK_NULL_HANDLE;
		vk.images[i] = VK_NULL_HANDLE;
		vk.imageLayout[i] = VK_IMAGE_LAYOUT_UNDEFINED;
	}
	vk.imageCount = 0;
	if(vk.renderPass){
		vkDestroyRenderPass(vk.dev, vk.renderPass, nil);
		vk.renderPass = VK_NULL_HANDLE;
	}
	if(vk.loadPass){
		vkDestroyRenderPass(vk.dev, vk.loadPass, nil);
		vk.loadPass = VK_NULL_HANDLE;
	}
	if(vk.offscreenPass){
		vkDestroyRenderPass(vk.dev, vk.offscreenPass, nil);
		vk.offscreenPass = VK_NULL_HANDLE;
	}
	if(vk.depthSnapView){
		vkDestroyImageView(vk.dev, vk.depthSnapView, nil);
		vk.depthSnapView = VK_NULL_HANDLE;
	}
	if(vk.depthSnap){
		vkDestroyImage(vk.dev, vk.depthSnap, nil);
		vk.depthSnap = VK_NULL_HANDLE;
	}
	if(vk.depthSnapMemory){
		vkFreeMemory(vk.dev, vk.depthSnapMemory, nil);
		vk.depthSnapMemory = VK_NULL_HANDLE;
	}
	if(vk.swapchain){
		vkDestroySwapchainKHR(vk.dev, vk.swapchain, nil);
		vk.swapchain = VK_NULL_HANDLE;
	}
	vk.swapchainValid = false;
}

static VkSurfaceFormatKHR
pickSurfaceFormat(void)
{
	uint32 count = 0;
	vkGetPhysicalDeviceSurfaceFormatsKHR(vk.phys, vk.surface, &count, nil);
	if(count == 0)
		return VkSurfaceFormatKHR{ VK_FORMAT_UNDEFINED, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
	VkSurfaceFormatKHR *formats = (VkSurfaceFormatKHR*)malloc(sizeof(VkSurfaceFormatKHR)*count);
	vkGetPhysicalDeviceSurfaceFormatsKHR(vk.phys, vk.surface, &count, formats);

	VkSurfaceFormatKHR chosen = formats[0];
	bool32 found = 0;
	// The Direct3D 12 path presents B8G8R8A8_UNORM, and the frame's numbers are
	// compared against Direct3D 9 through it: an UNORM surface keeps a clear
	// value a clear value. The sRGB variant is the fallback, not the first
	// choice, because it would re-encode every colour the game writes.
	for(uint32 i = 0; i < count; i++){
		if(formats[i].format == VK_FORMAT_B8G8R8A8_UNORM){
			chosen = formats[i];
			found = 1;
			if(formats[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
				break;
		}
	}
	if(!found)
		for(uint32 i = 0; i < count; i++)
			if(formats[i].format == VK_FORMAT_R8G8B8A8_UNORM){
				chosen = formats[i];
				found = 1;
				break;
			}
	free(formats);
	return chosen;
}

static VkPresentModeKHR
pickPresentMode(void)
{
	uint32 count = 0;
	vkGetPhysicalDeviceSurfacePresentModesKHR(vk.phys, vk.surface, &count, nil);
	if(count == 0)
		return VK_PRESENT_MODE_FIFO_KHR;
	VkPresentModeKHR *modes = (VkPresentModeKHR*)malloc(sizeof(VkPresentModeKHR)*count);
	vkGetPhysicalDeviceSurfacePresentModesKHR(vk.phys, vk.surface, &count, modes);
	// FIFO is the one mode every implementation must support, and a game that
	// presents a frame per tick wants the vsync it implies. MAILBOX is taken
	// only when it is offered, because tearing is a worse first impression
	// than a frame of latency.
	VkPresentModeKHR chosen = VK_PRESENT_MODE_FIFO_KHR;
	for(uint32 i = 0; i < count; i++)
		if(modes[i] == VK_PRESENT_MODE_FIFO_KHR)
			chosen = VK_PRESENT_MODE_FIFO_KHR;
	free(modes);
	return chosen;
}

// The three passes. They differ only in what they do to the attachments at the
// edges, so they are made from one description:
//
//   clear      the window's first pass of a frame: both attachments cleared
//   load       the window reopened after a reflection: both attachments kept
//   offscreen  a camera texture's pass: cleared, colour out sampleable
//
// All three carry the same colour and depth format and the same subpass, which
// is what makes a pipeline built for one usable in the other two - the reason
// the off-screen image has to take the swap chain's colour format at all.
static bool32
makeRenderPass(bool32 loadWindow, bool32 offscreen, VkRenderPass *out)
{
	VkAttachmentDescription attachments[2];
	memset(attachments, 0, sizeof(attachments));

	attachments[0].format = vk.colourFormat;
	attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
	attachments[0].loadOp = loadWindow ? VK_ATTACHMENT_LOAD_OP_LOAD
	                                   : VK_ATTACHMENT_LOAD_OP_CLEAR;
	attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	// PRESENT_SRC_KHR is what present expects, but it cannot be an attachment's
	// initial layout in a pass that is reopened: an off-screen camera closes the
	// window's pass and opens it again after the reflection. So the window's
	// passes end in the colour-attachment layout and present records the one
	// barrier to PRESENT_SRC_KHR at the end of the frame.
	attachments[0].initialLayout = loadWindow ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
	                                          : VK_IMAGE_LAYOUT_UNDEFINED;
	attachments[0].finalLayout = offscreen ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
	                                       : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

	attachments[1].format = vk.depthFormat;
	attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
	attachments[1].loadOp = loadWindow ? VK_ATTACHMENT_LOAD_OP_LOAD
	                                   : VK_ATTACHMENT_LOAD_OP_CLEAR;
	// Depth is stored in every pass, because both of its readers come after the
	// pass that wrote it: the offscreen depth is the sun shadow map the shaded
	// pass samples, and the window's depth is what the AO snapshot copies at the
	// end of the frame. DONT_CARE would leave the image undefined the moment the
	// pass ends, and a sampler that reads undefined depth reads zeros - a caster
	// at the near plane covering the whole map, which unlights every surface.
	attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	attachments[1].stencilLoadOp = loadWindow ? VK_ATTACHMENT_LOAD_OP_LOAD
	                                          : VK_ATTACHMENT_LOAD_OP_CLEAR;
	attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	attachments[1].initialLayout = loadWindow
		? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
		: VK_IMAGE_LAYOUT_UNDEFINED;
	attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

	VkAttachmentReference colourRef;
	colourRef.attachment = 0;
	colourRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	VkAttachmentReference depthRef;
	depthRef.attachment = 1;
	depthRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

	VkSubpassDescription subpass;
	memset(&subpass, 0, sizeof(subpass));
	subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
	subpass.colorAttachmentCount = 1;
	subpass.pColorAttachments = &colourRef;
	subpass.pDepthStencilAttachment = &depthRef;

	VkSubpassDependency deps[2];
	memset(deps, 0, sizeof(deps));
	deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
	deps[0].dstSubpass = 0;
	// The opening dependency reads a fragment stage too, so that an image that
	// was sampled after an earlier pass is fully handed over.
	deps[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT|
	                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT|
	                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
	deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT|
	                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
	deps[0].srcAccessMask = VK_ACCESS_MEMORY_READ_BIT;
	deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT|
	                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|
	                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	// The closing dependency hands the colour to the fragment stage rather than
	// to the bottom of the pipe: the reflection is sampled by the very next
	// draw in this command buffer. For the window's passes the fragment stage
	// simply never reads it, and the cost of saying so is nothing.
	deps[1].srcSubpass = 0;
	deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
	deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
	deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
	deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

	VkRenderPassCreateInfo info;
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
	info.attachmentCount = 2;
	info.pAttachments = attachments;
	info.subpassCount = 1;
	info.pSubpasses = &subpass;
	info.dependencyCount = 2;
	info.pDependencies = deps;

	if(vkCreateRenderPass(vk.dev, &info, nil, out) != VK_SUCCESS){
		logLine("vkCreateRenderPass failed (%s)\n",
		        offscreen ? "offscreen" : loadWindow ? "reopen" : "window");
		*out = VK_NULL_HANDLE;
		return 0;
	}
	return 1;
}

static bool32
createRenderPasses(void)
{
	if(!makeRenderPass(0, 0, &vk.renderPass))
		return 0;
	if(!makeRenderPass(1, 0, &vk.loadPass))
		return 0;
	if(!makeRenderPass(0, 1, &vk.offscreenPass))
		return 0;
	// Every camera texture's framebuffer was made for the pass objects above;
	// they are rebuilt the next time one is used.
	vk.passGeneration++;
	return 1;
}

static bool32
createSwapchain(void)
{
	VkSurfaceCapabilitiesKHR caps;
	if(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vk.phys, vk.surface, &caps) != VK_SUCCESS)
		return 0;

	VkSurfaceFormatKHR format = pickSurfaceFormat();
	vk.colourFormat = format.format;
	vk.colourSpace = format.colorSpace;
	vk.presentMode = pickPresentMode();

	VkExtent2D extent = caps.currentExtent;
	if(extent.width == 0xFFFFFFFF || extent.height == 0xFFFFFFFF){
		// The surface does not know: the window's own size is the extent, clamped
		// to what the surface allows.
		extent.width = vk.extent.width;
		extent.height = vk.extent.height;
		if(extent.width < caps.minImageExtent.width) extent.width = caps.minImageExtent.width;
		if(extent.width > caps.maxImageExtent.width) extent.width = caps.maxImageExtent.width;
		if(extent.height < caps.minImageExtent.height) extent.height = caps.minImageExtent.height;
		if(extent.height > caps.maxImageExtent.height) extent.height = caps.maxImageExtent.height;
	}
	if(extent.width == 0 || extent.height == 0)
		return 0;	// minimised: nothing to present, and not an error

	uint32 wanted = caps.minImageCount + 1;
	if(wanted > caps.maxImageCount && caps.maxImageCount > 0)
		wanted = caps.maxImageCount;
	if(wanted > MAX_SWAPCHAIN_IMAGES)
		wanted = MAX_SWAPCHAIN_IMAGES;

	VkCompositeAlphaFlagBitsKHR alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
	if(!(caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR))
		alpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;

	VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
	// The screenshot path reads the presented image back.
	if(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
		usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	else
		logLine("the surface cannot be a transfer source: screenshots are off\n");

	VkSwapchainCreateInfoKHR info;
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
	info.surface = vk.surface;
	info.minImageCount = wanted;
	info.imageFormat = vk.colourFormat;
	info.imageColorSpace = vk.colourSpace;
	info.imageExtent = extent;
	info.imageArrayLayers = 1;
	info.imageUsage = usage;
	info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
	info.preTransform = caps.currentTransform;
	info.compositeAlpha = alpha;
	info.presentMode = vk.presentMode;
	info.clipped = VK_TRUE;
	info.oldSwapchain = VK_NULL_HANDLE;

	VkSwapchainKHR swapchain;
	VkResult r = vkCreateSwapchainKHR(vk.dev, &info, nil, &swapchain);
	if(r != VK_SUCCESS){
		logLine("vkCreateSwapchainKHR failed: %d\n", (int)r);
		return 0;
	}
	vk.swapchain = swapchain;
	vk.extent = extent;

	r = vkGetSwapchainImagesKHR(vk.dev, vk.swapchain, &vk.imageCount, nil);
	if(r != VK_SUCCESS || vk.imageCount == 0 || vk.imageCount > MAX_SWAPCHAIN_IMAGES){
		logLine("vkGetSwapchainImagesKHR returned %u images\n", vk.imageCount);
		return 0;
	}
	vkGetSwapchainImagesKHR(vk.dev, vk.swapchain, &vk.imageCount, vk.images);

	for(uint32 i = 0; i < vk.imageCount; i++){
		vk.imageLayout[i] = VK_IMAGE_LAYOUT_UNDEFINED;
		vk.views[i] = createView(vk.images[i], vk.colourFormat, 1,
		                         VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT);
		if(vk.views[i] == VK_NULL_HANDLE){
			logLine("swap chain image %u has no view\n", i);
			return 0;
		}
		VkFormat depth = depthFormatFor();
		if(depth == VK_FORMAT_UNDEFINED)
			return 0;
		vk.depthFormat = depth;
		if(!createImage(extent.width, extent.height, vk.depthFormat, 1,
		                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT|
		                VK_IMAGE_USAGE_SAMPLED_BIT|
		                VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
		                &vk.depth[i], &vk.depthMemory[i]))
			return 0;
		vk.depthViews[i] = createView(vk.depth[i], vk.depthFormat, 1,
		                              VK_IMAGE_VIEW_TYPE_2D, aspectFor(vk.depthFormat));
		if(vk.depthViews[i] == VK_NULL_HANDLE)
			return 0;
	}

	if(!createRenderPasses())
		return 0;

	for(uint32 i = 0; i < vk.imageCount; i++){
		VkImageView attachments[2] = { vk.views[i], vk.depthViews[i] };
		VkFramebufferCreateInfo fb;
		memset(&fb, 0, sizeof(fb));
		fb.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
		fb.renderPass = vk.renderPass;
		fb.attachmentCount = 2;
		fb.pAttachments = attachments;
		fb.width = extent.width;
		fb.height = extent.height;
		fb.layers = 1;
		if(vkCreateFramebuffer(vk.dev, &fb, nil, &vk.framebuffers[i]) != VK_SUCCESS){
			logLine("vkCreateFramebuffer %u failed\n", i);
			return 0;
		}
		// The same attachments, reopened over what the first pass wrote.
		fb.renderPass = vk.loadPass;
		if(vkCreateFramebuffer(vk.dev, &fb, nil, &vk.loadFramebuffers[i]) != VK_SUCCESS){
			logLine("vkCreateFramebuffer %u (reopen) failed\n", i);
			return 0;
		}
	}

	// The AO snapshot: same size as the window's depth, one copy behind.
	if(!createImage(extent.width, extent.height, vk.depthFormat, 1,
	                VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_SAMPLED_BIT,
	                &vk.depthSnap, &vk.depthSnapMemory))
		return 0;
	vk.depthSnapView = createView(vk.depthSnap, vk.depthFormat, 1,
	                              VK_IMAGE_VIEW_TYPE_2D,
	                              (VkImageAspectFlags)aspectFor(vk.depthFormat));
	if(vk.depthSnapView == VK_NULL_HANDLE)
		return 0;
	vk.depthSnapExtent = extent;
	vk.depthSnapLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	vk.depthSnapReady = 0;

	// The per-image semaphores are tied to the images, not to the in-flight
	// slots, and the count can change when the swap chain is recreated.
	for(uint32 i = 0; i < vk.imageCount; i++)
		if(vk.renderFinished[i] == VK_NULL_HANDLE){
			VkSemaphoreCreateInfo si;
			memset(&si, 0, sizeof(si));
			si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
			vkCreateSemaphore(vk.dev, &si, nil, &vk.renderFinished[i]);
		}

	deviceInfo.surfaceFormat = vk.colourFormat;
	deviceInfo.surfaceColourSpace = vk.colourSpace;
	deviceInfo.presentMode = vk.presentMode;
	deviceInfo.imageCount = vk.imageCount;
	deviceInfo.width = (int32)extent.width;
	deviceInfo.height = (int32)extent.height;

	logLine("swap chain %ux%u, %u images, format %d colour space %d present %d (generation %u)\n",
	        extent.width, extent.height, vk.imageCount,
	        (int)vk.colourFormat, (int)vk.colourSpace, (int)vk.presentMode,
	        vk.swapchainGeneration + 1);
	vk.swapchainGeneration++;
	vk.swapchainValid = true;
	return 1;
}

void
updateTargetSize(void)
{
	if(!vk.real)
		return;

	// A swap chain that present marked out of date must still be recreated here:
	// returning early on `!swapchainValid` left a resized window drawing 1920 into
	// a 640 swap chain and nothing ever asked again - the guard refused the shot,
	// which is how it was found.
	//
	// What the camera renders into is the truth about the size the frame wants;
	// the window's client area is the fallback before a camera exists.
	int32 w = vk.extent.width, h = vk.extent.height;
	Camera *cam = (Camera*)engine->currentCamera;
	if(cam && cam->frameBuffer && cam->frameBuffer->width > 0 &&
	   cam->frameBuffer->height > 0 && cam->frameBuffer->type == Raster::CAMERA){
		w = cam->frameBuffer->width;
		h = cam->frameBuffer->height;
	}else{
		HWND hwnd = (HWND)deviceInfo.window;
		RECT r;
		if(hwnd && GetClientRect(hwnd, &r)){
			if(r.right - r.left > 0 && r.bottom - r.top > 0){
				w = r.right - r.left;
				h = r.bottom - r.top;
			}
		}
	}
	if(w <= 0 || h <= 0)
		return;

	VkSurfaceCapabilitiesKHR caps;
	if(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vk.phys, vk.surface, &caps) != VK_SUCCESS)
		return;

	// What the swap chain is, against what the frame wants. The surface's own
	// currentExtent is the window's size, not the swap chain's: comparing the
	// frame against that reported "nothing to do" while a 640x480 swap chain sat
	// in a 2560x1440 window, and the front end showed the top-left corner of its
	// frame magnified instead of the menu. The extent is only a clamp.
	int32 haveW = (int32)vk.extent.width;
	int32 haveH = (int32)vk.extent.height;
	if(caps.currentExtent.width != 0xFFFFFFFF){
		if(w > (int32)caps.currentExtent.width)
			w = (int32)caps.currentExtent.width;
		if(h > (int32)caps.currentExtent.height)
			h = (int32)caps.currentExtent.height;
	}
	if(w == haveW && h == haveH && vk.swapchainValid)
		return;

	logLine("resize %dx%d -> %dx%d\n", (int32)vk.extent.width, (int32)vk.extent.height, w, h);

	// The images the GPU is still reading have to finish before they go, and a
	// frame that is half recorded belongs to the swap chain being destroyed.
	if(vk.frameOpen || vk.recorded)
		discardFrame();
	vkDeviceWaitIdle(vk.dev);
	destroySwapchain();
	vk.extent.width = (uint32)w;
	vk.extent.height = (uint32)h;
	if(!createSwapchain()){
		logLine("the swap chain could not be recreated at %dx%d\n", w, h);
		deviceInfo.real = 0;
		vk.real = false;
	}
}

void
onDeviceLost(int32 result)
{
	logLine("device lost: %d at frame %llu size %dx%d\n", result,
	        (unsigned long long)framesPresented, (int32)vk.extent.width,
	        (int32)vk.extent.height);
	fflush(logFile);
	deviceInfo.real = 0;
	vk.real = false;
	vk.swapchainValid = false;
}

// --- frame loop ----------------------------------------------------------

static void
beginFrameFor(void)
{
	if(!vk.real || !vk.swapchainValid)
		return;
	if(vk.frameOpen)
		return;

	flushUploads();
	updateTargetSize();
	if(!vk.swapchainValid)
		return;

	VkFence fence = vk.inFlight[vk.frame];
	if(vkWaitForFences(vk.dev, 1, &fence, VK_TRUE, 8000ull*1000*1000) != VK_SUCCESS){
		onDeviceLost(VK_TIMEOUT);
		return;
	}
	fenceWaits++;
	vkResetFences(vk.dev, 1, &fence);

	uint32 index = 0;
	VkResult r = vkAcquireNextImageKHR(vk.dev, vk.swapchain, 8000ull*1000*1000,
	                                   vk.imageAvailable[vk.frame], VK_NULL_HANDLE, &index);
	if(r == VK_ERROR_OUT_OF_DATE_KHR){
		// A resize or a display change happened between frames. The semaphore
		// may or may not have been signalled, so the next acquire gets a fresh
		// one after the recreation below.
		logLine("acquire: out of date, recreating the swap chain\n");
		vkDeviceWaitIdle(vk.dev);
		destroySwapchain();
		if(!createSwapchain()){
			onDeviceLost((int32)r);
			return;
		}
		r = vkAcquireNextImageKHR(vk.dev, vk.swapchain, 8000ull*1000*1000,
		                          vk.imageAvailable[vk.frame], VK_NULL_HANDLE, &index);
	}
	if(r == VK_TIMEOUT){
		logLine("acquire timed out: no image came back in 8s\n");
		onDeviceLost((int32)r);
		return;
	}
	if(r == VK_SUBOPTIMAL_KHR){
		// Presenting still works; the size is stale and the next frame fixes it.
		vk.swapchainValid = true;
	}else if(r != VK_SUCCESS){
		onDeviceLost((int32)r);
		return;
	}

	vk.imageIndex = index < MAX_SWAPCHAIN_IMAGES ? index : 0;
	vk.frameImage = vk.imageIndex;

	VkCommandBuffer cmd = vk.cmd[vk.frame];
	vkResetCommandBuffer(cmd, 0);
	VkCommandBufferBeginInfo begin;
	memset(&begin, 0, sizeof(begin));
	begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	if(vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS){
		onDeviceLost(-1);
		return;
	}

	vk.imageLayout[vk.imageIndex] = VK_IMAGE_LAYOUT_UNDEFINED;

	vk.haveClearColour = false;
	vk.clearDepth = false;
	vk.passOpen = false;
	vk.frameOpen = true;
	vk.recorded = false;
	vk.submitted = false;

	// A new image: its first pass of the frame clears it, and the camera the
	// engine begins first decides where that pass draws.
	vk.windowOpened = false;
	vk.windowPassThisFrame = 0;
	vk.drawsAtFrameStart = drawCalls;
	vk.passesAtFrameStart = vk.windowPasses;
	vk.target = DeviceState::TARGET_WINDOW;
	vk.targetRaster = nil;
	vk.passTarget = DeviceState::TARGET_WINDOW;
	vk.passRaster = nil;
	vk.passFramebuffer = VK_NULL_HANDLE;
	vk.passRenderPass = VK_NULL_HANDLE;
	vk.passExtent = vk.extent;

	vk.textureSetsThisFrame = 0;
	vk.texturedMeshes = 0;
	vk.untexturedMeshes = 0;
	vk.albedoNilThisFrame = 0;
	vk.albedoNilNamed = 0;
	vk.textureSetFailures = 0;
	vk.vertexRingResets = 0;
	vk.constRingResets = 0;

	im2dNewFrame();
}

void
beginFrame(void)
{
	if(!vk.real)
		return;
	beginFrameFor();
	LARGE_INTEGER c;
	QueryPerformanceCounter(&c);
	vk.frameStart = c;
}

// A camera texture's framebuffer and depth attachment, made on first use and
// rebuilt when the render passes have been rebuilt under it. Vulkan's
// compatibility rule is what lets the object and 2D pipelines, built for the
// window's pass, draw into this one: same attachment formats, same subpass.
static bool32
ensureOffscreenTarget(Raster *raster)
{
	RasterExt *ext = getRasterExt(raster);
	if(ext == nil || ext->view == VK_NULL_HANDLE || ext->width <= 0 || ext->height <= 0)
		return 0;
	if(ext->framebuffer && ext->passGeneration == vk.passGeneration)
		return 1;

	// The old framebuffer may be in a submitted frame.
	if(vk.real)
		vkDeviceWaitIdle(vk.dev);
	if(ext->framebuffer){
		vkDestroyFramebuffer(vk.dev, (VkFramebuffer)ext->framebuffer, nil);
		ext->framebuffer = VK_NULL_HANDLE;
	}
	if(ext->depthView){
		vkDestroyImageView(vk.dev, (VkImageView)ext->depthView, nil);
		ext->depthView = VK_NULL_HANDLE;
	}
	if(ext->depthImage){
		vkDestroyImage(vk.dev, (VkImage)ext->depthImage, nil);
		ext->depthImage = VK_NULL_HANDLE;
	}
	if(ext->depthMemory){
		vkFreeMemory(vk.dev, (VkDeviceMemory)ext->depthMemory, nil);
		ext->depthMemory = VK_NULL_HANDLE;
	}

	// The depth attachment is also the sun shadow map when this camera is
	// CoralShadow's light camera: the pass writes depth, and the lit pass
	// samples it as a depth texture, so the image is a sampled one too.
	if(!createImage((uint32)ext->width, (uint32)ext->height, vk.depthFormat, 1,
	                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT|
	                VK_IMAGE_USAGE_SAMPLED_BIT,
	                (VkImage*)&ext->depthImage, (VkDeviceMemory*)&ext->depthMemory))
		return 0;
	ext->depthView = (VkHandle)createView((VkImage)ext->depthImage, vk.depthFormat, 1,
	                                      VK_IMAGE_VIEW_TYPE_2D,
	                                      (VkImageAspectFlags)aspectFor(vk.depthFormat));
	if(ext->depthView == VK_NULL_HANDLE)
		return 0;

	VkImageView attachments[2] = { (VkImageView)ext->view, (VkImageView)ext->depthView };
	VkFramebufferCreateInfo fb;
	memset(&fb, 0, sizeof(fb));
	fb.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
	fb.renderPass = vk.offscreenPass;
	fb.attachmentCount = 2;
	fb.pAttachments = attachments;
	fb.width = (uint32)ext->width;
	fb.height = (uint32)ext->height;
	fb.layers = 1;
	if(vkCreateFramebuffer(vk.dev, &fb, nil, (VkFramebuffer*)&ext->framebuffer) != VK_SUCCESS){
		logLine("a camera texture %dx%d has no framebuffer\n", ext->width, ext->height);
		ext->framebuffer = VK_NULL_HANDLE;
		return 0;
	}
	ext->passGeneration = vk.passGeneration;
	// A fresh image is in UNDEFINED; the pass's first use transitions it.
	ext->layout = VK_IMAGE_LAYOUT_UNDEFINED;
	ext->depthLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	return 1;
}

// Point the next pass at a camera's target. A change of target closes the open
// pass first, which is what hands the window's image back to the frame: the
// reflection camera's pass must never be left open while the window draws, and
// the window's pass must never be re-entered with the reflection's framebuffer.
static void
selectTarget(Camera *cam)
{
	Raster *fb = cam ? cam->frameBuffer : nil;
	bool32 offscreen = fb != nil && fb->type == Raster::CAMERATEXTURE &&
	                   getRasterExt(fb) != nil &&
	                   getRasterExt(fb)->image != VK_NULL_HANDLE;
	int32 kind = offscreen ? DeviceState::TARGET_OFFSCREEN
	                       : DeviceState::TARGET_WINDOW;
	if(vk.passOpen && (vk.passTarget != kind ||
	                   (offscreen && vk.passRaster != fb)))
		closePass();
	vk.target = kind;
	vk.targetRaster = offscreen ? fb : nil;
}

// Which camera the device is drawing for, from the engine's point of view.
// beginUpdate and clearCamera both call this; showRaster asserts that the
// window's camera is the one left selected when the frame is presented.
void
ensurePassOpen(void)
{
	if(!vk.frameOpen || vk.passOpen)
		return;

	VkRenderPass pass;
	VkFramebuffer framebuffer;
	VkExtent2D extent;
	Raster *raster = nil;

	if(vk.target == DeviceState::TARGET_OFFSCREEN &&
	   vk.targetRaster && ensureOffscreenTarget(vk.targetRaster)){
		RasterExt *ext = getRasterExt(vk.targetRaster);
		pass = vk.offscreenPass;
		framebuffer = (VkFramebuffer)ext->framebuffer;
		extent.width = (uint32)ext->width;
		extent.height = (uint32)ext->height;
		raster = vk.targetRaster;
	}else{
		// The window: cleared the first time this image is drawn to, and
		// loaded over what is already there when the reflection has closed it.
		if(vk.target == DeviceState::TARGET_OFFSCREEN)
			logLine("a camera texture has no framebuffer; its pass fell back to the window\n");
		bool32 first = !vk.windowOpened;
		pass = first ? vk.renderPass : vk.loadPass;
		framebuffer = first ? vk.framebuffers[vk.imageIndex]
		                    : vk.loadFramebuffers[vk.imageIndex];
		extent = vk.extent;
		vk.windowOpened = true;
	}

	VkClearValue clears[2];
	memset(clears, 0, sizeof(clears));
	if(vk.haveClearColour){
		clears[0].color.float32[0] = vk.clearColour[0];
		clears[0].color.float32[1] = vk.clearColour[1];
		clears[0].color.float32[2] = vk.clearColour[2];
		clears[0].color.float32[3] = vk.clearColour[3];
	}
	clears[1].depthStencil.depth = 1.0f;
	clears[1].depthStencil.stencil = 0;

	if(framebuffer == VK_NULL_HANDLE)
		return;

	VkRenderPassBeginInfo info;
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
	info.renderPass = pass;
	info.framebuffer = framebuffer;
	info.renderArea.offset.x = 0;
	info.renderArea.offset.y = 0;
	info.renderArea.extent = extent;
	info.clearValueCount = 2;
	info.pClearValues = clears;
	vkCmdBeginRenderPass(vk.cmd[vk.frame], &info, VK_SUBPASS_CONTENTS_INLINE);

	VkViewport vp;
	vp.x = 0.0f;
	vp.y = 0.0f;
	vp.width = (float)extent.width;
	vp.height = (float)extent.height;
	vp.minDepth = 0.0f;
	vp.maxDepth = 1.0f;
	vkCmdSetViewport(vk.cmd[vk.frame], 0, 1, &vp);
	VkRect2D sc;
	sc.offset.x = 0;
	sc.offset.y = 0;
	sc.extent = extent;
	vkCmdSetScissor(vk.cmd[vk.frame], 0, 1, &sc);

	vk.passOpen = true;
	// Audit row 13: a frame that opens no pass presents an image nobody wrote.
	// One counter per window pass, against framesPresented, says whether a flat
	// frame was a pass that never opened or a frame written and then cleared.
	// The window pass is the one with no raster: that is the only test that does
	// not depend on which of the two window render passes this frame uses.
	if(raster == nil){
		vk.windowPasses++;
		vk.passImage = vk.imageIndex;
		vk.windowPassThisFrame = 1;
		// The window pass that clears is the first one of the frame. Clearing
		// the image after the scene has already drawn into it - a reopen that
		// clears instead of loading - wipes the frame, and its grab is flat with
		// a healthy means and spread. One counter says whether that ever happens.
		if(pass == vk.renderPass && drawCalls > vk.drawsAtFrameStart){
			vk.clearsAfterDraw++;
			logLine("clear after draws: frame %llu gen %u image %u draws this "
			        "frame %llu\n", (unsigned long long)framesPresented,
			        vk.swapchainGeneration, vk.imageIndex,
			        (unsigned long long)(drawCalls - vk.drawsAtFrameStart));
		}
	}
	if(pass == vk.renderPass || pass == vk.loadPass)
		vk.depthValid[vk.imageIndex] = 1;
	vk.passTarget = vk.target;
	vk.passFramebuffer = framebuffer;
	vk.passRenderPass = pass;
	vk.passExtent = extent;
	vk.passRaster = raster;
	if(raster == nil)
		vk.imageLayout[vk.imageIndex] = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	vk.haveClearColour = false;
	vk.clearDepth = false;
}

// --- reading the window's depth ------------------------------------------

static bool32 windowDepthRead;

bool32
beginWindowDepthRead(void)
{
	if(!vk.real || !vk.frameOpen || vk.imageIndex >= vk.imageCount)
		return 0;
	// The depth is an attachment of the open pass until that pass ends; a
	// sample while it is both is the one thing this cannot do.
	closePass();
	VkImageMemoryBarrier b;
	memset(&b, 0, sizeof(b));
	b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = vk.depth[vk.imageIndex];
	b.subresourceRange.aspectMask = (VkImageAspectFlags)aspectFor(vk.depthFormat);
	b.subresourceRange.baseMipLevel = 0;
	b.subresourceRange.levelCount = 1;
	b.subresourceRange.baseArrayLayer = 0;
	b.subresourceRange.layerCount = 1;
	b.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	vkCmdPipelineBarrier(vk.cmd[vk.frame],
	                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nil, 0, nil, 1, &b);
	windowDepthRead = 1;
	return 1;
}

void
endWindowDepthRead(void)
{
	if(!windowDepthRead)
		return;
	windowDepthRead = 0;
	if(!vk.frameOpen || vk.imageIndex >= vk.imageCount)
		return;
	// Back to an attachment: the frame reopens its pass over what it drew and
	// the next frame clears the depth anyway.
	VkImageMemoryBarrier b;
	memset(&b, 0, sizeof(b));
	b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	b.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = vk.depth[vk.imageIndex];
	b.subresourceRange.aspectMask = (VkImageAspectFlags)aspectFor(vk.depthFormat);
	b.subresourceRange.baseMipLevel = 0;
	b.subresourceRange.levelCount = 1;
	b.subresourceRange.baseArrayLayer = 0;
	b.subresourceRange.layerCount = 1;
	b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
	b.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT|
	                  VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
	vkCmdPipelineBarrier(vk.cmd[vk.frame],
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
	                     0, 0, nil, 0, nil, 1, &b);
}

// A depth readback the bridge asked for, done after the frame is presented so
// it never touches the frame's own command buffer.
static Raster *pendingDepthReadback;

// The same for the probe's own texture coordinates: the point of a cross is
// comparing two images at two coordinates, so the readback has to be told which
// ones. One query is in flight at a time; a run that asks twice in a frame gets
// the second, and the log says which.
static Raster *pendingDepthSamples;
static float pendingSampleUv[8];
static int32 pendingSampleCount;
static char pendingSampleTag[16];
// And the whole attachment, as a file: five texels say what a few values are,
// the picture says what the map *is*.
static Raster *pendingDepthImage;
static char pendingDepthImagePath[512];

void
requestDepthImage(Raster *cameraTexture, const char *path)
{
	if(cameraTexture == nil || path == nil)
		return;
	pendingDepthImage = cameraTexture;
	snprintf(pendingDepthImagePath, sizeof(pendingDepthImagePath), "%s", path);
}

void
requestDepthReadback(Raster *cameraTexture)
{
	if(cameraTexture)
		pendingDepthReadback = cameraTexture;
}

void
requestDepthSamples(Raster *cameraTexture, const float *uvs, int32 count,
                    const char *tag)
{
	if(cameraTexture == nil || uvs == nil || count <= 0){
		logLine("coral shadow depth request (%s) dropped: %s\n",
		        tag ? tag : "?",
		        cameraTexture == nil ? "no raster" : "no coordinates");
		return;
	}
	if(count > 4)
		count = 4;
	pendingDepthSamples = cameraTexture;
	pendingSampleCount = count;
	for(int i = 0; i < count*2; i++)
		pendingSampleUv[i] = uvs[i];
	snprintf(pendingSampleTag, sizeof(pendingSampleTag), "%s", tag ? tag : "?");
	logLine("coral shadow depth request (%s) for raster %p, %d uv, ext %d\n",
	        pendingSampleTag, (void*)cameraTexture, (int)count,
	        getRasterExt(cameraTexture) != nil ? 1 : 0);
}

// Copies `count` depth texels to host memory and hands them back as floats. The
// single place a depth image is read, so the four-texel probe and the
// coordinate-query probe cannot disagree about a layout or a barrier. False
// leaves `why` saying what stopped it: a readback that silently does nothing is
// how the last two sessions measured a colour copy and called it the shader's
// texture.
static bool32
copyDepthTexels(Raster *raster, const uint32 *xs, const uint32 *ys, uint32 count,
                float *out, const char **why)
{
	if(!vk.real || raster == nil){
		*why = "no raster";
		return 0;
	}
	RasterExt *ext = getRasterExt(raster);
	if(ext == nil || ext->depthImage == VK_NULL_HANDLE){
		*why = "this camera texture has no depth image";
		return 0;
	}
	if(ext->depthLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL){
		*why = "the pass has not finished with the depth image";
		return 0;
	}
	uint32 w = (uint32)ext->width, h = (uint32)ext->height;
	if(w < 1 || h < 1){
		*why = "the depth image is empty";
		return 0;
	}
	const uint64 bytes = (uint64)count*4u;

	VkBuffer staging;
	VkDeviceMemory memory;
	VkBufferCreateInfo buf;
	memset(&buf, 0, sizeof(buf));
	buf.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	buf.size = bytes;
	buf.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	buf.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	if(vkCreateBuffer(vk.dev, &buf, nil, &staging) != VK_SUCCESS){
		*why = "no staging buffer";
		return 0;
	}
	VkMemoryRequirements req;
	vkGetBufferMemoryRequirements(vk.dev, staging, &req);
	VkMemoryAllocateInfo alloc;
	memset(&alloc, 0, sizeof(alloc));
	alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	alloc.allocationSize = req.size;
	uint32 type = findMemoryType(req.memoryTypeBits,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	alloc.memoryTypeIndex = type;
	if(type == 0xFFFFFFFF || vkAllocateMemory(vk.dev, &alloc, nil, &memory) != VK_SUCCESS){
		vkDestroyBuffer(vk.dev, staging, nil);
		*why = "no host-visible memory";
		return 0;
	}
	vkBindBufferMemory(vk.dev, staging, memory, 0);

	VkCommandBufferAllocateInfo cba;
	memset(&cba, 0, sizeof(cba));
	cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	cba.commandPool = vk.uploadPool;
	cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cba.commandBufferCount = 1;
	VkCommandBuffer cmd;
	if(vkAllocateCommandBuffers(vk.dev, &cba, &cmd) != VK_SUCCESS){
		vkDestroyBuffer(vk.dev, staging, nil);
		vkFreeMemory(vk.dev, memory, nil);
		*why = "no command buffer";
		return 0;
	}
	VkCommandBufferBeginInfo begin;
	memset(&begin, 0, sizeof(begin));
	begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(cmd, &begin);
	VkImageMemoryBarrier b;
	memset(&b, 0, sizeof(b));
	b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = (VkImage)ext->depthImage;
	b.subresourceRange.aspectMask = (VkImageAspectFlags)aspectFor(vk.depthFormat);
	b.subresourceRange.levelCount = 1;
	b.subresourceRange.layerCount = 1;
	b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
	b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nil, 0, nil, 1, &b);
	VkBufferImageCopy regions[4];
	memset(regions, 0, sizeof(regions));
	for(uint32 i = 0; i < count; i++){
		regions[i].bufferOffset = (VkDeviceSize)(i*4);
		regions[i].imageSubresource.aspectMask = (VkImageAspectFlags)aspectFor(vk.depthFormat);
		regions[i].imageSubresource.layerCount = 1;
		regions[i].imageOffset = { (int32)xs[i], (int32)ys[i], 0 };
		regions[i].imageExtent = { 1, 1, 1 };
	}
	vkCmdCopyImageToBuffer(cmd, (VkImage)ext->depthImage,
	                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging, count, regions);
	b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nil, 0, nil, 1, &b);
	vkEndCommandBuffer(cmd);
	VkSubmitInfo submit;
	memset(&submit, 0, sizeof(submit));
	submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers = &cmd;
	if(vkQueueSubmit(vk.queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS){
		vkQueueWaitIdle(vk.queue);
		void *mapped = nil;
		if(vkMapMemory(vk.dev, memory, 0, bytes, 0, &mapped) == VK_SUCCESS){
			memcpy(out, mapped, (size_t)bytes);
			vkUnmapMemory(vk.dev, memory);
		}else
			*why = "the copy could not be mapped";
	}else
		*why = "the copy was not submitted";
	vkFreeCommandBuffers(vk.dev, vk.uploadPool, 1, &cmd);
	vkDestroyBuffer(vk.dev, staging, nil);
	vkFreeMemory(vk.dev, memory, nil);
	return *why == nil ? 1 : 0;
}

// The whole depth attachment, written as a 16-bit PGM. The probe's colour image
// and this one are two resources holding "the map"; when they disagree, a few
// texels are not enough to say which is the picture and which is the copy, so
// the image the shader samples can be looked at the way the colour one can.
static void
runDepthImage(void)
{
	Raster *raster = pendingDepthImage;
	pendingDepthImage = nil;
	if(!vk.real || raster == nil)
		return;
	RasterExt *ext = getRasterExt(raster);
	if(ext == nil || ext->depthImage == VK_NULL_HANDLE || ext->depthLayout !=
	   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL){
		logLine("coral shadow depth image declined: %s\n",
		        ext == nil ? "no device record" :
		        ext->depthImage == VK_NULL_HANDLE ? "no depth image" :
		        "the pass has not finished with it");
		return;
	}
	uint32 w = (uint32)ext->width, h = (uint32)ext->height;
	const uint64 bytes = (uint64)w*h*4u;

	VkBuffer staging;
	VkDeviceMemory memory;
	VkBufferCreateInfo buf;
	memset(&buf, 0, sizeof(buf));
	buf.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	buf.size = bytes;
	buf.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	buf.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	if(vkCreateBuffer(vk.dev, &buf, nil, &staging) != VK_SUCCESS){
		logLine("coral shadow depth image declined: no staging buffer\n");
		return;
	}
	VkMemoryRequirements req;
	vkGetBufferMemoryRequirements(vk.dev, staging, &req);
	VkMemoryAllocateInfo alloc;
	memset(&alloc, 0, sizeof(alloc));
	alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	alloc.allocationSize = req.size;
	uint32 type = findMemoryType(req.memoryTypeBits,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	alloc.memoryTypeIndex = type;
	if(type == 0xFFFFFFFF || vkAllocateMemory(vk.dev, &alloc, nil, &memory) != VK_SUCCESS){
		vkDestroyBuffer(vk.dev, staging, nil);
		logLine("coral shadow depth image declined: no host-visible memory\n");
		return;
	}
	vkBindBufferMemory(vk.dev, staging, memory, 0);

	VkCommandBufferAllocateInfo cba;
	memset(&cba, 0, sizeof(cba));
	cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	cba.commandPool = vk.uploadPool;
	cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cba.commandBufferCount = 1;
	VkCommandBuffer cmd;
	if(vkAllocateCommandBuffers(vk.dev, &cba, &cmd) != VK_SUCCESS){
		vkDestroyBuffer(vk.dev, staging, nil);
		vkFreeMemory(vk.dev, memory, nil);
		return;
	}
	VkCommandBufferBeginInfo begin;
	memset(&begin, 0, sizeof(begin));
	begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(cmd, &begin);
	VkImageMemoryBarrier b;
	memset(&b, 0, sizeof(b));
	b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = (VkImage)ext->depthImage;
	b.subresourceRange.aspectMask = (VkImageAspectFlags)aspectFor(vk.depthFormat);
	b.subresourceRange.levelCount = 1;
	b.subresourceRange.layerCount = 1;
	b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
	b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nil, 0, nil, 1, &b);
	VkBufferImageCopy region;
	memset(&region, 0, sizeof(region));
	region.imageSubresource.aspectMask = (VkImageAspectFlags)aspectFor(vk.depthFormat);
	region.imageSubresource.layerCount = 1;
	region.imageExtent = { w, h, 1 };
	vkCmdCopyImageToBuffer(cmd, (VkImage)ext->depthImage,
	                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging, 1, &region);
	b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nil, 0, nil, 1, &b);
	vkEndCommandBuffer(cmd);
	VkSubmitInfo submit;
	memset(&submit, 0, sizeof(submit));
	submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers = &cmd;
	if(vkQueueSubmit(vk.queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS){
		vkQueueWaitIdle(vk.queue);
		void *mapped = nil;
		if(vkMapMemory(vk.dev, memory, 0, bytes, 0, &mapped) == VK_SUCCESS){
			const float *depth = (const float*)mapped;
			FILE *f = fopen(pendingDepthImagePath, "wb");
			if(f){
				fprintf(f, "P5\n%u %u\n65535\n", w, h);
				float lo = 1.0f, hi = 0.0f;
				double sum = 0.0;
				for(uint64 i = 0; i < (uint64)w*h; i++){
					float v = depth[i];
					if(v < lo) lo = v;
					if(v > hi) hi = v;
					sum += v;
					uint32 q = (uint32)(v*65535.0f + 0.5f);
					if(q > 65535u) q = 65535u;
					uint8 be[2] = { (uint8)(q >> 8), (uint8)(q & 0xFF) };
					fwrite(be, 1, 2, f);
				}
				fclose(f);
				logLine("coral shadow depth image %ux%u written to %s: stored "
				        "%.3f..%.3f mean %.3f\n", w, h, pendingDepthImagePath,
				        lo, hi, sum/(double)((uint64)w*h));
			}else
				logLine("coral shadow depth image: cannot write %s\n",
				        pendingDepthImagePath);
			vkUnmapMemory(vk.dev, memory);
		}
	}
	vkFreeCommandBuffers(vk.dev, vk.uploadPool, 1, &cmd);
	vkDestroyBuffer(vk.dev, staging, nil);
	vkFreeMemory(vk.dev, memory, nil);
}

// The four texels, the clear value, and the deepest a caster could be: enough to
// say whether the attachment holds geometry at all.
static void
runDepthReadback(void)
{
	Raster *raster = pendingDepthReadback;
	pendingDepthReadback = nil;
	if(!vk.real || raster == nil)
		return;
	RasterExt *ext = getRasterExt(raster);
	if(ext == nil)
		return;
	uint32 w = (uint32)ext->width, h = (uint32)ext->height;
	if(w < 4 || h < 4)
		return;
	// Quarter, half, three quarters along each axis: the centre of the map and
	// three points around it, so a map that is half empty is visible as such.
	uint32 xs[4] = { w/4, 3*w/4, w/2, w/4 };
	uint32 ys[4] = { h/4, h/4, h/2, 3*h/4 };
	float v[4] = { -1.0f, -1.0f, -1.0f, -1.0f };
	const char *why = nil;
	if(copyDepthTexels(raster, xs, ys, 4, v, &why))
		logLine("shadow depth readback %ux%u from the GPU: (q, q) %.3f, "
		        "(3q, q) %.3f, (q/2, q/2) %.3f, (q, 3q) %.3f | clear is 1.000, "
		        "near is 0.000\n", w, h, v[0], v[1], v[2], v[3]);
	else
		logLine("shadow depth readback declined: %s\n", why ? why : "?");
}

// The probe's own coordinates, in the image the shader samples. A cross reads
// the colour copy of each map; this says whether the depth attachment the shaded
// pass samples holds the same surface at the same coordinate.
static void
runDepthSamples(void)
{
	Raster *raster = pendingDepthSamples;
	pendingDepthSamples = nil;
	int32 count = pendingSampleCount;
	if(!vk.real || raster == nil || count <= 0)
		return;
	RasterExt *ext = getRasterExt(raster);
	if(ext == nil){
		logLine("coral shadow depth in the sampled image (%s) declined: the "
		        "raster has no device record\n", pendingSampleTag);
		return;
	}
	uint32 w = (uint32)ext->width, h = (uint32)ext->height;
	float uv[8];
	for(int32 i = 0; i < count*2; i++)
		uv[i] = pendingSampleUv[i];
	uint32 xs[4], ys[4];
	char where[8][16];
	for(int32 i = 0; i < count; i++){
		float u = uv[i*2], v = uv[i*2+1];
		bool inside = u >= 0.0f && u < 1.0f && v >= 0.0f && v < 1.0f;
		xs[i] = inside ? (uint32)(u*(float)w) : 0;
		ys[i] = inside ? (uint32)(v*(float)h) : 0;
		snprintf(where[i], sizeof(where[i]), "%s", inside ? "" : "outside-box");
	}
	float depth[4] = { -1.0f, -1.0f, -1.0f, -1.0f };
	const char *why = nil;
	if(copyDepthTexels(raster, xs, ys, (uint32)count, depth, &why)){
		if(count >= 2)
			logLine("coral shadow depth in the sampled image (%s %ux%u): at "
			        "uv %.4f %.4f -> %.4f%s | at uv %.4f %.4f -> %.4f%s\n",
			        pendingSampleTag, w, h, uv[0], uv[1], depth[0], where[0],
			        uv[2], uv[3], depth[1], where[1]);
		else
			logLine("coral shadow depth in the sampled image (%s %ux%u): at uv "
			        "%.4f %.4f -> %.4f%s\n", pendingSampleTag, w, h, uv[0], uv[1],
			        depth[0], where[0]);
	}else
		logLine("coral shadow depth in the sampled image (%s) declined: %s\n",
		        pendingSampleTag, why ? why : "?");
}

void
captureDepthSnapshot(void)
{
	if(!vk.real || vk.imageIndex >= vk.imageCount ||
	   vk.depthSnap == VK_NULL_HANDLE || !vk.depthValid[vk.imageIndex])
		return;
	// Two copies writing one image from two submissions is a race with nothing
	// to order them, so the previous copy has to be finished first. It had a
	// whole frame to finish, so this wait is the cheap kind.
	if(vk.snapPending){
		VkResult r = vkWaitForFences(vk.dev, 1, &vk.snapFence, VK_TRUE,
		                             2000ull*1000*1000);
		fenceWaits++;
		if(r == VK_TIMEOUT){
			logLine("the AO snapshot copy did not finish in 2s: treating the device as lost\n");
			onDeviceLost((int32)r);
			return;
		}
		vk.snapPending = false;
	}
	if(vk.depthSnapView == VK_NULL_HANDLE || vk.snapFence == VK_NULL_HANDLE)
		return;

	// One command buffer, reused: the fence above guarantees the previous
	// submission that used it has finished. Allocated from the upload pool for
	// the same reason the upload batch is: the frame's own buffer has been
	// submitted and belongs to the GPU.
	if(vk.snapCmd == VK_NULL_HANDLE){
		VkCommandBufferAllocateInfo cba;
		memset(&cba, 0, sizeof(cba));
		cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		cba.commandPool = vk.uploadPool;
		cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		cba.commandBufferCount = 1;
		if(vkAllocateCommandBuffers(vk.dev, &cba, &vk.snapCmd) != VK_SUCCESS){
			vk.snapCmd = VK_NULL_HANDLE;
			return;
		}
	}
	VkCommandBuffer cmd = vk.snapCmd;
	vkResetCommandBuffer(cmd, 0);
	VkCommandBufferBeginInfo begin;
	memset(&begin, 0, sizeof(begin));
	begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	if(vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS)
		return;

	// The window's depth, from the attachment layout the pass left it in, to a
	// transfer source and back: the next frame that draws into this swap image
	// opens its pass with the depth attachment layout.
	VkImageMemoryBarrier b;
	memset(&b, 0, sizeof(b));
	b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = vk.depth[vk.imageIndex];
	b.subresourceRange.aspectMask = (VkImageAspectFlags)aspectFor(vk.depthFormat);
	b.subresourceRange.levelCount = 1;
	b.subresourceRange.layerCount = 1;
	b.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
	                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nil, 0, nil, 1, &b);

	b.oldLayout = vk.depthSnapLayout;
	b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	b.image = vk.depthSnap;
	b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
	b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nil, 0, nil, 1, &b);

	VkImageCopy copy;
	memset(&copy, 0, sizeof(copy));
	copy.srcSubresource.aspectMask = (VkImageAspectFlags)aspectFor(vk.depthFormat);
	copy.srcSubresource.layerCount = 1;
	copy.dstSubresource = copy.srcSubresource;
	copy.extent.width = vk.depthSnapExtent.width;
	copy.extent.height = vk.depthSnapExtent.height;
	copy.extent.depth = 1;
	vkCmdCopyImage(cmd, vk.depth[vk.imageIndex],
	               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vk.depthSnap,
	               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

	b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	b.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	b.image = vk.depth[vk.imageIndex];
	b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	b.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT|
	                  VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
	                     0, 0, nil, 0, nil, 1, &b);

	b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	b.image = vk.depthSnap;
	b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nil, 0, nil, 1, &b);

	if(vkEndCommandBuffer(cmd) != VK_SUCCESS)
		return;
	VkSubmitInfo submit;
	memset(&submit, 0, sizeof(submit));
	submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers = &cmd;
	if(vkResetFences(vk.dev, 1, &vk.snapFence) == VK_SUCCESS &&
	   vkQueueSubmit(vk.queue, 1, &submit, vk.snapFence) == VK_SUCCESS){
		vk.snapPending = true;
		static bool32 said;
		if(!said){
			said = 1;
			logLine("coral ao: the first depth snapshot copy is running (%ux%u)\n",
			        vk.depthSnapExtent.width, vk.depthSnapExtent.height);
		}
	}
	vk.depthSnapLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	vk.depthSnapReady = 1;
}

VkHandle
depthSnapshotView(void)
{
	// Nothing has been copied into it yet, so it is not a frame's depth: the
	// shaded pass binds its 1x1 far-depth instead, and the AO is inert until a
	// capture has run. Sampling an image still in UNDEFINED was the validation
	// error this answers.
	if(vk.depthSnapView == VK_NULL_HANDLE || !vk.depthSnapReady)
		return VK_NULL_HANDLE;
	return (VkHandle)vk.depthSnapView;
}

VkHandle
windowDepthView(void)
{
	if(!vk.real || vk.imageIndex >= vk.imageCount)
		return VK_NULL_HANDLE;
	return (VkHandle)vk.depthViews[vk.imageIndex];
}

void
closePass(void)
{
	if(!vk.frameOpen || !vk.passOpen)
		return;
	vkCmdEndRenderPass(vk.cmd[vk.frame]);
	vk.passOpen = false;
	if(vk.passTarget == DeviceState::TARGET_OFFSCREEN && vk.passRaster){
		// The pass handed its colour out in SHADER_READ_ONLY_OPTIMAL, which is
		// where the reflection is sampled from. Its depth is the sun shadow map
		// when this camera is the light camera, so that too becomes a readable
		// image: the pass ended it in DEPTH_STENCIL_ATTACHMENT_OPTIMAL, and a
		// sample of it needs a barrier of its own.
		RasterExt *ext = getRasterExt(vk.passRaster);
		if(ext){
			ext->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			if(ext->depthImage){
				VkImageMemoryBarrier b;
				memset(&b, 0, sizeof(b));
				b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
				b.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
				b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
				b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				b.image = (VkImage)ext->depthImage;
				b.subresourceRange.aspectMask = (VkImageAspectFlags)aspectFor(vk.depthFormat);
				b.subresourceRange.baseMipLevel = 0;
				b.subresourceRange.levelCount = 1;
				b.subresourceRange.baseArrayLayer = 0;
				b.subresourceRange.layerCount = 1;
				b.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
				b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
				vkCmdPipelineBarrier(vk.cmd[vk.frame],
				                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
				                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
				                     0, 0, nil, 0, nil, 1, &b);
				ext->depthLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			}
		}
	}else{
		// Present needs the swap chain image in PRESENT_SRC_KHR, which cannot be
		// a reopen's initial layout: it is recorded at the end of the frame.
		vk.imageLayout[vk.imageIndex] = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	}
	vk.passRaster = nil;
}

static void
submitFrame(void)
{
	if(!vk.recorded || vk.submitted)
		return;

	// Texture uploads recorded since the last frame go first, on the same
	// queue: the batch carries the barriers that put a newly loaded texture
	// into the layout the frame's draws expect, and queue order is what makes
	// "first" true. This is the same ordering the Direct3D 12 backend gets by
	// executing its upload list before the frame's list.
	flushUploads();

	VkSemaphore wait = vk.imageAvailable[vk.frame];
	VkSemaphore signal = vk.renderFinished[vk.imageIndex];
	VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;

	VkSubmitInfo submit;
	memset(&submit, 0, sizeof(submit));
	submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submit.waitSemaphoreCount = 1;
	submit.pWaitSemaphores = &wait;
	submit.pWaitDstStageMask = &stage;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers = &vk.cmd[vk.frame];
	submit.signalSemaphoreCount = 1;
	submit.pSignalSemaphores = &signal;

	VkResult r = vkQueueSubmit(vk.queue, 1, &submit, vk.inFlight[vk.frame]);
	if(r != VK_SUCCESS){
		onDeviceLost((int32)r);
		return;
	}
	vk.frameSubmits++;
	vk.submitted = true;
}

void
present(uint32 flags)
{
	if(!vk.real)
		return;
	(void)flags;

	closePass();
	if(vk.frameOpen && !vk.recorded){
		// The window's passes end in the colour-attachment layout so that a
		// reflection can close and reopen them; present is the one place that
		// needs PRESENT_SRC_KHR, so the barrier is recorded here, once.
		if(vk.imageIndex < vk.imageCount &&
		   vk.imageLayout[vk.imageIndex] != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR){
			VkImageMemoryBarrier b;
			memset(&b, 0, sizeof(b));
			b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
			b.oldLayout = vk.imageLayout[vk.imageIndex];
			b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
			b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			b.image = vk.images[vk.imageIndex];
			b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
			b.subresourceRange.baseMipLevel = 0;
			b.subresourceRange.levelCount = 1;
			b.subresourceRange.baseArrayLayer = 0;
			b.subresourceRange.layerCount = 1;
			b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
			b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
			vkCmdPipelineBarrier(vk.cmd[vk.frame],
			                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			                     VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
			                     0, 0, nil, 0, nil, 1, &b);
			vk.imageLayout[vk.imageIndex] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
		}
		if(vkEndCommandBuffer(vk.cmd[vk.frame]) != VK_SUCCESS){
			vk.frameOpen = false;
			return;
		}
		vk.recorded = true;
	}

	submitFrame();
	if(!vk.submitted){
		vk.frameOpen = false;
		vk.recorded = false;
		vk.frame = (vk.frame + 1) % NUM_BUFFERS;
		return;
	}

	VkPresentInfoKHR info;
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
	info.waitSemaphoreCount = 1;
	info.pWaitSemaphores = &vk.renderFinished[vk.imageIndex];
	info.swapchainCount = 1;
	info.pSwapchains = &vk.swapchain;
	info.pImageIndices = &vk.imageIndex;

	VkResult r = vkQueuePresentKHR(vk.queue, &info);
	framesPresented++;
	if(!vk.windowPassThisFrame)
		vk.framesWithoutPass++;
	vk.imageLayout[vk.imageIndex] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
	if(r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR){
		// The next frame's acquire recreates it; the frame that just presented
		// is on screen, which is all that one can be asked of it.
		vk.swapchainValid = false;
	}else if(r != VK_SUCCESS){
		onDeviceLost((int32)r);
	}

	if(vk.frameStart.QuadPart){
		LARGE_INTEGER c, f;
		QueryPerformanceCounter(&c);
		QueryPerformanceFrequency(&f);
		lastFrameMs = (double)(c.QuadPart - vk.frameStart.QuadPart)*1000.0/(double)f.QuadPart;
	}

	// Once a second, the numbers a frame carries: how many presented, how long
	// the CPU spent in them, what was drawn, and whether validation has said
	// anything since the start. A backend that renders the wrong thing silently
	// is worse than one that says what it did.
	if(framesPresented % 60 == 1){
		logLine("frame %llu: %.2f ms, %llu draws, %llu triangles, %llu fence waits, validation %llu errors %llu warnings, texture sets %u (failed %u), ring resets %u/%u\n",
		        (unsigned long long)framesPresented, lastFrameMs,
		        (unsigned long long)drawCalls, (unsigned long long)drawnTriangles,
		        (unsigned long long)fenceWaits,
		        (unsigned long long)validationErrors,
		        (unsigned long long)validationWarnings,
		        vk.textureSetsThisFrame, vk.textureSetFailures,
		        vk.vertexRingResets, vk.constRingResets);
	}

	// Coral's AO reads the depth of the frame that just went to the window. The
	// copy is a submission of its own, after the present, so the frame's command
	// buffer never writes an image its own draws read.
	if(vk.recorded)
		captureDepthSnapshot();
	runDepthReadback();
	runDepthSamples();
	runDepthImage();

	// One line per frame. A frame that presents an empty picture is either a frame
	// that submitted no world draws or one drawn against a target that was
	// replaced underneath it, and nothing else records which: the counters below
	// are the difference, frame by frame.
	{
		static uint64 lastDraws;
		static uint64 lastTriangles;
		uint64 draws = drawCalls - lastDraws;
		uint64 tris = drawnTriangles - lastTriangles;
		lastDraws = drawCalls;
		lastTriangles = drawnTriangles;
		logLine("frame %llu: gen %u image %u slot %u extent %ux%u window %d "
		        "draws %llu tris %llu snapshot %d ms %.1f sets %u of %u "
		        "failed %u\n",
		        (unsigned long long)framesPresented, vk.swapchainGeneration,
		        vk.imageIndex, vk.frame, vk.extent.width, vk.extent.height,
		        vk.windowOpened ? 1 : 0, (unsigned long long)draws,
		        (unsigned long long)tris, vk.depthSnapReady ? 1 : 0,
		        lastFrameMs, vk.textureSetsThisFrame,
		        (uint32)MAX_DESC_SETS_PER_FRAME, vk.textureSetFailures);
	}

	vk.frameOpen = false;
	vk.recorded = false;
	vk.submitted = false;
	vk.passOpen = false;
	vk.frame = (vk.frame + 1) % NUM_BUFFERS;
}

void
flushGpu(void)
{
	if(!vk.real)
		return;
	flushUploads();
	closePass();
	if(vk.frameOpen && !vk.recorded){
		vkEndCommandBuffer(vk.cmd[vk.frame]);
		vk.recorded = true;
	}
	submitFrame();
	if(vk.dev)
		vkDeviceWaitIdle(vk.dev);
	// The frame stays "submitted, not presented": a screenshot reads the image
	// between the two, and present is still the step that gives it back to the
	// swap chain. Abandoning it is discardFrame's job.
}

void
discardFrame(void)
{
	flushGpu();
	if(vk.frameOpen || vk.recorded){
		vk.frameOpen = false;
		vk.recorded = false;
		vk.submitted = false;
		vk.passOpen = false;
		vk.imageLayout[vk.imageIndex] = VK_IMAGE_LAYOUT_UNDEFINED;
		vk.frame = (vk.frame + 1) % NUM_BUFFERS;
	}
}

bool32
grabBackBuffer(uint8 *dst, int32 width, int32 height)
{
	if(!vk.real || !vk.swapchainValid || dst == nil || width <= 0 || height <= 0)
		return 0;
	if(vk.imageIndex >= vk.imageCount)
		return 0;

	// The frame that was just drawn is still a recorded command buffer: submit
	// it and wait, so the image holds the pixels that are about to be copied.
	// It is presented afterwards, by the showRaster that always follows a
	// screenshot; the image stays the caller's until then.
	flushGpu();

	uint64 bytes = (uint64)width*height*4;
	VkBuffer staging;
	VkDeviceMemory stagingMemory;
	VkBufferCreateInfo buf;
	memset(&buf, 0, sizeof(buf));
	buf.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	buf.size = bytes;
	buf.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	buf.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	if(vkCreateBuffer(vk.dev, &buf, nil, &staging) != VK_SUCCESS)
		return 0;
	VkMemoryRequirements req;
	vkGetBufferMemoryRequirements(vk.dev, staging, &req);
	VkMemoryAllocateInfo alloc;
	memset(&alloc, 0, sizeof(alloc));
	alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	alloc.allocationSize = req.size;
	uint32 type = findMemoryType(req.memoryTypeBits,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	alloc.memoryTypeIndex = type;
	if(type == 0xFFFFFFFF || vkAllocateMemory(vk.dev, &alloc, nil, &stagingMemory) != VK_SUCCESS){
		vkDestroyBuffer(vk.dev, staging, nil);
		return 0;
	}
	vkBindBufferMemory(vk.dev, staging, stagingMemory, 0);

	// A command buffer of its own: the frame's has been submitted and belongs
	// to the GPU.
	//
	// The copy is taken twice when the first one hands back nothing. About one
	// grab in ten came back as four zero bytes per pixel with the frame's draws
	// in the counters and the image in the layout present had left it in, so the
	// read is what failed, not the frame; a second read of the same image, after
	// the queue has been waited on, is the same measurement again and cannot
	// damage a frame.
	bool32 ok = 0;
	for(int32 attempt = 0; attempt < 2 && !ok; attempt++){
	VkCommandBuffer cmd;
	VkCommandBufferAllocateInfo cba;
	memset(&cba, 0, sizeof(cba));
	cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	cba.commandPool = vk.uploadPool;
	cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cba.commandBufferCount = 1;
	if(vkAllocateCommandBuffers(vk.dev, &cba, &cmd) == VK_SUCCESS){
		VkCommandBufferBeginInfo begin;
		memset(&begin, 0, sizeof(begin));
		begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		vkBeginCommandBuffer(cmd, &begin);

		VkImage image = vk.images[vk.imageIndex];
		VkImageLayout from = vk.imageLayout[vk.imageIndex];
		if(from == VK_IMAGE_LAYOUT_UNDEFINED)
			from = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
		transitionImage(cmd, image, from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		VkBufferImageCopy copy;
		memset(&copy, 0, sizeof(copy));
		copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		copy.imageSubresource.layerCount = 1;
		copy.imageExtent.width = (uint32)width;
		copy.imageExtent.height = (uint32)height;
		copy.imageExtent.depth = 1;
		vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		                       staging, 1, &copy);
		transitionImage(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
		vk.imageLayout[vk.imageIndex] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
		vkEndCommandBuffer(cmd);

		VkSubmitInfo submit;
		memset(&submit, 0, sizeof(submit));
		submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		submit.commandBufferCount = 1;
		submit.pCommandBuffers = &cmd;
		if(vkQueueSubmit(vk.queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS){
			vk.copySubmits++;
			vkQueueWaitIdle(vk.queue);
			void *mapped = nil;
			if(vkMapMemory(vk.dev, stagingMemory, 0, bytes, 0, &mapped) == VK_SUCCESS){
				// The swap chain image is top-down, like the Direct3D 9
				// surface the engine's screenshots were written against, so
				// the rows go out in the order they arrive.
				memcpy(dst, mapped, (size_t)bytes);
				// A black grab at a new extent has to say which image was read
				// and whether that image was the one this frame drew into.
				{
					const uint32 *px = (const uint32*)mapped;
					uint32 first = px[0];
					uint32 centre = px[(height/2)*(width/2) + width/2];
					uint32 last = px[(size_t)height*width - 1];
					logLine("grab: frame image %u grab image %u of %u layout %d "
					        "window %d gen %u extent %ux%u first %08x centre %08x "
					        "last %08x textured %llu untextured %llu albedo nil %u "
					        "open %d submitted %d recorded %d pass image %u "
					        "submissions render %llu copy %llu\n",
					        vk.frameImage, vk.imageIndex, vk.imageCount,
					        (int32)vk.imageLayout[vk.imageIndex],
					        vk.windowOpened ? 1 : 0, vk.swapchainGeneration,
					        (uint32)width, (uint32)height, first, centre, last,
					        (unsigned long long)vk.texturedMeshes,
					        (unsigned long long)vk.untexturedMeshes,
					        vk.albedoNilThisFrame, vk.frameOpen ? 1 : 0,
					        vk.submitted ? 1 : 0, vk.recorded ? 1 : 0,
					        vk.passImage, (unsigned long long)vk.frameSubmits,
					        (unsigned long long)vk.copySubmits);
				}
				vkUnmapMemory(vk.dev, stagingMemory);
				// Did anything arrive at all?
				{
					const uint32 *p32 = (const uint32*)dst;
					uint64 n32 = bytes/4, i;
					bool32 any = 0;
					for(i = 0; i < n32; i++)
						if(p32[i] != 0){
							any = 1;
							break;
						}
					if(any)
						ok = 1;
					else if(attempt == 0)
						logLine("grab: the copy came back empty; reading the "
						        "image once more\n");
				}
			}
		}
		vkFreeCommandBuffers(vk.dev, vk.uploadPool, 1, &cmd);
	}
	}
	vkDestroyBuffer(vk.dev, staging, nil);
	vkFreeMemory(vk.dev, stagingMemory, nil);
	return ok;
}

// --- device entries ------------------------------------------------------

static void
beginUpdate(Camera *cam)
{
	recordCall(CALL_DEVICE_BEGINUPDATE);
	beginFrame();
	if(!vk.real || cam == nil || cam->getFrame() == nil)
		return;

	// Which target this camera draws into. A camera whose raster is a camera
	// texture renders into that texture; anything else, the window's camera
	// included, renders into the swap chain image.
	selectTarget(cam);

	// The view and projection matrices, derived exactly as the Direct3D 9 and
	// Direct3D 12 backends derive them: the engine's world is right handed and
	// the device view space left handed, so X is flipped. Keeping them
	// identical is what makes the same geometry land in the same place, and
	// what makes a Vulkan frame comparable with a Direct3D 9 one at all.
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

	memset(proj, 0, sizeof(proj));
	proj[0] = invwx;
	proj[5] = invwy;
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
endUpdate(Camera *cam)
{
	recordCall(CALL_DEVICE_ENDUPDATE);
	// A camera texture's picture is finished here: closing its pass hands the
	// colour out in the read layout the next draw samples. The window's pass is
	// left open - more of the frame follows it - and is closed at present.
	if(cam && cam->frameBuffer && cam->frameBuffer->type == Raster::CAMERATEXTURE)
		closePass();
}

static void
clearCamera(Camera *cam, RGBA *col, uint32 mode)
{
	recordCall(CALL_DEVICE_CLEARCAMERA);
	if(!vk.real)
		return;

	beginFrame();
	if(!vk.frameOpen)
		return;

	// D3D9's clearCamera binds the camera's own surfaces first; this does the
	// same. A clear for the reflection camera must not land on the window.
	selectTarget(cam);

	float c[4];
	if(col){
		c[0] = col->red/255.0f;
		c[1] = col->green/255.0f;
		c[2] = col->blue/255.0f;
		c[3] = col->alpha/255.0f;
	}else{
		c[0] = c[1] = c[2] = 0.0f;
		c[3] = 1.0f;
	}

	if(!vk.passOpen){
		if(mode & Camera::CLEARIMAGE){
			memcpy(vk.clearColour, c, sizeof(c));
			vk.haveClearColour = true;
		}
		if(mode & (Camera::CLEARZ|Camera::CLEARSTENCIL))
			vk.clearDepth = true;
		// The pass is opened lazily, so that a frame which only clears and a
		// frame which clears and draws record the same pass.
		return;
	}

	// The pass is already open: a second clear is an explicit attachment clear.
	VkClearAttachment attachments[2];
	uint32 count = 0;
	if(mode & Camera::CLEARIMAGE){
		attachments[count].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		attachments[count].colorAttachment = 0;
		attachments[count].clearValue.color.float32[0] = c[0];
		attachments[count].clearValue.color.float32[1] = c[1];
		attachments[count].clearValue.color.float32[2] = c[2];
		attachments[count].clearValue.color.float32[3] = c[3];
		count++;
	}
	if(mode & (Camera::CLEARZ|Camera::CLEARSTENCIL)){
		attachments[count].aspectMask = aspectFor(vk.depthFormat);
		attachments[count].colorAttachment = 0;
		attachments[count].clearValue.depthStencil.depth = 1.0f;
		attachments[count].clearValue.depthStencil.stencil = 0;
		count++;
	}
	if(count == 0)
		return;
	VkClearRect rect;
	rect.rect.offset.x = 0;
	rect.rect.offset.y = 0;
	rect.rect.extent = vk.passExtent;
	rect.baseArrayLayer = 0;
	rect.layerCount = 1;
	vkCmdClearAttachments(vk.cmd[vk.frame], count, attachments, 1, &rect);
}

static void
showRaster(Raster *raster, uint32 flags)
{
	recordCall(CALL_DEVICE_SHOWRASTER);
	// Only the window's camera owns the swap chain. Presenting anything else
	// would put a frame on screen from the middle of another camera's pass -
	// an off-screen reflection camera's picture, for one - and the frame that
	// was being built would be submitted before it is finished. A camera
	// texture is read as a texture when its pass ends, and a raster that is
	// still being drawn into has nothing to show yet.
	if(raster != nil && raster->type != Raster::CAMERA)
		return;
	// What Direct3D 9 taught: a reflection camera that ends returns the frame to
	// the window's camera, and everything drawn after it draws there. If this
	// frame is being presented while a camera texture is still the selected
	// target, the restore did not happen and the picture on screen would be
	// part of the reflection, so say so instead of presenting it.
	if(vk.target != DeviceState::TARGET_WINDOW){
		logLine("presenting with %s selected: the window target was not restored\n",
		        vk.target == DeviceState::TARGET_OFFSCREEN ? "a camera texture"
		                                                   : "no target");
		assert(vk.target == DeviceState::TARGET_WINDOW &&
		       "camera texture left selected at present");
		return;
	}
	present(flags);
}

static bool32
rasterRenderFast(Raster *, int32, int32)
{
	recordCall(CALL_DEVICE_RASTERRENDERFAST);
	// Blitting a raster to the screen is the one place a second pipeline would
	// be needed; nothing in the phase 1 path asks for it.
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
	(void)numVertices;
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
	(void)numVertices;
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
im3DTransformEntry(void *vertices, int32 numVertices, Matrix *world, uint32 flags)
{
	recordCall(CALL_DEVICE_IM3DTRANSFORM);
	im3dTransform(vertices, numVertices, world, flags);
}

static void
im3DRenderPrimitiveEntry(PrimitiveType primType)
{
	recordCall(CALL_DEVICE_IM3DPRIMITIVE);
	im3dRenderPrimitive(primType);
}

static void
im3DRenderIndexedPrimitiveEntry(PrimitiveType primType, void *indices, int32 numIndices)
{
	recordCall(CALL_DEVICE_IM3DINDEXEDPRIMITIVE);
	im3dRenderIndexedPrimitive(primType, indices, numIndices);
}

static void
im3DEndEntry(void)
{
	recordCall(CALL_DEVICE_IM3DEND);
	im3dEnd();
}

// --- lifetime ------------------------------------------------------------

static void
releaseAll(void)
{
	if(vk.real){
		waitForUploads();
		discardFrame();
		im2dClose();
		objClose();
		logLine("closed after %llu frames, %llu fence waits, validation %llu errors %llu warnings, last frame %.2f ms\n",
		        (unsigned long long)framesPresented,
		        (unsigned long long)fenceWaits,
		        (unsigned long long)validationErrors,
		        (unsigned long long)validationWarnings,
		        lastFrameMs);
	}

	if(vk.dev){
		vkDeviceWaitIdle(vk.dev);
		destroySwapchain();
		for(uint32 i = 0; i < NUM_BUFFERS; i++){
			if(vk.inFlight[i]){ vkDestroyFence(vk.dev, vk.inFlight[i], nil); vk.inFlight[i] = VK_NULL_HANDLE; }
			if(vk.imageAvailable[i]){ vkDestroySemaphore(vk.dev, vk.imageAvailable[i], nil); vk.imageAvailable[i] = VK_NULL_HANDLE; }
		}
		for(uint32 i = 0; i < MAX_SWAPCHAIN_IMAGES; i++)
			if(vk.renderFinished[i]){ vkDestroySemaphore(vk.dev, vk.renderFinished[i], nil); vk.renderFinished[i] = VK_NULL_HANDLE; }
		if(vk.uploadPool){ vkDestroyCommandPool(vk.dev, vk.uploadPool, nil); vk.uploadPool = VK_NULL_HANDLE; }
		if(vk.pool){ vkDestroyCommandPool(vk.dev, vk.pool, nil); vk.pool = VK_NULL_HANDLE; }
		if(vk.uploadFence){ vkDestroyFence(vk.dev, vk.uploadFence, nil); vk.uploadFence = VK_NULL_HANDLE; }
		if(vk.snapFence){ vkDestroyFence(vk.dev, vk.snapFence, nil); vk.snapFence = VK_NULL_HANDLE; }
		vk.snapCmd = VK_NULL_HANDLE;
		vk.snapPending = false;
		vk.depthSnapReady = 0;
		vk.uploadCmd = VK_NULL_HANDLE;
		vk.uploadOpen = false;
		vk.pendingStagingCount = 0;
	}
	if(vk.surface && vk.instance)
		vkDestroySurfaceKHR(vk.instance, vk.surface, nil);
	vk.surface = VK_NULL_HANDLE;
	if(vk.dev){
		vkDestroyDevice(vk.dev, nil);
		vk.dev = VK_NULL_HANDLE;
	}
	if(messenger && vk.instance){
		// The loader's entry point, not the instance's: the debug messenger is
		// an extension of the instance it was created for.
		PFN_vkDestroyDebugUtilsMessengerEXT destroy =
			(PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(vk.instance,
				"vkDestroyDebugUtilsMessengerEXT");
		if(destroy)
			destroy(vk.instance, messenger, nil);
		messenger = VK_NULL_HANDLE;
	}
	if(vk.instance){
		vkDestroyInstance(vk.instance, nil);
		vk.instance = VK_NULL_HANDLE;
	}
	vk.real = false;
	vk.frameOpen = false;
	vk.swapchainValid = false;
	deviceInfo.real = 0;
}

// The monitor's own modes, so the game's resolution menu offers the sizes the
// display actually has. The windowed entry (index 0) is the desktop: that is
// what "windowed" means on every other backend, and a pair of runs is only
// comparable when both halves come out the same size.
static void
addVideoMode(int32 width, int32 height, uint32 flags)
{
	if(width <= 0 || height <= 0)
		return;
	for(int32 i = 0; i < numVideoModes; i++)
		if(videoModes[i].width == width &&
		   videoModes[i].height == height &&
		   videoModes[i].flags == flags)
			return;
	// A size is one entry. Entry 0 is the window itself, so the desktop's size is
	// already there and a second row for it would be the same choice twice.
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

	videoModes[0].width = desktopW;
	videoModes[0].height = desktopH;
	videoModes[0].flags = 0;
	numVideoModes = 1;

	// The display's list is not guaranteed to contain the resolution it is
	// running at, so entry 0 (the window's own size) is what the game asks
	// for at the desktop size; addVideoMode keeps that size out of the list
	// below so the menu has one row per size.

	// Every mode the monitor offers. The exclusive flag is the one the game's
	// menu lists (that is what its resolution list has always meant); here it
	// only says "a size the game may size its window to".
	DEVMODEW dm;
	memset(&dm, 0, sizeof(dm));
	dm.dmSize = sizeof(dm);
	for(DWORD i = 0; EnumDisplaySettingsExW(nil, i, &dm, 0); i++){
		if(dm.dmPelsWidth < 640 || dm.dmPelsHeight < 480)
			continue;
		addVideoMode((int32)dm.dmPelsWidth, (int32)dm.dmPelsHeight,
		             VIDEOMODEEXCLUSIVE);
	}

	if(numVideoModes == 1)
		addVideoMode(640, 480, VIDEOMODEEXCLUSIVE);	// a display with no list

	logLine("video modes: %d (%dx%d windowed, %d exclusive, largest %dx%d)\n",
	        numVideoModes, videoModes[0].width, videoModes[0].height,
	        numVideoModes - 1, videoModes[numVideoModes-1].width,
	        videoModes[numVideoModes-1].height);
}

static bool32
openDevice(void *window, int32 width, int32 height)
{
	if(logFile == nil)
		logFile = fopen("vulkan-device.txt", "w");
	logLine("window %p size %dx%d\n", window, width, height);

	// --- instance
	VkApplicationInfo app;	memset(&app, 0, sizeof(app));
	app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
	app.pApplicationName = "reVC";
	app.applicationVersion = 1;
	app.pEngineName = "librw";
	app.engineVersion = 1;
	// 1.0 is the contract: every driver supports it, and nothing this backend
	// needs is newer. Asking for more is a way to fail on a machine that would
	// have run the frame.
	app.apiVersion = VK_API_VERSION_1_0;

	const char *extensions[3];
	uint32 numExtensions = 0;
	extensions[numExtensions++] = VK_KHR_SURFACE_EXTENSION_NAME;
	extensions[numExtensions++] = VK_KHR_WIN32_SURFACE_EXTENSION_NAME;

	bool32 validation = validationRequested();
	const char *layers[1];
	uint32 numLayers = 0;
	if(validation){
		if(layerAvailable("VK_LAYER_KHRONOS_validation")){
			layers[numLayers++] = "VK_LAYER_KHRONOS_validation";
			extensions[numExtensions++] = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
		}else{
			logLine("the Khronos validation layer is not installed\n");
			validation = 0;
		}
	}

	VkInstanceCreateInfo info;
	memset(&info, 0, sizeof(info));
	info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
	info.pApplicationInfo = &app;
	info.enabledExtensionCount = numExtensions;
	info.ppEnabledExtensionNames = extensions;
	info.enabledLayerCount = numLayers;
	info.ppEnabledLayerNames = layers;

	VkResult r = vkCreateInstance(&info, nil, &vk.instance);
	if(r != VK_SUCCESS){
		logLine("vkCreateInstance failed: %d\n", (int)r);
		return 0;
	}
	deviceInfo.validation = validation;

	if(validation){
		VkDebugUtilsMessengerCreateInfoEXT dbg;
		memset(&dbg, 0, sizeof(dbg));
		dbg.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
		dbg.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT|
		                      VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
		dbg.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT|
		                  VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT|
		                  VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
		dbg.pfnUserCallback = debugCallback;
		PFN_vkCreateDebugUtilsMessengerEXT create =
			(PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(vk.instance,
				"vkCreateDebugUtilsMessengerEXT");
		if(create)
			create(vk.instance, &dbg, nil, &messenger);
	}

	// --- surface
	VkWin32SurfaceCreateInfoKHR surfaceInfo;
	memset(&surfaceInfo, 0, sizeof(surfaceInfo));
	surfaceInfo.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
	surfaceInfo.hinstance = GetModuleHandle(NULL);
	surfaceInfo.hwnd = (HWND)window;
	r = vkCreateWin32SurfaceKHR(vk.instance, &surfaceInfo, nil, &vk.surface);
	if(r != VK_SUCCESS){
		logLine("vkCreateWin32SurfaceKHR failed: %d\n", (int)r);
		return 0;
	}

	// --- adapter
	uint32 count = 0;
	vkEnumeratePhysicalDevices(vk.instance, &count, nil);
	if(count == 0){
		logLine("no Vulkan device: the driver offers none\n");
		return 0;
	}
	VkPhysicalDevice *devices = (VkPhysicalDevice*)malloc(sizeof(VkPhysicalDevice)*count);
	vkEnumeratePhysicalDevices(vk.instance, &count, devices);
	vk.phys = VK_NULL_HANDLE;
	for(uint32 i = 0; i < count; i++){
		VkPhysicalDeviceProperties props;
		vkGetPhysicalDeviceProperties(devices[i], &props);
		uint32 families = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &families, nil);
		VkQueueFamilyProperties *fams =
			(VkQueueFamilyProperties*)malloc(sizeof(VkQueueFamilyProperties)*families);
		vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &families, fams);
		bool32 graphics = 0, present = 0;
		uint32 family = 0;
		for(uint32 f = 0; f < families; f++){
			VkBool32 supportsPresent = 0;
			vkGetPhysicalDeviceSurfaceSupportKHR(devices[i], f, vk.surface, &supportsPresent);
			if((fams[f].queueFlags & VK_QUEUE_GRAPHICS_BIT) && supportsPresent){
				graphics = 1;
				present = 1;
				family = f;
				break;
			}
		}
		free(fams);
		logLine("adapter %u: %s (type %d, api %u.%u.%u, driver %u)\n", i,
		        props.deviceName,
		        (int)props.deviceType,
		        (props.apiVersion >> 22) & 0x7F,
		        (props.apiVersion >> 12) & 0x3FF,
		        props.apiVersion & 0xFFF,
		        props.driverVersion);
		if(graphics && present && vk.phys == VK_NULL_HANDLE){
			vk.phys = devices[i];
			vk.queueFamily = family;
			strncpy(deviceInfo.adapter, props.deviceName, sizeof(deviceInfo.adapter)-1);
			deviceInfo.vendorId = props.vendorID;
			deviceInfo.deviceId = props.deviceID;
			deviceInfo.deviceType = (uint32)props.deviceType;
			deviceInfo.apiVersion = props.apiVersion;
			deviceInfo.driverVersion = props.driverVersion;
		}
	}
	free(devices);
	if(vk.phys == VK_NULL_HANDLE){
		logLine("no adapter has a graphics queue that can present to this window\n");
		return 0;
	}

	// --- device
	float priority = 1.0f;
	VkDeviceQueueCreateInfo queueInfo;
	memset(&queueInfo, 0, sizeof(queueInfo));
	queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
	queueInfo.queueFamilyIndex = vk.queueFamily;
	queueInfo.queueCount = 1;
	queueInfo.pQueuePriorities = &priority;

	const char *deviceExtensions[1] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };

	VkDeviceCreateInfo deviceInfoCreate;
	memset(&deviceInfoCreate, 0, sizeof(deviceInfoCreate));
	deviceInfoCreate.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
	deviceInfoCreate.queueCreateInfoCount = 1;
	deviceInfoCreate.pQueueCreateInfos = &queueInfo;
	deviceInfoCreate.enabledExtensionCount = 1;
	deviceInfoCreate.ppEnabledExtensionNames = deviceExtensions;

	r = vkCreateDevice(vk.phys, &deviceInfoCreate, nil, &vk.dev);
	if(r != VK_SUCCESS){
		logLine("vkCreateDevice failed: %d\n", (int)r);
		return 0;
	}
	vkGetDeviceQueue(vk.dev, vk.queueFamily, 0, &vk.queue);

	// --- pools, fences, semaphores
	VkCommandPoolCreateInfo poolInfo;
	memset(&poolInfo, 0, sizeof(poolInfo));
	poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	poolInfo.queueFamilyIndex = vk.queueFamily;
	if(vkCreateCommandPool(vk.dev, &poolInfo, nil, &vk.pool) != VK_SUCCESS)
		return 0;
	if(vkCreateCommandPool(vk.dev, &poolInfo, nil, &vk.uploadPool) != VK_SUCCESS)
		return 0;

	// The upload batch's fence: it is what says the staging buffers a texture
	// upload used may be freed.
	VkFenceCreateInfo uploadFenceInfo;
	memset(&uploadFenceInfo, 0, sizeof(uploadFenceInfo));
	uploadFenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
	uploadFenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
	if(vkCreateFence(vk.dev, &uploadFenceInfo, nil, &vk.uploadFence) != VK_SUCCESS)
		return 0;

	// The AO snapshot copy's fence, for the same reason: a fence has to be
	// created before the first copy can be submitted, and a copy that never
	// submits is an AO that silently has no depth to read.
	if(vkCreateFence(vk.dev, &uploadFenceInfo, nil, &vk.snapFence) != VK_SUCCESS)
		return 0;
	vk.snapPending = false;
	vk.snapCmd = VK_NULL_HANDLE;

	VkCommandBufferAllocateInfo cba;
	memset(&cba, 0, sizeof(cba));
	cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	cba.commandPool = vk.pool;
	cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cba.commandBufferCount = NUM_BUFFERS;
	if(vkAllocateCommandBuffers(vk.dev, &cba, vk.cmd) != VK_SUCCESS)
		return 0;

	for(uint32 i = 0; i < NUM_BUFFERS; i++){
		VkFenceCreateInfo fenceInfo;
		memset(&fenceInfo, 0, sizeof(fenceInfo));
		fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
		fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
		if(vkCreateFence(vk.dev, &fenceInfo, nil, &vk.inFlight[i]) != VK_SUCCESS)
			return 0;
		VkSemaphoreCreateInfo semInfo;
		memset(&semInfo, 0, sizeof(semInfo));
		semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
		if(vkCreateSemaphore(vk.dev, &semInfo, nil, &vk.imageAvailable[i]) != VK_SUCCESS)
			return 0;
	}

	// The window already exists when the device opens, so its client area is the
	// size to present at when the caller did not name one: creating the swap
	// chain at a guessed size would only resize on the first frame.
	if(width <= 0 || height <= 0){
		RECT r;
		if(window && GetClientRect((HWND)window, &r) &&
		   r.right > r.left && r.bottom > r.top){
			width = r.right - r.left;
			height = r.bottom - r.top;
			logLine("swap chain takes the window's client size %dx%d\n", width, height);
		}
	}
	vk.extent.width = (uint32)(width > 0 ? width : 640);
	vk.extent.height = (uint32)(height > 0 ? height : 480);
	if(!createSwapchain())
		return 0;

	deviceInfo.real = 1;
	deviceInfo.window = window;
	vk.real = true;
	buildVideoModeList(window);
	logLine("adapter %s vendor 0x%04x device 0x%04x api %u.%u.%u validation %d\n",
	        deviceInfo.adapter, deviceInfo.vendorId, deviceInfo.deviceId,
	        (deviceInfo.apiVersion >> 22) & 0x7F,
	        (deviceInfo.apiVersion >> 12) & 0x3FF,
	        deviceInfo.apiVersion & 0xFFF,
	        (int)deviceInfo.validation);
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
			int32 w = params->width > 0 ? params->width : 0;
			int32 h = params->height > 0 ? params->height : 0;
			if(!openDevice(params->window, w, h)){
				logLine("no usable device, the counted path takes over\n");
				releaseAll();
			}
		}
		return 1;

	case DEVICEINIT:
		if(vk.real && (!im2dOpen() || !objOpen()))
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
		        deviceInfo.real ? deviceInfo.adapter : "Vulkan (counted)",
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
			((VideoMode*)arg)->width = vk.extent.width > 0 ? (int32)vk.extent.width : 640;
			((VideoMode*)arg)->height = vk.extent.height > 0 ? (int32)vk.extent.height : 480;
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
	im3DTransformEntry,
	im3DRenderPrimitiveEntry,
	im3DRenderIndexedPrimitiveEntry,
	im3DEndEntry,
	deviceSystem
};

}
}
#endif	// RW_VULKAN
