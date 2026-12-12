// Vulkan rasters: images, camera targets and the CPU side of a lock.
//
// A raster owns a VkImage beside its view, and the layout the image is in is
// part of that state: every barrier this backend records updates it, and a
// barrier from a layout the image is not in is the single most common way a
// Vulkan port renders nothing at all.
//
// Lock hands out a CPU buffer, as GL3 and Direct3D 12 do; unlock copies it
// through a staging buffer into the image on the upload batch, which runs
// before the next frame. Nothing waits for the GPU unless a readback asks for
// it.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"

#include "rwvulkan.h"

#define PLUGIN_ID ID_DRIVER

#ifdef RW_VULKAN

#include "vkimpl.h"

namespace rw {
namespace vulkan {

int32 rasterNativeOffset;

RasterExt*
getRasterExt(Raster *raster)
{
	if(rasterNativeOffset == 0)
		return nil;
	return (RasterExt*)PLUGINOFFSET(void, raster, rasterNativeOffset);
}

static void*
createNativeRaster(void *object, int32, int32)
{
	RasterExt *ext = getRasterExt((Raster*)object);
	memset(ext, 0, sizeof(*ext));
	ext->layout = VK_IMAGE_LAYOUT_UNDEFINED;
	ext->depthLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	return object;
}

static void*
destroyNativeRaster(void *object, int32, int32)
{
	RasterExt *ext = getRasterExt((Raster*)object);
	if(vk.dev && ext->image){
		// The GPU may still be reading it; a texture destroyed while a
		// recorded frame references it is a validation error and a crash.
		if(vk.real)
			vkDeviceWaitIdle(vk.dev);
		// A camera texture owns a framebuffer and a depth attachment beside its
		// colour image; they are part of the raster's lifetime.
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
		if(ext->view)
			vkDestroyImageView(vk.dev, (VkImageView)ext->view, nil);
		ext->view = VK_NULL_HANDLE;
		vkDestroyImage(vk.dev, (VkImage)ext->image, nil);
		ext->image = VK_NULL_HANDLE;
		if(ext->memory){
			vkFreeMemory(vk.dev, (VkDeviceMemory)ext->memory, nil);
			ext->memory = VK_NULL_HANDLE;
		}
	}
	return object;
}

static void*
copyNativeRaster(void *dst, void *src, int32, int32)
{
	// A copied raster keeps its own image; the copy is only reached by engine
	// code that then hands the raster to the driver again.
	RasterExt *d = getRasterExt((Raster*)dst);
	RasterExt *s = getRasterExt((Raster*)src);
	*d = *s;
	d->image = VK_NULL_HANDLE;
	d->view = VK_NULL_HANDLE;
	d->memory = VK_NULL_HANDLE;
	d->layout = VK_IMAGE_LAYOUT_UNDEFINED;
	// The framebuffer and depth attachment belong to the source raster.
	d->framebuffer = VK_NULL_HANDLE;
	d->depthImage = VK_NULL_HANDLE;
	d->depthView = VK_NULL_HANDLE;
	d->depthMemory = VK_NULL_HANDLE;
	d->depthLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	d->passGeneration = 0;
	return dst;
}

void
registerNativeRaster(void)
{
	rasterNativeOffset = Raster::registerPlugin(sizeof(RasterExt), ID_RASTERVULKAN,
	                                            createNativeRaster, destroyNativeRaster,
	                                            copyNativeRaster);
}

// --- formats -------------------------------------------------------------

struct FormatInfo
{
	VkFormat format;
	int32 bpp;
	bool32 compressed;
	int32 blockBytes;
};

static bool32
formatFromRaster(Raster *raster, FormatInfo *info)
{
	memset(info, 0, sizeof(*info));
	int32 colour = raster->format & 0xF00;
	// A camera texture may be created with only its type, the way
	// RwRasterCreate(w, h, depth, rwRASTERTYPECAMERATEXTURE) does for the post
	// effects. The other backends read that as their default colour format; so
	// does this one.
	if(colour == 0 && (raster->type == Raster::CAMERATEXTURE ||
	                   raster->type == Raster::CAMERA))
		colour = Raster::C8888;
	switch(colour){
	case Raster::C8888:
	case Raster::C888:
		// Kept at four bytes per texel: the conversion from an image is the
		// same RGBA path, and a texture that is sampled does not care that the
		// alpha byte is 255.
		info->format = VK_FORMAT_R8G8B8A8_UNORM;
		info->bpp = 4;
		break;
	case Raster::C1555:
		info->format = VK_FORMAT_R8G8B8A8_UNORM;
		info->bpp = 4;
		break;
	default:
		return 0;
	}
	raster->depth = 32;
	return 1;
}

static int32
levelWidth(Raster *raster, int32 level)
{
	int32 w = raster->originalWidth;
	for(int i = 0; i < level && w > 1; i++)
		w /= 2;
	return w < 1 ? 1 : w;
}

static int32
levelHeight(Raster *raster, int32 level)
{
	int32 h = raster->originalHeight;
	for(int i = 0; i < level && h > 1; i++)
		h /= 2;
	return h < 1 ? 1 : h;
}

static uint32
levelSize(Raster *raster, FormatInfo *info, int32 level)
{
	int32 w = levelWidth(raster, level);
	int32 h = levelHeight(raster, level);
	if(info->compressed){
		int32 bw = (w + 3)/4;
		int32 bh = (h + 3)/4;
		return bw*bh*info->blockBytes;
	}
	return w*h*info->bpp;
}

static int32
numLevelsFor(Raster *raster)
{
	int32 levels = 1;
	if(raster->format & Raster::MIPMAP)
		levels = Raster::calculateNumLevels(raster->width, raster->height);
	// AUTOMIPMAP alone would need a generator; leaving the chain at one level
	// keeps the sampler inside a level that exists.
	if((raster->format & (Raster::MIPMAP|Raster::AUTOMIPMAP)) ==
	   (Raster::MIPMAP|Raster::AUTOMIPMAP))
		levels = 1;
	return levels < 1 ? 1 : levels;
}

// --- image creation ------------------------------------------------------

// A fresh image is in UNDEFINED, and a descriptor that names SHADER_READ_ONLY
// cannot be used with it. Priming it into the read layout on the upload batch
// means even a texture that is never unlocked samples as something defined.
static bool32
primeTexture(RasterExt *ext)
{
	if(!beginUploads())
		return 0;
	VkImageMemoryBarrier barrier;
	memset(&barrier, 0, sizeof(barrier));
	barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = (VkImage)ext->image;
	barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	barrier.subresourceRange.baseMipLevel = 0;
	barrier.subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
	barrier.subresourceRange.baseArrayLayer = 0;
	barrier.subresourceRange.layerCount = 1;
	barrier.srcAccessMask = 0;
	barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	vkCmdPipelineBarrier(vk.uploadCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nil, 0, nil,
	                     1, &barrier);
	ext->layout = (int32)VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	return 1;
}

static bool32
createTextureImage(Raster *raster, FormatInfo *info, int32 numLevels, bool32 renderTarget)
{
	RasterExt *ext = getRasterExt(raster);

	VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT|
	                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT|
	                          VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	if(renderTarget)
		usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

	VkImage image;
	VkDeviceMemory memory;
	if(!createImage(raster->width, raster->height, info->format, numLevels, usage,
	                &image, &memory))
		return 0;

	// A texture with no level uploaded yet still samples; the first upload
	// transitions it out of UNDEFINED, which is where a fresh image is.
	VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
	if(renderTarget){
		// A camera texture is rendered into before it is sampled, so it starts
		// in the layout a colour attachment has to be in.
		layout = VK_IMAGE_LAYOUT_UNDEFINED;
	}

	VkImageView view = createView(image, info->format, numLevels,
	                              VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT);
	if(view == VK_NULL_HANDLE){
		vkDestroyImage(vk.dev, image, nil);
		vkFreeMemory(vk.dev, memory, nil);
		return 0;
	}

	ext->image = (VkHandle)image;
	ext->view = (VkHandle)view;
	ext->memory = (VkHandle)memory;
	ext->format = (int32)info->format;
	ext->bpp = info->bpp;
	ext->width = raster->width;
	ext->height = raster->height;
	ext->isCompressed = info->compressed;
	ext->numLevels = numLevels;
	ext->isTexture = 1;
	ext->isRenderTarget = renderTarget;
	ext->layout = (int32)layout;
	// The image is sampleable from the moment it exists, whatever has been
	// uploaded to it. The batch is flushed here rather than at the next frame:
	// the layout ledger a draw consults is only true once the barrier has
	// actually been submitted, and a texture whose prime is still in flight is
	// exactly the one that gets sampled undefined.
	if(!primeTexture(ext))
		logLine("texture %dx%d could not be primed; its first draw may read an undefined layout\n",
		        raster->width, raster->height);
	waitForUploads();
	return 1;
}

Raster*
rasterCreate(Raster *raster)
{
	recordCall(CALL_RASTER_CREATE);

	RasterExt *ext = getRasterExt(raster);
	ext->image = VK_NULL_HANDLE;
	ext->view = VK_NULL_HANDLE;
	ext->memory = VK_NULL_HANDLE;
	ext->layout = VK_IMAGE_LAYOUT_UNDEFINED;

	if(raster->width == 0 || raster->height == 0){
		raster->flags |= Raster::DONTALLOCATE;
		raster->stride = 0;
		goto ret;
	}
	if(raster->flags & Raster::DONTALLOCATE)
		goto ret;

	if(raster->type == Raster::CAMERA){
		// The swap chain owns the window's camera image; this raster is the
		// marker the engine hands back, with the size the camera asks for.
		raster->stride = raster->width*4;
		goto ret;
	}
	if(raster->type == Raster::ZBUFFER){
		raster->stride = raster->width*4;
		goto ret;
	}
	if(raster->type != Raster::TEXTURE && raster->type != Raster::CAMERATEXTURE){
		RWERROR((ERR_INVRASTER));
		return nil;
	}
	if(raster->format & (Raster::PAL4|Raster::PAL8)){
		RWERROR((ERR_NOTEXTURE));
		return nil;
	}

	{
		FormatInfo info;
		if(!formatFromRaster(raster, &info)){
			RWERROR((ERR_INVRASTER));
			return nil;
		}
		// A camera texture is rendered into by a pass whose pipelines were built
		// for the window's pass, and Vulkan allows that only when the attachment
		// formats match. So the off-screen image takes the swap chain's colour
		// format rather than the RGBA one a sampled texture uses: the shader
		// still sees RGBA, because the format is what tells it the byte order.
		// (The alternative is a pipeline per format, and every pipeline in the
		// backend would have to be duplicated.)
		if(raster->type == Raster::CAMERATEXTURE && vk.colourFormat != VK_FORMAT_UNDEFINED){
			switch(vk.colourFormat){
			case VK_FORMAT_B8G8R8A8_UNORM:
			case VK_FORMAT_R8G8B8A8_UNORM:
			case VK_FORMAT_B8G8R8A8_SRGB:
			case VK_FORMAT_R8G8B8A8_SRGB:
				info.format = vk.colourFormat;
				info.bpp = 4;
				break;
			}
		}
		if(vk.real){
			bool32 renderTarget = raster->type == Raster::CAMERATEXTURE;
			if(!createTextureImage(raster, &info, numLevelsFor(raster), renderTarget))
				return nil;
		}else{
			// The counted fallback keeps the raster shape the engine expects
			// and nothing else; the call log says what would have been created.
			ext->numLevels = numLevelsFor(raster);
			ext->format = (int32)info.format;
			ext->bpp = info.bpp;
		}
		raster->stride = raster->width*info.bpp;
	}

ret:
	raster->originalWidth = raster->width;
	raster->originalHeight = raster->height;
	raster->originalStride = raster->stride;
	raster->originalPixels = raster->pixels;
	return raster;
}

void
allocateDXT(Raster *raster, int32 dxt, int32 numLevels, bool32 hasAlpha)
{
	FormatInfo info;
	memset(&info, 0, sizeof(info));
	if(dxt == 1){
		// BC1 with the one-bit alpha channel: a cutout texture is DXT1 too, and
		// the opaque variant would ignore the punch-through.
		info.format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
		info.blockBytes = 8;
	}else if(dxt == 3){
		info.format = VK_FORMAT_BC2_UNORM_BLOCK;
		info.blockBytes = 16;
	}else{
		assert(dxt == 5 && "invalid DXT format");
		info.format = VK_FORMAT_BC3_UNORM_BLOCK;
		info.blockBytes = 16;
	}
	info.bpp = 0;
	info.compressed = 1;

	RasterExt *ext = getRasterExt(raster);
	ext->hasAlpha = hasAlpha;

	// A compressed raster reports a stride that makes stride*height the size of
	// level 0, as the other backends do.
	raster->stride = ((raster->width+3)/4)*info.blockBytes;
	raster->originalStride = raster->stride;
	raster->depth = 16;

	ext->numLevels = numLevels;
	ext->isCompressed = 1;
	ext->format = (int32)info.format;
	ext->bpp = info.bpp;

	if(!vk.real)
		return;
	if(!createTextureImage(raster, &info, numLevels, 0))
		return;
	ext->numLevels = numLevels;
	raster->flags &= ~Raster::DONTALLOCATE;
}

// --- uploads -------------------------------------------------------------

void
flushUploads(void)
{
	if(!vk.dev || vk.uploadPool == VK_NULL_HANDLE)
		return;

	if(vk.uploadOpen){
		vkEndCommandBuffer(vk.uploadCmd);
		VkSubmitInfo submit;
		memset(&submit, 0, sizeof(submit));
		submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		submit.commandBufferCount = 1;
		submit.pCommandBuffers = &vk.uploadCmd;
		if(vkResetFences(vk.dev, 1, &vk.uploadFence) == VK_SUCCESS &&
		   vkQueueSubmit(vk.queue, 1, &submit, vk.uploadFence) == VK_SUCCESS)
			vk.uploadPending = true;
		vk.uploadOpen = false;
	}

	// The batch is waited for whether or not it owns staging buffers: the
	// command buffer it ran in is the one the next batch begins, and a buffer
	// that is still pending may not be begun again. A batch of pure layout
	// barriers - which is what a texture prime is - has no staging at all, and
	// that is how this was missed.
	if(vk.uploadPending){
		VkResult r = vkWaitForFences(vk.dev, 1, &vk.uploadFence, VK_TRUE,
		                             2000ull*1000*1000);
		fenceWaits++;
		if(r == VK_TIMEOUT){
			logLine("the upload batch did not finish in 2s: treating the device as lost\n");
			onDeviceLost((int32)r);
			return;
		}
		vk.uploadPending = false;
	}

	if(vk.pendingStagingCount){
		for(uint32 i = 0; i < vk.pendingStagingCount; i++){
			vkDestroyBuffer(vk.dev, vk.pendingStaging[i], nil);
			vkFreeMemory(vk.dev, vk.pendingStagingMemory[i], nil);
		}
		vk.pendingStagingCount = 0;
	}
}

void
waitForUploads(void)
{
	flushUploads();
}

static bool32
beginUploads(void)
{
	if(vk.uploadOpen)
		return 1;
	// A batch that is still pending owns this command buffer; beginning it
	// again is a validation error and a lost barrier.
	if(vk.uploadPending)
		return 0;

	VkCommandBufferAllocateInfo cba;
	memset(&cba, 0, sizeof(cba));
	cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	cba.commandPool = vk.uploadPool;
	cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cba.commandBufferCount = 1;
	if(vk.uploadCmd == VK_NULL_HANDLE){
		if(vkAllocateCommandBuffers(vk.dev, &cba, &vk.uploadCmd) != VK_SUCCESS)
			return 0;
	}
	VkCommandBufferBeginInfo begin;
	memset(&begin, 0, sizeof(begin));
	begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	if(vkBeginCommandBuffer(vk.uploadCmd, &begin) != VK_SUCCESS)
		return 0;
	vk.uploadOpen = true;
	return 1;
}

bool32
uploadTexture(RasterExt *ext, int32 level, const void *data, uint32 size)
{
	if(ext == nil || ext->image == VK_NULL_HANDLE || data == nil || size == 0)
		return 0;
	if(!vk.real)
		return 0;
	if(!beginUploads())
		return 0;

	// A staging buffer of its own, remembered so it can be freed once the GPU
	// has run past it. Running out of slots ends the batch, and a closed batch
	// has to be opened again before anything can be recorded into it.
	if(vk.pendingStagingCount >= nelem(vk.pendingStaging)){
		flushUploads();
		if(!beginUploads())
			return 0;
	}

	VkBufferCreateInfo buf;
	memset(&buf, 0, sizeof(buf));
	buf.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	buf.size = size;
	buf.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	buf.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VkBuffer staging;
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
	VkDeviceMemory memory;
	if(type == 0xFFFFFFFF || vkAllocateMemory(vk.dev, &alloc, nil, &memory) != VK_SUCCESS){
		vkDestroyBuffer(vk.dev, staging, nil);
		return 0;
	}
	vkBindBufferMemory(vk.dev, staging, memory, 0);
	void *mapped;
	if(vkMapMemory(vk.dev, memory, 0, size, 0, &mapped) != VK_SUCCESS){
		vkDestroyBuffer(vk.dev, staging, nil);
		vkFreeMemory(vk.dev, memory, nil);
		return 0;
	}
	memcpy(mapped, data, size);
	vkUnmapMemory(vk.dev, memory);

	VkImage image = (VkImage)ext->image;
	VkImageLayout from = (VkImageLayout)ext->layout;
	// The barrier's old layout has to be the one the image is actually in; two
	// uploads in one batch are consistent because each sets the layout it left
	// the image in.

	VkImageMemoryBarrier barrier;
	memset(&barrier, 0, sizeof(barrier));
	barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	barrier.oldLayout = from;
	barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = image;
	barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	barrier.subresourceRange.baseMipLevel = 0;
	barrier.subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
	barrier.subresourceRange.baseArrayLayer = 0;
	barrier.subresourceRange.layerCount = 1;
	barrier.srcAccessMask = 0;
	barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	vkCmdPipelineBarrier(vk.uploadCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
	                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nil, 0, nil, 1, &barrier);

	int32 w = ext->width;
	int32 h = ext->height;
	for(int i = 0; i < level; i++){
		if(w > 1) w /= 2;
		if(h > 1) h /= 2;
	}
	VkBufferImageCopy copy;
	memset(&copy, 0, sizeof(copy));
	copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	copy.imageSubresource.mipLevel = (uint32)level;
	copy.imageSubresource.layerCount = 1;
	copy.imageExtent.width = (uint32)(w < 1 ? 1 : w);
	copy.imageExtent.height = (uint32)(h < 1 ? 1 : h);
	copy.imageExtent.depth = 1;
	vkCmdCopyBufferToImage(vk.uploadCmd, staging, image,
	                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

	barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	vkCmdPipelineBarrier(vk.uploadCmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nil, 0, nil,
	                     1, &barrier);
	ext->layout = (int32)VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

	// The buffer belongs to the GPU until the fence after this submission.
	vk.pendingStaging[vk.pendingStagingCount] = staging;
	vk.pendingStagingMemory[vk.pendingStagingCount] = memory;
	vk.pendingStagingCount++;
	return 1;
}

// --- locking -------------------------------------------------------------

static uint32
levelSizeOf(Raster *raster, RasterExt *ext, int32 level)
{
	FormatInfo info;
	memset(&info, 0, sizeof(info));
	info.bpp = ext->bpp;
	info.compressed = ext->isCompressed;
	info.blockBytes = ext->isCompressed ?
		(ext->format == VK_FORMAT_BC1_RGBA_UNORM_BLOCK ? 8 : 16) : 0;
	return levelSize(raster, &info, level);
}

static bool32
readTexture(Raster *raster, RasterExt *ext, int32 level, void *dst, uint32 size)
{
	if(!vk.real || ext->image == VK_NULL_HANDLE)
		return 0;
	// A readback in the middle of a frame has to publish that frame first: the
	// swap chain image cannot be given back while the application still holds
	// it, and the next acquire would wait for an image nobody presents.
	if(vk.frameOpen || vk.recorded)
		present(0);

	VkBufferCreateInfo buf;
	memset(&buf, 0, sizeof(buf));
	buf.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	buf.size = size;
	buf.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	buf.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VkBuffer staging;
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
	VkDeviceMemory memory;
	if(type == 0xFFFFFFFF || vkAllocateMemory(vk.dev, &alloc, nil, &memory) != VK_SUCCESS){
		vkDestroyBuffer(vk.dev, staging, nil);
		return 0;
	}
	vkBindBufferMemory(vk.dev, staging, memory, 0);

	VkCommandBuffer cmd;
	VkCommandBufferAllocateInfo cba;
	memset(&cba, 0, sizeof(cba));
	cba.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	cba.commandPool = vk.uploadPool;
	cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cba.commandBufferCount = 1;
	bool32 ok = 0;
	if(vkAllocateCommandBuffers(vk.dev, &cba, &cmd) == VK_SUCCESS){
		VkCommandBufferBeginInfo begin;
		memset(&begin, 0, sizeof(begin));
		begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		vkBeginCommandBuffer(cmd, &begin);
		VkImage image = (VkImage)ext->image;
		VkImageLayout from = (VkImageLayout)ext->layout;
		if(from == VK_IMAGE_LAYOUT_UNDEFINED)
			from = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		transitionImage(cmd, image, from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		VkBufferImageCopy copy;
		memset(&copy, 0, sizeof(copy));
		copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		copy.imageSubresource.mipLevel = (uint32)level;
		copy.imageSubresource.layerCount = 1;
		copy.imageExtent.width = (uint32)levelWidth(raster, level);
		copy.imageExtent.height = (uint32)levelHeight(raster, level);
		copy.imageExtent.depth = 1;
		vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		                       staging, 1, &copy);
		transitionImage(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		                (VkImageLayout)ext->layout);
		vkEndCommandBuffer(cmd);
		VkSubmitInfo submit;
		memset(&submit, 0, sizeof(submit));
		submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		submit.commandBufferCount = 1;
		submit.pCommandBuffers = &cmd;
		if(vkQueueSubmit(vk.queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS){
			vkQueueWaitIdle(vk.queue);
			void *mapped;
			if(vkMapMemory(vk.dev, memory, 0, size, 0, &mapped) == VK_SUCCESS){
				memcpy(dst, mapped, size);
				vkUnmapMemory(vk.dev, memory);
				ok = 1;
			}
		}
		vkFreeCommandBuffers(vk.dev, vk.uploadPool, 1, &cmd);
	}
	vkDestroyBuffer(vk.dev, staging, nil);
	vkFreeMemory(vk.dev, memory, nil);
	return ok;
}

uint8*
rasterLock(Raster *raster, int32 level, int32 lockMode)
{
	recordCall(CALL_RASTER_LOCK);
	RasterExt *ext = getRasterExt(raster);

	if(raster->type == Raster::CAMERA){
		// Locking the window's camera reads the presented image back. The
		// pixels are top-down BGRA, which is what the Direct3D 9 path gives its
		// callers too.
		int32 w = (int32)vk.extent.width;
		int32 h = (int32)vk.extent.height;
		if(w <= 0 || h <= 0)
			return nil;
		uint8 *px = (uint8*)rwMalloc(w*h*4, memHint(MEMDUR_EVENT, ID_DRIVER));
		if(px == nil)
			return nil;
		memset(px, 0, w*h*4);
		if(vk.real)
			grabBackBuffer(px, w, h);
		raster->width = w;
		raster->height = h;
		raster->stride = w*4;
		raster->pixels = px;
		raster->privateFlags = lockMode;
		return px;
	}

	if(raster->type != Raster::TEXTURE && raster->type != Raster::CAMERATEXTURE){
		rwFree(raster->pixels);
		raster->pixels = nil;
		assert(0 && "vulkan: cannot lock this raster type");
		return nil;
	}

	int32 w = raster->width;
	int32 h = raster->height;
	int32 s = raster->stride;
	for(int i = 0; i < level; i++){
		if(w > 1) w /= 2;
		if(h > 1) h /= 2;
		if(s > 1) s /= 2;
	}
	raster->width = w;
	raster->height = h;
	raster->stride = s;

	uint32 size = levelSizeOf(raster, ext, level);
	uint8 *px = (uint8*)rwMalloc(size, memHint(MEMDUR_EVENT, ID_DRIVER));
	if(px == nil)
		return nil;
	raster->pixels = px;
	raster->privateFlags = lockMode;

	bool32 read = (lockMode & Raster::LOCKREAD) || !(lockMode & Raster::LOCKNOFETCH);
	if(read && vk.real && ext->image){
		if(!readTexture(raster, ext, level, px, size))
			memset(px, 0, size);
	}else
		memset(px, 0, size);
	return px;
}

void
rasterUnlock(Raster *raster, int32 level)
{
	recordCall(CALL_RASTER_UNLOCK);
	RasterExt *ext = getRasterExt(raster);

	if(raster->type == Raster::CAMERA){
		rwFree(raster->pixels);
		raster->pixels = nil;
	}else if((raster->privateFlags & Raster::LOCKWRITE) &&
	         (raster->type == Raster::TEXTURE || raster->type == Raster::CAMERATEXTURE) &&
	         vk.real && ext->image && raster->pixels){
		uint32 size = levelSizeOf(raster, ext, level);
		uploadTexture(ext, level, raster->pixels, size);
		rwFree(raster->pixels);
		raster->pixels = nil;
	}else{
		rwFree(raster->pixels);
		raster->pixels = nil;
	}

	raster->width = raster->originalWidth;
	raster->height = raster->originalHeight;
	raster->stride = raster->originalStride;
	raster->pixels = raster->originalPixels;
	raster->privateFlags = 0;
}

int32
rasterNumLevels(Raster *raster)
{
	recordCall(CALL_RASTER_NUMLEVELS);
	RasterExt *ext = getRasterExt(raster);
	return ext->numLevels > 0 ? ext->numLevels : 1;
}

// --- image conversion ----------------------------------------------------

bool32
imageFindRasterFormat(Image *image, int32 type,
                      int32 *pWidth, int32 *pHeight, int32 *pDepth, int32 *pFormat)
{
	recordCall(CALL_RASTER_IMAGEFINDRASTERFORMAT);
	assert((type&0xF) == Raster::TEXTURE);

	int32 width = image->width;
	int32 height = image->height;
	int32 depth = image->depth;
	int32 format;

	if(depth <= 8)
		depth = 32;

	switch(depth){
	case 32: format = image->hasAlpha() ? Raster::C8888 : Raster::C888; break;
	case 24: format = Raster::C888; break;
	case 16: format = Raster::C1555; break;
	case 8:
	case 4:
	default:
		RWERROR((ERR_INVRASTER));
		return 0;
	}
	if(format == Raster::C888)
		depth = 24;

	format |= type;
	*pWidth = width;
	*pHeight = height;
	*pDepth = depth;
	*pFormat = format;
	return 1;
}

bool32
rasterFromImage(Raster *raster, Image *image)
{
	recordCall(CALL_RASTER_FROMIMAGE);
	if((raster->type&0xF) != Raster::TEXTURE)
		return 0;

	// Palettes disappear here; the texture path wants texels.
	Image *truecol = nil;
	if(image->depth <= 8){
		truecol = Image::create(image->width, image->height, image->depth);
		truecol->pixels = image->pixels;
		truecol->stride = image->stride;
		truecol->palette = image->palette;
		truecol->unpalettize();
		image = truecol;
	}

	void (*conv)(uint8*, uint8*) = nil;
	switch(image->depth){
	case 32: conv = conv_RGBA8888_from_RGBA8888; break;
	case 24: conv = conv_RGBA8888_from_RGB888; break;
	case 16: conv = conv_RGBA8888_from_ARGB1555; break;
	default:
		if(truecol)
			truecol->destroy();
		RWERROR((ERR_INVRASTER));
		return 0;
	}

	bool32 unlock = false;
	if(raster->pixels == nil){
		raster->lock(0, Raster::LOCKWRITE|Raster::LOCKNOFETCH);
		unlock = true;
	}

	uint8 *pixels = raster->pixels;
	assert(pixels);
	// Rows go in top-down, the way Direct3D 9 stores them: a texture coordinate
	// v=0 is the first row of the data, so the engine's uv pairs - written for
	// the Direct3D 9 backend - land on the glyph they name. Vulkan's images are
	// top-down as well, which is why there is no flip here and there is one in
	// GL3.
	uint8 *imgpixels = image->pixels;
	for(int y = 0; y < image->height; y++){
		uint8 *imgrow = imgpixels;
		uint8 *rasrow = pixels;
		for(int x = 0; x < image->width; x++){
			conv(rasrow, imgrow);
			imgrow += image->bpp;
			rasrow += 4;
		}
		imgpixels += image->stride;
		pixels += raster->stride;
	}

	if(unlock)
		raster->unlock(0);
	if(truecol)
		truecol->destroy();
	return 1;
}

Image*
rasterToImage(Raster *raster)
{
	recordCall(CALL_RASTER_TOIMAGE);
	RasterExt *ext = getRasterExt(raster);
	if(ext->isCompressed){
		RWERROR((ERR_INVRASTER));
		return nil;
	}

	bool32 unlock = false;
	if(raster->pixels == nil){
		raster->lock(0, Raster::LOCKREAD);
		unlock = true;
	}

	Image *image = Image::create(raster->width, raster->height, 32);
	image->allocate();
	uint8 *dst = image->pixels;
	uint8 *src = raster->pixels;
	// A camera raster is read back as the swap chain stores it, BGRA; an image
	// is RGBA, so the two outer bytes trade places.
	bool swapRB = raster->type == Raster::CAMERA &&
	              vk.colourFormat == VK_FORMAT_B8G8R8A8_UNORM;
	for(int y = 0; y < raster->height; y++){
		for(int x = 0; x < raster->width; x++){
			if(swapRB){
				dst[0] = src[2];
				dst[1] = src[1];
				dst[2] = src[0];
			}else{
				dst[0] = src[0];
				dst[1] = src[1];
				dst[2] = src[2];
			}
			dst[3] = src[3];
			dst += 4;
			src += 4;
		}
	}
	if(unlock)
		raster->unlock(0);
	return image;
}

}
}
#endif	// RW_VULKAN
