// Direct3D 12 rasters: textures, camera targets and the CPU side of a lock.
//
// A raster carries a texture on the default heap and one slot in the
// shader-visible descriptor heap. Lock gives out a CPU buffer, as GL3 does;
// unlock copies it through a staging buffer into the texture, in a batch that
// runs before the next frame. Nothing here waits for the GPU unless a readback
// asks for it.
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

#include "rwd3d12.h"
#include "d3d12impl.h"

#define PLUGIN_ID ID_DRIVER

#ifdef RW_D3D12

namespace rw {
namespace d3d12 {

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
	ext->srv = 0xFFFFFFFF;
	return object;
}

static void*
destroyNativeRaster(void *object, int32, int32)
{
	RasterExt *ext = getRasterExt((Raster*)object);
	if(ext->texture){
		if(d12.real)
			flushGpu();	// the GPU may still be reading it
		ext->texture->Release();
		ext->texture = nil;
	}
	if(ext->srv != 0xFFFFFFFF){
		freeSrvSlot(ext->srv);
		ext->srv = 0xFFFFFFFF;
	}
	return object;
}

static void*
copyNativeRaster(void *dst, void *src, int32, int32)
{
	// A copied raster keeps its own texture; the copy is only reached by
	// engine code that then hands the raster to the driver again.
	RasterExt *d = getRasterExt((Raster*)dst);
	RasterExt *s = getRasterExt((Raster*)src);
	*d = *s;
	d->texture = nil;
	d->srv = 0xFFFFFFFF;
	return dst;
}

void
registerNativeRaster(void)
{
	rasterNativeOffset = Raster::registerPlugin(sizeof(RasterExt), ID_RASTERD3D12,
	                                            createNativeRaster, destroyNativeRaster,
	                                            copyNativeRaster);
}

// --- formats -------------------------------------------------------------

struct FormatInfo
{
	int32 dxgi;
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
		info->dxgi = DXGI_FORMAT_R8G8B8A8_UNORM;
		info->bpp = 4;
		break;
	case Raster::C888:
		// Kept at four bytes per texel: the conversion from an image is the
		// same RGBA path, and a texture that is sampled does not care that
		// the alpha byte is 255.
		info->dxgi = DXGI_FORMAT_R8G8B8A8_UNORM;
		info->bpp = 4;
		break;
	case Raster::C1555:
		info->dxgi = DXGI_FORMAT_R8G8B8A8_UNORM;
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

// --- texture creation ----------------------------------------------------

static bool32
createTextureResource(Raster *raster, FormatInfo *info, int32 numLevels, bool32 renderTarget)
{
	RasterExt *ext = getRasterExt(raster);

	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;

	D3D12_RESOURCE_DESC desc;
	memset(&desc, 0, sizeof(desc));
	desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	desc.Width = raster->width;
	desc.Height = raster->height;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = (uint16)numLevels;
	desc.Format = (DXGI_FORMAT)info->dxgi;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
	desc.Flags = renderTarget ? D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
	                          : D3D12_RESOURCE_FLAG_NONE;

	D3D12_CLEAR_VALUE clear;
	memset(&clear, 0, sizeof(clear));
	clear.Format = (DXGI_FORMAT)info->dxgi;

	D3D12_RESOURCE_STATES initialState = renderTarget
		? D3D12_RESOURCE_STATE_RENDER_TARGET
		: D3D12_RESOURCE_STATE_COPY_DEST;

	HRESULT hr = d12.dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
	                                              initialState,
	                                              renderTarget ? &clear : nil,
	                                              IID_PPV_ARGS(&ext->texture));
	if(FAILED(hr)){
		printf("d3d12: texture creation failed (0x%08x) for %dx%d level %d\n",
		       (unsigned)hr, raster->width, raster->height, info->dxgi);
		return 0;
	}

	ext->dxgiFormat = info->dxgi;
	ext->bpp = info->bpp;
	ext->isCompressed = info->compressed;
	ext->numLevels = numLevels;
	ext->isTexture = 1;
	ext->resourceState = (int32)initialState;
	ext->srv = allocSrvSlot();

	D3D12_SHADER_RESOURCE_VIEW_DESC srv;
	memset(&srv, 0, sizeof(srv));
	srv.Format = (DXGI_FORMAT)info->dxgi;
	srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	srv.Texture2D.MostDetailedMip = 0;
	srv.Texture2D.MipLevels = numLevels;
	d12.dev->CreateShaderResourceView(ext->texture, &srv, srvCpu(ext->srv));

	// A texture with no levels uploaded yet is still sampleable; it reads as
	// black rather than as a validation error because the copy-dest state is
	// promoted at first draw.
	return 1;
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

Raster*
rasterCreate(Raster *raster)
{
	recordCall(CALL_RASTER_CREATE);

	RasterExt *ext = getRasterExt(raster);
	ext->srv = 0xFFFFFFFF;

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
	if(!d12.real){
		// The counted fallback keeps the raster shape the engine expects and
		// nothing else; the call log says what would have been created.
		FormatInfo info;
		if(!formatFromRaster(raster, &info))
			goto ret;
		raster->stride = raster->width*info.bpp;
		ext->numLevels = numLevelsFor(raster);
		goto ret;
	}

	{
		FormatInfo info;
		if(!formatFromRaster(raster, &info)){
			RWERROR((ERR_INVRASTER));
			return nil;
		}
		bool32 renderTarget = raster->type == Raster::CAMERATEXTURE;
		if(!createTextureResource(raster, &info, numLevelsFor(raster), renderTarget))
			return nil;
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
		info.dxgi = DXGI_FORMAT_BC1_UNORM;
		info.blockBytes = 8;
	}else if(dxt == 3){
		info.dxgi = DXGI_FORMAT_BC2_UNORM;
		info.blockBytes = 16;
	}else{
		assert(dxt == 5 && "invalid DXT format");
		info.dxgi = DXGI_FORMAT_BC3_UNORM;
		info.blockBytes = 16;
	}
	info.bpp = 0;
	info.compressed = 1;

	RasterExt *ext = getRasterExt(raster);
	ext->srv = 0xFFFFFFFF;
	ext->hasAlpha = hasAlpha;

	// A compressed raster reports a stride that makes stride*height the size
	// of level 0, as the other backends do. The raster arrived with
	// DONTALLOCATE, so its original stride was zero; a later unlock would
	// restore that if it is not set here too.
	raster->stride = ((raster->width+3)/4)*info.blockBytes;
	raster->originalStride = raster->stride;
	raster->depth = 16;

	if(!d12.real){
		ext->numLevels = numLevels;
		ext->isCompressed = 1;
		ext->dxgiFormat = info.dxgi;
		ext->bpp = info.bpp;
		return;
	}
	if(!createTextureResource(raster, &info, numLevels, 0))
		return;
	ext->numLevels = numLevels;
	raster->flags &= ~Raster::DONTALLOCATE;
}

// --- uploads -------------------------------------------------------------

void
flushUploads(void)
{
	// Staging buffers of the batch that just finished may only be released
	// after the GPU has run past them.
	if(d12.uploadPendingCount &&
	   d12.fence->GetCompletedValue() >= d12.uploadPendingFence){
		for(uint32 i = 0; i < d12.uploadPendingCount; i++)
			d12.uploadPending[i]->Release();
		d12.uploadPendingCount = 0;
	}

	if(!d12.uploadOpen)
		return;
	HRESULT hr = d12.uploadList->Close();
	if(FAILED(hr)){
		onDeviceLost(hr);
		return;
	}
	ID3D12CommandList *lists[1] = { d12.uploadList };
	d12.queue->ExecuteCommandLists(1, lists);
	d12.fenceCounter++;
	d12.uploadFence = d12.fenceCounter;
	d12.queue->Signal(d12.fence, d12.fenceCounter);
	d12.uploadOpen = false;

	// The buffers of this batch now belong to the GPU until the fence passes.
	if(d12.uploadPendingCount){
		// Two batches outstanding is already unexpected; wait for the older one
		// rather than drop its references.
		if(d12.fence->GetCompletedValue() < d12.uploadPendingFence){
			d12.fence->SetEventOnCompletion(d12.uploadPendingFence, d12.fenceEvent);
			WaitForSingleObject(d12.fenceEvent, INFINITE);
			fenceWaits++;
		}
		for(uint32 i = 0; i < d12.uploadPendingCount; i++)
			d12.uploadPending[i]->Release();
		d12.uploadPendingCount = 0;
	}
	for(uint32 i = 0; i < d12.uploadStagingCount; i++)
		d12.uploadPending[i] = d12.uploadStaging[i];
	d12.uploadPendingCount = d12.uploadStagingCount;
	d12.uploadStagingCount = 0;
	d12.uploadPendingFence = d12.uploadFence;
}

void
waitForUploads(void)
{
	flushUploads();
	if(d12.uploadPendingCount){
		if(d12.fence->GetCompletedValue() < d12.uploadPendingFence){
			d12.fence->SetEventOnCompletion(d12.uploadPendingFence, d12.fenceEvent);
			WaitForSingleObject(d12.fenceEvent, INFINITE);
			fenceWaits++;
		}
		for(uint32 i = 0; i < d12.uploadPendingCount; i++)
			d12.uploadPending[i]->Release();
		d12.uploadPendingCount = 0;
	}
}

static bool32
ensureUploadBatch(void)
{
	if(d12.uploadList)
		return 1;
	if(FAILED(d12.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                           IID_PPV_ARGS(&d12.uploadAllocator))))
		return 0;
	if(FAILED(d12.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
	                                     d12.uploadAllocator, nil,
	                                     IID_PPV_ARGS(&d12.uploadList))))
		return 0;
	d12.uploadList->Close();
	return 1;
}

bool32
uploadTexture(RasterExt *ext, int32 level, const void *data, uint32 size)
{
	if(ext == nil || ext->texture == nil || data == nil || size == 0)
		return 0;
	if(!ensureUploadBatch())
		return 0;

	if(d12.uploadStagingCount >= nelem(d12.uploadStaging)){
		waitForUploads();
		if(d12.uploadStagingCount >= nelem(d12.uploadStaging))
			return 0;
	}

	// The allocator may only be reset once the batch it fed has finished.
	if(d12.uploadFence != 0 && d12.fence->GetCompletedValue() < d12.uploadFence){
		d12.fence->SetEventOnCompletion(d12.uploadFence, d12.fenceEvent);
		WaitForSingleObject(d12.fenceEvent, INFINITE);
		fenceWaits++;
	}

	if(!d12.uploadOpen){
		if(FAILED(d12.uploadAllocator->Reset()))
			return 0;
		if(FAILED(d12.uploadList->Reset(d12.uploadAllocator, nil)))
			return 0;
		d12.uploadOpen = true;
	}

	D3D12_RESOURCE_DESC desc = ext->texture->GetDesc();

	UINT64 totalBytes = 0;
	UINT64 rowSize = 0;
	UINT32 numRows = 0;
	D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout;
	d12.dev->GetCopyableFootprints(&desc, level, 1, 0, &layout, &numRows, &rowSize, &totalBytes);
	if(totalBytes == 0)
		return 0;

	D3D12_HEAP_PROPERTIES heap;
	memset(&heap, 0, sizeof(heap));
	heap.Type = D3D12_HEAP_TYPE_UPLOAD;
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
	                                           D3D12_RESOURCE_STATE_GENERIC_READ, nil,
	                                           IID_PPV_ARGS(&staging))))
		return 0;

	uint8 *mapped;
	if(FAILED(staging->Map(0, nil, (void**)&mapped))){
		staging->Release();
		return 0;
	}
	// The source is tightly packed; the copy needs the row pitch the driver
	// asked for, which is 256-aligned.
	uint32 rowBytes = (uint32)rowSize;
	uint32 srcRow = size/numRows;
	if(srcRow > rowBytes)
		srcRow = rowBytes;
	for(uint32 r = 0; r < numRows; r++)
		memcpy(mapped + layout.Offset + (uint64)r*layout.Footprint.RowPitch,
		       (const uint8*)data + (uint64)r*srcRow, srcRow);
	staging->Unmap(0, nil);

	ID3D12Resource *tex = ext->texture;

	// The copy needs the texture in COPY_DEST. Everything else is a
	// transition away from whatever the last operation left it in.
	D3D12_RESOURCE_BARRIER b;
	memset(&b, 0, sizeof(b));
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = tex;
	b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	if(ext->resourceState != D3D12_RESOURCE_STATE_COPY_DEST){
		b.Transition.StateBefore = (D3D12_RESOURCE_STATES)ext->resourceState;
		b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
		d12.uploadList->ResourceBarrier(1, &b);
	}

	D3D12_TEXTURE_COPY_LOCATION dst;
	memset(&dst, 0, sizeof(dst));
	dst.pResource = tex;
	dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	dst.SubresourceIndex = (UINT)level;

	D3D12_TEXTURE_COPY_LOCATION src;
	memset(&src, 0, sizeof(src));
	src.pResource = staging;
	src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	src.PlacedFootprint = layout;

	d12.uploadList->CopyTextureRegion(&dst, 0, 0, 0, &src, nil);

	D3D12_RESOURCE_BARRIER toSrv;
	memset(&toSrv, 0, sizeof(toSrv));
	toSrv.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	toSrv.Transition.pResource = tex;
	toSrv.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	toSrv.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
	toSrv.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	d12.uploadList->ResourceBarrier(1, &toSrv);
	ext->resourceState = (int32)D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

	d12.uploadStaging[d12.uploadStagingCount++] = staging;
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
	info.blockBytes = ext->isCompressed ? (ext->dxgiFormat == DXGI_FORMAT_BC1_UNORM ? 8 : 16) : 0;
	return levelSize(raster, &info, level);
}

static bool32
readTexture(RasterExt *ext, int32 level, void *dst, uint32 size)
{
	waitForUploads();
	flushGpu();

	D3D12_RESOURCE_DESC desc = ext->texture->GetDesc();
	UINT64 totalBytes = 0;
	UINT64 rowSize = 0;
	UINT32 numRows = 0;
	D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout;
	d12.dev->GetCopyableFootprints(&desc, level, 1, 0, &layout, &numRows, &rowSize, &totalBytes);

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
	b.Transition.pResource = ext->texture;
	b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	b.Transition.StateBefore = (D3D12_RESOURCE_STATES)ext->resourceState;
	b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
	list->ResourceBarrier(1, &b);

	D3D12_TEXTURE_COPY_LOCATION srcLoc;
	memset(&srcLoc, 0, sizeof(srcLoc));
	srcLoc.pResource = ext->texture;
	srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	srcLoc.SubresourceIndex = (UINT)level;
	D3D12_TEXTURE_COPY_LOCATION dstLoc;
	memset(&dstLoc, 0, sizeof(dstLoc));
	dstLoc.pResource = staging;
	dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	dstLoc.PlacedFootprint = layout;
	list->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nil);

	memset(&b, 0, sizeof(b));
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = ext->texture;
	b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
	b.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
	list->ResourceBarrier(1, &b);
	ext->resourceState = (int32)D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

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

	uint8 *mapped;
	HRESULT hr = staging->Map(0, nil, (void**)&mapped);
	if(SUCCEEDED(hr)){
		uint32 srcRow = size/numRows;
		if(srcRow > (uint32)rowSize)
			srcRow = (uint32)rowSize;
		for(UINT32 r = 0; r < numRows; r++)
			memcpy((uint8*)dst + (uint64)r*srcRow,
			       mapped + layout.Offset + (uint64)r*layout.Footprint.RowPitch,
			       srcRow);
		staging->Unmap(0, nil);
	}

	list->Release();
	alloc->Release();
	staging->Release();
	return SUCCEEDED(hr);
}

uint8*
rasterLock(Raster *raster, int32 level, int32 lockMode)
{
	recordCall(CALL_RASTER_LOCK);
	RasterExt *ext = getRasterExt(raster);

	if(raster->type == Raster::CAMERA){
		// Locking the window's camera reads the presented image back. The
		// pixels are top-down BGRA, which is what the Direct3D 9 path gives
		// its callers too.
		int32 w = d12.width;
		int32 h = d12.height;
		if(w <= 0 || h <= 0)
			return nil;
		uint8 *px = (uint8*)rwMalloc(w*h*4, memHint(MEMDUR_EVENT, ID_DRIVER));
		if(px == nil)
			return nil;
		memset(px, 0, w*h*4);
		if(d12.real)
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
		assert(0 && "d3d12: cannot lock this raster type");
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
	if(read && d12.real && ext->texture){
		if(!readTexture(ext, level, px, size))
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
	         d12.real && ext->texture && raster->pixels){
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

D3D12_CPU_DESCRIPTOR_HANDLE
ensureRasterRtv(Raster *raster)
{
	RasterExt *ext = getRasterExt(raster);
	D3D12_CPU_DESCRIPTOR_HANDLE h;
	h.ptr = (SIZE_T)ext->rtv;
	if(h.ptr == 0){
		h = d12.rtvHeap->GetCPUDescriptorHandleForHeapStart();
		uint32 slot = NUM_BUFFERS + d12.rtvNext++;
		h.ptr += (SIZE_T)slot*d12.rtvStride;
		d12.dev->CreateRenderTargetView(ext->texture, nil, h);
		ext->rtv = (uint64)h.ptr;
	}
	return h;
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
	// Rows go in top-down, the way Direct3D 9 stores them: a Direct3D texture
	// coordinate v=0 is the first row of the data, so the engine's uv pairs -
	// which were written for the Direct3D 9 backend - land on the glyph they
	// name. GL3 walks the image backwards on purpose, because there v=0 is the
	// bottom row and its shader flips v; copying that here put every texture in
	// the device upside down and made each glyph sample an empty row.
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
	bool swapRB = raster->type == Raster::CAMERA;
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
#endif	// RW_D3D12
