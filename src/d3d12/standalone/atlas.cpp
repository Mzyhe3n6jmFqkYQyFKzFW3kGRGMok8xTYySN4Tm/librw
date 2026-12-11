// Atlas probe for the Direct3D 12 texture path.
//
// The HUD text comes out blank while the atlas itself draws, so this check
// separates the two claims that could explain it: what the device actually
// holds for the charset atlas, and where a glyph quad's UVs land in it.
//
// It creates the engine's bitmap Charset, reads the atlas raster back out of
// the device, writes it to atlas-texture.bmp, and prints the formats side by
// side. Then it draws the atlas 1:1 and one glyph cell next to it, and counts
// the pixels each probe rectangle ended up with.
//
//   atlas.cmd
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "../../../rw.h"

extern "C" void PoolBudgetAccountRw(long long) {}
extern "C" void PoolBudgetAccountVideo(long long) {}

static const int WIDTH = 800;
static const int HEIGHT = 600;
static HWND window;

static LRESULT CALLBACK
wndProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam)
{
	if(msg == WM_CLOSE){ DestroyWindow(hwnd); return 0; }
	if(msg == WM_DESTROY){ PostQuitMessage(0); return 0; }
	if(msg == WM_KEYDOWN && wparam == VK_ESCAPE){ PostQuitMessage(0); return 0; }
	return DefWindowProc(hwnd, msg, wparam, lparam);
}

static HWND
createWindow(void)
{
	WNDCLASSA wc;
	memset(&wc, 0, sizeof(wc));
	wc.style = CS_HREDRAW|CS_VREDRAW;
	wc.lpfnWndProc = wndProc;
	wc.hInstance = GetModuleHandleA(nil);
	wc.hCursor = LoadCursor(nil, IDC_ARROW);
	wc.lpszClassName = "reVCd3d12atlas";
	RegisterClassA(&wc);
	RECT r = { 0, 0, WIDTH, HEIGHT };
	AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
	HWND hwnd = CreateWindowA(wc.lpszClassName, "reVC - Direct3D 12 atlas probe",
	                          WS_OVERLAPPEDWINDOW, 80, 80,
	                          r.right - r.left, r.bottom - r.top,
	                          nil, nil, wc.hInstance, nil);
	if(hwnd){
		ShowWindow(hwnd, SW_SHOW);
		UpdateWindow(hwnd);
	}
	return hwnd;
}

// A 32-bit BMP of RGBA rows, top-down in memory.
static void
saveBmpRgba(const char *path, const unsigned char *pixels, int w, int h)
{
	FILE *f = fopen(path, "wb");
	if(f == nil){
		printf("could not write %s\n", path);
		return;
	}
	unsigned int rowBytes = (unsigned int)w*4;
	unsigned int imageSize = rowBytes*h;
	unsigned char header[54];
	memset(header, 0, sizeof(header));
	header[0] = 'B';
	header[1] = 'M';
	*(unsigned int*)(header+2) = 54 + imageSize;
	*(unsigned int*)(header+10) = 54;
	*(unsigned int*)(header+14) = 40;
	*(int*)(header+18) = w;
	*(int*)(header+22) = h;
	*(unsigned short*)(header+26) = 1;
	*(unsigned short*)(header+28) = 32;
	*(unsigned int*)(header+34) = imageSize;
	fwrite(header, 1, sizeof(header), f);
	for(int y = h-1; y >= 0; y--){
		const unsigned char *row = pixels + (size_t)y*rowBytes;
		for(int x = 0; x < w; x++){
			unsigned char bgra[4] = { row[x*4+2], row[x*4+1], row[x*4+0], row[x*4+3] };
			fwrite(bgra, 1, 4, f);
		}
	}
	fclose(f);
	printf("wrote %s (%dx%d)\n", path, w, h);
}

// A 32-bit BMP of BGRA rows, top-down in memory. The camera readback is
// already in the swap chain's order, so the frame dump does not swap channels.
static void
saveBmpBgra(const char *path, const unsigned char *pixels, int w, int h)
{
	FILE *f = fopen(path, "wb");
	if(f == nil){
		printf("could not write %s\n", path);
		return;
	}
	unsigned int rowBytes = (unsigned int)w*4;
	unsigned int imageSize = rowBytes*h;
	unsigned char header[54];
	memset(header, 0, sizeof(header));
	header[0] = 'B';
	header[1] = 'M';
	*(unsigned int*)(header+2) = 54 + imageSize;
	*(unsigned int*)(header+10) = 54;
	*(unsigned int*)(header+14) = 40;
	*(int*)(header+18) = w;
	*(int*)(header+22) = h;
	*(unsigned short*)(header+26) = 1;
	*(unsigned short*)(header+28) = 32;
	*(unsigned int*)(header+34) = imageSize;
	fwrite(header, 1, sizeof(header), f);
	for(int y = h-1; y >= 0; y--)
		fwrite(pixels + (size_t)y*rowBytes, 1, rowBytes, f);
	fclose(f);
	printf("wrote %s (%dx%d)\n", path, w, h);
}

// Opaque pixels in a rectangle of a 32-bit RGBA buffer.
static int
opaquePixels(const unsigned char *pixels, int stridePixels, int w, int h,
             int x0, int y0, int x1, int y1)
{
	int n = 0;
	for(int y = y0; y < y1 && y < h; y++)
		for(int x = x0; x < x1 && x < w; x++)
			if(pixels[(y*stridePixels + x)*4 + 3] > 8)
				n++;
	return n;
}

// Pixels that changed away from the clear colour, in a BGRA framebuffer.
static int
changedPixels(const unsigned char *pixels, int stridePixels, int w, int h,
              int x0, int y0, int x1, int y1)
{
	int n = 0;
	for(int y = y0; y < y1 && y < h; y++)
		for(int x = x0; x < x1 && x < w; x++){
			const unsigned char *p = pixels + (y*stridePixels + x)*4;
			int dr = (int)p[2] - 24, dg = (int)p[1] - 48, db = (int)p[0] - 96;
			if(dr*dr + dg*dg + db*db > 400)
				n++;
		}
	return n;
}

static void
setVertex(rw::d3d12::Im2DVertex &v, float x, float y, float u, float w)
{
	v.setScreenX(x);
	v.setScreenY(y);
	v.setScreenZ(0.0f);
	v.setRecipCameraZ(1.0f);
	v.setColor(255, 255, 255, 255);
	v.setU(u, 1.0f);
	v.setV(w, 1.0f);
}

int
main(void)
{
	printf("d3d12 atlas probe\n");
	window = createWindow();
	if(window == nil)
		return 1;

	if(!rw::Engine::init(nil))
		return 1;

	rw::EngineOpenParams params;
	memset(&params, 0, sizeof(params));
	params.window = window;
	params.width = WIDTH;
	params.height = HEIGHT;

	if(!rw::Engine::open(&params) || !rw::Engine::start())
		return 1;

	rw::Camera *cam = rw::Camera::create();
	rw::Frame *frame = rw::Frame::create();
	rw::V3d origin = { 0.0f, 0.0f, 0.0f };
	frame->translate(&origin);
	cam->setFrame(frame);
	cam->frameBuffer = rw::Raster::create(WIDTH, HEIGHT, 32, rw::Raster::CAMERA);
	cam->zBuffer = rw::Raster::create(WIDTH, HEIGHT, 32, rw::Raster::ZBUFFER);
	cam->nearPlane = 0.5f;
	cam->farPlane = 100.0f;
	cam->fogPlane = 80.0f;

	rw::Charset::open();
	rw::RGBA fg = rw::makeRGBA(255, 255, 255, 255);
	rw::RGBA bg = rw::makeRGBA(0, 0, 0, 0);
	rw::Charset *charset = rw::Charset::create(&fg, &bg);
	if(charset == nil){
		printf("no charset\n");
		return 1;
	}

	rw::Raster *atlas = charset->raster;
	rw::d3d12::RasterExt *ext = rw::d3d12::getRasterExt(atlas);
	printf("\natlas raster: %dx%d format 0x%x depth %d stride %d\n",
	       atlas->width, atlas->height, atlas->format, atlas->depth, atlas->stride);
	printf("atlas resource: dxgiFormat %d (%s), bpp %d, levels %d, srv slot %u\n",
	       ext->dxgiFormat,
	       ext->dxgiFormat == 28 ? "R8G8B8A8_UNORM" : "?",
	       ext->bpp, ext->numLevels, ext->srv);
	printf("shader samples as float4 from a Texture2D, so RGBA in that order\n");

	// The atlas as the device holds it, read back through the same lock a
	// texture takes.
	unsigned char *texels = atlas->lock(0, rw::Raster::LOCKREAD);
	int w = atlas->width, h = atlas->height;
	if(texels == nil){
		printf("could not read the atlas back\n");
		return 1;
	}
	saveBmpRgba("atlas-texture.bmp", texels, w, h);

	// Where the glyphs are in what the device holds, and where the UVs say
	// cell (12,2) - 'D' - is: 9x16 cells, 28 per row.
	int all = opaquePixels(texels, w, w, h, 0, 0, w, h);
	int top = opaquePixels(texels, w, w, h, 0, 0, w, h/2);
	int bottom = opaquePixels(texels, w, w, h, 0, h/2, w, h);
	int cell = opaquePixels(texels, w, w, h, 12*9, 2*16, 12*9+9, 2*16+16);
	int mirrored = opaquePixels(texels, w, w, h, 12*9, h-(2*16+16), 12*9+9, h-2*16);
	printf("\natlas content: %d opaque of %d; top half %d, bottom half %d\n",
	       all, w*h, top, bottom);
	printf("cell (12,2) at x %d..%d y %d..%d: %d opaque\n",
	       12*9, 12*9+9, 2*16, 2*16+16, cell);
	printf("same cell mirrored in v: %d opaque\n", mirrored);

	// A compressed texture through the same path: 64x64 BC1, four 4x4 block
	// rows of four blocks, alternating solid red and green. The HUD numbers
	// come from a TXD, so this is the format that has to work.
	rw::Raster *bc = rw::Raster::create(64, 64, 16,
	                                    rw::Raster::C8888|rw::Raster::TEXTURE|
	                                    rw::Raster::DONTALLOCATE);
	bool bcOk = false;
	if(bc){
		rw::d3d12::allocateDXT(bc, 1, 1, 0);
		unsigned char *blocks = bc->lock(0, rw::Raster::LOCKWRITE|rw::Raster::LOCKNOFETCH);
		if(blocks){
			for(int by = 0; by < 4; by++)
				for(int bx = 0; bx < 4; bx++){
					unsigned char *blk = blocks + (by*4 + bx)*8;
					if((bx + by) & 1){
						blk[0] = 0xE0; blk[1] = 0x07;	// green
					}else{
						blk[0] = 0x00; blk[1] = 0xF8;	// red
					}
					memset(blk+2, 0, 6);	// c1 black, every index 0
				}
			bc->unlock(0);
			bcOk = true;
		}
		printf("bc1 raster: %dx%d format 0x%x stride %d dxgi %d srv %u\n",
		       bc->width, bc->height, bc->format, bc->stride,
		       rw::d3d12::getRasterExt(bc)->dxgiFormat,
		       rw::d3d12::getRasterExt(bc)->srv);
	}

	float u0 = (12*9 + 0.5f)/256.0f;
	float v0 = (2*16 + 0.5f)/256.0f;
	float du = 9.0f/256.0f;
	float dv = 16.0f/256.0f;
	printf("quad UVs for 'D': u %.4f..%.4f  v %.4f..%.4f\n", u0, u0+du, v0, v0+dv);
	atlas->unlock(0);

	// One frame: the atlas 1:1 at the top left, the single cell beside it, a
	// ten times larger copy, and the string.
	rw::RGBA clear = rw::makeRGBA(24, 48, 96, 255);
	cam->clear(&clear, rw::Camera::CLEARIMAGE|rw::Camera::CLEARZ);
	cam->beginUpdate();

	rw::SetRenderStatePtr(rw::TEXTURERASTER, atlas);
	rw::d3d12::Im2DVertex quad[4];
	setVertex(quad[0], 0, 0, 0, 0);
	setVertex(quad[1], 256, 0, 1, 0);
	setVertex(quad[2], 256, 256, 1, 1);
	setVertex(quad[3], 0, 256, 0, 1);
	rw::im2d::RenderPrimitive(rw::PRIMTYPETRIFAN, quad, 4);

	setVertex(quad[0], 300, 40, u0, v0);
	setVertex(quad[1], 309, 40, u0+du, v0);
	setVertex(quad[2], 309, 56, u0+du, v0+dv);
	setVertex(quad[3], 300, 56, u0, v0+dv);
	rw::im2d::RenderPrimitive(rw::PRIMTYPETRIFAN, quad, 4);

	setVertex(quad[0], 300, 80, u0, v0);
	setVertex(quad[1], 390, 80, u0+du, v0);
	setVertex(quad[2], 390, 240, u0+du, v0+dv);
	setVertex(quad[3], 300, 240, u0, v0+dv);
	rw::im2d::RenderPrimitive(rw::PRIMTYPETRIFAN, quad, 4);

	charset->print("D3D12 atlas probe: the quick brown fox", 40, 300, 0);

	// The compressed quad, 64x64 at 1:1, sampling the whole texture.
	if(bcOk){
		rw::SetRenderStatePtr(rw::TEXTURERASTER, bc);
		setVertex(quad[0], 400, 40, 0, 0);
		setVertex(quad[1], 464, 40, 1, 0);
		setVertex(quad[2], 464, 104, 1, 1);
		setVertex(quad[3], 400, 104, 0, 1);
		rw::im2d::RenderPrimitive(rw::PRIMTYPETRIFAN, quad, 4);
	}

	cam->endUpdate();
	cam->showRaster(rw::Raster::FLIPWAITVSYNCH);

	// What the frame got.
	unsigned char *fb = cam->frameBuffer->lock(0, rw::Raster::LOCKREAD);
	if(fb){
		int fw = cam->frameBuffer->width;
		printf("\nframe probes (pixels that differ from the clear colour):\n");
		printf("  atlas 1:1   0..256 x 0..256      %d\n",
		       changedPixels(fb, fw, fw, HEIGHT, 0, 0, 256, 256));
		printf("  cell 1:1    300..309 x 40..56    %d\n",
		       changedPixels(fb, fw, fw, HEIGHT, 300, 40, 309, 56));
		printf("  cell x10    300..390 x 80..240   %d\n",
		       changedPixels(fb, fw, fw, HEIGHT, 300, 80, 390, 240));
		printf("  string      40..390 x 300..316   %d\n",
		       changedPixels(fb, fw, fw, HEIGHT, 40, 300, 390, 316));
		printf("  bc1 1:1     400..464 x 40..104   %d\n",
		       changedPixels(fb, fw, fw, HEIGHT, 400, 40, 464, 104));
		saveBmpBgra("atlas-frame.bmp", fb, fw, cam->frameBuffer->height);
		cam->frameBuffer->unlock(0);
	}

	charset->destroy();
	rw::Charset::close();
	cam->frameBuffer->destroy();
	cam->zBuffer->destroy();
	cam->destroy();
	frame->destroy();
	rw::Engine::stop();
	rw::Engine::close();
	rw::Engine::term();
	if(IsWindow(window))
		DestroyWindow(window);
	return 0;
}
