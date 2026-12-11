// Phase 1 acceptance for the Direct3D 12 platform.
//
// What this proves, in order: a real adapter, device, direct queue, swap chain
// and fence loop; a window that clears to a colour the caller asked for through
// the engine's own camera clear and camera update; and immediate-mode geometry
// - a solid rectangle and a texture - arriving in that same swap chain.
//
// It writes the frame it presented to phase1-frame.bmp, so the picture can be
// looked at without trusting the compositor, and prints the frame time, the
// fence waits and whatever the debug layer had to say.
//
//   phase1.cmd [image.png] [frames]
//
// Build and run it with phase1.cmd next to this file.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "../../../rw.h"

extern "C" void PoolBudgetAccountRw(long long) {}
extern "C" void PoolBudgetAccountVideo(long long) {}

static int windowWidth = 800;
static int windowHeight = 600;
static bool quit;
static HWND window;

static LRESULT CALLBACK
wndProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam)
{
	switch(msg){
	case WM_CLOSE:
		quit = true;
		DestroyWindow(hwnd);
		return 0;
	case WM_DESTROY:
		PostQuitMessage(0);
		return 0;
	case WM_KEYDOWN:
		if(wparam == VK_ESCAPE)
			quit = true;
		return 0;
	}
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
	wc.lpszClassName = "reVCd3d12phase1";
	if(!RegisterClassA(&wc))
		return nil;

	RECT r;
	r.left = 0;
	r.top = 0;
	r.right = windowWidth;
	r.bottom = windowHeight;
	AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);

	HWND hwnd = CreateWindowA(wc.lpszClassName, "reVC - Direct3D 12 phase 1",
	                          WS_OVERLAPPEDWINDOW, 80, 80,
	                          r.right - r.left, r.bottom - r.top,
	                          nil, nil, wc.hInstance, nil);
	if(hwnd){
		ShowWindow(hwnd, SW_SHOW);
		UpdateWindow(hwnd);
	}
	return hwnd;
}

static void
pumpMessages(void)
{
	MSG msg;
	while(PeekMessageA(&msg, nil, 0, 0, PM_REMOVE)){
		if(msg.message == WM_QUIT)
			quit = true;
		TranslateMessage(&msg);
		DispatchMessageA(&msg);
	}
}

static void
setVertex(rw::d3d12::Im2DVertex &v, float x, float y, float u, float w,
          unsigned char r, unsigned char g, unsigned char b, unsigned char a)
{
	v.setScreenX(x);
	v.setScreenY(y);
	v.setScreenZ(0.0f);
	v.setRecipCameraZ(1.0f);
	v.setColor(r, g, b, a);
	v.setU(u, 1.0f);
	v.setV(w, 1.0f);
}

static rw::Raster*
rasterFromFile(const char *path)
{
	rw::Image *image = rw::Image::read(path);
	if(image == nil){
		printf("sprite: could not read %s (Image::read takes the name without an extension)\n", path);
		return nil;
	}

	rw::int32 width, height, depth, format;
	rw::Raster::imageFindRasterFormat(image, rw::Raster::TEXTURE,
	                                  &width, &height, &depth, &format);
	rw::Raster *raster = rw::Raster::create(width, height, depth,
	                                        format|rw::Raster::TEXTURE);
	if(raster){
		raster->setFromImage(image);
		printf("sprite: %s %dx%d depth %d format 0x%x\n", path,
		       width, height, depth, format);
	}else
		printf("sprite: %s could not become a raster\n", path);
	image->destroy();
	return raster;
}

static void saveBmp(const char *path, unsigned char *pixels, int w, int h)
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
	*(int*)(header+22) = h;	// bottom-up: flipped below
	*(unsigned short*)(header+26) = 1;
	*(unsigned short*)(header+28) = 32;
	*(unsigned int*)(header+34) = imageSize;
	fwrite(header, 1, sizeof(header), f);
	// The readback is top-down BGRA, BMP wants bottom-up, and BGRA is what a
	// 32-bit BMP stores.
	for(int y = h-1; y >= 0; y--)
		fwrite(pixels + (size_t)y*rowBytes, 1, rowBytes, f);
	fclose(f);
	printf("frame written to %s\n", path);
}

int
main(int argc, char **argv)
{
	const char *imagePath = argc > 1 ? argv[1] : "res/images/logo_1024";
	int framesToRun = argc > 2 ? atoi(argv[2]) : 240;

	printf("d3d12 phase 1\n");
	if(rw::platform != rw::PLATFORM_D3D12){
		printf("the library was not built with RW_D3D12\n");
		return 1;
	}

	window = createWindow();
	if(window == nil){
		printf("could not create a window\n");
		return 1;
	}

	if(!rw::Engine::init(nil)){
		printf("Engine::init failed\n");
		return 1;
	}

	rw::EngineOpenParams params;
	memset(&params, 0, sizeof(params));
	params.window = window;
	params.width = windowWidth;
	params.height = windowHeight;

	if(!rw::Engine::open(&params)){
		printf("Engine::open failed\n");
		return 1;
	}
	if(!rw::Engine::start()){
		printf("Engine::start failed\n");
		return 1;
	}

	printf("adapter: %s (vendor 0x%04x device 0x%04x), feature level %d, debug layer %s\n",
	       rw::d3d12::deviceInfo.adapter, rw::d3d12::deviceInfo.vendorId,
	       rw::d3d12::deviceInfo.deviceId, rw::d3d12::deviceInfo.featureLevel,
	       rw::d3d12::deviceInfo.debugLayer ? "on" : "off");
	if(!rw::d3d12::deviceInfo.real){
		printf("no real device: this is the counted fallback\n");
		return 1;
	}

	// The camera the frame is drawn through, with the window's raster and a
	// depth buffer. This is the engine's own clear/beginUpdate/endUpdate path,
	// not a raw ClearRenderTargetView in this file.
	rw::Camera *cam = rw::Camera::create();
	if(cam == nil){
		printf("could not create a camera\n");
		return 1;
	}
	rw::Frame *frame = rw::Frame::create();
	rw::V3d origin = { 0.0f, 0.0f, 0.0f };
	frame->translate(&origin);
	cam->setFrame(frame);
	cam->frameBuffer = rw::Raster::create(windowWidth, windowHeight, 32, rw::Raster::CAMERA);
	cam->zBuffer = rw::Raster::create(windowWidth, windowHeight, 32, rw::Raster::ZBUFFER);
	cam->nearPlane = 0.5f;
	cam->farPlane = 100.0f;
	cam->fogPlane = 80.0f;

	rw::Raster *spriteRaster = rasterFromFile(imagePath);
	rw::Texture *sprite = spriteRaster ? rw::Texture::create(spriteRaster) : nil;

	// Im3D: a perspective triangle and a rotating cube, both in world space and
	// both through the object pipeline. The cube's frame carries the rotation;
	// the triangle passes nil, so it sits where its vertices are.
	rw::Frame *cubeFrame = rw::Frame::create();
	rw::V3d cubePos = { 1.2f, 0.0f, 5.0f };
	cubeFrame->translate(&cubePos);

	rw::d3d12::Im3DVertex triangle[3];
	triangle[0].setX(-2.0f); triangle[0].setY(-1.0f); triangle[0].setZ(4.0f);
	triangle[1].setX(-0.6f); triangle[1].setY(-1.0f); triangle[1].setZ(4.0f);
	triangle[2].setX(-1.3f); triangle[2].setY( 1.2f); triangle[2].setZ(4.0f);
	for(int k = 0; k < 3; k++){
		triangle[k].setNormalX(0.0f); triangle[k].setNormalY(0.0f);
		triangle[k].setNormalZ(-1.0f);
		triangle[k].setU(0.0f); triangle[k].setV(0.0f);
	}
	triangle[0].setColor(230, 120, 90, 255);
	triangle[1].setColor(120, 230, 90, 255);
	triangle[2].setColor(90, 120, 230, 255);

	// A unit cube, six faces of two triangles each, each face its own colour so
	// a rotation can be read from a still frame.
	rw::d3d12::Im3DVertex cube[36];
	const float s = 1.0f;
	const float corners[8][3] = {
		{-s,-s,-s}, { s,-s,-s}, { s, s,-s}, {-s, s,-s},
		{-s,-s, s}, { s,-s, s}, { s, s, s}, {-s, s, s},
	};
	const int faces[6][4] = {
		{0,1,2,3}, {5,4,7,6}, {4,0,3,7}, {1,5,6,2}, {3,2,6,7}, {4,5,1,0},
	};
	const unsigned char faceColor[6][3] = {
		{220,80,80}, {80,220,80}, {80,80,220},
		{220,220,80}, {220,80,220}, {80,220,220},
	};
	int vi = 0;
	for(int f = 0; f < 6; f++){
		int order[6] = { faces[f][0], faces[f][1], faces[f][2],
		                 faces[f][0], faces[f][2], faces[f][3] };
		for(int k = 0; k < 6; k++){
			int c = order[k];
			rw::d3d12::Im3DVertex &v = cube[vi++];
			v.setX(corners[c][0]); v.setY(corners[c][1]); v.setZ(corners[c][2]);
			v.setNormalX(0.0f); v.setNormalY(0.0f); v.setNormalZ(0.0f);
			v.setU(0.0f); v.setV(0.0f);
			v.setColor(faceColor[f][0], faceColor[f][1], faceColor[f][2], 255);
		}
	}

	// The colour the window is asked to clear to. A screenshot of a colour that
	// is not white is the cheapest way to see that the clear value travelled.
	rw::RGBA clearColour = rw::makeRGBA(24, 48, 96, 255);
	printf("clear colour: %d %d %d %d\n", clearColour.red, clearColour.green,
	       clearColour.blue, clearColour.alpha);

	LARGE_INTEGER freq, start, now;
	QueryPerformanceFrequency(&freq);
	QueryPerformanceCounter(&start);

	for(int i = 0; i < framesToRun; i++){
		pumpMessages();
		if(quit)
			break;

		cam->clear(&clearColour, rw::Camera::CLEARIMAGE|rw::Camera::CLEARZ);
		cam->beginUpdate();

		// The 3D half: depth tested, world space, untinted.
		rw::SetRenderStatePtr(rw::TEXTURERASTER, nil);
		rw::SetRenderState(rw::ALPHATESTFUNC, rw::ALPHAALWAYS);
		rw::SetRenderState(rw::FOGENABLE, 0);
		rw::im3d::Transform(triangle, 3, nil, rw::im3d::EVERYTHING);
		rw::im3d::RenderPrimitive(rw::PRIMTYPETRILIST);
		rw::im3d::End();

		float angle = i*0.02f;
		rw::V3d axis = { 0.35f, 1.0f, 0.2f };
		cubeFrame->matrix.setIdentity();
		cubeFrame->translate(&cubePos);
		cubeFrame->rotate(&axis, angle);
		rw::im3d::Transform(cube, 36, cubeFrame->getLTM(), rw::im3d::EVERYTHING);
		rw::im3d::RenderPrimitive(rw::PRIMTYPETRILIST);
		rw::im3d::End();

		// A solid rectangle, no texture bound.
		rw::SetRenderStatePtr(rw::TEXTURERASTER, nil);
		rw::d3d12::Im2DVertex rect[4];
		float x0 = 40.0f, y0 = 40.0f, x1 = 360.0f, y1 = 160.0f;
		setVertex(rect[0], x0, y0, 0.0f, 0.0f, 230, 200, 120, 255);
		setVertex(rect[1], x1, y0, 0.0f, 0.0f, 230, 200, 120, 255);
		setVertex(rect[2], x1, y1, 0.0f, 0.0f, 230, 200, 120, 255);
		setVertex(rect[3], x0, y1, 0.0f, 0.0f, 230, 200, 120, 255);
		rw::im2d::RenderPrimitive(rw::PRIMTYPETRIFAN, rect, 4);

		// The sprite, from the texture loaded above, where it does not cover
		// the cube.
		if(sprite){
			rw::SetRenderStatePtr(rw::TEXTURERASTER, sprite->raster);
			rw::d3d12::Im2DVertex quad[4];
			float sx = 20.0f, sy = 440.0f, sw = 240.0f, sh = 140.0f;
			setVertex(quad[0], sx, sy, 0.0f, 0.0f, 255, 255, 255, 255);
			setVertex(quad[1], sx+sw, sy, 1.0f, 0.0f, 255, 255, 255, 255);
			setVertex(quad[2], sx+sw, sy+sh, 1.0f, 1.0f, 255, 255, 255, 255);
			setVertex(quad[3], sx, sy+sh, 0.0f, 1.0f, 255, 255, 255, 255);
			rw::im2d::RenderPrimitive(rw::PRIMTYPETRIFAN, quad, 4);
		}

		cam->endUpdate();
		cam->showRaster(rw::Raster::FLIPWAITVSYNCH);
	}

	QueryPerformanceCounter(&now);
	double seconds = (double)(now.QuadPart - start.QuadPart)/(double)freq.QuadPart;

	// Read the frame out of the swap chain and keep it, so the report has a
	// picture rather than a description of one.
	if(cam->frameBuffer){
		unsigned char *pixels = (unsigned char*)cam->frameBuffer->lock(0, rw::Raster::LOCKREAD);
		if(pixels){
			saveBmp("phase1-frame.bmp", pixels, cam->frameBuffer->width,
			        cam->frameBuffer->height);
			cam->frameBuffer->unlock(0);
		}
	}

	printf("\nframes presented: %llu\n", (unsigned long long)rw::d3d12::framesPresented);
	printf("fence waits: %llu\n", (unsigned long long)rw::d3d12::fenceWaits);
	if(rw::d3d12::framesPresented > 0)
		printf("wall time: %.2f s, %.2f ms/frame, last frame %.2f ms\n",
		       seconds, seconds*1000.0/rw::d3d12::framesPresented,
		       rw::d3d12::lastFrameMs);
	printf("validation: %llu errors, %llu warnings\n",
	       (unsigned long long)rw::d3d12::validationErrors,
	       (unsigned long long)rw::d3d12::validationWarnings);
	printf("draws: im2d primitive %llu, indexed %llu\n",
	       (unsigned long long)rw::d3d12::callCounts[rw::d3d12::CALL_DEVICE_IM2DPRIMITIVE],
	       (unsigned long long)rw::d3d12::callCounts[rw::d3d12::CALL_DEVICE_IM2DINDEXEDPRIMITIVE]);
	printf("gpu: %llu draw calls, %llu triangles\n",
	       (unsigned long long)rw::d3d12::drawCalls,
	       (unsigned long long)rw::d3d12::drawnTriangles);

	if(sprite)
		sprite->destroy();	// destroys its raster with it
	else if(spriteRaster)
		spriteRaster->destroy();
	if(cam->frameBuffer) cam->frameBuffer->destroy();
	if(cam->zBuffer) cam->zBuffer->destroy();
	cam->destroy();
	frame->destroy();

	rw::Engine::stop();
	rw::Engine::close();
	rw::Engine::term();

	if(IsWindow(window))
		DestroyWindow(window);

	return 0;
}
