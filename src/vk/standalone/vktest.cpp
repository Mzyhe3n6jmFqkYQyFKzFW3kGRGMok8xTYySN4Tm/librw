// Phase 0 acceptance for the Vulkan side: an instance, a device, and one frame
// cleared offscreen.
//
// It is deliberately not a window and not a librw platform yet. What it proves
// is that this machine's SDK can create a device through the validation layer
// and that a cleared colour comes back exactly as asked, which is the layer
// everything in the plan's phase 5 sits on.
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include <vulkan/vulkan.h>

#define WIDTH 256
#define HEIGHT 256

static VkInstance instance;
static VkDebugUtilsMessengerEXT messenger;
static VkPhysicalDevice physicalDevice;
static VkDevice device;
static VkQueue queue;
static uint32_t queueFamily;
static VkImage image;
static VkDeviceMemory imageMemory;
static VkImageView imageView;
static VkRenderPass renderPass;
static VkFramebuffer framebuffer;
static VkCommandPool commandPool;
static VkCommandBuffer commandBuffer;
static VkBuffer readback;
static VkDeviceMemory readbackMemory;
static VkFence fence;

static int validationErrors;
static int validationWarnings;

static VKAPI_ATTR VkBool32 VKAPI_CALL
debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
              VkDebugUtilsMessageTypeFlagsEXT,
              const VkDebugUtilsMessengerCallbackDataEXT *data,
              void *)
{
	if(severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT){
		validationErrors++;
		printf("  [validation:error] %s\n", data->pMessage);
	}else if(severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT){
		validationWarnings++;
		printf("  [validation:warn] %s\n", data->pMessage);
	}
	return VK_FALSE;
}

// Everything a run creates is a file-scope handle, so the teardown can clean up
// a partial run as easily as a complete one.
static void
shutdown(void)
{
	if(device){
		if(fence) vkDestroyFence(device, fence, nullptr);
		if(readback) vkDestroyBuffer(device, readback, nullptr);
		if(readbackMemory) vkFreeMemory(device, readbackMemory, nullptr);
		if(commandPool) vkDestroyCommandPool(device, commandPool, nullptr);
		if(framebuffer) vkDestroyFramebuffer(device, framebuffer, nullptr);
		if(renderPass) vkDestroyRenderPass(device, renderPass, nullptr);
		if(imageView) vkDestroyImageView(device, imageView, nullptr);
		if(image) vkDestroyImage(device, image, nullptr);
		if(imageMemory) vkFreeMemory(device, imageMemory, nullptr);
		vkDestroyDevice(device, nullptr);
	}
	if(messenger){
		PFN_vkDestroyDebugUtilsMessengerEXT destroy =
			(PFN_vkDestroyDebugUtilsMessengerEXT)
			vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT");
		if(destroy)
			destroy(instance, messenger, nullptr);
	}
	if(instance)
		vkDestroyInstance(instance, nullptr);
}

// The first memory type that has every bit the resource asked for.
static int
findMemoryType(VkPhysicalDeviceMemoryProperties *props, uint32_t wanted)
{
	for(uint32_t i = 0; i < props->memoryTypeCount; i++)
		if((props->memoryTypes[i].propertyFlags & wanted) == wanted)
			return (int)i;
	return -1;
}

static const char*
deviceTypeName(VkPhysicalDeviceType type)
{
	switch(type){
	case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated gpu";
	case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return "discrete gpu";
	case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return "virtual gpu";
	case VK_PHYSICAL_DEVICE_TYPE_CPU:            return "cpu";
	default:                                     return "other";
	}
}

// A failed call ends the run; main tears down whatever exists by then.
#define CHECK(expr) do { \
	VkResult r_ = (expr); \
	if(r_ != VK_SUCCESS){ \
		printf("  FAILED %s: VkResult %d\n", #expr, (int)r_); \
		return 1; \
	} \
} while(0)

static int
run(void)
{
	// Instance.
	uint32_t layerCount = 0;
	vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
	VkLayerProperties *layers = (VkLayerProperties*)calloc(layerCount ? layerCount : 1,
	                                                       sizeof(VkLayerProperties));
	if(layerCount)
		vkEnumerateInstanceLayerProperties(&layerCount, layers);
	int haveValidation = 0;
	for(uint32_t i = 0; i < layerCount; i++)
		if(strcmp(layers[i].layerName, "VK_LAYER_KHRONOS_validation") == 0)
			haveValidation = 1;

	uint32_t extCount = 0;
	vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
	VkExtensionProperties *exts = (VkExtensionProperties*)calloc(extCount ? extCount : 1,
	                                                             sizeof(VkExtensionProperties));
	if(extCount)
		vkEnumerateInstanceExtensionProperties(nullptr, &extCount, exts);
	int haveDebugUtils = 0;
	for(uint32_t i = 0; i < extCount; i++)
		if(strcmp(exts[i].extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0)
			haveDebugUtils = 1;

	printf("instance:\n");
	printf("  layers available: %u, validation layer: %s\n",
	       layerCount, haveValidation ? "present" : "MISSING");
	printf("  VK_EXT_debug_utils: %s\n", haveDebugUtils ? "present" : "MISSING");

	const char *enabledLayers[1];
	uint32_t enabledLayerCount = 0;
	if(haveValidation)
		enabledLayers[enabledLayerCount++] = "VK_LAYER_KHRONOS_validation";
	const char *enabledExts[1];
	uint32_t enabledExtCount = 0;
	if(haveDebugUtils)
		enabledExts[enabledExtCount++] = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;

	VkApplicationInfo app = {};
	app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
	app.pApplicationName = "librw backend phase 0";
	app.apiVersion = VK_API_VERSION_1_1;

	VkInstanceCreateInfo instInfo = {};
	instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
	instInfo.pApplicationInfo = &app;
	instInfo.enabledLayerCount = enabledLayerCount;
	instInfo.ppEnabledLayerNames = enabledLayers;
	instInfo.enabledExtensionCount = enabledExtCount;
	instInfo.ppEnabledExtensionNames = enabledExts;
	CHECK(vkCreateInstance(&instInfo, nullptr, &instance));

	if(haveDebugUtils){
		VkDebugUtilsMessengerCreateInfoEXT dbg = {};
		dbg.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
		dbg.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
		                      VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
		dbg.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
		                  VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
		                  VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
		dbg.pfnUserCallback = debugCallback;
		PFN_vkCreateDebugUtilsMessengerEXT create =
			(PFN_vkCreateDebugUtilsMessengerEXT)
			vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
		if(create)
			create(instance, &dbg, nullptr, &messenger);
	}

	// Physical device: the first one with a graphics queue.
	printf("\nphysical devices:\n");
	uint32_t deviceCount = 0;
	CHECK(vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr));
	if(deviceCount == 0){
		printf("  none\n");
		return 1;
	}
	VkPhysicalDevice *devices = (VkPhysicalDevice*)calloc(deviceCount,
	                                                     sizeof(VkPhysicalDevice));
	CHECK(vkEnumeratePhysicalDevices(instance, &deviceCount, devices));
	for(uint32_t i = 0; i < deviceCount; i++){
		VkPhysicalDeviceProperties props;
		vkGetPhysicalDeviceProperties(devices[i], &props);
		printf("  %u: %s (%s), api %u.%u.%u\n", i, props.deviceName,
		       deviceTypeName(props.deviceType),
		       VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion),
		       VK_VERSION_PATCH(props.apiVersion));
		if(physicalDevice == VK_NULL_HANDLE){
			uint32_t familyCount = 0;
			vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &familyCount, nullptr);
			VkQueueFamilyProperties *families =
				(VkQueueFamilyProperties*)calloc(familyCount,
				                                 sizeof(VkQueueFamilyProperties));
			vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &familyCount, families);
			for(uint32_t f = 0; f < familyCount; f++)
				if((families[f].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
				   physicalDevice == VK_NULL_HANDLE){
					physicalDevice = devices[i];
					queueFamily = f;
				}
			free(families);
		}
	}
	free(devices);
	if(physicalDevice == VK_NULL_HANDLE){
		printf("  no device with a graphics queue\n");
		return 1;
	}

	VkPhysicalDeviceProperties props;
	vkGetPhysicalDeviceProperties(physicalDevice, &props);
	printf("\nchosen device:\n");
	printf("  name:        %s\n", props.deviceName);
	printf("  type:        %s\n", deviceTypeName(props.deviceType));
	printf("  api version: %u.%u.%u\n", VK_VERSION_MAJOR(props.apiVersion),
	       VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion));
	printf("  driver:      %u.%u.%u\n", (props.driverVersion >> 22) & 0x3FF,
	       (props.driverVersion >> 12) & 0x3FF, props.driverVersion & 0xFFF);
	printf("  queue family %u has a graphics queue\n", queueFamily);
	if(props.apiVersion < VK_API_VERSION_1_1){
		printf("  the device is older than 1.1, which the backend will need\n");
		return 1;
	}

	float priority = 1.0f;
	VkDeviceQueueCreateInfo queueInfo = {};
	queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
	queueInfo.queueFamilyIndex = queueFamily;
	queueInfo.queueCount = 1;
	queueInfo.pQueuePriorities = &priority;

	VkDeviceCreateInfo devInfo = {};
	devInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
	devInfo.queueCreateInfoCount = 1;
	devInfo.pQueueCreateInfos = &queueInfo;
	CHECK(vkCreateDevice(physicalDevice, &devInfo, nullptr, &device));
	vkGetDeviceQueue(device, queueFamily, 0, &queue);

	// Image, memory, view.
	VkImageCreateInfo imageInfo = {};
	imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	imageInfo.imageType = VK_IMAGE_TYPE_2D;
	imageInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
	imageInfo.extent.width = WIDTH;
	imageInfo.extent.height = HEIGHT;
	imageInfo.extent.depth = 1;
	imageInfo.mipLevels = 1;
	imageInfo.arrayLayers = 1;
	imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
	imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
	imageInfo.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	CHECK(vkCreateImage(device, &imageInfo, nullptr, &image));

	VkMemoryRequirements requirements;
	vkGetImageMemoryRequirements(device, image, &requirements);
	VkPhysicalDeviceMemoryProperties memory;
	vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memory);
	int memoryType = findMemoryType(&memory, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	if(memoryType < 0){
		printf("  no device local memory type\n");
		return 1;
	}
	VkMemoryAllocateInfo allocInfo = {};
	allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	allocInfo.allocationSize = requirements.size;
	allocInfo.memoryTypeIndex = (uint32_t)memoryType;
	CHECK(vkAllocateMemory(device, &allocInfo, nullptr, &imageMemory));
	CHECK(vkBindImageMemory(device, image, imageMemory, 0));

	VkImageViewCreateInfo viewInfo = {};
	viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	viewInfo.image = image;
	viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
	viewInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
	viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	viewInfo.subresourceRange.levelCount = 1;
	viewInfo.subresourceRange.layerCount = 1;
	CHECK(vkCreateImageView(device, &viewInfo, nullptr, &imageView));

	// A render pass whose clear is the frame.
	VkAttachmentDescription attachment = {};
	attachment.format = VK_FORMAT_R8G8B8A8_UNORM;
	attachment.samples = VK_SAMPLE_COUNT_1_BIT;
	attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	attachment.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

	VkAttachmentReference reference = {};
	reference.attachment = 0;
	reference.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

	VkSubpassDescription subpass = {};
	subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
	subpass.colorAttachmentCount = 1;
	subpass.pColorAttachments = &reference;

	VkRenderPassCreateInfo passInfo = {};
	passInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
	passInfo.attachmentCount = 1;
	passInfo.pAttachments = &attachment;
	passInfo.subpassCount = 1;
	passInfo.pSubpasses = &subpass;
	CHECK(vkCreateRenderPass(device, &passInfo, nullptr, &renderPass));

	VkFramebufferCreateInfo fbInfo = {};
	fbInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
	fbInfo.renderPass = renderPass;
	fbInfo.attachmentCount = 1;
	fbInfo.pAttachments = &imageView;
	fbInfo.width = WIDTH;
	fbInfo.height = HEIGHT;
	fbInfo.layers = 1;
	CHECK(vkCreateFramebuffer(device, &fbInfo, nullptr, &framebuffer));

	// Read-back buffer, so the clear is checked and not just claimed.
	VkBufferCreateInfo bufferInfo = {};
	bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	bufferInfo.size = WIDTH*HEIGHT*4;
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	CHECK(vkCreateBuffer(device, &bufferInfo, nullptr, &readback));
	vkGetBufferMemoryRequirements(device, readback, &requirements);
	int hostType = findMemoryType(&memory, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
	                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	if(hostType < 0){
		printf("  no host visible memory type\n");
		return 1;
	}
	allocInfo.allocationSize = requirements.size;
	allocInfo.memoryTypeIndex = (uint32_t)hostType;
	CHECK(vkAllocateMemory(device, &allocInfo, nullptr, &readbackMemory));
	CHECK(vkBindBufferMemory(device, readback, readbackMemory, 0));

	// Record: clear, then copy the image out.
	VkCommandPoolCreateInfo poolInfo = {};
	poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	poolInfo.queueFamilyIndex = queueFamily;
	CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool));

	VkCommandBufferAllocateInfo cmdInfo = {};
	cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	cmdInfo.commandPool = commandPool;
	cmdInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cmdInfo.commandBufferCount = 1;
	CHECK(vkAllocateCommandBuffers(device, &cmdInfo, &commandBuffer));

	VkCommandBufferBeginInfo beginInfo = {};
	beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	CHECK(vkBeginCommandBuffer(commandBuffer, &beginInfo));

	VkClearValue clear;
	clear.color.float32[0] = 0.25f;
	clear.color.float32[1] = 0.50f;
	clear.color.float32[2] = 0.75f;
	clear.color.float32[3] = 1.00f;

	VkRenderPassBeginInfo passBegin = {};
	passBegin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
	passBegin.renderPass = renderPass;
	passBegin.framebuffer = framebuffer;
	passBegin.renderArea.extent.width = WIDTH;
	passBegin.renderArea.extent.height = HEIGHT;
	passBegin.clearValueCount = 1;
	passBegin.pClearValues = &clear;
	vkCmdBeginRenderPass(commandBuffer, &passBegin, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdEndRenderPass(commandBuffer);

	VkBufferImageCopy region = {};
	region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	region.imageSubresource.layerCount = 1;
	region.imageExtent.width = WIDTH;
	region.imageExtent.height = HEIGHT;
	region.imageExtent.depth = 1;
	vkCmdCopyImageToBuffer(commandBuffer, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
	                       readback, 1, &region);
	CHECK(vkEndCommandBuffer(commandBuffer));

	VkFenceCreateInfo fenceInfo = {};
	fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
	CHECK(vkCreateFence(device, &fenceInfo, nullptr, &fence));
	VkSubmitInfo submit = {};
	submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers = &commandBuffer;
	CHECK(vkQueueSubmit(queue, 1, &submit, fence));
	CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));

	// The centre pixel must be the colour the render pass was told to clear to.
	void *mapped;
	CHECK(vkMapMemory(device, readbackMemory, 0, VK_WHOLE_SIZE, 0, &mapped));
	uint8_t *pixels = (uint8_t*)mapped;
	uint8_t *centre = pixels + ((HEIGHT/2)*WIDTH + WIDTH/2)*4;
	printf("\nframebuffer:\n");
	printf("  cleared %ux%u, centre pixel rgba = %u %u %u %u\n",
	       (unsigned)WIDTH, (unsigned)HEIGHT,
	       centre[0], centre[1], centre[2], centre[3]);
	int colourOk = centre[0] > 62 && centre[0] < 66 &&
	               centre[1] > 126 && centre[1] < 130 &&
	               centre[2] > 189 && centre[2] < 193 &&
	               centre[3] == 255;
	vkUnmapMemory(device, readbackMemory);
	printf("  clear value matches what was asked for: %s\n", colourOk ? "yes" : "NO");
	return colourOk ? 0 : 1;
}

int
main(void)
{
	int status = run();
	shutdown();
	printf("\nvalidation: %d error(s), %d warning(s)\n", validationErrors,
	       validationWarnings);
	if(validationErrors)
		status = 1;
	printf("\n%s\n", status == 0 ? "PASSED" : "FAILED");
	return status;
}
