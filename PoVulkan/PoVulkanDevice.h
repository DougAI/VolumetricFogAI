#pragma once

#include "PoGlfw.h"
#include "PoVulkanSwapchain.h"
#include "PoGameObject.h"
#include "PoTexture.h"
#include "PoMesh.h"
#include "PoWindow.h"
#include "PoSlang.h"
#include "PoVulkanPipeline.h"
#include "PoGui.h"
#include "PoGpuCaps.h"
#include "PoGpuTimer.h"
#include "PoFogScene.h"
#include "PoFogCapture.h"
#include "PoFogNet.h"
#include "PoFogFroxel.h"
#include "PoFogReplay.h"

#include <array>
#include <vector>

struct SPoSlangResources;
struct SPoSlangState;

struct SPoWindowId
{
	int mId = -1;

	static int sUniqueIdSeed;
	bool operator==(SPoWindowId const &other) { return other.mId == mId; }
};

struct SPoVulkanWindowSettings
{
	SPoVulkanSwapchainSettings mSwapchain;
	std::array<SPoGameObjectSettings, NPoGameObjectBehavior::gk_max_game_objects> mGameObjects;
	SPoGuiSettings mGui;
	SPoGpuTimerSettings mGpuTimer;
	SPoFogSceneSettings mFogScene;
	SPoFogCaptureSettings mFogCapture;
	SPoFogNetSettings mFogNet;
	SPoFogFroxelSettings mFogFroxel;
	SPoVulkanPipelineSettings mPipeline = {};
	static int const skMaxShaders = 10;
};

struct SPoVulkanWindowState
{
	GLFWwindow *mpWindow = nullptr;
	std::array<SPoGameObjectState, NPoGameObjectBehavior::gk_max_game_objects> mGameObjects;
	SPoVulkanSwapchainState mSwapchain;
	int mCurrentFrame = 0;
	bool mFramebufferResized = false;
	SSwapchainSupportDetails mSwapchainSupportDetails = {};
	SPoWindowId mUniqueId = {};
	SPoGuiState mGui = {};
	SPoGpuTimerState mGpuTimer = {};
	SPoFogSceneState mFogScene = {};
	SPoFogCaptureState mFogCapture = {};
	SPoFogNetState mFogNet = {};
	SPoFogFroxelState mFogFroxel = {};
	SPoFogReplayState mFogReplay = {};
};

struct SPoVulkanWindowResources
{
	VkSurfaceKHR mSurface = VK_NULL_HANDLE;
	SPoVulkanSwapchainResources mSwapchain;
	VkDescriptorSetLayout mDescriptorSetLayout = VK_NULL_HANDLE;
	VkPipelineLayout mPipelineLayout = VK_NULL_HANDLE;
	VkPipeline mGraphicsPipeline = VK_NULL_HANDLE;
	VkCommandPool mCommandPool = VK_NULL_HANDLE;
	VkDescriptorPool mDescriptorPool = VK_NULL_HANDLE;
	std::vector<VkCommandBuffer> mCommandBuffers;
	std::vector<VkSemaphore> mImageAvailableSemaphores;
	std::vector<VkSemaphore> mRenderFinishedSemaphores;
	std::vector<VkFence> mInFlightFences;
	std::array<SPoGameObjectResources, NPoGameObjectBehavior::gk_max_game_objects> mGameObjects;
	SPoGuiResources mGui = {};
	SPoGpuTimerResources mGpuTimer = {};
	SPoFogSceneResources mFogScene = {};
	SPoFogCaptureResources mFogCapture = {};
	SPoFogNetResources mFogNet = {};
	SPoFogFroxelResources mFogFroxel = {};
	SPoFogReplayResources mFogReplay = {};
};

struct SPoVulkanDeviceSettings
{
	std::vector<const char *> mDeviceExtensions = {
		VK_KHR_SWAPCHAIN_EXTENSION_NAME,
		VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME
	};

	SPoTextureSettings mTexture;
	SPoMeshCollectionSettings mMeshCollection;
	SPoTextureCollectionSettings mTextureCollection;

	SPoVulkanWindowSettings mWindowsSettings;
	SPoSlangSettings mSlang;
	SPoVulkanPipelineSettings mPipeline;
	std::string mCachePath = "shaders/pipelines.cache";

};

struct SPoVulkanDeviceState
{
	VkInstance mInstance = VK_NULL_HANDLE;

	VkPhysicalDevice mPhysicalDevice = VK_NULL_HANDLE;
	SPoGpuCaps mGpuCaps = {};
	SQueueFamilyIndices mQueueFamilyIndices = {};
	// note this is managed by the logical device
	VkQueue mGraphicsQueue;
	VkQueue mPresentQueue;
	std::vector<SPoVulkanWindowState> mWindowStateVector;


	VkSampleCountFlagBits mMsaaCount = VK_SAMPLE_COUNT_1_BIT;
	VkPhysicalDeviceMemoryProperties mMemoryProperties;
	VkSurfaceFormatKHR mSurfaceFormat = {};
	VkFormat mDepthFormat = {};
	SPoTextureState mTexture;
	SPoMeshCollectionState mMeshCollection;
	SPoTextureCollectionState mTextureCollection;
	SPoSlangState mSlang;
	SPoVulkanPipelineState mPipeline;
};

struct SPoVulkanDeviceResources
{
	VkDevice mLogicalDevice = VK_NULL_HANDLE;
	SPoTextureResources mTexture;
	SPoMeshCollectionResources mMeshCollection;
	SPoTextureCollectionResources mTextureCollection;
	VkCommandPool mCommandPool = VK_NULL_HANDLE;
	std::vector<VkCommandBuffer> mCommandBuffers;
	std::vector<SPoVulkanWindowResources> mWindowResourcesVector;
	SPoSlangResources mSlang;
	SPoVulkanPipelineResources mPipeline;
	VkPipelineCache mCache;
};

namespace NPoVulkanDeviceBehavior
{
	SQueueFamilyIndices find_queue_families(VkSurfaceKHR surface, VkPhysicalDevice device);

	void create_image(VkImage &outImage, VkDeviceMemory &outImageMemory, VkDevice logicalDevice, uint32_t width, uint32_t height, uint32_t mipLevels, VkSampleCountFlagBits numSamples, VkFormat format, VkImageTiling tiling, VkImageUsageFlags usage,
		VkMemoryPropertyFlags properties, VkPhysicalDeviceMemoryProperties const &memoryProperties);
	VkImageView create_image_view(VkDevice device, VkImage image, VkFormat format, VkImageAspectFlags aspectFlags, uint32_t mipLevels);
	
	void transition_image_layout_command(VkCommandBuffer commandBuffer, VkImage image, VkFormat format, VkImageLayout oldLayout, VkImageLayout newLayout, uint32_t mipLevels);
	void transition_image_layout(VkDevice device, VkCommandPool commandPool, VkQueue graphicsQueue, VkImage image, VkFormat format, VkImageLayout oldLayout, VkImageLayout newLayout, uint32_t mipLevels);


	void begin_command_buffer(VkCommandBuffer commandBuffer, VkCommandBufferUsageFlags const flags);
	void begin_rendering(VkCommandBuffer commandBuffer, VkImage swapChainResolveImage, VkImage swapChainColorImage, VkImageView swapChainResolveImageView, VkImageView swapChainColorImageView, VkImageView swapChainDepthImageView, VkExtent2D const extent, VkFormat const colorFormat, VkClearValue const *pColorClear, VkClearValue const *pDepthClear);

	void create_dynamic_graphcs_pipeline_from_layouts(VkPipeline &outGraphicsPipeline, VkPipelineLayout const pipelineLayout,
		VkPipelineCache cache, VkDevice device,
		SPoSlangState const &slangState, SPoSlangResources &slangResources, char const *pShaderFile,
		VkSampleCountFlagBits const msaaSamples, VkFormat const colorFormat, VkFormat const depthFormat);
	void create_dynamic_graphics_pipeline(VkPipelineLayout &outPipelineLayout, VkPipeline &outGraphicsPipeline,
		VkPipelineCache cache, VkDevice device, VkDescriptorSetLayout descriptorSetLayout,
		SPoSlangState const &slangState, SPoSlangResources &slangResources, char const *pShaderFile,
		VkSampleCountFlagBits const msaaSamples, VkFormat const colorFormat, VkFormat const depthFormat);
	void create_command_buffers(std::vector<VkCommandBuffer> &outCommandBuffers, VkDevice device, VkCommandPool commandPool, int const imageCount);
	void create_buffer(VkBuffer &inOutBuffer, VkDeviceMemory &inOutBufferMemory, VkDevice device, VkDeviceSize const size, VkBufferUsageFlags const usage, VkMemoryPropertyFlags const properties, VkPhysicalDeviceMemoryProperties const &memoryProperties);
	void copy_buffer_to_image(VkImage image, VkBuffer buffer, VkDevice device, VkCommandPool commandPool, VkQueue graphicsQueue, uint32_t const width, uint32_t const height);
	void generate_mipmaps(VkImage image, VkDevice device, VkPhysicalDevice physicalDevice, VkCommandPool commandPool, VkQueue graphicsQueue,
		VkFormat const imageFormat, int32_t const texWidth, int32_t const texHeight, uint32_t const mipLevels);
	void copy_buffer(VkBuffer dstBuffer, VkBuffer srcBuffer, VkDevice device, VkCommandPool commandPool, VkQueue graphicsQueue, VkDeviceSize const deviceSize);

	SPoVulkanDeviceState init(SPoVulkanDeviceResources &outResources, SPoVulkanDeviceSettings const &settings, VkInstance instance, GLFWwindow *pWindow);
	void cleanup(SPoVulkanDeviceResources &inOutResources, SPoVulkanDeviceState &inOutState, SPoVulkanDeviceSettings const &settings);

	//void draw_frame(SPoVulkanDeviceResources &inOutResources, SPoVulkanDeviceState &inOutState, SPoVulkanDeviceSettings const &settings);
	void recreate_swap_chains_for_resize(SPoVulkanDeviceResources &inOutResources, SPoVulkanDeviceState &inOutState, SPoVulkanDeviceSettings const &settings, GLFWwindow *pWindow);

	void add_window(SPoVulkanDeviceResources &inOutResources, SPoVulkanDeviceState &inOutState, SPoVulkanDeviceSettings const &settings, GLFWwindow *pWindow);
	void close_window(SPoVulkanDeviceResources &inOutResources, SPoVulkanDeviceState &inOutState, SPoVulkanDeviceSettings const &settings, GLFWwindow *pWindow);
	void draw_window_frames(SPoVulkanDeviceResources &inOutResources, SPoVulkanDeviceState &inOutState, SPoVulkanDeviceSettings const &settings);
}