#pragma once

#include "PoGlfw.h"

#include <string>
#include <filesystem>

struct SPoTextureHandle;

// TODO : I am thinking I might want to rename these as PoVulkanTextures since they are very specific to vulkan implementation
// the instinct is that game code will probably just want to have an opaque texture

// TODO : Move this to its own header file
enum class EPoMipmapCreationType : uint8_t
{
	None,
	Max

};

struct SPoTextureSettings
{
	std::string mPath = "textures/viking_room.png";
	EPoMipmapCreationType  mMipMapCreationType = EPoMipmapCreationType::Max;
	VkFormat mImageFormat = VK_FORMAT_R8G8B8A8_SRGB;
};

struct SPoTextureState
{
	int mWidth = 0;
	int mHeight = 0;
	int mChannels = 0;
	int mReferences = 0;
	int mGeneration = -1;
	VkDeviceSize mImageSize = 0;
	uint32_t mMipLevels = 0;
	VkDevice mDevice = VK_NULL_HANDLE;
};


struct SPoTextureResources
{
	VkImage mImage = VK_NULL_HANDLE;
	VkDeviceMemory mImageMemory = VK_NULL_HANDLE;
	VkImageView mImageView = VK_NULL_HANDLE;
	VkSampler mSampler = VK_NULL_HANDLE;
};

struct SPoTextureUpdateInfo
{
	std::filesystem::file_time_type mTime = {};
	int mCurrentGeneration = -1;
};


struct SPoTextureCollectionSettings
{
	static int const skMax = 3;
	SPoTextureSettings mTexture;
};

struct SPoTextureCollectionState
{
	std::vector<std::filesystem::path> mPaths = {};
	std::vector<SPoTextureUpdateInfo> mUpdateInfo = {};
	VkDevice mDevice = VK_NULL_HANDLE;
	VkPhysicalDevice mPhysicalDevice = VK_NULL_HANDLE;
	VkCommandPool mCommandPool = VK_NULL_HANDLE;
	VkQueue mGraphicsQueue = VK_NULL_HANDLE;
	VkPhysicalDeviceMemoryProperties mMemoryProperties = {};
	std::vector<std::array<SPoTextureState, SPoTextureCollectionSettings::skMax>> mTexturesStates = {};
};

struct SPoTextureCollectionResources
{
	std::vector<std::array<SPoTextureResources, SPoTextureCollectionSettings::skMax>> mTexturesResources = {};
};

namespace NPoTextureBehavior
{
	VkSampler create_texture_sampler(VkDevice device, VkPhysicalDevice physicalDevice);

	SPoTextureState init(SPoTextureResources &outResources, SPoTextureSettings const &settings,
		VkDevice device, VkPhysicalDevice physicalDevice, VkCommandPool commandPool, VkQueue graphicsQueue,
		VkPhysicalDeviceMemoryProperties const &memoryProperties); 
	SPoTextureCollectionState init_collection(SPoTextureCollectionResources &outResources, VkDevice device, VkPhysicalDevice physicalDevice, VkCommandPool commandPool, VkQueue graphicsQueue,
		VkPhysicalDeviceMemoryProperties const &memoryProperties);
	SPoTextureResources &init_handle(SPoTextureHandle &outState, SPoTextureCollectionResources &inOutTextureCollectionResources, SPoTextureCollectionState &inOutTextureCollectionState, int const numFrames, char const *pTexture);
	bool refresh_handle_frame(SPoTextureHandle &inOutState, SPoTextureResources **ppOutResources, SPoTextureCollectionResources &inOutTextureCollectionResources, SPoTextureCollectionState &inOutTextureCollectionState, int const frameIndex);
	void cleanup_handle(SPoTextureHandle &inOutState, SPoTextureCollectionResources &inOutTextureCollectionResources, SPoTextureCollectionState &inOutTextureCollectionState);
	void cleanup_collection(SPoTextureCollectionResources &inOutResources, SPoTextureCollectionState &inOutState);

	SPoTextureResources &get_texture_asset(SPoTextureState **ppOutTextureState, SPoTextureCollectionResources &textureCollectionResources, SPoTextureCollectionState &textureCollectionState, char const *texturPath);
	bool refresh_texture_asset(SPoTextureCollectionResources &inOutResources, SPoTextureCollectionState &inOutState, char const *texturePath);

	void cleanup(SPoTextureResources &inOutResources, SPoTextureState &inOutState, SPoTextureSettings const &settings);
}