#pragma once
#include "PoGlfw.h"
#include <vector>

struct SPoFrameContextSettings
{
	// default initialization size
	// setting for strategy of initializing
	VkDeviceSize mInitialSize = 1024;
};


/*
* 
* draw_scene
* - frame context
* - - 
*/

struct SPoFrameContextState
{
	VkDevice mDevice = VK_NULL_HANDLE;

	// active state
	uint32_t mBaseOffset = 0;
	uint32_t mCurrentOffset = 0;

	// we will want to group draws by descriptor layout (then use one descriptor set per group)
	// can use pDynamicOffsets parameter in vkCmdBindDescriptorSets
	std::vector<VkDescriptorSet> mSets;
	std::vector<std::vector<uint32_t>> mDynamicOffsets;
	// std::array<int, NPoGameObjectBehavior::gk_max_game_objects> mGameObjectMeshMap;
	// std::vector<char const *> models;

	VkRect2D scissor = { 0 };
	VkViewport viewport = { 0 };
};

struct SPoFrameContextResources
{
	VkBuffer mUniformBuffer;
	VkDeviceMemory mUniformBufferMemory;
	void *mUniformBufferMapped;
};

struct SPoFrameContextCollectionSettings
{
};

// the states will carry the per frame data
struct SPoFrameContextCollectionState
{
	std::vector<SPoFrameContextState> mStates;
};

// we'll share these resources across frames
struct SPoFrameContextCollectionResources 
{
	VkDescriptorPool mDescriptorPool;
	VkBuffer mUniformBuffer;
	VkDeviceMemory mUniformBufferMemory;
	void *mUniformBufferMapped;
};

namespace NPoFrameContext
{
	SPoFrameContextState init(SPoFrameContextResources &outResources, SPoFrameContextSettings const &settings,
		VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties);
	void write_descriptor(SPoFrameContextCollectionResources &inOutResources, SPoFrameContextCollectionState &inOutState, VkDescriptorSet const descriptorSet, void *pMemory, uint32_t const size, int const frameIndex);
	void cleanup(SPoFrameContextResources &inOutResources, SPoFrameContextState &inOutState, SPoFrameContextState const &settings);
}