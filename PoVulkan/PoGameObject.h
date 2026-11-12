#pragma once

#include "PoGlm.h"
#include "PoGlfw.h"
#include "PoTransform.h"
#include "PoVulkanPipeline.h"
#include "PoTextureHandle.h"

#include <string>
struct SPoTextureCollectionResources; 
struct SPoTextureCollectionState;

/// <summary>
/// This is temporary. Will remove this in favor of something like a draw call structure
/// </summary>

struct SPoGameObjectSettings
{
};

struct SPoGameObjectState
{
	SPoTransform mTransform;
	glm::vec3 mVelocity = { 0.0f, 0.0f, 0.0f };
	VkDevice mDevice = VK_NULL_HANDLE;
	// this is used to help identify which group it renders with
	std::string mModel;
	std::string mShader;
	SPoTextureHandle mTexture;
	SPoVulkanPipelineState mPipeline;
};

struct SPoGameObjectResources
{
	std::vector<VkBuffer> mUniformBuffers;
	std::vector<VkDeviceMemory> mUniformBuffersMemory;
	std::vector<void *> mUniformBuffersMapped;

	std::vector<VkDescriptorSet> mDescriptorSets;
	SPoVulkanPipelineResources mPipeline;
};

namespace NPoGameObjectBehavior
{
	size_t const gk_max_game_objects = 10;
	SPoGameObjectState init(SPoGameObjectResources &outResources, SPoGameObjectSettings const &settings,
		VkDevice device, SPoTextureCollectionResources &textureCollectionResources, SPoTextureCollectionState &textureCollectionState, 
		std::vector<VkDescriptorSetLayout> &layouts, VkDescriptorPool descriptorPool,
		VkPhysicalDeviceMemoryProperties const &memoryProperties, int const numFrames, char const *pTexture);

	void update_uniform_buffers(SPoGameObjectResources &resources, SPoGameObjectState const &state, SPoGameObjectSettings const &settings,
		int const frameIndex, glm::mat4 const &view, glm::mat4 const &projection);

	void update_texture_resources(SPoGameObjectResources &resources, SPoTextureCollectionResources &textureCollectionResources, SPoTextureCollectionState &textureCollectionState, SPoGameObjectState &inOutState, SPoGameObjectSettings const &settings,
		int const frameIndex);

	void cleanup(SPoGameObjectResources &inOutResources, SPoGameObjectState &inOutState, SPoTextureCollectionResources &textureCollectionResources, SPoTextureCollectionState &textureCollectionState, SPoGameObjectSettings const &settings);

}