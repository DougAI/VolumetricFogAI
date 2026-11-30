#include "PoFogFroxel.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>

namespace NPoFogFroxelPrivate
{
	struct SFroxelPush
	{
		glm::mat4 mPrevViewProj;
		uint32_t mHistoryValid;
		float mBlend;
		uint32_t mPad0, mPad1;
	};

	uint32_t find_memory_type(VkPhysicalDeviceMemoryProperties const &memoryProperties, uint32_t typeFilter, VkMemoryPropertyFlags properties)
	{
		for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i)
		{
			if ((typeFilter & (1u << i)) && (memoryProperties.memoryTypes[i].propertyFlags & properties) == properties)
			{
				return i;
			}
		}
		throw std::runtime_error("froxel fog: no suitable memory type");
	}

	void create_volume(SPoFogFroxelImage &outImage, VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties,
		SPoFogFroxelSettings const &settings)
	{
		VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
		info.imageType = VK_IMAGE_TYPE_3D;
		info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
		info.extent = { settings.mGridX, settings.mGridY, settings.mGridZ };
		info.mipLevels = 1;
		info.arrayLayers = 1;
		info.samples = VK_SAMPLE_COUNT_1_BIT;
		info.tiling = VK_IMAGE_TILING_OPTIMAL;
		info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
		info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		if (vkCreateImage(device, &info, nullptr, &outImage.mImage) != VK_SUCCESS)
		{
			throw std::runtime_error("froxel fog: failed to create volume");
		}
		VkMemoryRequirements requirements;
		vkGetImageMemoryRequirements(device, outImage.mImage, &requirements);
		VkMemoryAllocateInfo alloc{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
		alloc.allocationSize = requirements.size;
		alloc.memoryTypeIndex = find_memory_type(memoryProperties, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
		vkAllocateMemory(device, &alloc, nullptr, &outImage.mMemory);
		vkBindImageMemory(device, outImage.mImage, outImage.mMemory, 0);
		VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
		view.image = outImage.mImage;
		view.viewType = VK_IMAGE_VIEW_TYPE_3D;
		view.format = info.format;
		view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		vkCreateImageView(device, &view, nullptr, &outImage.mView);
	}

	void destroy_volume(SPoFogFroxelImage &inOutImage, VkDevice device)
	{
		if (inOutImage.mView) vkDestroyImageView(device, inOutImage.mView, nullptr);
		if (inOutImage.mImage) vkDestroyImage(device, inOutImage.mImage, nullptr);
		if (inOutImage.mMemory) vkFreeMemory(device, inOutImage.mMemory, nullptr);
		inOutImage = {};
	}

	// UNDEFINED -> clear to zero -> GENERAL, once at start-up
	void clear_volumes(std::array<VkImage, 3> const &images, VkDevice device, VkCommandPool commandPool, VkQueue queue)
	{
		VkCommandBufferAllocateInfo alloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
		alloc.commandPool = commandPool;
		alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		alloc.commandBufferCount = 1;
		VkCommandBuffer cmd = VK_NULL_HANDLE;
		vkAllocateCommandBuffers(device, &alloc, &cmd);
		VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
		begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		vkBeginCommandBuffer(cmd, &begin);

		VkImageSubresourceRange const range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		std::array<VkImageMemoryBarrier2, 3> toTransfer{};
		std::array<VkImageMemoryBarrier2, 3> toGeneral{};
		for (size_t i = 0; i < images.size(); ++i)
		{
			toTransfer[i] = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
			toTransfer[i].srcStageMask = VK_PIPELINE_STAGE_2_NONE;
			toTransfer[i].dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
			toTransfer[i].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			toTransfer[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
			toTransfer[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			toTransfer[i].srcQueueFamilyIndex = toTransfer[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			toTransfer[i].image = images[i];
			toTransfer[i].subresourceRange = range;
			toGeneral[i] = toTransfer[i];
			toGeneral[i].srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
			toGeneral[i].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			toGeneral[i].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			toGeneral[i].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
			toGeneral[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			toGeneral[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
		}
		VkDependencyInfo dependency{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dependency.imageMemoryBarrierCount = static_cast<uint32_t>(toTransfer.size());
		dependency.pImageMemoryBarriers = toTransfer.data();
		vkCmdPipelineBarrier2(cmd, &dependency);
		VkClearColorValue const zero{ { 0.0f, 0.0f, 0.0f, 0.0f } };
		for (VkImage image : images)
		{
			vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
		}
		dependency.pImageMemoryBarriers = toGeneral.data();
		vkCmdPipelineBarrier2(cmd, &dependency);

		vkEndCommandBuffer(cmd);
		VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
		submit.commandBufferCount = 1;
		submit.pCommandBuffers = &cmd;
		vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
		vkQueueWaitIdle(queue);
		vkFreeCommandBuffers(device, commandPool, 1, &cmd);
	}

	VkPipeline create_pipeline(VkDevice device, VkPipelineCache cache, VkPipelineLayout layout, std::string const &path)
	{
		std::ifstream file(path, std::ios::ate | std::ios::binary);
		if (!file.is_open())
		{
			throw std::runtime_error("froxel fog: missing shader " + path);
		}
		size_t const size = static_cast<size_t>(file.tellg());
		std::vector<char> code(size);
		file.seekg(0);
		file.read(code.data(), size);
		VkShaderModuleCreateInfo moduleInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
		moduleInfo.codeSize = code.size();
		moduleInfo.pCode = reinterpret_cast<uint32_t const *>(code.data());
		VkShaderModule module = VK_NULL_HANDLE;
		vkCreateShaderModule(device, &moduleInfo, nullptr, &module);
		VkComputePipelineCreateInfo info{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
		info.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr };
		info.layout = layout;
		VkPipeline pipeline = VK_NULL_HANDLE;
		VkResult const result = vkCreateComputePipelines(device, cache, 1, &info, nullptr, &pipeline);
		vkDestroyShaderModule(device, module, nullptr);
		if (result != VK_SUCCESS)
		{
			throw std::runtime_error("froxel fog: failed to create pipeline " + path);
		}
		return pipeline;
	}

	void write_sets(SPoFogFroxelResources &inOutResources, SPoFogFroxelState const &state, VkDevice device, SPoFogSceneResources const &fog)
	{
		constexpr VkDescriptorType sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		constexpr VkDescriptorType storage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
		constexpr VkDescriptorType uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		VkImageLayout const ro = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		VkImageLayout const general = VK_IMAGE_LAYOUT_GENERAL;
		for (uint32_t slot = 0; slot < state.mFramesInFlight; ++slot)
		{
			for (uint32_t depthParity = 0; depthParity < 2; ++depthParity)
			{
				for (uint32_t history = 0; history < 2; ++history)
				{
					VkDescriptorSet set = inOutResources.mSets[(slot * 2 + depthParity) * 2 + history];
					std::array<VkDescriptorImageInfo, 9> images = { {
						{ fog.mPointSampler, fog.mDepth[depthParity].mView, ro },
						{ fog.mPointSampler, fog.mShadowMap.mView, ro },
						{ fog.mPointSampler, fog.mBlueNoise.mView, ro },
						{ fog.mRepeatSampler, fog.mNoiseVolume.mView, ro },
						{ inOutResources.mClampSampler, inOutResources.mInjected[1 - history].mView, general },   // previous
						{ VK_NULL_HANDLE, inOutResources.mInjected[history].mView, general },                    // current
						{ VK_NULL_HANDLE, inOutResources.mIntegrated.mView, general },
						{ inOutResources.mClampSampler, inOutResources.mIntegrated.mView, general },
						{ VK_NULL_HANDLE, fog.mFogFull.mView, general },
					} };
					VkDescriptorBufferInfo lightUbo{ fog.mLightUbo[slot], 0, sizeof(SPoFogLightUbo) };
					VkDescriptorBufferInfo frameUbo{ fog.mFrameUbo[slot], 0, sizeof(SPoFogFrameUbo) };
					struct SBinding { uint32_t mBinding; VkDescriptorType mType; VkDescriptorImageInfo const *pImage; VkDescriptorBufferInfo const *pBuffer; };
					SBinding const bindings[] = {
						{ 0, sampled, &images[0], nullptr }, { 1, sampled, &images[1], nullptr },
						{ 2, uniform, nullptr, &lightUbo }, { 3, uniform, nullptr, &frameUbo },
						{ 4, sampled, &images[2], nullptr }, { 5, sampled, &images[3], nullptr },
						{ 6, sampled, &images[4], nullptr }, { 7, storage, &images[5], nullptr },
						{ 8, storage, &images[6], nullptr }, { 9, sampled, &images[7], nullptr },
						{ 10, storage, &images[8], nullptr },
					};
					std::array<VkWriteDescriptorSet, 11> writes{};
					for (size_t i = 0; i < writes.size(); ++i)
					{
						writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
						writes[i].dstSet = set;
						writes[i].dstBinding = bindings[i].mBinding;
						writes[i].descriptorCount = 1;
						writes[i].descriptorType = bindings[i].mType;
						writes[i].pImageInfo = bindings[i].pImage;
						writes[i].pBufferInfo = bindings[i].pBuffer;
					}
					vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
				}
			}
		}
	}

	void compute_barrier(VkCommandBuffer cmd)
	{
		VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
		barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
		barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		VkDependencyInfo dependency{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dependency.memoryBarrierCount = 1;
		dependency.pMemoryBarriers = &barrier;
		vkCmdPipelineBarrier2(cmd, &dependency);
	}

	uint32_t groups(uint32_t size, uint32_t groupSize)
	{
		return (size + groupSize - 1) / groupSize;
	}
}

// =================================================================================================
SPoFogFroxelState NPoFogFroxelBehavior::init(SPoFogFroxelResources &outResources, SPoFogFroxelSettings const &settings, VkDevice device,
	VkPhysicalDeviceMemoryProperties const &memoryProperties, VkPipelineCache cache, VkCommandPool commandPool, VkQueue queue,
	SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources, char const *pShaderDirectory)
{
	using namespace NPoFogFroxelPrivate;
	SPoFogFroxelState state;
	state.mFramesInFlight = fogState.mFramesInFlight;
	state.mBlend = settings.mBlend;
	char blendEnv[32] = {};
	size_t blendLength = 0;
	if (getenv_s(&blendLength, blendEnv, sizeof(blendEnv), "PO_FROXEL_BLEND") == 0 && blendLength > 1)
	{
		state.mBlend = static_cast<float>(std::atof(blendEnv));   // PO_FROXEL_BLEND: weight of the new sample (1 = no history)
	}

	for (SPoFogFroxelImage &image : outResources.mInjected)
	{
		create_volume(image, device, memoryProperties, settings);
	}
	create_volume(outResources.mIntegrated, device, memoryProperties, settings);
	clear_volumes({ outResources.mInjected[0].mImage, outResources.mInjected[1].mImage, outResources.mIntegrated.mImage }, device, commandPool, queue);

	VkSamplerCreateInfo samplerInfo{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
	samplerInfo.magFilter = VK_FILTER_LINEAR;
	samplerInfo.minFilter = VK_FILTER_LINEAR;
	samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
	samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	samplerInfo.maxLod = 0.0f;
	vkCreateSampler(device, &samplerInfo, nullptr, &outResources.mClampSampler);

	constexpr VkDescriptorType sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	constexpr VkDescriptorType storage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
	constexpr VkDescriptorType uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	VkDescriptorType const types[] = { sampled, sampled, uniform, uniform, sampled, sampled, sampled, storage, storage, sampled, storage };
	std::array<VkDescriptorSetLayoutBinding, 11> bindings{};
	for (uint32_t i = 0; i < bindings.size(); ++i)
	{
		bindings[i] = { i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
	}
	VkDescriptorSetLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
	layoutInfo.pBindings = bindings.data();
	vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &outResources.mSetLayout);
	VkPushConstantRange push{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SFroxelPush) };
	VkPipelineLayoutCreateInfo pipelineLayoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	pipelineLayoutInfo.setLayoutCount = 1;
	pipelineLayoutInfo.pSetLayouts = &outResources.mSetLayout;
	pipelineLayoutInfo.pushConstantRangeCount = 1;
	pipelineLayoutInfo.pPushConstantRanges = &push;
	vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &outResources.mPipelineLayout);

	std::string const dir = pShaderDirectory;
	outResources.mInjectPipeline = create_pipeline(device, cache, outResources.mPipelineLayout, dir + "fog_froxel_inject.cs.spv");
	outResources.mIntegratePipeline = create_pipeline(device, cache, outResources.mPipelineLayout, dir + "fog_froxel_integrate.cs.spv");
	outResources.mApplyPipeline = create_pipeline(device, cache, outResources.mPipelineLayout, dir + "fog_froxel_apply.cs.spv");

	uint32_t const setCount = state.mFramesInFlight * 4;
	std::array<VkDescriptorPoolSize, 3> sizes = { {
		{ sampled, setCount * 6 },
		{ storage, setCount * 3 },
		{ uniform, setCount * 2 },
	} };
	VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	poolInfo.maxSets = setCount;
	poolInfo.poolSizeCount = static_cast<uint32_t>(sizes.size());
	poolInfo.pPoolSizes = sizes.data();
	vkCreateDescriptorPool(device, &poolInfo, nullptr, &outResources.mPool);
	std::vector<VkDescriptorSetLayout> layouts(setCount, outResources.mSetLayout);
	outResources.mSets.resize(setCount);
	VkDescriptorSetAllocateInfo alloc{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	alloc.descriptorPool = outResources.mPool;
	alloc.descriptorSetCount = setCount;
	alloc.pSetLayouts = layouts.data();
	if (vkAllocateDescriptorSets(device, &alloc, outResources.mSets.data()) != VK_SUCCESS)
	{
		throw std::runtime_error("froxel fog: failed to allocate descriptor sets");
	}
	write_sets(outResources, state, device, fogResources);
	state.mReady = true;
	std::printf("[Froxel] %ux%ux%u froxels, exponential slices, temporal blend %.2f\n", settings.mGridX, settings.mGridY, settings.mGridZ, state.mBlend);
	return state;
}

void NPoFogFroxelBehavior::resize(SPoFogFroxelResources &inOutResources, SPoFogFroxelState &inOutState, VkDevice device,
	SPoFogSceneState const &, SPoFogSceneResources const &fogResources)
{
	if (!inOutState.mReady)
	{
		return;
	}
	NPoFogFroxelPrivate::write_sets(inOutResources, inOutState, device, fogResources);
	inOutState.mLastFrame = ~0ull;
}

void NPoFogFroxelBehavior::cleanup(SPoFogFroxelResources &inOutResources, SPoFogFroxelState &inOutState, VkDevice device)
{
	using namespace NPoFogFroxelPrivate;
	for (VkPipeline p : { inOutResources.mInjectPipeline, inOutResources.mIntegratePipeline, inOutResources.mApplyPipeline })
	{
		if (p) vkDestroyPipeline(device, p, nullptr);
	}
	if (inOutResources.mPipelineLayout) vkDestroyPipelineLayout(device, inOutResources.mPipelineLayout, nullptr);
	if (inOutResources.mPool) vkDestroyDescriptorPool(device, inOutResources.mPool, nullptr);
	if (inOutResources.mSetLayout) vkDestroyDescriptorSetLayout(device, inOutResources.mSetLayout, nullptr);
	if (inOutResources.mClampSampler) vkDestroySampler(device, inOutResources.mClampSampler, nullptr);
	for (SPoFogFroxelImage &image : inOutResources.mInjected)
	{
		destroy_volume(image, device);
	}
	destroy_volume(inOutResources.mIntegrated, device);
	inOutResources = {};
	inOutState = {};
}

void NPoFogFroxelBehavior::record(VkCommandBuffer cmd, SPoFogFroxelState &inOutState, SPoFogFroxelResources const &resources,
	SPoFogSceneState const &fogState, uint32_t frameIndex, SPoGpuTimerState &timerState, SPoGpuTimerResources const &timerResources)
{
	using namespace NPoFogFroxelPrivate;
	if (!inOutState.mReady || fogState.mCompositeSource != EPoFogCompositeSource::Froxel)
	{
		return;
	}
	// the history is valid only if the froxel volume was also built on the previous simulated frame
	bool const historyValid = fogState.mHistoryValid && fogState.mHasPrevViewProj && inOutState.mLastFrame + 1 == fogState.mFrameCounter;
	if (inOutState.mLastFrame != fogState.mFrameCounter)
	{
		inOutState.mHistoryIndex ^= 1u;   // one new volume per simulated frame
	}
	inOutState.mLastFrame = fogState.mFrameCounter;

	uint32_t const depthParity = NPoFogSceneBehavior::current_depth_index(fogState);
	VkDescriptorSet const set = resources.mSets[(frameIndex * 2 + depthParity) * 2 + inOutState.mHistoryIndex];
	SFroxelPush push{ fogState.mHasPrevViewProj ? fogState.mPrevViewProj : fogState.mViewProj, historyValid ? 1u : 0u, inOutState.mBlend, 0, 0 };

	// previous readers of fogFull / the volumes (composite, last frame's passes) vs. this frame's writes
	compute_barrier(cmd);
	int const scope = NPoGpuTimerBehavior::begin_scope(timerState, timerResources, cmd, "fog froxel");
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mPipelineLayout, 0, 1, &set, 0, nullptr);
	vkCmdPushConstants(cmd, resources.mPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);

	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mInjectPipeline);
	vkCmdDispatch(cmd, groups(160, 4), groups(90, 4), groups(64, 4));
	compute_barrier(cmd);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mIntegratePipeline);
	vkCmdDispatch(cmd, groups(160, 8), groups(90, 8), 1);
	compute_barrier(cmd);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mApplyPipeline);
	vkCmdDispatch(cmd, groups(fogState.mExtent.width, 8), groups(fogState.mExtent.height, 8), 1);
	compute_barrier(cmd);
	NPoGpuTimerBehavior::end_scope(timerState, timerResources, cmd, scope);
}
