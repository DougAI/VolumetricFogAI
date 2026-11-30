#include "PoFogNet.h"
#include "PoVulkanDevice.h"

#include "imgui.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace NPoFogNetPrivate
{
	std::string get_env(char const *pName)
	{
		char buffer[512] = {};
		size_t length = 0;
		if (getenv_s(&length, buffer, sizeof(buffer), pName) != 0)
		{
			return {};
		}
		return std::string(buffer);
	}

	std::vector<char> read_binary(std::string const &path)
	{
		std::ifstream file(path, std::ios::ate | std::ios::binary);
		if (!file.is_open())
		{
			return {};
		}
		size_t const size = static_cast<size_t>(file.tellg());
		std::vector<char> data(size);
		file.seekg(0);
		file.read(data.data(), size);
		return data;
	}

	VkShaderModule load_shader(VkDevice device, std::string const &path)
	{
		std::vector<char> code = read_binary(path);
		if (code.empty())
		{
			throw std::runtime_error("fog net: missing shader " + path);
		}
		VkShaderModuleCreateInfo info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
		info.codeSize = code.size();
		info.pCode = reinterpret_cast<uint32_t const *>(code.data());
		VkShaderModule module = VK_NULL_HANDLE;
		if (vkCreateShaderModule(device, &info, nullptr, &module) != VK_SUCCESS)
		{
			throw std::runtime_error("fog net: failed to create shader module " + path);
		}
		return module;
	}

	VkDescriptorSetLayout create_set_layout(VkDevice device, std::vector<VkDescriptorType> const &types)
	{
		std::vector<VkDescriptorSetLayoutBinding> bindings(types.size());
		for (size_t i = 0; i < types.size(); ++i)
		{
			bindings[i] = { static_cast<uint32_t>(i), types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
		}
		VkDescriptorSetLayoutCreateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
		info.bindingCount = static_cast<uint32_t>(bindings.size());
		info.pBindings = bindings.data();
		VkDescriptorSetLayout layout = VK_NULL_HANDLE;
		if (vkCreateDescriptorSetLayout(device, &info, nullptr, &layout) != VK_SUCCESS)
		{
			throw std::runtime_error("fog net: failed to create set layout");
		}
		return layout;
	}

	VkPipelineLayout create_pipeline_layout(VkDevice device, VkDescriptorSetLayout setLayout, uint32_t pushSize)
	{
		VkPushConstantRange push{ VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize };
		VkPipelineLayoutCreateInfo info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
		info.setLayoutCount = 1;
		info.pSetLayouts = &setLayout;
		info.pushConstantRangeCount = 1;
		info.pPushConstantRanges = &push;
		VkPipelineLayout layout = VK_NULL_HANDLE;
		if (vkCreatePipelineLayout(device, &info, nullptr, &layout) != VK_SUCCESS)
		{
			throw std::runtime_error("fog net: failed to create pipeline layout");
		}
		return layout;
	}

	VkPipeline create_compute_pipeline(VkDevice device, VkPipelineCache cache, VkPipelineLayout layout, std::string const &path)
	{
		VkShaderModule module = load_shader(device, path);
		VkComputePipelineCreateInfo info{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
		info.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr };
		info.layout = layout;
		VkPipeline pipeline = VK_NULL_HANDLE;
		VkResult const result = vkCreateComputePipelines(device, cache, 1, &info, nullptr, &pipeline);
		vkDestroyShaderModule(device, module, nullptr);
		if (result != VK_SUCCESS)
		{
			throw std::runtime_error("fog net: failed to create pipeline " + path);
		}
		return pipeline;
	}

	void compute_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 srcStages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
	{
		VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
		barrier.srcStageMask = srcStages;
		barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		VkDependencyInfo dependency{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dependency.memoryBarrierCount = 1;
		dependency.pMemoryBarriers = &barrier;
		vkCmdPipelineBarrier2(cmd, &dependency);
	}

	uint32_t pad16(uint32_t v)
	{
		return (v + 15u) / 16u * 16u;
	}

	uint32_t groups(uint32_t size, uint32_t groupSize)
	{
		return (size + groupSize - 1) / groupSize;
	}

	bool parse_layers(std::vector<SPoFogNetLayer> &outLayers, std::string const &path)
	{
		std::ifstream file(path);
		if (!file.is_open())
		{
			return false;
		}
		std::string line;
		while (std::getline(file, line))
		{
			if (line.empty() || line[0] == '#')
			{
				continue;
			}
			std::istringstream s(line);
			SPoFogNetLayer layer;
			std::string type;
			s >> layer.mName >> type >> layer.mCin >> layer.mCout >> layer.mCinTiles >> layer.mCoutTiles
				>> layer.mDwWeight >> layer.mDwBias >> layer.mPwWeight >> layer.mPwBias;
			if (s.fail())
			{
				return false;
			}
			outLayers.push_back(layer);
		}
		return outLayers.size() == 7;
	}

	// Graph of training/model.py FogUNet.forward
	bool wire_layers(std::vector<SPoFogNetLayer> &inOutLayers)
	{
		struct SWire { char const *mName; int mSrc, mDst, mSkip; uint32_t mResample; bool mActivation; };
		SWire const wires[] = {
			{ "e1", NetX, NetE1, -1, 0, true },
			{ "e2", NetE1, NetE2, -1, 1, true },
			{ "e3", NetE2, NetE3, -1, 1, true },
			{ "d3", NetE3, NetD3, -1, 0, true },
			{ "d2", NetD3, NetD2, NetE2, 2, true },
			{ "d1", NetD2, NetD1, NetE1, 2, true },
			{ "head", NetD1, NetHead, -1, 0, false },
		};
		for (size_t i = 0; i < inOutLayers.size(); ++i)
		{
			if (inOutLayers[i].mName != wires[i].mName)
			{
				return false;
			}
			inOutLayers[i].mSrc = wires[i].mSrc;
			inOutLayers[i].mDst = wires[i].mDst;
			inOutLayers[i].mSkip = wires[i].mSkip;
			inOutLayers[i].mResample = wires[i].mResample;
			inOutLayers[i].mActivation = wires[i].mActivation;
		}
		return true;
	}

	void destroy_buffers(SPoFogNetResources &inOutResources, VkDevice device)
	{
		for (int i = 0; i < NetBufferCount; ++i)
		{
			if (inOutResources.mBuffers[i]) vkDestroyBuffer(device, inOutResources.mBuffers[i], nullptr);
			if (inOutResources.mBufferMemory[i]) vkFreeMemory(device, inOutResources.mBufferMemory[i], nullptr);
			inOutResources.mBuffers[i] = VK_NULL_HANDLE;
			inOutResources.mBufferMemory[i] = VK_NULL_HANDLE;
		}
	}

	void create_buffers(SPoFogNetResources &inOutResources, SPoFogNetState &inOutState, VkDevice device,
		VkPhysicalDeviceMemoryProperties const &memoryProperties, SPoFogSceneState const &fogState)
	{
		VkExtent2D const half = fogState.mHalfExtent;
		inOutState.mLevelExtent = { half, VkExtent2D{ half.width / 2, half.height / 2 }, VkExtent2D{ half.width / 4, half.height / 4 } };
		for (int level = 0; level < 3; ++level)
		{
			inOutState.mLevelPaddedWidth[level] = pad16(inOutState.mLevelExtent[level].width);
		}
		for (int i = 0; i < NetBufferCount; ++i)
		{
			uint32_t const level = inOutState.mLevel[i];
			VkDeviceSize const size = static_cast<VkDeviceSize>(inOutState.mLevelPaddedWidth[level]) * inOutState.mLevelExtent[level].height
				* inOutState.mChannels[i] * sizeof(uint16_t);
			inOutResources.mBufferSize[i] = size;
			NPoVulkanDeviceBehavior::create_buffer(inOutResources.mBuffers[i], inOutResources.mBufferMemory[i], device, size,
				VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
				VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, memoryProperties);
		}
	}

	VkWriteDescriptorSet write_image(VkDescriptorSet set, uint32_t binding, VkDescriptorType type, VkDescriptorImageInfo const *pInfo)
	{
		VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
		write.dstSet = set;
		write.dstBinding = binding;
		write.descriptorCount = 1;
		write.descriptorType = type;
		write.pImageInfo = pInfo;
		return write;
	}

	VkWriteDescriptorSet write_buffer(VkDescriptorSet set, uint32_t binding, VkDescriptorType type, VkDescriptorBufferInfo const *pInfo)
	{
		VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
		write.dstSet = set;
		write.dstBinding = binding;
		write.descriptorCount = 1;
		write.descriptorType = type;
		write.pBufferInfo = pInfo;
		return write;
	}

	void write_sets(SPoFogNetResources &inOutResources, SPoFogNetState const &state, VkDevice device,
		SPoFogSceneState const &fogState, SPoFogSceneResources const &fog)
	{
		constexpr VkDescriptorType sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		constexpr VkDescriptorType storageImage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
		constexpr VkDescriptorType storageBuffer = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		constexpr VkDescriptorType uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		VkImageLayout const ro = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		VkImageLayout const general = VK_IMAGE_LAYOUT_GENERAL;
		auto buffer = [&](int index) { return VkDescriptorBufferInfo{ inOutResources.mBuffers[index], 0, VK_WHOLE_SIZE }; };

		for (uint32_t slot = 0; slot < state.mFramesInFlight; ++slot)
		{
			for (uint32_t parity = 0; parity < 2; ++parity)
			{
				uint32_t const prev = 1u - parity;
				// reprojection
				VkDescriptorSet set = inOutResources.mReprojectSets[slot * 2 + parity];
				VkDescriptorImageInfo depth{ fog.mPointSampler, fog.mDepth[parity].mView, ro };
				VkDescriptorImageInfo motion{ fog.mPointSampler, fog.mMotion.mView, ro };
				VkDescriptorImageInfo noisy{ fog.mPointSampler, fog.mFogNoisy.mView, general };
				VkDescriptorImageInfo prevHistory{ fog.mLinearSampler, fog.mHistory[prev].mView, general };
				VkDescriptorImageInfo prevHidden{ fog.mLinearSampler, fog.mHidden[prev].mView, general };
				VkDescriptorImageInfo prevDepthHalf{ fog.mLinearSampler, fog.mDepthHalf[prev].mView, general };
				VkDescriptorImageInfo depthHalf{ VK_NULL_HANDLE, fog.mDepthHalf[parity].mView, general };
				VkDescriptorImageInfo warped{ VK_NULL_HANDLE, fog.mWarpedHistory.mView, general };
				VkDescriptorBufferInfo x = buffer(NetX);
				VkDescriptorBufferInfo frameUbo{ fog.mFrameUbo[slot], 0, sizeof(SPoFogFrameUbo) };
				VkDescriptorBufferInfo lightUbo{ fog.mLightUbo[slot], 0, sizeof(SPoFogLightUbo) };
				std::array<VkWriteDescriptorSet, 11> writes = {
					write_image(set, 0, sampled, &depth), write_image(set, 1, sampled, &motion), write_image(set, 2, sampled, &noisy),
					write_image(set, 3, sampled, &prevHistory), write_image(set, 4, sampled, &prevHidden), write_image(set, 5, sampled, &prevDepthHalf),
					write_image(set, 6, storageImage, &depthHalf), write_image(set, 7, storageImage, &warped),
					write_buffer(set, 8, storageBuffer, &x), write_buffer(set, 9, uniform, &frameUbo), write_buffer(set, 10, uniform, &lightUbo),
				};
				vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

				// KPCN
				VkDescriptorSet kset = inOutResources.mKpcnSets[slot * 2 + parity];
				VkDescriptorBufferInfo head = buffer(NetHead);
				VkDescriptorImageInfo warpedRead{ fog.mPointSampler, fog.mWarpedHistory.mView, general };
				VkDescriptorImageInfo historyOut{ VK_NULL_HANDLE, fog.mHistory[parity].mView, general };
				VkDescriptorImageInfo hiddenOut{ VK_NULL_HANDLE, fog.mHidden[parity].mView, general };
				std::array<VkWriteDescriptorSet, 7> kwrites = {
					write_buffer(kset, 0, storageBuffer, &head), write_buffer(kset, 1, storageBuffer, &x),
					write_image(kset, 2, sampled, &noisy), write_image(kset, 3, sampled, &warpedRead),
					write_image(kset, 4, storageImage, &historyOut), write_image(kset, 5, storageImage, &hiddenOut),
					write_buffer(kset, 6, uniform, &lightUbo),
				};
				vkUpdateDescriptorSets(device, static_cast<uint32_t>(kwrites.size()), kwrites.data(), 0, nullptr);

				// fused tail: layer d1 (src d2, skip e1) -> head -> KPCN
				VkDescriptorSet tset = inOutResources.mTailSets[slot * 2 + parity];
				VkDescriptorBufferInfo d2 = buffer(NetD2);
				VkDescriptorBufferInfo e1 = buffer(NetE1);
				VkDescriptorBufferInfo weights{ inOutResources.mWeights, 0, VK_WHOLE_SIZE };
				std::array<VkWriteDescriptorSet, 10> twrites = {
					write_buffer(tset, 0, storageBuffer, &d2), write_buffer(tset, 1, storageBuffer, &head),
					write_buffer(tset, 2, storageBuffer, &e1), write_buffer(tset, 3, storageBuffer, &weights),
					write_buffer(tset, 4, storageBuffer, &x),
					write_image(tset, 5, sampled, &noisy), write_image(tset, 6, sampled, &warpedRead),
					write_image(tset, 7, storageImage, &historyOut), write_image(tset, 8, storageImage, &hiddenOut),
					write_buffer(tset, 9, uniform, &lightUbo),
				};
				vkUpdateDescriptorSets(device, static_cast<uint32_t>(twrites.size()), twrites.data(), 0, nullptr);
			}
		}

		for (size_t i = 0; i < state.mLayers.size(); ++i)
		{
			SPoFogNetLayer const &layer = state.mLayers[i];
			VkDescriptorSet set = inOutResources.mLayerSets[i];
			VkDescriptorBufferInfo src = buffer(layer.mSrc);
			VkDescriptorBufferInfo dst = buffer(layer.mDst);
			VkDescriptorBufferInfo skip = buffer(layer.mSkip >= 0 ? layer.mSkip : layer.mDst);
			VkDescriptorBufferInfo weights{ inOutResources.mWeights, 0, VK_WHOLE_SIZE };
			std::array<VkWriteDescriptorSet, 4> writes = {
				write_buffer(set, 0, storageBuffer, &src), write_buffer(set, 1, storageBuffer, &dst),
				write_buffer(set, 2, storageBuffer, &skip), write_buffer(set, 3, storageBuffer, &weights),
			};
			vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
		}
	}

	constexpr uint32_t gk_coop_tile_h = 8;

	struct SReprojectPush { uint32_t mHistoryValid, mPaddedWidth, mPad0, mPad1; };
	struct SLayerPush
	{
		uint32_t mSrcW, mSrcH, mSrcWp, mDstW, mDstH, mDstWp, mSkipWp;
		uint32_t mCin, mCout, mCinTiles, mCoutTiles;
		uint32_t mDwWeight, mDwBias, mPwWeight, mPwBias, mFlags;
		uint32_t mHeadPwWeight, mHeadPwBias, mPad0, mPad1;   // fused tail only
	};
	struct SKpcnPush { uint32_t mWidth, mHeight, mPaddedWidth, mMode; float mBaselineAlpha, mPad0, mPad1, mPad2; };
}

// =================================================================================================
SPoFogNetState NPoFogNetBehavior::init(SPoFogNetResources &outResources, SPoFogNetSettings const &settings, SPoGpuCaps const &caps,
	VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, VkPipelineCache cache,
	VkCommandPool commandPool, VkQueue queue, SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources,
	char const *pShaderDirectory)
{
	using namespace NPoFogNetPrivate;
	SPoFogNetState state;
	state.mFramesInFlight = fogState.mFramesInFlight;
	state.mBaselineAlpha = settings.mBaselineAlpha;
	state.mPerLayerTimers = !get_env("PO_FOG_LAYER_TIMERS").empty();
	if (!caps.mHas16BitStorage || !caps.mHasFloat16)
	{
		state.mStatus = "unavailable: needs shaderFloat16 + 16-bit storage buffers";
		std::printf("[FogNet] %s\n", state.mStatus.c_str());
		return state;
	}
	std::string prefix = get_env("PO_FOG_WEIGHTS");
	if (prefix.empty())
	{
		prefix = settings.mWeightsPrefix;
	}
	std::vector<char> blob = read_binary(prefix + ".bin");
	if (blob.empty() || !parse_layers(state.mLayers, prefix + ".layers.txt") || !wire_layers(state.mLayers))
	{
		state.mStatus = "unavailable: no weights at " + prefix + ".bin/.layers.txt (run training/export.py)";
		std::printf("[FogNet] %s\n", state.mStatus.c_str());
		state.mLayers.clear();
		return state;
	}

	// weights -> device-local SSBO
	VkDeviceSize const blobSize = blob.size();
	VkBuffer staging = VK_NULL_HANDLE;
	VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
	NPoVulkanDeviceBehavior::create_buffer(staging, stagingMemory, device, blobSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memoryProperties);
	void *pMapped = nullptr;
	vkMapMemory(device, stagingMemory, 0, blobSize, 0, &pMapped);
	std::memcpy(pMapped, blob.data(), blob.size());
	vkUnmapMemory(device, stagingMemory);
	NPoVulkanDeviceBehavior::create_buffer(outResources.mWeights, outResources.mWeightsMemory, device, blobSize,
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, memoryProperties);
	NPoVulkanDeviceBehavior::copy_buffer(outResources.mWeights, staging, device, commandPool, queue, blobSize);
	vkDestroyBuffer(device, staging, nullptr);
	vkFreeMemory(device, stagingMemory, nullptr);

	create_buffers(outResources, state, device, memoryProperties, fogState);

	// pipelines
	constexpr VkDescriptorType sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	constexpr VkDescriptorType storageImage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
	constexpr VkDescriptorType storageBuffer = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	constexpr VkDescriptorType uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	outResources.mReprojectSetLayout = create_set_layout(device, { sampled, sampled, sampled, sampled, sampled, sampled, storageImage, storageImage, storageBuffer, uniform, uniform });
	outResources.mLayerSetLayout = create_set_layout(device, { storageBuffer, storageBuffer, storageBuffer, storageBuffer });
	outResources.mKpcnSetLayout = create_set_layout(device, { storageBuffer, storageBuffer, sampled, sampled, storageImage, storageImage, uniform });
	outResources.mReprojectLayout = create_pipeline_layout(device, outResources.mReprojectSetLayout, sizeof(SReprojectPush));
	outResources.mLayerLayout = create_pipeline_layout(device, outResources.mLayerSetLayout, sizeof(SLayerPush));
	outResources.mKpcnLayout = create_pipeline_layout(device, outResources.mKpcnSetLayout, sizeof(SKpcnPush));
	outResources.mTailSetLayout = create_set_layout(device, { storageBuffer, storageBuffer, storageBuffer, storageBuffer, storageBuffer,
		sampled, sampled, storageImage, storageImage, uniform });
	outResources.mTailLayout = create_pipeline_layout(device, outResources.mTailSetLayout, sizeof(SLayerPush));
	std::string const dir = pShaderDirectory;
	state.mUseCoopMat = caps.mHasCoopMat16x16x16 && caps.mHasMemoryModel && get_env("PO_FOG_SCALAR").empty();
	state.mFusedTail = get_env("PO_FOG_UNFUSED").empty();
	outResources.mTailPipeline = create_compute_pipeline(device, cache, outResources.mTailLayout,
		dir + (state.mUseCoopMat ? "fog_net_tail_coopmat.cs.spv" : "fog_net_tail_scalar.cs.spv"));
	outResources.mReprojectPipeline = create_compute_pipeline(device, cache, outResources.mReprojectLayout, dir + "fog_reproject.cs.spv");
	for (int v = 0; v < 3; ++v)
	{
		std::string const variant = std::string(state.mUseCoopMat ? "fog_net_layer_coopmat_c" : "fog_net_layer_scalar_c") + std::to_string(16 << v) + ".cs.spv";
		outResources.mLayerPipelines[v] = create_compute_pipeline(device, cache, outResources.mLayerLayout, dir + variant);
	}
	outResources.mKpcnPipeline = create_compute_pipeline(device, cache, outResources.mKpcnLayout, dir + "fog_kpcn.cs.spv");

	// descriptor sets
	uint32_t const pairSets = state.mFramesInFlight * 2;
	uint32_t const layerSets = static_cast<uint32_t>(state.mLayers.size());
	std::array<VkDescriptorPoolSize, 4> sizes = { {     // per pair: reprojection + KPCN + fused tail
		{ sampled, pairSets * (6 + 2 + 2) },
		{ storageImage, pairSets * (2 + 2 + 2) },
		{ storageBuffer, pairSets * (1 + 2 + 5) + layerSets * 4 },
		{ uniform, pairSets * (2 + 1 + 1) },
	} };
	VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	poolInfo.maxSets = pairSets * 3 + layerSets;
	poolInfo.poolSizeCount = static_cast<uint32_t>(sizes.size());
	poolInfo.pPoolSizes = sizes.data();
	if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &outResources.mPool) != VK_SUCCESS)
	{
		throw std::runtime_error("fog net: failed to create descriptor pool");
	}
	auto allocate = [&](VkDescriptorSetLayout layout, uint32_t count, std::vector<VkDescriptorSet> &out)
		{
			std::vector<VkDescriptorSetLayout> layouts(count, layout);
			out.resize(count);
			VkDescriptorSetAllocateInfo alloc{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
			alloc.descriptorPool = outResources.mPool;
			alloc.descriptorSetCount = count;
			alloc.pSetLayouts = layouts.data();
			if (vkAllocateDescriptorSets(device, &alloc, out.data()) != VK_SUCCESS)
			{
				throw std::runtime_error("fog net: failed to allocate descriptor sets");
			}
		};
	allocate(outResources.mReprojectSetLayout, pairSets, outResources.mReprojectSets);
	allocate(outResources.mKpcnSetLayout, pairSets, outResources.mKpcnSets);
	allocate(outResources.mLayerSetLayout, layerSets, outResources.mLayerSets);
	allocate(outResources.mTailSetLayout, pairSets, outResources.mTailSets);
	write_sets(outResources, state, device, fogState, fogResources);

	state.mLoaded = true;
	state.mStatus = std::string(state.mUseCoopMat ? "cooperative-matrix" : "scalar fp16") + " path"
		+ (state.mFusedTail ? " (fused d1+head+kpcn)" : " (unfused)") + ", weights " + prefix + ".bin";
	std::printf("[FogNet] %s (%zu bytes), network input %ux%u (padded %u)\n", state.mStatus.c_str(), blob.size(),
		state.mLevelExtent[0].width, state.mLevelExtent[0].height, state.mLevelPaddedWidth[0]);
	std::fflush(stdout);
	return state;
}

void NPoFogNetBehavior::resize(SPoFogNetResources &inOutResources, SPoFogNetState &inOutState, VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties,
	SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources)
{
	using namespace NPoFogNetPrivate;
	if (!inOutState.mLoaded)
	{
		return;
	}
	destroy_buffers(inOutResources, device);
	create_buffers(inOutResources, inOutState, device, memoryProperties, fogState);
	write_sets(inOutResources, inOutState, device, fogState, fogResources);
	inOutState.mLastFrame = ~0ull;
}

void NPoFogNetBehavior::cleanup(SPoFogNetResources &inOutResources, SPoFogNetState &inOutState, VkDevice device)
{
	using namespace NPoFogNetPrivate;
	destroy_buffers(inOutResources, device);
	if (inOutResources.mWeights) vkDestroyBuffer(device, inOutResources.mWeights, nullptr);
	if (inOutResources.mWeightsMemory) vkFreeMemory(device, inOutResources.mWeightsMemory, nullptr);
	for (VkPipeline p : { inOutResources.mReprojectPipeline, inOutResources.mLayerPipelines[0], inOutResources.mLayerPipelines[1], inOutResources.mLayerPipelines[2],
		inOutResources.mKpcnPipeline, inOutResources.mTailPipeline })
	{
		if (p) vkDestroyPipeline(device, p, nullptr);
	}
	for (VkPipelineLayout l : { inOutResources.mReprojectLayout, inOutResources.mLayerLayout, inOutResources.mKpcnLayout, inOutResources.mTailLayout })
	{
		if (l) vkDestroyPipelineLayout(device, l, nullptr);
	}
	if (inOutResources.mPool) vkDestroyDescriptorPool(device, inOutResources.mPool, nullptr);
	for (VkDescriptorSetLayout l : { inOutResources.mReprojectSetLayout, inOutResources.mLayerSetLayout, inOutResources.mKpcnSetLayout, inOutResources.mTailSetLayout })
	{
		if (l) vkDestroyDescriptorSetLayout(device, l, nullptr);
	}
	inOutResources = {};
	inOutState = {};
}

void NPoFogNetBehavior::record(VkCommandBuffer cmd, SPoFogNetState &inOutState, SPoFogNetResources const &resources,
	SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources, uint32_t frameIndex,
	SPoGpuTimerState &timerState, SPoGpuTimerResources const &timerResources)
{
	using namespace NPoFogNetPrivate;
	EPoFogCompositeSource const source = fogState.mCompositeSource;
	bool const neural = source == EPoFogCompositeSource::Neural;
	if (!inOutState.mLoaded || (!neural && source != EPoFogCompositeSource::Temporal))
	{
		return;
	}
	uint32_t const parity = NPoFogSceneBehavior::current_depth_index(fogState);
	uint32_t const setIndex = frameIndex * 2 + parity;
	VkExtent2D const half = inOutState.mLevelExtent[0];
	// history is valid only if this mode also ran on the previous simulated frame
	bool const historyValid = fogState.mHistoryValid && inOutState.mLastFrame + 1 == fogState.mFrameCounter
		&& inOutState.mLastMode == static_cast<int>(source);
	if (inOutState.mLastFrame != fogState.mFrameCounter)
	{
		inOutState.mLastMode = static_cast<int>(source);
	}
	inOutState.mLastFrame = fogState.mFrameCounter;

	// previous frame's composite / present reads vs. this frame's writes (WAR), Pass 1 writes (RAW)
	compute_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);

	// ---- Pass 2: reprojection + input packing
	int scope = NPoGpuTimerBehavior::begin_scope(timerState, timerResources, cmd, "fog reproject");
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mReprojectPipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mReprojectLayout, 0, 1, &resources.mReprojectSets[setIndex], 0, nullptr);
	SReprojectPush reprojectPush{ historyValid ? 1u : 0u, inOutState.mLevelPaddedWidth[0], 0, 0 };
	vkCmdPushConstants(cmd, resources.mReprojectLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(reprojectPush), &reprojectPush);
	vkCmdDispatch(cmd, groups(half.width, 8), groups(half.height, 8), 1);
	compute_barrier(cmd);
	NPoGpuTimerBehavior::end_scope(timerState, timerResources, cmd, scope);

	// ---- Pass 3: U-Net, one dispatch per layer; with the fused tail, d1 + head + KPCN are the last dispatch
	bool const fused = neural && inOutState.mFusedTail;
	if (neural)
	{
		scope = NPoGpuTimerBehavior::begin_scope(timerState, timerResources, cmd, inOutState.mUseCoopMat ? "fog net (coopmat)" : "fog net (scalar)");
		// 64 output pixels per workgroup: 16 x 4 for cooperative matrices (one 16-pixel row = one row tile), 8 x 8 scalar
		uint32_t const tileW = inOutState.mUseCoopMat ? 16u : 8u;
		uint32_t const tileH = inOutState.mUseCoopMat ? gk_coop_tile_h : 8u;   // must match COOP_TILE_H in fog_net_layer.slang
		size_t const tail = 5;   // d1; the head (6) follows
		for (size_t i = 0; i < inOutState.mLayers.size(); ++i)
		{
			SPoFogNetLayer const &layer = inOutState.mLayers[i];
			uint32_t const srcLevel = inOutState.mLevel[layer.mSrc];
			uint32_t const dstLevel = inOutState.mLevel[layer.mDst];
			VkExtent2D const srcExtent = inOutState.mLevelExtent[srcLevel];
			VkExtent2D const dstExtent = inOutState.mLevelExtent[dstLevel];
			SLayerPush push{};
			push.mSrcW = srcExtent.width; push.mSrcH = srcExtent.height; push.mSrcWp = inOutState.mLevelPaddedWidth[srcLevel];
			push.mDstW = dstExtent.width; push.mDstH = dstExtent.height; push.mDstWp = inOutState.mLevelPaddedWidth[dstLevel];
			push.mSkipWp = layer.mSkip >= 0 ? inOutState.mLevelPaddedWidth[inOutState.mLevel[layer.mSkip]] : push.mDstWp;
			push.mCin = layer.mCin; push.mCout = layer.mCout; push.mCinTiles = layer.mCinTiles; push.mCoutTiles = layer.mCoutTiles;
			push.mDwWeight = static_cast<uint32_t>(std::max(layer.mDwWeight, 0)); push.mDwBias = static_cast<uint32_t>(std::max(layer.mDwBias, 0));
			push.mPwWeight = static_cast<uint32_t>(layer.mPwWeight); push.mPwBias = static_cast<uint32_t>(layer.mPwBias);
			push.mFlags = layer.mResample | (layer.mDwWeight >= 0 ? 4u : 0u) | (layer.mActivation ? 8u : 0u) | (layer.mSkip >= 0 ? 16u : 0u);
			bool const isTail = fused && i == tail;
			static char const *sLayerScopes[] = { "  net e1", "  net e2", "  net e3", "  net d3", "  net d2", "  net d1", "  net head" };
			int const layerScope = inOutState.mPerLayerTimers
				? NPoGpuTimerBehavior::begin_scope(timerState, timerResources, cmd, isTail ? "  net d1+head+kpcn" : sLayerScopes[i % 7]) : -1;
			if (isTail)
			{
				SPoFogNetLayer const &head = inOutState.mLayers[tail + 1];
				push.mHeadPwWeight = static_cast<uint32_t>(head.mPwWeight);
				push.mHeadPwBias = static_cast<uint32_t>(head.mPwBias);
				push.mFlags |= inOutState.mWriteHead ? 32u : 0u;
				vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mTailPipeline);
				vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mTailLayout, 0, 1, &resources.mTailSets[setIndex], 0, nullptr);
				vkCmdPushConstants(cmd, resources.mTailLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
			}
			else
			{
				uint32_t const maxChannels = std::max(layer.mCin, layer.mCout);
				vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mLayerPipelines[maxChannels <= 16 ? 0 : (maxChannels <= 32 ? 1 : 2)]);
				vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mLayerLayout, 0, 1, &resources.mLayerSets[i], 0, nullptr);
				vkCmdPushConstants(cmd, resources.mLayerLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
			}
			vkCmdDispatch(cmd, groups(dstExtent.width, tileW), groups(dstExtent.height, tileH), 1);
			compute_barrier(cmd);
			NPoGpuTimerBehavior::end_scope(timerState, timerResources, cmd, layerScope);
			if (isTail)
			{
				break;   // head and KPCN ran inside the tail
			}
		}
		NPoGpuTimerBehavior::end_scope(timerState, timerResources, cmd, scope);
	}
	if (fused)
	{
		return;
	}

	// ---- KPCN apply + temporal blend (or the fixed-alpha baseline)
	scope = NPoGpuTimerBehavior::begin_scope(timerState, timerResources, cmd, neural ? "fog kpcn" : "fog temporal");
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mKpcnPipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mKpcnLayout, 0, 1, &resources.mKpcnSets[setIndex], 0, nullptr);
	SKpcnPush kpcnPush{ half.width, half.height, inOutState.mLevelPaddedWidth[0], neural ? 0u : 1u, inOutState.mBaselineAlpha, 0, 0, 0 };
	vkCmdPushConstants(cmd, resources.mKpcnLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(kpcnPush), &kpcnPush);
	vkCmdDispatch(cmd, groups(half.width, 8), groups(half.height, 8), 1);
	compute_barrier(cmd);
	NPoGpuTimerBehavior::end_scope(timerState, timerResources, cmd, scope);
}

void NPoFogNetBehavior::draw_imgui(SPoFogNetState const &state)
{
	ImGui::Text("neural: %s", state.mStatus.c_str());
}
