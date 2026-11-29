#include "PoFogScene.h"
#include "PoVulkanDevice.h"
#include "PoMesh.h"

#include "imgui.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace NPoFogScenePrivate
{
	// ---------------------------------------------------------------------------------------------
	// small helpers
	// ---------------------------------------------------------------------------------------------
	std::vector<char> read_binary(std::string const &path)
	{
		std::ifstream file(path, std::ios::ate | std::ios::binary);
		if (!file.is_open())
		{
			throw std::runtime_error("fog: failed to open " + path + " (did the pre-build shader compile run?)");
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
		VkShaderModuleCreateInfo info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
		info.codeSize = code.size();
		info.pCode = reinterpret_cast<uint32_t const *>(code.data());
		VkShaderModule module = VK_NULL_HANDLE;
		if (vkCreateShaderModule(device, &info, nullptr, &module) != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to create shader module " + path);
		}
		return module;
	}

	void create_fog_image(SPoFogImage &outImage, VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties,
		uint32_t width, uint32_t height, VkSampleCountFlagBits samples, VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect)
	{
		NPoVulkanDeviceBehavior::create_image(outImage.mImage, outImage.mMemory, device, width, height, 1, samples, format,
			VK_IMAGE_TILING_OPTIMAL, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, memoryProperties);
		outImage.mView = NPoVulkanDeviceBehavior::create_image_view(device, outImage.mImage, format, aspect, 1);
	}

	void destroy_fog_image(SPoFogImage &inOutImage, VkDevice device)
	{
		if (inOutImage.mView != VK_NULL_HANDLE) vkDestroyImageView(device, inOutImage.mView, nullptr);
		if (inOutImage.mImage != VK_NULL_HANDLE) vkDestroyImage(device, inOutImage.mImage, nullptr);
		if (inOutImage.mMemory != VK_NULL_HANDLE) vkFreeMemory(device, inOutImage.mMemory, nullptr);
		inOutImage = {};
	}

	VkImageMemoryBarrier2 image_barrier(VkImage image, VkImageAspectFlags aspect,
		VkImageLayout oldLayout, VkImageLayout newLayout,
		VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
		VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
	{
		VkImageMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
		barrier.srcStageMask = srcStage;
		barrier.srcAccessMask = srcAccess;
		barrier.dstStageMask = dstStage;
		barrier.dstAccessMask = dstAccess;
		barrier.oldLayout = oldLayout;
		barrier.newLayout = newLayout;
		barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.image = image;
		barrier.subresourceRange = { aspect, 0, 1, 0, 1 };
		return barrier;
	}

	void submit_barriers(VkCommandBuffer cmd, VkImageMemoryBarrier2 const *pBarriers, uint32_t count, VkMemoryBarrier2 const *pMemoryBarrier = nullptr)
	{
		VkDependencyInfo dependency{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dependency.imageMemoryBarrierCount = count;
		dependency.pImageMemoryBarriers = pBarriers;
		dependency.memoryBarrierCount = pMemoryBarrier ? 1u : 0u;
		dependency.pMemoryBarriers = pMemoryBarrier;
		vkCmdPipelineBarrier2(cmd, &dependency);
	}

	// Readers of the scene inputs: the debug view (fragment) and the fog passes (compute).
	constexpr VkPipelineStageFlags2 gk_reader_stages = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	// Depth/stencil resolves of a render pass are performed in COLOR_ATTACHMENT_OUTPUT with
	// COLOR_ATTACHMENT_WRITE access; the depth attachment itself is written in the fragment test stages.
	constexpr VkPipelineStageFlags2 gk_depth_writer_stages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
		VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	constexpr VkAccessFlags2 gk_depth_writer_access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;

	VkCommandBuffer begin_one_time(VkDevice device, VkCommandPool pool)
	{
		VkCommandBufferAllocateInfo alloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
		alloc.commandPool = pool;
		alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		alloc.commandBufferCount = 1;
		VkCommandBuffer cmd = VK_NULL_HANDLE;
		vkAllocateCommandBuffers(device, &alloc, &cmd);
		VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
		begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		vkBeginCommandBuffer(cmd, &begin);
		return cmd;
	}

	void end_one_time(VkCommandBuffer cmd, VkDevice device, VkCommandPool pool, VkQueue queue)
	{
		vkEndCommandBuffer(cmd);
		VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
		submit.commandBufferCount = 1;
		submit.pCommandBuffers = &cmd;
		vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
		vkQueueWaitIdle(queue);
		vkFreeCommandBuffers(device, pool, 1, &cmd);
	}

	// ---------------------------------------------------------------------------------------------
	// size-dependent targets
	// ---------------------------------------------------------------------------------------------
	void create_sized_targets(SPoFogSceneResources &inOutResources, SPoFogSceneState &inOutState, SPoFogSceneSettings const &settings,
		VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, VkCommandPool commandPool, VkQueue queue)
	{
		uint32_t const w = inOutState.mExtent.width;
		uint32_t const h = inOutState.mExtent.height;
		inOutState.mHalfExtent = { std::max(1u, (w + 1) / 2), std::max(1u, (h + 1) / 2) };
		uint32_t const hw = inOutState.mHalfExtent.width;
		uint32_t const hh = inOutState.mHalfExtent.height;

		VkImageUsageFlags const depthUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
		for (SPoFogImage &depth : inOutResources.mDepth)
		{
			create_fog_image(depth, device, memoryProperties, w, h, VK_SAMPLE_COUNT_1_BIT, inOutState.mDepthFormat, depthUsage, VK_IMAGE_ASPECT_DEPTH_BIT);
		}
		if (inOutState.mMsaa != VK_SAMPLE_COUNT_1_BIT)
		{
			create_fog_image(inOutResources.mMotionMsaa, device, memoryProperties, w, h, inOutState.mMsaa, settings.mMotionFormat,
				VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
		}
		create_fog_image(inOutResources.mMotion, device, memoryProperties, w, h, VK_SAMPLE_COUNT_1_BIT, settings.mMotionFormat,
			VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);

		VkImageUsageFlags const halfUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
		create_fog_image(inOutResources.mFogNoisy, device, memoryProperties, hw, hh, VK_SAMPLE_COUNT_1_BIT, settings.mHalfResFormat, halfUsage, VK_IMAGE_ASPECT_COLOR_BIT);
		for (SPoFogImage &image : inOutResources.mHistory)
		{
			create_fog_image(image, device, memoryProperties, hw, hh, VK_SAMPLE_COUNT_1_BIT, settings.mHalfResFormat, halfUsage, VK_IMAGE_ASPECT_COLOR_BIT);
		}
		for (SPoFogImage &image : inOutResources.mHidden)
		{
			create_fog_image(image, device, memoryProperties, hw, hh, VK_SAMPLE_COUNT_1_BIT, settings.mHalfResFormat, halfUsage, VK_IMAGE_ASPECT_COLOR_BIT);
		}

		// Initial contents + layouts: depth = 1 (far), motion = 0, half-res = 0 (GENERAL).
		VkCommandBuffer cmd = begin_one_time(device, commandPool);
		std::vector<VkImageMemoryBarrier2> toTransfer;
		std::vector<VkImageMemoryBarrier2> toFinal;
		auto add = [&](VkImage image, VkImageAspectFlags aspect, VkImageLayout finalLayout)
			{
				toTransfer.push_back(image_barrier(image, aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
				toFinal.push_back(image_barrier(image, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, finalLayout,
					VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, gk_reader_stages,
					VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT));
			};
		for (SPoFogImage &depth : inOutResources.mDepth) add(depth.mImage, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		add(inOutResources.mMotion.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		add(inOutResources.mFogNoisy.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
		for (SPoFogImage &image : inOutResources.mHistory) add(image.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
		for (SPoFogImage &image : inOutResources.mHidden) add(image.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
		submit_barriers(cmd, toTransfer.data(), static_cast<uint32_t>(toTransfer.size()));

		VkImageSubresourceRange const colorRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		VkImageSubresourceRange const depthRange{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
		VkClearDepthStencilValue const farDepth{ 1.0f, 0 };
		VkClearColorValue const zero{ { 0.0f, 0.0f, 0.0f, 0.0f } };
		for (SPoFogImage &depth : inOutResources.mDepth)
		{
			vkCmdClearDepthStencilImage(cmd, depth.mImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &farDepth, 1, &depthRange);
		}
		vkCmdClearColorImage(cmd, inOutResources.mMotion.mImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &colorRange);
		vkCmdClearColorImage(cmd, inOutResources.mFogNoisy.mImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &colorRange);
		for (SPoFogImage &image : inOutResources.mHistory) vkCmdClearColorImage(cmd, image.mImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &colorRange);
		for (SPoFogImage &image : inOutResources.mHidden) vkCmdClearColorImage(cmd, image.mImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &colorRange);

		submit_barriers(cmd, toFinal.data(), static_cast<uint32_t>(toFinal.size()));
		end_one_time(cmd, device, commandPool, queue);

		inOutState.mHistoryValid = false;
		inOutState.mHasPrevViewProj = false;
	}

	void destroy_sized_targets(SPoFogSceneResources &inOutResources, VkDevice device)
	{
		for (SPoFogImage &depth : inOutResources.mDepth) destroy_fog_image(depth, device);
		destroy_fog_image(inOutResources.mMotionMsaa, device);
		destroy_fog_image(inOutResources.mMotion, device);
		destroy_fog_image(inOutResources.mFogNoisy, device);
		for (SPoFogImage &image : inOutResources.mHistory) destroy_fog_image(image, device);
		for (SPoFogImage &image : inOutResources.mHidden) destroy_fog_image(image, device);
	}

	void write_debug_sets(SPoFogSceneResources &inOutResources, VkDevice device)
	{
		std::array<VkDescriptorImageInfo, 4> infos{};
		infos[0] = { inOutResources.mPointSampler, inOutResources.mDepth[0].mView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		infos[1] = { inOutResources.mPointSampler, inOutResources.mDepth[1].mView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		infos[2] = { inOutResources.mPointSampler, inOutResources.mMotion.mView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		infos[3] = { inOutResources.mPointSampler, inOutResources.mShadowMap.mView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		std::array<VkWriteDescriptorSet, 4> writes{};
		for (size_t i = 0; i < writes.size(); ++i)
		{
			writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
			writes[i].dstSet = inOutResources.mDebugSets[i];
			writes[i].dstBinding = 0;
			writes[i].descriptorCount = 1;
			writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			writes[i].pImageInfo = &infos[i];
		}
		vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
	}

	// ---------------------------------------------------------------------------------------------
	// pipelines
	// ---------------------------------------------------------------------------------------------
	void create_shadow_pipeline(SPoFogSceneResources &inOutResources, SPoFogSceneSettings const &settings, VkDevice device, VkPipelineCache cache)
	{
		VkPushConstantRange push{ VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4) };
		VkPipelineLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
		layoutInfo.pushConstantRangeCount = 1;
		layoutInfo.pPushConstantRanges = &push;
		if (vkCreatePipelineLayout(device, &layoutInfo, nullptr, &inOutResources.mShadowPipelineLayout) != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to create shadow pipeline layout");
		}

		VkShaderModule vs = load_shader(device, std::string(settings.mShaderDirectory) + "shadow_depth.vs.spv");
		VkPipelineShaderStageCreateInfo stage{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
		stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
		stage.module = vs;
		stage.pName = "main";

		VkVertexInputBindingDescription binding = Vertex::getBindingDescription();
		VkVertexInputAttributeDescription position{ 0, 0, VK_FORMAT_R32G32B32_SFLOAT, static_cast<uint32_t>(offsetof(Vertex, pos)) };
		VkPipelineVertexInputStateCreateInfo vertexInput{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
		vertexInput.vertexBindingDescriptionCount = 1;
		vertexInput.pVertexBindingDescriptions = &binding;
		vertexInput.vertexAttributeDescriptionCount = 1;
		vertexInput.pVertexAttributeDescriptions = &position;

		VkPipelineInputAssemblyStateCreateInfo inputAssembly{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
		inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

		VkPipelineViewportStateCreateInfo viewport{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
		viewport.viewportCount = 1;
		viewport.scissorCount = 1;

		VkPipelineRasterizationStateCreateInfo raster{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
		raster.polygonMode = VK_POLYGON_MODE_FILL;
		raster.cullMode = VK_CULL_MODE_NONE;
		raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
		raster.lineWidth = 1.0f;
		raster.depthBiasEnable = VK_TRUE;
		raster.depthBiasConstantFactor = 1.25f;
		raster.depthBiasSlopeFactor = 1.75f;

		VkPipelineMultisampleStateCreateInfo multisample{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
		multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

		VkPipelineDepthStencilStateCreateInfo depth{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
		depth.depthTestEnable = VK_TRUE;
		depth.depthWriteEnable = VK_TRUE;
		depth.depthCompareOp = VK_COMPARE_OP_LESS;

		VkPipelineColorBlendStateCreateInfo blend{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };

		VkDynamicState dynamicStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		VkPipelineDynamicStateCreateInfo dynamic{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
		dynamic.dynamicStateCount = 2;
		dynamic.pDynamicStates = dynamicStates;

		VkPipelineRenderingCreateInfo rendering{ VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
		rendering.depthAttachmentFormat = settings.mShadowFormat;

		VkGraphicsPipelineCreateInfo info{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
		info.pNext = &rendering;
		info.stageCount = 1;
		info.pStages = &stage;
		info.pVertexInputState = &vertexInput;
		info.pInputAssemblyState = &inputAssembly;
		info.pViewportState = &viewport;
		info.pRasterizationState = &raster;
		info.pMultisampleState = &multisample;
		info.pDepthStencilState = &depth;
		info.pColorBlendState = &blend;
		info.pDynamicState = &dynamic;
		info.layout = inOutResources.mShadowPipelineLayout;
		VkResult const result = vkCreateGraphicsPipelines(device, cache, 1, &info, nullptr, &inOutResources.mShadowPipeline);
		vkDestroyShaderModule(device, vs, nullptr);
		if (result != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to create shadow pipeline");
		}
	}

	struct SDebugPushConstants
	{
		uint32_t mMode;
		float mNear;
		float mFar;
		float mScale;
	};

	void create_debug_pipeline(SPoFogSceneResources &inOutResources, SPoFogSceneState const &state, SPoFogSceneSettings const &settings, VkDevice device, VkPipelineCache cache)
	{
		VkDescriptorSetLayoutBinding binding{};
		binding.binding = 0;
		binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		binding.descriptorCount = 1;
		binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
		VkDescriptorSetLayoutCreateInfo setInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
		setInfo.bindingCount = 1;
		setInfo.pBindings = &binding;
		if (vkCreateDescriptorSetLayout(device, &setInfo, nullptr, &inOutResources.mDebugSetLayout) != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to create debug set layout");
		}

		VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, static_cast<uint32_t>(inOutResources.mDebugSets.size()) };
		VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
		poolInfo.maxSets = static_cast<uint32_t>(inOutResources.mDebugSets.size());
		poolInfo.poolSizeCount = 1;
		poolInfo.pPoolSizes = &poolSize;
		if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &inOutResources.mDebugPool) != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to create debug descriptor pool");
		}
		std::array<VkDescriptorSetLayout, 4> layouts;
		layouts.fill(inOutResources.mDebugSetLayout);
		VkDescriptorSetAllocateInfo alloc{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
		alloc.descriptorPool = inOutResources.mDebugPool;
		alloc.descriptorSetCount = static_cast<uint32_t>(layouts.size());
		alloc.pSetLayouts = layouts.data();
		if (vkAllocateDescriptorSets(device, &alloc, inOutResources.mDebugSets.data()) != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to allocate debug descriptor sets");
		}

		VkPushConstantRange push{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SDebugPushConstants) };
		VkPipelineLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
		layoutInfo.setLayoutCount = 1;
		layoutInfo.pSetLayouts = &inOutResources.mDebugSetLayout;
		layoutInfo.pushConstantRangeCount = 1;
		layoutInfo.pPushConstantRanges = &push;
		if (vkCreatePipelineLayout(device, &layoutInfo, nullptr, &inOutResources.mDebugPipelineLayout) != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to create debug pipeline layout");
		}

		VkShaderModule vs = load_shader(device, std::string(settings.mShaderDirectory) + "debug_view.vs.spv");
		VkShaderModule fs = load_shader(device, std::string(settings.mShaderDirectory) + "debug_view.fs.spv");
		VkPipelineShaderStageCreateInfo stages[2] = {};
		stages[0] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr };
		stages[1] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr };

		VkPipelineVertexInputStateCreateInfo vertexInput{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
		VkPipelineInputAssemblyStateCreateInfo inputAssembly{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
		inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
		VkPipelineViewportStateCreateInfo viewport{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
		viewport.viewportCount = 1;
		viewport.scissorCount = 1;
		VkPipelineRasterizationStateCreateInfo raster{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
		raster.polygonMode = VK_POLYGON_MODE_FILL;
		raster.cullMode = VK_CULL_MODE_NONE;
		raster.lineWidth = 1.0f;
		VkPipelineMultisampleStateCreateInfo multisample{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
		multisample.rasterizationSamples = state.mMsaa;
		VkPipelineDepthStencilStateCreateInfo depth{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
		VkPipelineColorBlendAttachmentState blendAttachment{};
		blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
		VkPipelineColorBlendStateCreateInfo blend{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
		blend.attachmentCount = 1;
		blend.pAttachments = &blendAttachment;
		VkDynamicState dynamicStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		VkPipelineDynamicStateCreateInfo dynamic{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
		dynamic.dynamicStateCount = 2;
		dynamic.pDynamicStates = dynamicStates;

		VkPipelineRenderingCreateInfo rendering{ VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
		rendering.colorAttachmentCount = 1;
		rendering.pColorAttachmentFormats = &state.mColorFormat;

		VkGraphicsPipelineCreateInfo info{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
		info.pNext = &rendering;
		info.stageCount = 2;
		info.pStages = stages;
		info.pVertexInputState = &vertexInput;
		info.pInputAssemblyState = &inputAssembly;
		info.pViewportState = &viewport;
		info.pRasterizationState = &raster;
		info.pMultisampleState = &multisample;
		info.pDepthStencilState = &depth;
		info.pColorBlendState = &blend;
		info.pDynamicState = &dynamic;
		info.layout = inOutResources.mDebugPipelineLayout;
		VkResult const result = vkCreateGraphicsPipelines(device, cache, 1, &info, nullptr, &inOutResources.mDebugPipeline);
		vkDestroyShaderModule(device, vs, nullptr);
		vkDestroyShaderModule(device, fs, nullptr);
		if (result != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to create debug pipeline");
		}
	}

	void set_viewport_scissor(VkCommandBuffer cmd, VkExtent2D extent)
	{
		VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f };
		VkRect2D scissor{ { 0, 0 }, extent };
		vkCmdSetViewport(cmd, 0, 1, &viewport);
		vkCmdSetScissor(cmd, 0, 1, &scissor);
	}
}

// =================================================================================================
// lifetime
// =================================================================================================
SPoFogSceneState NPoFogSceneBehavior::init(SPoFogSceneResources &outResources, SPoFogSceneSettings const &settings,
	VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, VkPipelineCache cache,
	VkCommandPool commandPool, VkQueue queue,
	VkExtent2D extent, VkSampleCountFlagBits msaa, VkFormat colorFormat, VkFormat depthFormat, uint32_t framesInFlight)
{
	using namespace NPoFogScenePrivate;
	SPoFogSceneState state;
	state.mExtent = extent;
	state.mMsaa = msaa;
	state.mColorFormat = colorFormat;
	state.mDepthFormat = depthFormat;
	state.mFramesInFlight = framesInFlight;

	// Optional start-up debug view for scripted captures: PO_FOG_DEBUG_VIEW=0..3 (off, depth, motion, shadow)
	char debugViewEnv[8] = {};
	size_t debugViewLength = 0;
	if (getenv_s(&debugViewLength, debugViewEnv, sizeof(debugViewEnv), "PO_FOG_DEBUG_VIEW") == 0 && debugViewEnv[0] != '\0')
	{
		int const view = std::atoi(debugViewEnv);
		if (view >= 0 && view < static_cast<int>(EPoFogDebugView::Count))
		{
			state.mDebugView = static_cast<EPoFogDebugView>(view);
		}
	}

	// samplers
	VkSamplerCreateInfo samplerInfo{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
	samplerInfo.magFilter = VK_FILTER_NEAREST;
	samplerInfo.minFilter = VK_FILTER_NEAREST;
	samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
	samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	samplerInfo.maxLod = 0.0f;
	vkCreateSampler(device, &samplerInfo, nullptr, &outResources.mPointSampler);
	samplerInfo.magFilter = VK_FILTER_LINEAR;
	samplerInfo.minFilter = VK_FILTER_LINEAR;
	vkCreateSampler(device, &samplerInfo, nullptr, &outResources.mLinearSampler);

	// light UBOs (one per frame in flight, persistently mapped)
	outResources.mLightUbo.resize(framesInFlight);
	outResources.mLightUboMemory.resize(framesInFlight);
	outResources.mLightUboMapped.resize(framesInFlight);
	for (uint32_t i = 0; i < framesInFlight; ++i)
	{
		NPoVulkanDeviceBehavior::create_buffer(outResources.mLightUbo[i], outResources.mLightUboMemory[i], device, sizeof(SPoFogLightUbo),
			VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memoryProperties);
		vkMapMemory(device, outResources.mLightUboMemory[i], 0, sizeof(SPoFogLightUbo), 0, &outResources.mLightUboMapped[i]);
	}

	// shadow map (fixed size)
	create_fog_image(outResources.mShadowMap, device, memoryProperties, settings.mShadowMapSize, settings.mShadowMapSize, VK_SAMPLE_COUNT_1_BIT,
		settings.mShadowFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
	{
		VkCommandBuffer cmd = begin_one_time(device, commandPool);
		VkImageMemoryBarrier2 toTransfer = image_barrier(outResources.mShadowMap.mImage, VK_IMAGE_ASPECT_DEPTH_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
		submit_barriers(cmd, &toTransfer, 1);
		VkClearDepthStencilValue const farDepth{ 1.0f, 0 };
		VkImageSubresourceRange const range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
		vkCmdClearDepthStencilImage(cmd, outResources.mShadowMap.mImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &farDepth, 1, &range);
		VkImageMemoryBarrier2 toRead = image_barrier(outResources.mShadowMap.mImage, VK_IMAGE_ASPECT_DEPTH_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, gk_reader_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		submit_barriers(cmd, &toRead, 1);
		end_one_time(cmd, device, commandPool, queue);
	}

	create_shadow_pipeline(outResources, settings, device, cache);
	create_debug_pipeline(outResources, state, settings, device, cache);
	create_sized_targets(outResources, state, settings, device, memoryProperties, commandPool, queue);
	write_debug_sets(outResources, device);

	std::printf("[Fog] scene inputs: %ux%u (half %ux%u), msaa %d, shadow %u^2\n", state.mExtent.width, state.mExtent.height,
		state.mHalfExtent.width, state.mHalfExtent.height, static_cast<int>(state.mMsaa), settings.mShadowMapSize);
	return state;
}

void NPoFogSceneBehavior::resize(SPoFogSceneResources &inOutResources, SPoFogSceneState &inOutState, SPoFogSceneSettings const &settings,
	VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, VkCommandPool commandPool, VkQueue queue, VkExtent2D extent)
{
	using namespace NPoFogScenePrivate;
	// caller guarantees the device is idle (swapchain recreation path)
	destroy_sized_targets(inOutResources, device);
	inOutState.mExtent = extent;
	create_sized_targets(inOutResources, inOutState, settings, device, memoryProperties, commandPool, queue);
	write_debug_sets(inOutResources, device);
	std::printf("[Fog] resized scene inputs: %ux%u (half %ux%u)\n", inOutState.mExtent.width, inOutState.mExtent.height,
		inOutState.mHalfExtent.width, inOutState.mHalfExtent.height);
	std::fflush(stdout);
}

void NPoFogSceneBehavior::cleanup(SPoFogSceneResources &inOutResources, SPoFogSceneState &inOutState, VkDevice device)
{
	using namespace NPoFogScenePrivate;
	destroy_sized_targets(inOutResources, device);
	destroy_fog_image(inOutResources.mShadowMap, device);
	for (size_t i = 0; i < inOutResources.mLightUbo.size(); ++i)
	{
		vkUnmapMemory(device, inOutResources.mLightUboMemory[i]);
		vkDestroyBuffer(device, inOutResources.mLightUbo[i], nullptr);
		vkFreeMemory(device, inOutResources.mLightUboMemory[i], nullptr);
	}
	if (inOutResources.mShadowPipeline) vkDestroyPipeline(device, inOutResources.mShadowPipeline, nullptr);
	if (inOutResources.mShadowPipelineLayout) vkDestroyPipelineLayout(device, inOutResources.mShadowPipelineLayout, nullptr);
	if (inOutResources.mDebugPipeline) vkDestroyPipeline(device, inOutResources.mDebugPipeline, nullptr);
	if (inOutResources.mDebugPipelineLayout) vkDestroyPipelineLayout(device, inOutResources.mDebugPipelineLayout, nullptr);
	if (inOutResources.mDebugPool) vkDestroyDescriptorPool(device, inOutResources.mDebugPool, nullptr);
	if (inOutResources.mDebugSetLayout) vkDestroyDescriptorSetLayout(device, inOutResources.mDebugSetLayout, nullptr);
	if (inOutResources.mPointSampler) vkDestroySampler(device, inOutResources.mPointSampler, nullptr);
	if (inOutResources.mLinearSampler) vkDestroySampler(device, inOutResources.mLinearSampler, nullptr);
	inOutResources = {};
	inOutState = {};
}

uint32_t NPoFogSceneBehavior::current_depth_index(SPoFogSceneState const &state)
{
	return static_cast<uint32_t>(state.mFrameCounter & 1ull);
}

uint32_t NPoFogSceneBehavior::previous_depth_index(SPoFogSceneState const &state)
{
	return static_cast<uint32_t>((state.mFrameCounter + 1ull) & 1ull);
}

// =================================================================================================
// per frame
// =================================================================================================
void NPoFogSceneBehavior::update_frame(SPoFogSceneState &inOutState, SPoFogSceneResources &resources, SPoFogSceneSettings const &settings,
	uint32_t frameIndex, glm::mat4 const &view, glm::mat4 const &proj, float nearPlane, float farPlane,
	std::vector<SPoFogDrawItem> const &drawItems)
{
	inOutState.mView = view;
	inOutState.mProj = proj;
	inOutState.mViewProj = proj * view;
	inOutState.mNear = nearPlane;
	inOutState.mFar = farPlane;

	// world-space bounds of everything drawn -> bounding sphere for the orthographic shadow fit
	glm::vec3 worldMin(std::numeric_limits<float>::max());
	glm::vec3 worldMax(-std::numeric_limits<float>::max());
	for (SPoFogDrawItem const &item : drawItems)
	{
		for (int corner = 0; corner < 8; ++corner)
		{
			glm::vec3 const local((corner & 1) ? item.mBoundsMax.x : item.mBoundsMin.x,
				(corner & 2) ? item.mBoundsMax.y : item.mBoundsMin.y,
				(corner & 4) ? item.mBoundsMax.z : item.mBoundsMin.z);
			glm::vec3 const world = glm::vec3(item.mModel * glm::vec4(local, 1.0f));
			worldMin = glm::min(worldMin, world);
			worldMax = glm::max(worldMax, world);
		}
	}
	if (drawItems.empty())
	{
		worldMin = glm::vec3(-1.0f);
		worldMax = glm::vec3(1.0f);
	}
	glm::vec3 const center = 0.5f * (worldMin + worldMax);
	float const radius = std::max(0.5f * glm::length(worldMax - worldMin), 1e-3f);
	inOutState.mSceneSphere = glm::vec4(center, radius);

	glm::vec3 const dir = glm::normalize(inOutState.mLight.mDirection);
	glm::vec3 const up = std::abs(dir.z) > 0.99f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
	glm::mat4 const lightView = glm::lookAt(center - dir * (2.0f * radius), center, up);
	glm::mat4 lightProj = glm::ortho(-radius, radius, -radius, radius, radius * 0.5f, radius * 3.5f);
	lightProj[1][1] *= -1.0f; // same y convention as the camera projection
	inOutState.mLightViewProj = lightProj * lightView;

	if (frameIndex < resources.mLightUboMapped.size())
	{
		SPoFogLightUbo ubo{};
		ubo.mLightViewProj = inOutState.mLightViewProj;
		ubo.mDirection = glm::vec4(dir, 0.0f);
		ubo.mColorIntensity = glm::vec4(inOutState.mLight.mColor, inOutState.mLight.mIntensity);
		ubo.mSceneSphere = inOutState.mSceneSphere;
		ubo.mShadowParams = glm::vec4(1.0f / static_cast<float>(settings.mShadowMapSize), 0.002f, 0.0f, 0.0f);
		std::memcpy(resources.mLightUboMapped[frameIndex], &ubo, sizeof(ubo));
	}
}

void NPoFogSceneBehavior::record_shadow_pass(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources, SPoFogSceneSettings const &settings,
	std::vector<SPoFogDrawItem> const &drawItems)
{
	using namespace NPoFogScenePrivate;
	VkImageMemoryBarrier2 toAttachment = image_barrier(resources.mShadowMap.mImage, VK_IMAGE_ASPECT_DEPTH_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		gk_reader_stages, VK_ACCESS_2_NONE, // WAR against last frame's readers: execution dependency only
		VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
	submit_barriers(cmd, &toAttachment, 1);

	VkRenderingAttachmentInfo depth{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	depth.imageView = resources.mShadowMap.mView;
	depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	depth.clearValue.depthStencil = { 1.0f, 0 };
	VkExtent2D const extent{ settings.mShadowMapSize, settings.mShadowMapSize };
	VkRenderingInfo rendering{ VK_STRUCTURE_TYPE_RENDERING_INFO };
	rendering.renderArea = { { 0, 0 }, extent };
	rendering.layerCount = 1;
	rendering.pDepthAttachment = &depth;
	vkCmdBeginRendering(cmd, &rendering);

	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, resources.mShadowPipeline);
	set_viewport_scissor(cmd, extent);
	VkDeviceSize const offset = 0;
	for (SPoFogDrawItem const &item : drawItems)
	{
		glm::mat4 const lightMvp = state.mLightViewProj * item.mModel;
		vkCmdPushConstants(cmd, resources.mShadowPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4), &lightMvp);
		vkCmdBindVertexBuffers(cmd, 0, 1, &item.mVertexBuffer, &offset);
		vkCmdBindIndexBuffer(cmd, item.mIndexBuffer, 0, VK_INDEX_TYPE_UINT32);
		vkCmdDrawIndexed(cmd, item.mIndexCount, 1, 0, 0, 0);
	}
	vkCmdEndRendering(cmd);

	VkImageMemoryBarrier2 toRead = image_barrier(resources.mShadowMap.mImage, VK_IMAGE_ASPECT_DEPTH_BIT,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		gk_reader_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	submit_barriers(cmd, &toRead, 1);
}

void NPoFogSceneBehavior::begin_scene_rendering(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources,
	VkImageView colorMsaaView, VkImageView colorResolveView, VkImageView depthMsaaView,
	VkClearValue const &colorClear, VkClearValue const &depthClear)
{
	using namespace NPoFogScenePrivate;
	bool const msaa = state.mMsaa != VK_SAMPLE_COUNT_1_BIT;
	SPoFogImage const &depth = resources.mDepth[current_depth_index(state)];

	// Current depth slot + motion targets: discard old contents (UNDEFINED), WAR vs. last reads.
	std::array<VkImageMemoryBarrier2, 3> barriers;
	uint32_t count = 0;
	barriers[count++] = image_barrier(depth.mImage, VK_IMAGE_ASPECT_DEPTH_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		gk_reader_stages, VK_ACCESS_2_NONE, gk_depth_writer_stages, gk_depth_writer_access);
	barriers[count++] = image_barrier(resources.mMotion.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		gk_reader_stages, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
		VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
	if (msaa)
	{
		barriers[count++] = image_barrier(resources.mMotionMsaa.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
			VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
	}
	submit_barriers(cmd, barriers.data(), count);

	std::array<VkRenderingAttachmentInfo, 2> colors{};
	colors[0] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	colors[0].imageView = colorMsaaView;
	colors[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colors[0].resolveMode = msaa ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE;
	colors[0].resolveImageView = msaa ? colorResolveView : VK_NULL_HANDLE;
	colors[0].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colors[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	colors[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	colors[0].clearValue = colorClear;

	colors[1] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	colors[1].imageView = msaa ? resources.mMotionMsaa.mView : resources.mMotion.mView;
	colors[1].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colors[1].resolveMode = msaa ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE;
	colors[1].resolveImageView = msaa ? resources.mMotion.mView : VK_NULL_HANDLE;
	colors[1].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colors[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	colors[1].storeOp = msaa ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
	colors[1].clearValue.color = { { 0.0f, 0.0f, 0.0f, 0.0f } };

	VkRenderingAttachmentInfo depthAttachment{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	depthAttachment.imageView = msaa ? depthMsaaView : depth.mView;
	depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depthAttachment.resolveMode = msaa ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT : VK_RESOLVE_MODE_NONE;
	depthAttachment.resolveImageView = msaa ? depth.mView : VK_NULL_HANDLE;
	depthAttachment.resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE; // the ImGui pass loads it afterwards
	depthAttachment.clearValue = depthClear;

	VkRenderingInfo rendering{ VK_STRUCTURE_TYPE_RENDERING_INFO };
	rendering.renderArea = { { 0, 0 }, state.mExtent };
	rendering.layerCount = 1;
	rendering.colorAttachmentCount = static_cast<uint32_t>(colors.size());
	rendering.pColorAttachments = colors.data();
	rendering.pDepthAttachment = &depthAttachment;
	vkCmdBeginRendering(cmd, &rendering);
}

void NPoFogSceneBehavior::end_scene_rendering(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources)
{
	using namespace NPoFogScenePrivate;
	vkCmdEndRendering(cmd);
	SPoFogImage const &depth = resources.mDepth[current_depth_index(state)];
	std::array<VkImageMemoryBarrier2, 2> barriers;
	barriers[0] = image_barrier(depth.mImage, VK_IMAGE_ASPECT_DEPTH_BIT,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		gk_depth_writer_stages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		gk_reader_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	barriers[1] = image_barrier(resources.mMotion.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		gk_reader_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	submit_barriers(cmd, barriers.data(), static_cast<uint32_t>(barriers.size()));
}

void NPoFogSceneBehavior::record_debug_view(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources,
	VkImageView colorMsaaView, VkImageView colorResolveView)
{
	using namespace NPoFogScenePrivate;
	if (state.mDebugView == EPoFogDebugView::Off)
	{
		return;
	}
	// WAW on the scene colour target (MSAA image + its resolve) from the main pass.
	VkMemoryBarrier2 colorDependency{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	colorDependency.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	colorDependency.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	colorDependency.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	colorDependency.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	submit_barriers(cmd, nullptr, 0, &colorDependency);

	bool const msaa = state.mMsaa != VK_SAMPLE_COUNT_1_BIT;
	VkRenderingAttachmentInfo color{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	color.imageView = colorMsaaView;
	color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.resolveMode = msaa ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE;
	color.resolveImageView = msaa ? colorResolveView : VK_NULL_HANDLE;
	color.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; // full-screen overwrite
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	VkRenderingInfo rendering{ VK_STRUCTURE_TYPE_RENDERING_INFO };
	rendering.renderArea = { { 0, 0 }, state.mExtent };
	rendering.layerCount = 1;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments = &color;
	vkCmdBeginRendering(cmd, &rendering);

	SDebugPushConstants push{};
	VkDescriptorSet set = VK_NULL_HANDLE;
	switch (state.mDebugView)
	{
	case EPoFogDebugView::Depth:
		push = { 1u, state.mNear, state.mFar, state.mDebugDepthContrast };
		set = resources.mDebugSets[current_depth_index(state)];
		break;
	case EPoFogDebugView::Motion:
		push = { 2u, state.mNear, state.mFar, state.mDebugMotionGain };
		set = resources.mDebugSets[2];
		break;
	case EPoFogDebugView::Shadow:
	default:
		push = { 3u, state.mNear, state.mFar, state.mDebugShadowContrast };
		set = resources.mDebugSets[3];
		break;
	}
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, resources.mDebugPipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, resources.mDebugPipelineLayout, 0, 1, &set, 0, nullptr);
	vkCmdPushConstants(cmd, resources.mDebugPipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
	set_viewport_scissor(cmd, state.mExtent);
	vkCmdDraw(cmd, 3, 1, 0, 0);
	vkCmdEndRendering(cmd);
}

void NPoFogSceneBehavior::end_frame(SPoFogSceneState &inOutState)
{
	inOutState.mPrevViewProj = inOutState.mViewProj;
	inOutState.mHasPrevViewProj = true;
	inOutState.mHistoryValid = true;
	++inOutState.mFrameCounter;
}

void NPoFogSceneBehavior::draw_imgui(SPoFogSceneState &inOutState)
{
	static char const *sViews[] = { "off (scene)", "depth", "motion vectors", "shadow map" };
	int view = static_cast<int>(inOutState.mDebugView);
	if (ImGui::Combo("debug view", &view, sViews, IM_ARRAYSIZE(sViews)))
	{
		inOutState.mDebugView = static_cast<EPoFogDebugView>(view);
	}
	if (inOutState.mDebugView == EPoFogDebugView::Motion)
	{
		ImGui::SliderFloat("motion gain", &inOutState.mDebugMotionGain, 1.0f, 5000.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
	}
	if (ImGui::TreeNode("light"))
	{
		ImGui::SliderFloat3("direction", &inOutState.mLight.mDirection.x, -1.0f, 1.0f);
		if (glm::length(inOutState.mLight.mDirection) < 1e-3f)
		{
			inOutState.mLight.mDirection = glm::vec3(0.0f, 0.0f, -1.0f);
		}
		ImGui::ColorEdit3("color", &inOutState.mLight.mColor.x);
		ImGui::SliderFloat("intensity", &inOutState.mLight.mIntensity, 0.0f, 20.0f);
		ImGui::TreePop();
	}
}
