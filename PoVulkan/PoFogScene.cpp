#include "PoFogScene.h"
#include "PoVulkanDevice.h"
#include "PoMesh.h"

#include "imgui.h"
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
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
	std::string get_env(char const *pName)
	{
		char buffer[256] = {};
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

	void create_mapped_buffers(std::vector<VkBuffer> &outBuffers, std::vector<VkDeviceMemory> &outMemory, std::vector<void *> &outMapped,
		VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, VkDeviceSize size, uint32_t count)
	{
		outBuffers.resize(count);
		outMemory.resize(count);
		outMapped.resize(count);
		for (uint32_t i = 0; i < count; ++i)
		{
			NPoVulkanDeviceBehavior::create_buffer(outBuffers[i], outMemory[i], device, size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memoryProperties);
			vkMapMemory(device, outMemory[i], 0, size, 0, &outMapped[i]);
		}
	}

	void destroy_mapped_buffers(std::vector<VkBuffer> &inOutBuffers, std::vector<VkDeviceMemory> &inOutMemory, VkDevice device)
	{
		for (size_t i = 0; i < inOutBuffers.size(); ++i)
		{
			vkUnmapMemory(device, inOutMemory[i]);
			vkDestroyBuffer(device, inOutBuffers[i], nullptr);
			vkFreeMemory(device, inOutMemory[i], nullptr);
		}
		inOutBuffers.clear();
		inOutMemory.clear();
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

	// Readers of the scene inputs: the present/debug pass (fragment), the fog passes (compute) and capture (copy).
	constexpr VkPipelineStageFlags2 gk_reader_stages = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
	constexpr VkAccessFlags2 gk_reader_access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
	// Depth/stencil resolves of a render pass are performed in COLOR_ATTACHMENT_OUTPUT with
	// COLOR_ATTACHMENT_WRITE access; the depth attachment itself is written in the fragment test stages.
	constexpr VkPipelineStageFlags2 gk_depth_writer_stages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
		VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	constexpr VkAccessFlags2 gk_depth_writer_access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	constexpr VkAccessFlags2 gk_color_attachment_access = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;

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

	VkExtent2D parse_resolution(std::string const &text)
	{
		unsigned w = 0, h = 0;
		if (sscanf_s(text.c_str(), "%ux%u", &w, &h) == 2 && w >= 16 && h >= 16)
		{
			return { w, h };
		}
		return { 0, 0 };
	}

	VkSampleCountFlagBits to_sample_count(int samples, VkSampleCountFlagBits maxSamples)
	{
		int clamped = std::max(1, std::min(samples, static_cast<int>(maxSamples)));
		int pow2 = 1;
		while (pow2 * 2 <= clamped) pow2 *= 2;
		return static_cast<VkSampleCountFlagBits>(pow2);
	}

	// ---------------------------------------------------------------------------------------------
	// blue noise (128x128 R8, generated offline by tools/gen_blue_noise.py)
	// ---------------------------------------------------------------------------------------------
	void load_blue_noise(SPoFogImage &outImage, SPoFogSceneSettings const &settings, VkDevice device,
		VkPhysicalDeviceMemoryProperties const &memoryProperties, VkCommandPool commandPool, VkQueue queue)
	{
		int w = 0, h = 0, channels = 0;
		stbi_uc *pPixels = stbi_load(settings.mBlueNoisePath, &w, &h, &channels, 1);
		if (pPixels == nullptr)
		{
			throw std::runtime_error(std::string("fog: failed to load blue noise ") + settings.mBlueNoisePath + " (run tools/gen_blue_noise.py)");
		}
		VkDeviceSize const size = static_cast<VkDeviceSize>(w) * h;
		VkBuffer staging = VK_NULL_HANDLE;
		VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
		NPoVulkanDeviceBehavior::create_buffer(staging, stagingMemory, device, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memoryProperties);
		void *pMapped = nullptr;
		vkMapMemory(device, stagingMemory, 0, size, 0, &pMapped);
		std::memcpy(pMapped, pPixels, static_cast<size_t>(size));
		vkUnmapMemory(device, stagingMemory);
		stbi_image_free(pPixels);

		create_fog_image(outImage, device, memoryProperties, w, h, VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_R8_UNORM,
			VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
		VkCommandBuffer cmd = begin_one_time(device, commandPool);
		VkImageMemoryBarrier2 toTransfer = image_barrier(outImage.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
		submit_barriers(cmd, &toTransfer, 1);
		VkBufferImageCopy region{};
		region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		region.imageExtent = { static_cast<uint32_t>(w), static_cast<uint32_t>(h), 1 };
		vkCmdCopyBufferToImage(cmd, staging, outImage.mImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
		VkImageMemoryBarrier2 toRead = image_barrier(outImage.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		submit_barriers(cmd, &toRead, 1);
		end_one_time(cmd, device, commandPool, queue);
		vkDestroyBuffer(device, staging, nullptr);
		vkFreeMemory(device, stagingMemory, nullptr);
	}

	// ---------------------------------------------------------------------------------------------
	// tileable fbm noise volume (64^3 R8). Value noise on a periodic lattice: octave o has
	// 4 * 2^o cells across the tile, so the volume wraps seamlessly with a REPEAT sampler.
	// Baking replaces ~24 hashes per octave per ray-march step with one trilinear fetch.
	// ---------------------------------------------------------------------------------------------
	uint32_t lattice_hash(int x, int y, int z, int period, uint32_t seed)
	{
		x = ((x % period) + period) % period;
		y = ((y % period) + period) % period;
		z = ((z % period) + period) % period;
		uint32_t h = static_cast<uint32_t>(x) * 73856093u ^ static_cast<uint32_t>(y) * 19349663u ^ static_cast<uint32_t>(z) * 83492791u ^ seed * 2654435761u;
		h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
		return h;
	}

	float periodic_value_noise(float x, float y, float z, int period, uint32_t seed)
	{
		int const ix = static_cast<int>(std::floor(x));
		int const iy = static_cast<int>(std::floor(y));
		int const iz = static_cast<int>(std::floor(z));
		float const fx = x - ix, fy = y - iy, fz = z - iz;
		auto smooth = [](float t) { return t * t * (3.0f - 2.0f * t); };
		float const ux = smooth(fx), uy = smooth(fy), uz = smooth(fz);
		auto v = [&](int dx, int dy, int dz) { return (lattice_hash(ix + dx, iy + dy, iz + dz, period, seed) >> 8) * (1.0f / 16777216.0f); };
		auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
		float const x00 = lerp(v(0, 0, 0), v(1, 0, 0), ux);
		float const x10 = lerp(v(0, 1, 0), v(1, 1, 0), ux);
		float const x01 = lerp(v(0, 0, 1), v(1, 0, 1), ux);
		float const x11 = lerp(v(0, 1, 1), v(1, 1, 1), ux);
		return lerp(lerp(x00, x10, uy), lerp(x01, x11, uy), uz);
	}

	uint32_t find_memory_type(VkPhysicalDeviceMemoryProperties const &memoryProperties, uint32_t typeFilter, VkMemoryPropertyFlags properties)
	{
		for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i)
		{
			if ((typeFilter & (1u << i)) && (memoryProperties.memoryTypes[i].propertyFlags & properties) == properties)
			{
				return i;
			}
		}
		throw std::runtime_error("fog: no suitable memory type");
	}

	void bake_noise_volume(SPoFogImage &outImage, VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties,
		VkCommandPool commandPool, VkQueue queue)
	{
		constexpr int size = 64;
		constexpr int octaves = 3;
		std::vector<uint8_t> voxels(static_cast<size_t>(size) * size * size);
		for (int z = 0; z < size; ++z)
		{
			for (int y = 0; y < size; ++y)
			{
				for (int x = 0; x < size; ++x)
				{
					float sum = 0.0f;
					float amplitude = 0.5f;
					for (int octave = 0; octave < octaves; ++octave)
					{
						int const period = 4 << octave; // lattice cells across the tile
						float const scale = static_cast<float>(period) / size;
						sum += amplitude * periodic_value_noise(x * scale, y * scale, z * scale, period, 17u + octave);
						amplitude *= 0.5f;
					}
					float const value = std::clamp(sum / 0.875f, 0.0f, 1.0f);
					voxels[(static_cast<size_t>(z) * size + y) * size + x] = static_cast<uint8_t>(value * 255.0f + 0.5f);
				}
			}
		}

		VkImageCreateInfo imageInfo{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
		imageInfo.imageType = VK_IMAGE_TYPE_3D;
		imageInfo.format = VK_FORMAT_R8_UNORM;
		imageInfo.extent = { static_cast<uint32_t>(size), static_cast<uint32_t>(size), static_cast<uint32_t>(size) };
		imageInfo.mipLevels = 1;
		imageInfo.arrayLayers = 1;
		imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
		imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
		imageInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
		imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		if (vkCreateImage(device, &imageInfo, nullptr, &outImage.mImage) != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to create noise volume");
		}
		VkMemoryRequirements requirements;
		vkGetImageMemoryRequirements(device, outImage.mImage, &requirements);
		VkMemoryAllocateInfo alloc{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
		alloc.allocationSize = requirements.size;
		alloc.memoryTypeIndex = find_memory_type(memoryProperties, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
		vkAllocateMemory(device, &alloc, nullptr, &outImage.mMemory);
		vkBindImageMemory(device, outImage.mImage, outImage.mMemory, 0);
		VkImageViewCreateInfo viewInfo{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
		viewInfo.image = outImage.mImage;
		viewInfo.viewType = VK_IMAGE_VIEW_TYPE_3D;
		viewInfo.format = VK_FORMAT_R8_UNORM;
		viewInfo.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		vkCreateImageView(device, &viewInfo, nullptr, &outImage.mView);

		VkBuffer staging = VK_NULL_HANDLE;
		VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
		NPoVulkanDeviceBehavior::create_buffer(staging, stagingMemory, device, voxels.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memoryProperties);
		void *pMapped = nullptr;
		vkMapMemory(device, stagingMemory, 0, voxels.size(), 0, &pMapped);
		std::memcpy(pMapped, voxels.data(), voxels.size());
		vkUnmapMemory(device, stagingMemory);

		VkCommandBuffer cmd = begin_one_time(device, commandPool);
		VkImageMemoryBarrier2 toTransfer = image_barrier(outImage.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
		submit_barriers(cmd, &toTransfer, 1);
		VkBufferImageCopy region{};
		region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		region.imageExtent = imageInfo.extent;
		vkCmdCopyBufferToImage(cmd, staging, outImage.mImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
		VkImageMemoryBarrier2 toRead = image_barrier(outImage.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		submit_barriers(cmd, &toRead, 1);
		end_one_time(cmd, device, commandPool, queue);
		vkDestroyBuffer(device, staging, nullptr);
		vkFreeMemory(device, stagingMemory, nullptr);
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
		bool const msaa = inOutState.mSceneMsaa != VK_SAMPLE_COUNT_1_BIT;
		VkImageUsageFlags const transfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

		if (msaa)
		{
			create_fog_image(inOutResources.mSceneColorMsaa, device, memoryProperties, w, h, inOutState.mSceneMsaa, gk_po_scene_color_format,
				VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
			create_fog_image(inOutResources.mDepthMsaa, device, memoryProperties, w, h, inOutState.mSceneMsaa, inOutState.mDepthFormat,
				VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
			create_fog_image(inOutResources.mMotionMsaa, device, memoryProperties, w, h, inOutState.mSceneMsaa, settings.mMotionFormat,
				VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
		}
		create_fog_image(inOutResources.mSceneColor, device, memoryProperties, w, h, VK_SAMPLE_COUNT_1_BIT, gk_po_scene_color_format,
			VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | transfer, VK_IMAGE_ASPECT_COLOR_BIT);
		for (SPoFogImage &depth : inOutResources.mDepth)
		{
			create_fog_image(depth, device, memoryProperties, w, h, VK_SAMPLE_COUNT_1_BIT, inOutState.mDepthFormat,
				VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | transfer, VK_IMAGE_ASPECT_DEPTH_BIT);
		}
		create_fog_image(inOutResources.mMotion, device, memoryProperties, w, h, VK_SAMPLE_COUNT_1_BIT, settings.mMotionFormat,
			VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | transfer, VK_IMAGE_ASPECT_COLOR_BIT);
		create_fog_image(inOutResources.mFinal, device, memoryProperties, w, h, VK_SAMPLE_COUNT_1_BIT, gk_po_scene_color_format,
			VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | transfer, VK_IMAGE_ASPECT_COLOR_BIT);
		create_fog_image(inOutResources.mReferenceAccum, device, memoryProperties, w, h, VK_SAMPLE_COUNT_1_BIT, settings.mReferenceFormat,
			VK_IMAGE_USAGE_STORAGE_BIT | transfer, VK_IMAGE_ASPECT_COLOR_BIT);

		VkImageUsageFlags const halfUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | transfer;
		create_fog_image(inOutResources.mFogNoisy, device, memoryProperties, hw, hh, VK_SAMPLE_COUNT_1_BIT, settings.mHalfResFormat, halfUsage, VK_IMAGE_ASPECT_COLOR_BIT);
		for (SPoFogImage &image : inOutResources.mHistory)
		{
			create_fog_image(image, device, memoryProperties, hw, hh, VK_SAMPLE_COUNT_1_BIT, settings.mHalfResFormat, halfUsage, VK_IMAGE_ASPECT_COLOR_BIT);
		}
		for (SPoFogImage &image : inOutResources.mHidden)
		{
			create_fog_image(image, device, memoryProperties, hw, hh, VK_SAMPLE_COUNT_1_BIT, settings.mHalfResFormat, halfUsage, VK_IMAGE_ASPECT_COLOR_BIT);
		}
		for (SPoFogImage &image : inOutResources.mDepthHalf)
		{
			create_fog_image(image, device, memoryProperties, hw, hh, VK_SAMPLE_COUNT_1_BIT, settings.mHalfResFormat, halfUsage, VK_IMAGE_ASPECT_COLOR_BIT);
		}
		create_fog_image(inOutResources.mWarpedHistory, device, memoryProperties, hw, hh, VK_SAMPLE_COUNT_1_BIT, settings.mHalfResFormat, halfUsage, VK_IMAGE_ASPECT_COLOR_BIT);
		create_fog_image(inOutResources.mFogFull, device, memoryProperties, w, h, VK_SAMPLE_COUNT_1_BIT, settings.mHalfResFormat, halfUsage, VK_IMAGE_ASPECT_COLOR_BIT);

		// Initial contents + steady-state layouts:
		//   sampled-only images  -> SHADER_READ_ONLY_OPTIMAL (depth = far, colour/motion = 0)
		//   storage images       -> GENERAL (0)
		VkCommandBuffer cmd = begin_one_time(device, commandPool);
		std::vector<VkImageMemoryBarrier2> toTransfer;
		std::vector<VkImageMemoryBarrier2> toFinal;
		auto add = [&](VkImage image, VkImageAspectFlags aspect, VkImageLayout finalLayout)
			{
				toTransfer.push_back(image_barrier(image, aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
				toFinal.push_back(image_barrier(image, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, finalLayout,
					VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, gk_reader_stages,
					gk_reader_access | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT));
			};
		std::vector<VkImage> colorImages;
		for (SPoFogImage &depth : inOutResources.mDepth) add(depth.mImage, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		add(inOutResources.mSceneColor.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		add(inOutResources.mMotion.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		add(inOutResources.mFinal.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
		add(inOutResources.mReferenceAccum.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
		add(inOutResources.mFogNoisy.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
		for (SPoFogImage &image : inOutResources.mHistory) add(image.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
		for (SPoFogImage &image : inOutResources.mHidden) add(image.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
		for (SPoFogImage &image : inOutResources.mDepthHalf) add(image.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
		add(inOutResources.mWarpedHistory.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
		add(inOutResources.mFogFull.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
		submit_barriers(cmd, toTransfer.data(), static_cast<uint32_t>(toTransfer.size()));

		VkImageSubresourceRange const colorRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		VkImageSubresourceRange const depthRange{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
		VkClearDepthStencilValue const farDepth{ 1.0f, 0 };
		VkClearColorValue const zero{ { 0.0f, 0.0f, 0.0f, 0.0f } };
		for (VkImageMemoryBarrier2 const &barrier : toTransfer)
		{
			if (barrier.subresourceRange.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT)
			{
				vkCmdClearDepthStencilImage(cmd, barrier.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &farDepth, 1, &depthRange);
			}
			else
			{
				vkCmdClearColorImage(cmd, barrier.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &colorRange);
			}
		}
		submit_barriers(cmd, toFinal.data(), static_cast<uint32_t>(toFinal.size()));
		end_one_time(cmd, device, commandPool, queue);

		inOutState.mHistoryValid = false;
		inOutState.mHasPrevViewProj = false;
		inOutState.mReferenceSamples = 0;
	}

	void destroy_sized_targets(SPoFogSceneResources &inOutResources, VkDevice device)
	{
		destroy_fog_image(inOutResources.mSceneColorMsaa, device);
		destroy_fog_image(inOutResources.mSceneColor, device);
		destroy_fog_image(inOutResources.mDepthMsaa, device);
		for (SPoFogImage &depth : inOutResources.mDepth) destroy_fog_image(depth, device);
		destroy_fog_image(inOutResources.mMotionMsaa, device);
		destroy_fog_image(inOutResources.mMotion, device);
		destroy_fog_image(inOutResources.mFinal, device);
		destroy_fog_image(inOutResources.mReferenceAccum, device);
		destroy_fog_image(inOutResources.mFogNoisy, device);
		for (SPoFogImage &image : inOutResources.mHistory) destroy_fog_image(image, device);
		for (SPoFogImage &image : inOutResources.mHidden) destroy_fog_image(image, device);
		for (SPoFogImage &image : inOutResources.mDepthHalf) destroy_fog_image(image, device);
		destroy_fog_image(inOutResources.mWarpedHistory, device);
		destroy_fog_image(inOutResources.mFogFull, device);
	}

	// ---------------------------------------------------------------------------------------------
	// descriptors
	// ---------------------------------------------------------------------------------------------
	VkDescriptorSetLayout create_set_layout(VkDevice device, std::vector<std::pair<VkDescriptorType, VkShaderStageFlags>> const &bindings)
	{
		std::vector<VkDescriptorSetLayoutBinding> vkBindings(bindings.size());
		for (size_t i = 0; i < bindings.size(); ++i)
		{
			vkBindings[i].binding = static_cast<uint32_t>(i);
			vkBindings[i].descriptorType = bindings[i].first;
			vkBindings[i].descriptorCount = 1;
			vkBindings[i].stageFlags = bindings[i].second;
		}
		VkDescriptorSetLayoutCreateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
		info.bindingCount = static_cast<uint32_t>(vkBindings.size());
		info.pBindings = vkBindings.data();
		VkDescriptorSetLayout layout = VK_NULL_HANDLE;
		if (vkCreateDescriptorSetLayout(device, &info, nullptr, &layout) != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to create descriptor set layout");
		}
		return layout;
	}

	VkPipelineLayout create_pipeline_layout(VkDevice device, VkDescriptorSetLayout setLayout, VkShaderStageFlags pushStages, uint32_t pushSize)
	{
		VkPushConstantRange push{ pushStages, 0, pushSize };
		VkPipelineLayoutCreateInfo info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
		info.setLayoutCount = setLayout != VK_NULL_HANDLE ? 1u : 0u;
		info.pSetLayouts = &setLayout;
		info.pushConstantRangeCount = pushSize > 0 ? 1u : 0u;
		info.pPushConstantRanges = &push;
		VkPipelineLayout layout = VK_NULL_HANDLE;
		if (vkCreatePipelineLayout(device, &info, nullptr, &layout) != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to create pipeline layout");
		}
		return layout;
	}

	VkPipeline create_compute_pipeline(VkDevice device, VkPipelineCache cache, VkPipelineLayout layout, std::string const &spvPath)
	{
		VkShaderModule module = load_shader(device, spvPath);
		VkComputePipelineCreateInfo info{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
		info.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main", nullptr };
		info.layout = layout;
		VkPipeline pipeline = VK_NULL_HANDLE;
		VkResult const result = vkCreateComputePipelines(device, cache, 1, &info, nullptr, &pipeline);
		vkDestroyShaderModule(device, module, nullptr);
		if (result != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to create compute pipeline " + spvPath);
		}
		return pipeline;
	}

	VkDescriptorImageInfo image_info(VkSampler sampler, VkImageView view, VkImageLayout layout)
	{
		return VkDescriptorImageInfo{ sampler, view, layout };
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

	VkWriteDescriptorSet write_buffer(VkDescriptorSet set, uint32_t binding, VkDescriptorBufferInfo const *pInfo)
	{
		VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
		write.dstSet = set;
		write.dstBinding = binding;
		write.descriptorCount = 1;
		write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		write.pBufferInfo = pInfo;
		return write;
	}

	void write_descriptor_sets(SPoFogSceneResources &inOutResources, SPoFogSceneState const &state, VkDevice device)
	{
		VkImageLayout const ro = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		VkImageLayout const general = VK_IMAGE_LAYOUT_GENERAL;
		constexpr VkDescriptorType sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		constexpr VkDescriptorType storage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

		// fog ray march: [slot * 2 + parity]
		for (uint32_t slot = 0; slot < state.mFramesInFlight; ++slot)
		{
			for (uint32_t parity = 0; parity < 2; ++parity)
			{
				VkDescriptorSet set = inOutResources.mFogSets[slot * 2 + parity];
				VkDescriptorImageInfo depth = image_info(inOutResources.mPointSampler, inOutResources.mDepth[parity].mView, ro);
				VkDescriptorImageInfo shadow = image_info(inOutResources.mPointSampler, inOutResources.mShadowMap.mView, ro);
				VkDescriptorBufferInfo lightUbo{ inOutResources.mLightUbo[slot], 0, sizeof(SPoFogLightUbo) };
				VkDescriptorBufferInfo frameUbo{ inOutResources.mFrameUbo[slot], 0, sizeof(SPoFogFrameUbo) };
				VkDescriptorImageInfo blue = image_info(inOutResources.mPointSampler, inOutResources.mBlueNoise.mView, ro);
				VkDescriptorImageInfo noisy = image_info(VK_NULL_HANDLE, inOutResources.mFogNoisy.mView, general);
				VkDescriptorImageInfo accum = image_info(VK_NULL_HANDLE, inOutResources.mReferenceAccum.mView, general);
				VkDescriptorImageInfo noiseVolume = image_info(inOutResources.mRepeatSampler, inOutResources.mNoiseVolume.mView, ro);
				std::array<VkWriteDescriptorSet, 8> writes = {
					write_image(set, 0, sampled, &depth),
					write_image(set, 1, sampled, &shadow),
					write_buffer(set, 2, &lightUbo),
					write_buffer(set, 3, &frameUbo),
					write_image(set, 4, sampled, &blue),
					write_image(set, 5, storage, &noisy),
					write_image(set, 6, storage, &accum),
					write_image(set, 7, sampled, &noiseVolume),
				};
				vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
			}
		}

		// composite: [slot * 2 + parity]
		for (uint32_t slot = 0; slot < state.mFramesInFlight; ++slot)
		{
			for (uint32_t parity = 0; parity < 2; ++parity)
			{
				VkDescriptorSet set = inOutResources.mCompositeSets[slot * 2 + parity];
				VkDescriptorImageInfo scene = image_info(inOutResources.mPointSampler, inOutResources.mSceneColor.mView, ro);
				VkDescriptorImageInfo fog = image_info(inOutResources.mLinearSampler, inOutResources.mFogNoisy.mView, general);
				VkDescriptorImageInfo accum = image_info(VK_NULL_HANDLE, inOutResources.mReferenceAccum.mView, general);
				VkDescriptorImageInfo final = image_info(VK_NULL_HANDLE, inOutResources.mFinal.mView, general);
				VkDescriptorImageInfo history = image_info(inOutResources.mPointSampler, inOutResources.mHistory[parity].mView, general);
				VkDescriptorImageInfo depthHalf = image_info(inOutResources.mPointSampler, inOutResources.mDepthHalf[parity].mView, general);
				VkDescriptorImageInfo depth = image_info(inOutResources.mPointSampler, inOutResources.mDepth[parity].mView, ro);
				VkDescriptorImageInfo fogFull = image_info(VK_NULL_HANDLE, inOutResources.mFogFull.mView, general);
				VkDescriptorBufferInfo lightUbo{ inOutResources.mLightUbo[slot], 0, sizeof(SPoFogLightUbo) };
				std::array<VkWriteDescriptorSet, 9> writes = {
					write_image(set, 0, sampled, &scene),
					write_image(set, 1, sampled, &fog),
					write_image(set, 2, storage, &accum),
					write_image(set, 3, storage, &final),
					write_image(set, 4, sampled, &history),
					write_image(set, 5, sampled, &depthHalf),
					write_image(set, 6, sampled, &depth),
					write_image(set, 7, storage, &fogFull),
					write_buffer(set, 8, &lightUbo),
				};
				vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
			}
		}

		// present / debug: final, depth0, depth1, motion, shadow, fogNoisy
		{
			std::array<VkDescriptorImageInfo, 6> infos = {
				image_info(inOutResources.mLinearSampler, inOutResources.mFinal.mView, general),
				image_info(inOutResources.mPointSampler, inOutResources.mDepth[0].mView, ro),
				image_info(inOutResources.mPointSampler, inOutResources.mDepth[1].mView, ro),
				image_info(inOutResources.mPointSampler, inOutResources.mMotion.mView, ro),
				image_info(inOutResources.mLinearSampler, inOutResources.mShadowMap.mView, ro),
				image_info(inOutResources.mPointSampler, inOutResources.mFogNoisy.mView, general),
			};
			std::array<VkWriteDescriptorSet, 6> writes;
			for (size_t i = 0; i < writes.size(); ++i)
			{
				writes[i] = write_image(inOutResources.mPresentSets[i], 0, sampled, &infos[i]);
			}
			vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
		}
	}

	// ---------------------------------------------------------------------------------------------
	// graphics pipelines
	// ---------------------------------------------------------------------------------------------
	void create_shadow_pipeline(SPoFogSceneResources &inOutResources, SPoFogSceneSettings const &settings, VkDevice device, VkPipelineCache cache)
	{
		inOutResources.mShadowPipelineLayout = create_pipeline_layout(device, VK_NULL_HANDLE, VK_SHADER_STAGE_VERTEX_BIT, sizeof(glm::mat4));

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

	struct SSkyMotionPushConstants
	{
		glm::mat4 mCurrentToPreviousClip;
		glm::vec4 mViewport;
	};

	void create_sky_motion_pipeline(SPoFogSceneResources &inOutResources, SPoFogSceneState const &state, SPoFogSceneSettings const &settings, VkDevice device, VkPipelineCache cache)
	{
		inOutResources.mSkyMotionPipelineLayout = create_pipeline_layout(device, VK_NULL_HANDLE, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(SSkyMotionPushConstants));
		VkShaderModule vs = load_shader(device, std::string(settings.mShaderDirectory) + "sky_motion.vs.spv");
		VkShaderModule fs = load_shader(device, std::string(settings.mShaderDirectory) + "sky_motion.fs.spv");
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
		multisample.rasterizationSamples = state.mSceneMsaa;
		VkPipelineDepthStencilStateCreateInfo depth{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
		depth.depthTestEnable = VK_TRUE;
		depth.depthWriteEnable = VK_FALSE;
		depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
		std::array<VkPipelineColorBlendAttachmentState, 2> blendAttachments{};
		blendAttachments[0].colorWriteMask = 0; // scene colour untouched
		blendAttachments[1].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
		VkPipelineColorBlendStateCreateInfo blend{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
		blend.attachmentCount = static_cast<uint32_t>(blendAttachments.size());
		blend.pAttachments = blendAttachments.data();
		VkDynamicState dynamicStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		VkPipelineDynamicStateCreateInfo dynamic{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
		dynamic.dynamicStateCount = 2;
		dynamic.pDynamicStates = dynamicStates;
		VkFormat const colorFormats[2] = { gk_po_scene_color_format, settings.mMotionFormat };
		VkPipelineRenderingCreateInfo rendering{ VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
		rendering.colorAttachmentCount = 2;
		rendering.pColorAttachmentFormats = colorFormats;
		rendering.depthAttachmentFormat = state.mDepthFormat;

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
		info.layout = inOutResources.mSkyMotionPipelineLayout;
		VkResult const result = vkCreateGraphicsPipelines(device, cache, 1, &info, nullptr, &inOutResources.mSkyMotionPipeline);
		vkDestroyShaderModule(device, vs, nullptr);
		vkDestroyShaderModule(device, fs, nullptr);
		if (result != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to create sky motion pipeline");
		}
	}

	struct SPresentPushConstants
	{
		uint32_t mMode;
		float mNear;
		float mFar;
		float mScale;
	};

	void create_present_pipeline(SPoFogSceneResources &inOutResources, SPoFogSceneState const &state, SPoFogSceneSettings const &settings, VkDevice device, VkPipelineCache cache)
	{
		inOutResources.mPresentPipelineLayout = create_pipeline_layout(device, inOutResources.mPresentSetLayout, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(SPresentPushConstants));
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
		multisample.rasterizationSamples = state.mPresentMsaa;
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
		rendering.pColorAttachmentFormats = &state.mPresentFormat;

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
		info.layout = inOutResources.mPresentPipelineLayout;
		VkResult const result = vkCreateGraphicsPipelines(device, cache, 1, &info, nullptr, &inOutResources.mPresentPipeline);
		vkDestroyShaderModule(device, vs, nullptr);
		vkDestroyShaderModule(device, fs, nullptr);
		if (result != VK_SUCCESS)
		{
			throw std::runtime_error("fog: failed to create present pipeline");
		}
	}

	void set_viewport_scissor(VkCommandBuffer cmd, VkExtent2D extent)
	{
		VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f };
		VkRect2D scissor{ { 0, 0 }, extent };
		vkCmdSetViewport(cmd, 0, 1, &viewport);
		vkCmdSetScissor(cmd, 0, 1, &scissor);
	}

	// Internal resolution is a multiple of 8 so the half-res U-Net input divides by 4 (two 2x2 pools).
	VkExtent2D round_extent(VkExtent2D extent)
	{
		return { std::max(8u, extent.width / 8u * 8u), std::max(8u, extent.height / 8u * 8u) };
	}

	uint32_t groups(uint32_t size, uint32_t groupSize)
	{
		return (size + groupSize - 1) / groupSize;
	}

	struct SMarchPushConstants
	{
		uint32_t mSampleIndex;
		uint32_t mSampleCount;
		uint32_t mPad0;
		uint32_t mPad1;
	};

	struct SCompositePushConstants
	{
		uint32_t mWidth;
		uint32_t mHeight;
		uint32_t mSource;
		uint32_t mReferenceSamples;
		uint32_t mHalfWidth;
		uint32_t mHalfHeight;
		float mNear;
		float mFar;
	};
}

// =================================================================================================
// lifetime
// =================================================================================================
SPoFogSceneState NPoFogSceneBehavior::init(SPoFogSceneResources &outResources, SPoFogSceneSettings const &settings,
	VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, VkPipelineCache cache,
	VkCommandPool commandPool, VkQueue queue,
	VkExtent2D windowExtent, VkSampleCountFlagBits presentMsaa, VkFormat presentFormat, VkFormat depthFormat, uint32_t framesInFlight)
{
	using namespace NPoFogScenePrivate;
	SPoFogSceneState state;
	state.mWindowExtent = windowExtent;
	state.mPresentMsaa = presentMsaa;
	state.mPresentFormat = presentFormat;
	state.mDepthFormat = depthFormat;
	state.mFramesInFlight = framesInFlight;
	state.mReferenceTarget = settings.mReferenceSamplesTarget;
	state.mReferencePerFrame = settings.mReferenceSamplesPerFrame;

	// internal resolution + scene MSAA
	VkExtent2D const fixedExtent = parse_resolution(get_env("PO_RES"));
	state.mFixedResolution = fixedExtent.width > 0;
	state.mExtent = round_extent(state.mFixedResolution ? fixedExtent : windowExtent);
	state.mSceneMsaa = state.mFixedResolution ? VK_SAMPLE_COUNT_1_BIT : presentMsaa;
	std::string const msaaEnv = get_env("PO_MSAA");
	if (!msaaEnv.empty())
	{
		state.mSceneMsaa = to_sample_count(std::atoi(msaaEnv.c_str()), presentMsaa);
	}

	// Optional start-up views for scripted captures
	std::string const debugView = get_env("PO_FOG_DEBUG_VIEW");
	if (!debugView.empty())
	{
		int const view = std::atoi(debugView.c_str());
		if (view >= 0 && view < static_cast<int>(EPoFogDebugView::Count))
		{
			state.mDebugView = static_cast<EPoFogDebugView>(view);
		}
	}
	std::string const composite = get_env("PO_FOG_COMPOSITE");
	if (!composite.empty())
	{
		int const source = std::atoi(composite.c_str());
		if (source >= 0 && source < static_cast<int>(EPoFogCompositeSource::Count))
		{
			state.mCompositeSource = static_cast<EPoFogCompositeSource>(source);
			state.mReferenceActive = state.mCompositeSource == EPoFogCompositeSource::Reference;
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
	samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	vkCreateSampler(device, &samplerInfo, nullptr, &outResources.mRepeatSampler);

	create_mapped_buffers(outResources.mLightUbo, outResources.mLightUboMemory, outResources.mLightUboMapped, device, memoryProperties, sizeof(SPoFogLightUbo), framesInFlight);
	create_mapped_buffers(outResources.mFrameUbo, outResources.mFrameUboMemory, outResources.mFrameUboMapped, device, memoryProperties, sizeof(SPoFogFrameUbo), framesInFlight);

	// shadow map (fixed size), cleared to far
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
	load_blue_noise(outResources.mBlueNoise, settings, device, memoryProperties, commandPool, queue);
	bake_noise_volume(outResources.mNoiseVolume, device, memoryProperties, commandPool, queue);

	// descriptor set layouts (binding tables documented in the .slang files)
	constexpr VkDescriptorType sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	constexpr VkDescriptorType storage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
	constexpr VkDescriptorType uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	constexpr VkShaderStageFlags cs = VK_SHADER_STAGE_COMPUTE_BIT;
	outResources.mFogSetLayout = create_set_layout(device, { { sampled, cs }, { sampled, cs }, { uniform, cs }, { uniform, cs }, { sampled, cs }, { storage, cs }, { storage, cs }, { sampled, cs } });
	outResources.mCompositeSetLayout = create_set_layout(device, { { sampled, cs }, { sampled, cs }, { storage, cs }, { storage, cs },
		{ sampled, cs }, { sampled, cs }, { sampled, cs }, { storage, cs }, { uniform, cs } });
	outResources.mPresentSetLayout = create_set_layout(device, { { sampled, VK_SHADER_STAGE_FRAGMENT_BIT } });

	uint32_t const fogSetCount = framesInFlight * 2;
	uint32_t const presentSetCount = static_cast<uint32_t>(outResources.mPresentSets.size());
	uint32_t const compositeSetCount = framesInFlight * 2;
	std::array<VkDescriptorPoolSize, 3> poolSizes = { {
		{ sampled, fogSetCount * 4 + compositeSetCount * 5 + presentSetCount },
		{ storage, fogSetCount * 2 + compositeSetCount * 3 },
		{ uniform, fogSetCount * 2 + compositeSetCount },
	} };
	VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	poolInfo.maxSets = fogSetCount + compositeSetCount + presentSetCount;
	poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
	poolInfo.pPoolSizes = poolSizes.data();
	if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &outResources.mDescriptorPool) != VK_SUCCESS)
	{
		throw std::runtime_error("fog: failed to create descriptor pool");
	}
	auto allocate = [&](VkDescriptorSetLayout layout, uint32_t count, VkDescriptorSet *pOut)
		{
			std::vector<VkDescriptorSetLayout> layouts(count, layout);
			VkDescriptorSetAllocateInfo alloc{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
			alloc.descriptorPool = outResources.mDescriptorPool;
			alloc.descriptorSetCount = count;
			alloc.pSetLayouts = layouts.data();
			if (vkAllocateDescriptorSets(device, &alloc, pOut) != VK_SUCCESS)
			{
				throw std::runtime_error("fog: failed to allocate descriptor sets");
			}
		};
	outResources.mFogSets.resize(fogSetCount);
	allocate(outResources.mFogSetLayout, fogSetCount, outResources.mFogSets.data());
	outResources.mCompositeSets.resize(compositeSetCount);
	allocate(outResources.mCompositeSetLayout, compositeSetCount, outResources.mCompositeSets.data());
	allocate(outResources.mPresentSetLayout, presentSetCount, outResources.mPresentSets.data());

	// pipelines
	std::string const dir = settings.mShaderDirectory;
	outResources.mFogPipelineLayout = create_pipeline_layout(device, outResources.mFogSetLayout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof(SMarchPushConstants));
	outResources.mFogNoisyPipeline = create_compute_pipeline(device, cache, outResources.mFogPipelineLayout, dir + "fog_raymarch_noisy.cs.spv");
	outResources.mFogReferencePipeline = create_compute_pipeline(device, cache, outResources.mFogPipelineLayout, dir + "fog_raymarch_reference.cs.spv");
	outResources.mCompositePipelineLayout = create_pipeline_layout(device, outResources.mCompositeSetLayout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof(SCompositePushConstants));
	outResources.mCompositePipeline = create_compute_pipeline(device, cache, outResources.mCompositePipelineLayout, dir + "fog_composite.cs.spv");
	create_shadow_pipeline(outResources, settings, device, cache);
	create_sky_motion_pipeline(outResources, state, settings, device, cache);
	create_present_pipeline(outResources, state, settings, device, cache);

	create_sized_targets(outResources, state, settings, device, memoryProperties, commandPool, queue);
	write_descriptor_sets(outResources, state, device);

	std::printf("[Fog] internal %ux%u (half %ux%u)%s, scene msaa %d, present msaa %d, shadow %u^2\n", state.mExtent.width, state.mExtent.height,
		state.mHalfExtent.width, state.mHalfExtent.height, state.mFixedResolution ? " fixed" : " (window)",
		static_cast<int>(state.mSceneMsaa), static_cast<int>(state.mPresentMsaa), settings.mShadowMapSize);
	std::fflush(stdout);
	return state;
}

void NPoFogSceneBehavior::resize(SPoFogSceneResources &inOutResources, SPoFogSceneState &inOutState, SPoFogSceneSettings const &settings,
	VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, VkCommandPool commandPool, VkQueue queue, VkExtent2D windowExtent)
{
	using namespace NPoFogScenePrivate;
	inOutState.mWindowExtent = windowExtent;
	if (inOutState.mFixedResolution)
	{
		return; // internal targets are independent of the window
	}
	// caller guarantees the device is idle (swapchain recreation path)
	destroy_sized_targets(inOutResources, device);
	inOutState.mExtent = round_extent(windowExtent);
	create_sized_targets(inOutResources, inOutState, settings, device, memoryProperties, commandPool, queue);
	write_descriptor_sets(inOutResources, inOutState, device);
	std::printf("[Fog] resized internal targets: %ux%u (half %ux%u)\n", inOutState.mExtent.width, inOutState.mExtent.height,
		inOutState.mHalfExtent.width, inOutState.mHalfExtent.height);
	std::fflush(stdout);
}

void NPoFogSceneBehavior::cleanup(SPoFogSceneResources &inOutResources, SPoFogSceneState &inOutState, VkDevice device)
{
	using namespace NPoFogScenePrivate;
	destroy_sized_targets(inOutResources, device);
	destroy_fog_image(inOutResources.mShadowMap, device);
	destroy_fog_image(inOutResources.mBlueNoise, device);
	destroy_fog_image(inOutResources.mNoiseVolume, device);
	destroy_mapped_buffers(inOutResources.mLightUbo, inOutResources.mLightUboMemory, device);
	destroy_mapped_buffers(inOutResources.mFrameUbo, inOutResources.mFrameUboMemory, device);
	for (VkPipeline pipeline : { inOutResources.mSkyMotionPipeline, inOutResources.mShadowPipeline, inOutResources.mPresentPipeline, inOutResources.mFogNoisyPipeline,
		inOutResources.mFogReferencePipeline, inOutResources.mCompositePipeline })
	{
		if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
	}
	for (VkPipelineLayout layout : { inOutResources.mSkyMotionPipelineLayout, inOutResources.mShadowPipelineLayout, inOutResources.mPresentPipelineLayout,
		inOutResources.mFogPipelineLayout, inOutResources.mCompositePipelineLayout })
	{
		if (layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, layout, nullptr);
	}
	if (inOutResources.mDescriptorPool) vkDestroyDescriptorPool(device, inOutResources.mDescriptorPool, nullptr);
	for (VkDescriptorSetLayout layout : { inOutResources.mFogSetLayout, inOutResources.mCompositeSetLayout, inOutResources.mPresentSetLayout })
	{
		if (layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, layout, nullptr);
	}
	if (inOutResources.mPointSampler) vkDestroySampler(device, inOutResources.mPointSampler, nullptr);
	if (inOutResources.mLinearSampler) vkDestroySampler(device, inOutResources.mLinearSampler, nullptr);
	if (inOutResources.mRepeatSampler) vkDestroySampler(device, inOutResources.mRepeatSampler, nullptr);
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
	float simTime, uint64_t simFrame, std::vector<SPoFogDrawItem> const &drawItems)
{
	inOutState.mView = view;
	inOutState.mProj = proj;
	inOutState.mViewProj = proj * view;
	inOutState.mNear = nearPlane;
	inOutState.mFar = farPlane;
	inOutState.mSimTime = simTime;
	inOutState.mSimFrame = simFrame;
	inOutState.mCameraPos = glm::vec3(glm::inverse(view)[3]);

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
	// camera paths orbit the focus mesh; when it did not load (e.g. models/ is gitignored and the .obj is missing on
	// this machine) fall back to the whole scene and let the capture refuse to run
	SPoFogDrawItem const *pFocus = nullptr;
	for (SPoFogDrawItem const &item : drawItems)
	{
		if (item.mIsFocus)
		{
			pFocus = &item;
			break;
		}
	}
	if (pFocus != nullptr)
	{
		glm::vec3 const localCenter = 0.5f * (pFocus->mBoundsMin + pFocus->mBoundsMax);
		float const localRadius = 0.5f * glm::length(pFocus->mBoundsMax - pFocus->mBoundsMin);
		inOutState.mFocusSphere = glm::vec4(glm::vec3(pFocus->mModel * glm::vec4(localCenter, 1.0f)), localRadius);
	}
	else
	{
		static bool sWarned = false;
		if (!sWarned)
		{
			sWarned = true;
			std::printf("[Fog] WARNING: focus mesh not loaded, camera paths use the whole-scene sphere (radius %.2f)\n", radius);
		}
		inOutState.mFocusSphere = inOutState.mSceneSphere;
	}
	inOutState.mFocusValid = pFocus != nullptr;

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

		SPoFogMedium const &m = inOutState.mMedium;
		SPoFogFrameUbo frame{};
		frame.mInvViewProj = glm::inverse(inOutState.mViewProj);
		frame.mCameraPosTime = glm::vec4(inOutState.mCameraPos, simTime);
		frame.mFullSize = glm::vec4(float(inOutState.mExtent.width), float(inOutState.mExtent.height),
			1.0f / float(inOutState.mExtent.width), 1.0f / float(inOutState.mExtent.height));
		frame.mHalfSize = glm::vec4(float(inOutState.mHalfExtent.width), float(inOutState.mHalfExtent.height),
			1.0f / float(inOutState.mHalfExtent.width), 1.0f / float(inOutState.mHalfExtent.height));
		frame.mFrame = glm::uvec4(static_cast<uint32_t>(simFrame), std::max(1u, m.mSteps), std::max(1u, m.mReferenceSteps), m.mEnabled ? 1u : 0u);
		frame.mMedium0 = glm::vec4(m.mBaseDensity, m.mHeightDensity, m.mHeightFalloff, m.mHeightReference);
		frame.mMedium1 = glm::vec4(m.mNoiseScale, m.mNoiseStrength, m.mAnisotropy, m.mMaxDistance);
		frame.mAlbedoAmbient = glm::vec4(m.mAlbedo, m.mAmbient);
		frame.mWind = glm::vec4(m.mWind, m.mNoiseDetail);
		// R1 (golden ratio) sequence offset, computed in double so it stays precise for large frame indices
		double const r1 = std::fmod(static_cast<double>(simFrame) * 0.61803398874989484820, 1.0);
		frame.mDepthParams = glm::vec4(nearPlane, farPlane, 0.0f, static_cast<float>(r1));
		std::memcpy(resources.mFrameUboMapped[frameIndex], &frame, sizeof(frame));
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
	VkClearValue const &colorClear, VkClearValue const &depthClear)
{
	using namespace NPoFogScenePrivate;
	bool const msaa = state.mSceneMsaa != VK_SAMPLE_COUNT_1_BIT;
	SPoFogImage const &depth = resources.mDepth[current_depth_index(state)];

	// Discard old contents (UNDEFINED); the source scopes cover WAR against last frame's readers.
	std::array<VkImageMemoryBarrier2, 6> barriers;
	uint32_t count = 0;
	barriers[count++] = image_barrier(depth.mImage, VK_IMAGE_ASPECT_DEPTH_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		gk_reader_stages, VK_ACCESS_2_NONE, gk_depth_writer_stages, gk_depth_writer_access);
	barriers[count++] = image_barrier(resources.mSceneColor.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		gk_reader_stages, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, gk_color_attachment_access);
	barriers[count++] = image_barrier(resources.mMotion.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		gk_reader_stages, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, gk_color_attachment_access);
	if (msaa)
	{
		barriers[count++] = image_barrier(resources.mSceneColorMsaa.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, gk_color_attachment_access);
		barriers[count++] = image_barrier(resources.mMotionMsaa.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, gk_color_attachment_access);
		barriers[count++] = image_barrier(resources.mDepthMsaa.mImage, VK_IMAGE_ASPECT_DEPTH_BIT,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
			gk_depth_writer_stages, VK_ACCESS_2_NONE, gk_depth_writer_stages, gk_depth_writer_access);
	}
	submit_barriers(cmd, barriers.data(), count);

	std::array<VkRenderingAttachmentInfo, 2> colors{};
	colors[0] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	colors[0].imageView = msaa ? resources.mSceneColorMsaa.mView : resources.mSceneColor.mView;
	colors[0].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colors[0].resolveMode = msaa ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE;
	colors[0].resolveImageView = msaa ? resources.mSceneColor.mView : VK_NULL_HANDLE;
	colors[0].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colors[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	colors[0].storeOp = msaa ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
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
	depthAttachment.imageView = msaa ? resources.mDepthMsaa.mView : depth.mView;
	depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depthAttachment.resolveMode = msaa ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT : VK_RESOLVE_MODE_NONE;
	depthAttachment.resolveImageView = msaa ? depth.mView : VK_NULL_HANDLE;
	depthAttachment.resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	depthAttachment.storeOp = msaa ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
	depthAttachment.clearValue = depthClear;

	VkRenderingInfo rendering{ VK_STRUCTURE_TYPE_RENDERING_INFO };
	rendering.renderArea = { { 0, 0 }, state.mExtent };
	rendering.layerCount = 1;
	rendering.colorAttachmentCount = static_cast<uint32_t>(colors.size());
	rendering.pColorAttachments = colors.data();
	rendering.pDepthAttachment = &depthAttachment;
	vkCmdBeginRendering(cmd, &rendering);
}

void NPoFogSceneBehavior::record_sky_motion(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources)
{
	using namespace NPoFogScenePrivate;
	SSkyMotionPushConstants push{};
	glm::mat4 const previous = state.mHasPrevViewProj ? state.mPrevViewProj : state.mViewProj;
	push.mCurrentToPreviousClip = previous * glm::inverse(state.mViewProj);
	push.mViewport = glm::vec4(float(state.mExtent.width), float(state.mExtent.height), 1.0f / float(state.mExtent.width), 1.0f / float(state.mExtent.height));
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, resources.mSkyMotionPipeline);
	vkCmdPushConstants(cmd, resources.mSkyMotionPipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
	set_viewport_scissor(cmd, state.mExtent);
	vkCmdDraw(cmd, 3, 1, 0, 0);
}

void NPoFogSceneBehavior::end_scene_rendering(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources)
{
	using namespace NPoFogScenePrivate;
	vkCmdEndRendering(cmd);
	SPoFogImage const &depth = resources.mDepth[current_depth_index(state)];
	std::array<VkImageMemoryBarrier2, 3> barriers;
	barriers[0] = image_barrier(depth.mImage, VK_IMAGE_ASPECT_DEPTH_BIT,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		gk_depth_writer_stages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		gk_reader_stages, gk_reader_access);
	barriers[1] = image_barrier(resources.mMotion.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		gk_reader_stages, gk_reader_access);
	barriers[2] = image_barrier(resources.mSceneColor.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		gk_reader_stages, gk_reader_access);
	submit_barriers(cmd, barriers.data(), static_cast<uint32_t>(barriers.size()));
}

void NPoFogSceneBehavior::record_reference_samples(VkCommandBuffer cmd, SPoFogSceneState &inOutState, SPoFogSceneResources const &resources, uint32_t frameIndex, uint32_t count)
{
	using namespace NPoFogScenePrivate;
	VkDescriptorSet const set = resources.mFogSets[frameIndex * 2 + current_depth_index(inOutState)];
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mFogReferencePipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mFogPipelineLayout, 0, 1, &set, 0, nullptr);
	for (uint32_t i = 0; i < count; ++i)
	{
		// read-modify-write of the accumulation image: serialise against the previous sample / readers
		VkImageMemoryBarrier2 accum = image_barrier(resources.mReferenceAccum.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		submit_barriers(cmd, &accum, 1);
		SMarchPushConstants push{ inOutState.mReferenceSamples, inOutState.mReferenceSamples, 0, 0 };
		vkCmdPushConstants(cmd, resources.mFogPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
		vkCmdDispatch(cmd, groups(inOutState.mExtent.width, 8), groups(inOutState.mExtent.height, 8), 1);
		++inOutState.mReferenceSamples;
	}
	VkImageMemoryBarrier2 accumToRead = image_barrier(resources.mReferenceAccum.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
	submit_barriers(cmd, &accumToRead, 1);
}

void NPoFogSceneBehavior::record_fog(VkCommandBuffer cmd, SPoFogSceneState &inOutState, SPoFogSceneResources const &resources, uint32_t frameIndex,
	SPoGpuTimerState &timerState, SPoGpuTimerResources const &timerResources,
	bool renderNoisy, uint32_t referenceSamples, bool resetReference)
{
	using namespace NPoFogScenePrivate;
	VkDescriptorSet const fogSet = resources.mFogSets[frameIndex * 2 + current_depth_index(inOutState)];

	// --- Pass 1: 1-spp half-res ray march
	if (renderNoisy)
	{
		int const scope = NPoGpuTimerBehavior::begin_scope(timerState, timerResources, cmd, "fog 1spp");
		// WAR/WAW vs. last frame's composite/present reads and this image's previous write
		VkImageMemoryBarrier2 noisy = image_barrier(resources.mFogNoisy.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
			gk_reader_stages, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		submit_barriers(cmd, &noisy, 1);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mFogNoisyPipeline);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mFogPipelineLayout, 0, 1, &fogSet, 0, nullptr);
		SMarchPushConstants push{ 0, 0, 0, 0 };
		vkCmdPushConstants(cmd, resources.mFogPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
		vkCmdDispatch(cmd, groups(inOutState.mHalfExtent.width, 8), groups(inOutState.mHalfExtent.height, 8), 1);
		VkImageMemoryBarrier2 noisyToRead = image_barrier(resources.mFogNoisy.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			gk_reader_stages, gk_reader_access);
		submit_barriers(cmd, &noisyToRead, 1);
		NPoGpuTimerBehavior::end_scope(timerState, timerResources, cmd, scope);
	}

	// --- progressive full-res reference (interactive accumulation or capture)
	if (resetReference)
	{
		inOutState.mReferenceSamples = 0;
	}
	if (referenceSamples > 0)
	{
		int const scope = NPoGpuTimerBehavior::begin_scope(timerState, timerResources, cmd, "fog reference");
		record_reference_samples(cmd, inOutState, resources, frameIndex, referenceSamples);
		NPoGpuTimerBehavior::end_scope(timerState, timerResources, cmd, scope);
	}

}

void NPoFogSceneBehavior::record_composite(VkCommandBuffer cmd, SPoFogSceneState &inOutState, SPoFogSceneResources const &resources, uint32_t frameIndex,
	SPoGpuTimerState &timerState, SPoGpuTimerResources const &timerResources)
{
	using namespace NPoFogScenePrivate;
	// --- composite: scene * T + inScatter
	{
		int const scope = NPoGpuTimerBehavior::begin_scope(timerState, timerResources, cmd, "composite");
		VkImageMemoryBarrier2 final = image_barrier(resources.mFinal.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
			gk_reader_stages, VK_ACCESS_2_NONE,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		submit_barriers(cmd, &final, 1);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mCompositePipeline);
		VkDescriptorSet const compositeSet = resources.mCompositeSets[frameIndex * 2 + current_depth_index(inOutState)];
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resources.mCompositePipelineLayout, 0, 1, &compositeSet, 0, nullptr);
		SCompositePushConstants push{ inOutState.mExtent.width, inOutState.mExtent.height,
			static_cast<uint32_t>(inOutState.mCompositeSource), inOutState.mReferenceSamples,
			inOutState.mHalfExtent.width, inOutState.mHalfExtent.height, inOutState.mNear, inOutState.mFar };
		vkCmdPushConstants(cmd, resources.mCompositePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
		vkCmdDispatch(cmd, groups(inOutState.mExtent.width, 8), groups(inOutState.mExtent.height, 8), 1);
		VkImageMemoryBarrier2 finalToRead = image_barrier(resources.mFinal.mImage, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			gk_reader_stages, gk_reader_access);
		submit_barriers(cmd, &finalToRead, 1);
		NPoGpuTimerBehavior::end_scope(timerState, timerResources, cmd, scope);
	}
}

void NPoFogSceneBehavior::record_present(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources,
	VkImageView swapchainMsaaView, VkImageView swapchainResolveView)
{
	using namespace NPoFogScenePrivate;
	bool const msaa = state.mPresentMsaa != VK_SAMPLE_COUNT_1_BIT;
	VkRenderingAttachmentInfo color{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	color.imageView = swapchainMsaaView;
	color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.resolveMode = msaa ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_NONE;
	color.resolveImageView = msaa ? swapchainResolveView : VK_NULL_HANDLE;
	color.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; // full-screen overwrite
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;   // the ImGui pass loads it
	VkRenderingInfo rendering{ VK_STRUCTURE_TYPE_RENDERING_INFO };
	rendering.renderArea = { { 0, 0 }, state.mWindowExtent };
	rendering.layerCount = 1;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments = &color;
	vkCmdBeginRendering(cmd, &rendering);

	SPresentPushConstants push{};
	VkDescriptorSet set = VK_NULL_HANDLE;
	switch (state.mDebugView)
	{
	case EPoFogDebugView::Depth:
		push = { 1u, state.mNear, state.mFar, state.mDebugDepthContrast };
		set = resources.mPresentSets[1 + current_depth_index(state)];
		break;
	case EPoFogDebugView::Motion:
		push = { 2u, state.mNear, state.mFar, state.mDebugMotionGain };
		set = resources.mPresentSets[3];
		break;
	case EPoFogDebugView::Shadow:
		push = { 3u, state.mNear, state.mFar, state.mDebugShadowContrast };
		set = resources.mPresentSets[4];
		break;
	case EPoFogDebugView::FogInScatter:
		push = { 4u, state.mNear, state.mFar, state.mDebugFogGain };
		set = resources.mPresentSets[5];
		break;
	case EPoFogDebugView::FogTransmittance:
		push = { 5u, state.mNear, state.mFar, 1.0f };
		set = resources.mPresentSets[5];
		break;
	case EPoFogDebugView::Final:
	default:
		push = { 4u, state.mNear, state.mFar, state.mExposure };
		set = resources.mPresentSets[0];
		break;
	}
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, resources.mPresentPipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, resources.mPresentPipelineLayout, 0, 1, &set, 0, nullptr);
	vkCmdPushConstants(cmd, resources.mPresentPipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
	set_viewport_scissor(cmd, state.mWindowExtent);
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

void NPoFogSceneBehavior::reset_reference(SPoFogSceneState &inOutState)
{
	inOutState.mReferenceSamples = 0;
}

void NPoFogSceneBehavior::draw_imgui(SPoFogSceneState &inOutState)
{
	ImGui::Text("internal %ux%u (half %ux%u), scene msaa %dx", inOutState.mExtent.width, inOutState.mExtent.height,
		inOutState.mHalfExtent.width, inOutState.mHalfExtent.height, static_cast<int>(inOutState.mSceneMsaa));

	static char const *sViews[] = { "final", "depth", "motion vectors", "shadow map", "fog in-scatter (half)", "fog transmittance (half)" };
	int view = static_cast<int>(inOutState.mDebugView);
	if (ImGui::Combo("view", &view, sViews, IM_ARRAYSIZE(sViews)))
	{
		inOutState.mDebugView = static_cast<EPoFogDebugView>(view);
	}
	static char const *sSources[] = { "scene only", "raw 1-spp (bilinear)", "reference", "temporal baseline", "neural", "froxel (Wronski/Hillaire)" };
	int source = static_cast<int>(inOutState.mCompositeSource);
	if (ImGui::Combo("fog", &source, sSources, IM_ARRAYSIZE(sSources)))
	{
		inOutState.mCompositeSource = static_cast<EPoFogCompositeSource>(source);
		inOutState.mReferenceActive = inOutState.mCompositeSource == EPoFogCompositeSource::Reference;
		reset_reference(inOutState);
	}
	if (inOutState.mReferenceActive)
	{
		ImGui::Text("reference: %u / %u spp (scene frozen)", inOutState.mReferenceSamples, inOutState.mReferenceTarget);
	}
	if (inOutState.mDebugView == EPoFogDebugView::Motion)
	{
		ImGui::SliderFloat("motion gain", &inOutState.mDebugMotionGain, 1.0f, 5000.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
	}
	ImGui::SliderFloat("exposure", &inOutState.mExposure, 0.1f, 4.0f);

	bool changed = false;
	if (ImGui::TreeNode("medium"))
	{
		SPoFogMedium &m = inOutState.mMedium;
		changed |= ImGui::Checkbox("enabled", &m.mEnabled);
		changed |= ImGui::SliderFloat("base density", &m.mBaseDensity, 0.0f, 2.0f);
		changed |= ImGui::SliderFloat("height density", &m.mHeightDensity, 0.0f, 4.0f);
		changed |= ImGui::SliderFloat("height falloff", &m.mHeightFalloff, 0.0f, 8.0f);
		changed |= ImGui::SliderFloat("height ref (z)", &m.mHeightReference, -2.0f, 2.0f);
		changed |= ImGui::SliderFloat("noise scale", &m.mNoiseScale, 0.1f, 10.0f);
		changed |= ImGui::SliderFloat("noise strength", &m.mNoiseStrength, 0.0f, 1.0f);
		changed |= ImGui::SliderFloat("noise detail", &m.mNoiseDetail, 0.0f, 1.0f);
		changed |= ImGui::SliderFloat("anisotropy g", &m.mAnisotropy, -0.9f, 0.95f);
		changed |= ImGui::ColorEdit3("albedo", &m.mAlbedo.x);
		changed |= ImGui::SliderFloat("ambient", &m.mAmbient, 0.0f, 1.0f);
		changed |= ImGui::SliderFloat("max distance", &m.mMaxDistance, 1.0f, 50.0f);
		int steps = static_cast<int>(m.mSteps);
		if (ImGui::SliderInt("steps", &steps, 4, 16)) { m.mSteps = static_cast<uint32_t>(steps); changed = true; }
		int refSteps = static_cast<int>(m.mReferenceSteps);
		if (ImGui::SliderInt("reference steps", &refSteps, 16, 512)) { m.mReferenceSteps = static_cast<uint32_t>(refSteps); changed = true; }
		changed |= ImGui::SliderFloat3("wind", &m.mWind.x, -1.0f, 1.0f);
		ImGui::TreePop();
	}
	if (ImGui::TreeNode("light"))
	{
		changed |= ImGui::SliderFloat3("direction", &inOutState.mLight.mDirection.x, -1.0f, 1.0f);
		if (glm::length(inOutState.mLight.mDirection) < 1e-3f)
		{
			inOutState.mLight.mDirection = glm::vec3(0.0f, 0.0f, -1.0f);
		}
		changed |= ImGui::ColorEdit3("color", &inOutState.mLight.mColor.x);
		changed |= ImGui::SliderFloat("intensity", &inOutState.mLight.mIntensity, 0.0f, 20.0f);
		ImGui::TreePop();
	}
	if (changed)
	{
		reset_reference(inOutState);
	}
}
