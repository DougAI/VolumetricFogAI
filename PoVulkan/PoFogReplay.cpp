#include "PoFogReplay.h"
#include "PoVulkanDevice.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace NPoFogReplayPrivate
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

	struct SNpy
	{
		std::vector<size_t> mShape;
		std::vector<uint16_t> mData; // float16 bits
	};

	bool read_npy_f16(SNpy &out, std::filesystem::path const &path)
	{
		std::ifstream file(path, std::ios::binary);
		if (!file.is_open())
		{
			return false;
		}
		char magic[8];
		file.read(magic, 8);
		uint16_t headerLength = 0;
		file.read(reinterpret_cast<char *>(&headerLength), 2);
		std::string header(headerLength, '\0');
		file.read(header.data(), headerLength);
		if (header.find("'<f2'") == std::string::npos)
		{
			return false;
		}
		size_t const open = header.find('(', header.find("'shape'"));
		size_t const close = header.find(')', open);
		std::string dims = header.substr(open + 1, close - open - 1);
		for (char &c : dims) if (c == ',') c = ' ';
		std::istringstream s(dims);
		size_t d;
		size_t count = 1;
		out.mShape.clear();
		while (s >> d)
		{
			out.mShape.push_back(d);
			count *= d;
		}
		out.mData.resize(count);
		file.read(reinterpret_cast<char *>(out.mData.data()), static_cast<std::streamsize>(count * 2));
		return static_cast<size_t>(file.gcount()) == count * 2;
	}

	float half_to_float(uint16_t h)
	{
		uint32_t const sign = (h & 0x8000u) << 16;
		uint32_t exponent = (h >> 10) & 0x1fu;
		uint32_t mantissa = h & 0x3ffu;
		uint32_t bits;
		if (exponent == 0)
		{
			if (mantissa == 0) { bits = sign; }
			else
			{
				exponent = 127 - 15 + 1;
				while ((mantissa & 0x400u) == 0) { mantissa <<= 1; --exponent; }
				mantissa &= 0x3ffu;
				bits = sign | (exponent << 23) | (mantissa << 13);
			}
		}
		else if (exponent == 31) { bits = sign | 0x7f800000u | (mantissa << 13); }
		else { bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13); }
		float f;
		std::memcpy(&f, &bits, 4);
		return f;
	}

	void write_npy_f16(std::filesystem::path const &path, uint16_t const *pData, std::vector<size_t> const &shape)
	{
		std::ostringstream header;
		header << "{'descr': '<f2', 'fortran_order': False, 'shape': (";
		size_t count = 1;
		for (size_t i = 0; i < shape.size(); ++i)
		{
			header << shape[i] << (shape.size() == 1 ? "," : (i + 1 < shape.size() ? ", " : ""));
			count *= shape[i];
		}
		header << "), }";
		std::string text = header.str();
		size_t const padded = ((10 + text.size() + 1 + 63) / 64) * 64;
		text.append(padded - 10 - text.size() - 1, ' ');
		text.push_back('\n');
		std::ofstream file(path, std::ios::binary);
		char const magic[8] = { '\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0 };
		file.write(magic, 8);
		uint16_t const length = static_cast<uint16_t>(text.size());
		file.write(reinterpret_cast<char const *>(&length), 2);
		file.write(text.data(), static_cast<std::streamsize>(text.size()));
		file.write(reinterpret_cast<char const *>(pData), static_cast<std::streamsize>(count * 2));
	}

	float json_number_after(std::string const &json, std::string const &key, size_t from = 0)
	{
		size_t const k = json.find(key, from);
		if (k == std::string::npos) return 0.0f;
		size_t const colon = json.find(':', k);
		return std::strtof(json.c_str() + colon + 1, nullptr);
	}

	VkDeviceSize align(VkDeviceSize v) { return (v + 255) / 256 * 256; }

	struct SUploadLayout { VkDeviceSize mNoisy, mDepth, mMotion, mTotal; };
	SUploadLayout upload_layout(SPoFogSceneState const &fog)
	{
		VkDeviceSize const full = VkDeviceSize(fog.mExtent.width) * fog.mExtent.height;
		VkDeviceSize const half = VkDeviceSize(fog.mHalfExtent.width) * fog.mHalfExtent.height;
		SUploadLayout l;
		l.mNoisy = 0;
		l.mDepth = align(half * 8);
		l.mMotion = align(l.mDepth + full * 4);
		l.mTotal = align(l.mMotion + full * 4);
		return l;
	}

	struct SReadbackLayout { VkDeviceSize mX, mHead, mWarped, mHistory, mHidden, mDepthHalf, mFogFull, mTotal; };
	SReadbackLayout readback_layout(SPoFogSceneState const &fog, SPoFogNetState const &net)
	{
		VkDeviceSize const full = VkDeviceSize(fog.mExtent.width) * fog.mExtent.height;
		VkDeviceSize const half = VkDeviceSize(fog.mHalfExtent.width) * fog.mHalfExtent.height;
		VkDeviceSize const net16 = VkDeviceSize(net.mLevelPaddedWidth[0]) * net.mLevelExtent[0].height * 16 * 2;
		SReadbackLayout l;
		l.mX = 0;
		l.mHead = align(net16);
		l.mWarped = align(l.mHead + net16);
		l.mHistory = align(l.mWarped + half * 8);
		l.mHidden = align(l.mHistory + half * 8);
		l.mDepthHalf = align(l.mHidden + half * 8);
		l.mFogFull = align(l.mDepthHalf + half * 8);
		l.mTotal = align(l.mFogFull + full * 8);
		return l;
	}

	VkImageMemoryBarrier2 image_barrier(VkImage image, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to,
		VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
	{
		VkImageMemoryBarrier2 b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
		b.srcStageMask = srcStage; b.srcAccessMask = srcAccess; b.dstStageMask = dstStage; b.dstAccessMask = dstAccess;
		b.oldLayout = from; b.newLayout = to;
		b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		b.image = image; b.subresourceRange = { aspect, 0, 1, 0, 1 };
		return b;
	}

	void submit(VkCommandBuffer cmd, VkImageMemoryBarrier2 const *pImages, uint32_t imageCount, VkMemoryBarrier2 const *pMemory)
	{
		VkDependencyInfo dependency{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dependency.imageMemoryBarrierCount = imageCount;
		dependency.pImageMemoryBarriers = pImages;
		dependency.memoryBarrierCount = pMemory ? 1u : 0u;
		dependency.pMemoryBarriers = pMemory;
		vkCmdPipelineBarrier2(cmd, &dependency);
	}

	constexpr VkPipelineStageFlags2 gk_readers = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
}

SPoFogReplayState NPoFogReplayBehavior::init(SPoFogReplayResources &outResources, VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties,
	SPoFogSceneState const &fogState, SPoFogNetState const &netState)
{
	using namespace NPoFogReplayPrivate;
	SPoFogReplayState state;
	state.mSequenceDir = get_env("PO_REPLAY");
	if (state.mSequenceDir.empty())
	{
		return state;
	}
	state.mOutDir = get_env("PO_REPLAY_OUT");
	if (state.mOutDir.empty())
	{
		state.mOutDir = state.mSequenceDir + "_engine";
	}
	std::string const frames = get_env("PO_REPLAY_FRAMES");
	state.mFrames = frames.empty() ? 8u : static_cast<uint32_t>(std::atoi(frames.c_str()));
	std::string const mode = get_env("PO_REPLAY_MODE");
	state.mMode = mode == "3" ? EPoFogCompositeSource::Temporal : EPoFogCompositeSource::Neural;
	if (state.mSequenceDir == "live")
	{
		// dump the live renderer (scene, light and camera as configured) instead of replaying a capture
		state.mLive = true;
		std::string const prime = get_env("PO_REPLAY_PRIME");
		state.mPrimeFrames = prime.empty() ? 120 : std::atoi(prime.c_str());
		if (!netState.mLoaded)
		{
			std::printf("[Replay] live dump disabled: no weights\n");
			return state;
		}
		std::error_code error;
		std::filesystem::create_directories(state.mOutDir, error);
		SReadbackLayout const rb = readback_layout(fogState, netState);
		NPoVulkanDeviceBehavior::create_buffer(outResources.mReadback, outResources.mReadbackMemory, device, rb.mTotal, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memoryProperties);
		vkMapMemory(device, outResources.mReadbackMemory, 0, rb.mTotal, 0, &outResources.mpReadback);
		state.mActive = true;
		std::printf("[Replay] live dump -> %s, %u frames after %d warm-up frames\n", state.mOutDir.c_str(), state.mFrames, state.mPrimeFrames);
		std::fflush(stdout);
		return state;
	}

	std::ifstream jsonFile(std::filesystem::path(state.mSequenceDir) / "params.json");
	std::stringstream jsonText;
	jsonText << jsonFile.rdbuf();
	std::string const json = jsonText.str();
	size_t const light = json.find("\"light\"");
	state.mIntensity = json_number_after(json, "\"intensity\"", light);
	uint32_t const w = static_cast<uint32_t>(json_number_after(json, "\"resolution\": [") );
	size_t const res = json.find("\"resolution\"");
	uint32_t const width = static_cast<uint32_t>(std::strtoul(json.c_str() + json.find('[', res) + 1, nullptr, 10));
	uint32_t const height = static_cast<uint32_t>(std::strtoul(json.c_str() + json.find(',', res) + 1, nullptr, 10));
	(void)w;
	if (!netState.mLoaded || width != fogState.mExtent.width || height != fogState.mExtent.height || state.mIntensity <= 0.0f)
	{
		std::printf("[Replay] disabled: need loaded weights and PO_RES=%ux%u (internal %ux%u), intensity %.3f\n", width, height,
			fogState.mExtent.width, fogState.mExtent.height, state.mIntensity);
		std::fflush(stdout);
		return state;
	}
	std::error_code error;
	std::filesystem::create_directories(state.mOutDir, error);

	SUploadLayout const up = upload_layout(fogState);
	NPoVulkanDeviceBehavior::create_buffer(outResources.mUpload, outResources.mUploadMemory, device, up.mTotal, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memoryProperties);
	vkMapMemory(device, outResources.mUploadMemory, 0, up.mTotal, 0, &outResources.mpUpload);
	SReadbackLayout const rb = readback_layout(fogState, netState);
	NPoVulkanDeviceBehavior::create_buffer(outResources.mReadback, outResources.mReadbackMemory, device, rb.mTotal, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memoryProperties);
	vkMapMemory(device, outResources.mReadbackMemory, 0, rb.mTotal, 0, &outResources.mpReadback);
	state.mActive = true;
	std::printf("[Replay] %s -> %s, %u frames, mode %s, light intensity %.3f\n", state.mSequenceDir.c_str(), state.mOutDir.c_str(), state.mFrames,
		state.mMode == EPoFogCompositeSource::Neural ? "neural" : "temporal", state.mIntensity);
	std::fflush(stdout);
	return state;
}

void NPoFogReplayBehavior::cleanup(SPoFogReplayResources &inOutResources, SPoFogReplayState &inOutState, VkDevice device)
{
	if (inOutResources.mUpload) { vkUnmapMemory(device, inOutResources.mUploadMemory); vkDestroyBuffer(device, inOutResources.mUpload, nullptr); vkFreeMemory(device, inOutResources.mUploadMemory, nullptr); }
	if (inOutResources.mReadback) { vkUnmapMemory(device, inOutResources.mReadbackMemory); vkDestroyBuffer(device, inOutResources.mReadback, nullptr); vkFreeMemory(device, inOutResources.mReadbackMemory, nullptr); }
	inOutResources = {};
	inOutState = {};
}

bool NPoFogReplayBehavior::begin_frame(SPoFogReplayState &inOutState, SPoFogReplayResources &resources, SPoFogSceneState &inOutFogState)
{
	using namespace NPoFogReplayPrivate;
	inOutState.mFrameUploaded = false;
	if (!inOutState.mActive)
	{
		return false;
	}
	if (inOutState.mPrimeFrames > 0)
	{
		--inOutState.mPrimeFrames;
		return false;
	}
	if (inOutState.mLive)
	{
		inOutState.mFrameUploaded = true;   // read back this frame; the scene renders normally
		return false;
	}
	char prefix[32];
	std::snprintf(prefix, sizeof(prefix), "f%04u_", inOutState.mFrame);
	std::filesystem::path const dir = inOutState.mSequenceDir;
	SNpy noisy, depth, motion;
	if (!read_npy_f16(noisy, dir / (std::string(prefix) + "noisy.npy")) || !read_npy_f16(depth, dir / (std::string(prefix) + "depth.npy")) ||
		!read_npy_f16(motion, dir / (std::string(prefix) + "motion.npy")))
	{
		std::printf("[Replay] missing input files for frame %u\n", inOutState.mFrame);
		inOutState.mActive = false;
		inOutState.mDone = true;
		return false;
	}
	SUploadLayout const up = upload_layout(inOutFogState);
	uint8_t *pBase = static_cast<uint8_t *>(resources.mpUpload);
	std::memcpy(pBase + up.mNoisy, noisy.mData.data(), noisy.mData.size() * 2);
	std::memcpy(pBase + up.mMotion, motion.mData.data(), motion.mData.size() * 2);
	// linear view depth (fp16) -> D32 NDC depth (glm::perspective, depth 0..1)
	float const n = inOutFogState.mNear, f = inOutFogState.mFar;
	float *pDepth = reinterpret_cast<float *>(pBase + up.mDepth);
	for (size_t i = 0; i < depth.mData.size(); ++i)
	{
		float const z = half_to_float(depth.mData[i]);
		pDepth[i] = (z >= f) ? 1.0f : f * (z - n) / (z * (f - n));
	}
	inOutFogState.mLight.mIntensity = inOutState.mIntensity;
	inOutFogState.mCompositeSource = inOutState.mMode;
	inOutFogState.mReferenceActive = false;
	inOutState.mFrameUploaded = true;
	return true;
}

void NPoFogReplayBehavior::record_upload(VkCommandBuffer cmd, SPoFogReplayState const &state, SPoFogReplayResources const &resources,
	SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources)
{
	using namespace NPoFogReplayPrivate;
	if (!state.mFrameUploaded || state.mLive)
	{
		return;
	}
	SUploadLayout const up = upload_layout(fogState);
	VkImage const depth = fogResources.mDepth[NPoFogSceneBehavior::current_depth_index(fogState)].mImage;
	std::array<VkImageMemoryBarrier2, 3> toDst = {
		image_barrier(depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			gk_readers, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
		image_barrier(fogResources.mMotion.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			gk_readers, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
		image_barrier(fogResources.mFogNoisy.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
			gk_readers, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
	};
	submit(cmd, toDst.data(), static_cast<uint32_t>(toDst.size()), nullptr);
	auto copy = [&](VkImage image, VkImageLayout layout, VkImageAspectFlags aspect, VkExtent2D extent, VkDeviceSize offset)
		{
			VkBufferImageCopy region{};
			region.bufferOffset = offset;
			region.imageSubresource = { aspect, 0, 0, 1 };
			region.imageExtent = { extent.width, extent.height, 1 };
			vkCmdCopyBufferToImage(cmd, resources.mUpload, image, layout, 1, &region);
		};
	copy(depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT, fogState.mExtent, up.mDepth);
	copy(fogResources.mMotion.mImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, fogState.mExtent, up.mMotion);
	copy(fogResources.mFogNoisy.mImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT, fogState.mHalfExtent, up.mNoisy);
	std::array<VkImageMemoryBarrier2, 3> toRead = {
		image_barrier(depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, gk_readers, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
		image_barrier(fogResources.mMotion.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, gk_readers, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
		image_barrier(fogResources.mFogNoisy.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, gk_readers, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
	};
	submit(cmd, toRead.data(), static_cast<uint32_t>(toRead.size()), nullptr);
}

void NPoFogReplayBehavior::record_readback(VkCommandBuffer cmd, SPoFogReplayState const &state, SPoFogReplayResources const &resources,
	SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources, SPoFogNetState const &netState, SPoFogNetResources const &netResources)
{
	using namespace NPoFogReplayPrivate;
	if (!state.mFrameUploaded)
	{
		return;
	}
	SReadbackLayout const rb = readback_layout(fogState, netState);
	VkMemoryBarrier2 toCopy{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	toCopy.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	toCopy.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
	toCopy.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
	toCopy.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
	submit(cmd, nullptr, 0, &toCopy);

	VkBufferCopy x{ 0, rb.mX, netResources.mBufferSize[NetX] };
	vkCmdCopyBuffer(cmd, netResources.mBuffers[NetX], resources.mReadback, 1, &x);
	VkBufferCopy head{ 0, rb.mHead, netResources.mBufferSize[NetHead] };
	vkCmdCopyBuffer(cmd, netResources.mBuffers[NetHead], resources.mReadback, 1, &head);
	uint32_t const parity = NPoFogSceneBehavior::current_depth_index(fogState);
	auto copy = [&](VkImage image, VkExtent2D extent, VkDeviceSize offset)
		{
			VkBufferImageCopy region{};
			region.bufferOffset = offset;
			region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
			region.imageExtent = { extent.width, extent.height, 1 };
			vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_GENERAL, resources.mReadback, 1, &region);
		};
	copy(fogResources.mWarpedHistory.mImage, fogState.mHalfExtent, rb.mWarped);
	copy(fogResources.mHistory[parity].mImage, fogState.mHalfExtent, rb.mHistory);
	copy(fogResources.mHidden[parity].mImage, fogState.mHalfExtent, rb.mHidden);
	copy(fogResources.mDepthHalf[parity].mImage, fogState.mHalfExtent, rb.mDepthHalf);
	copy(fogResources.mFogFull.mImage, fogState.mExtent, rb.mFogFull);

	VkMemoryBarrier2 toHost{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	toHost.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
	toHost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	toHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
	toHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
	submit(cmd, nullptr, 0, &toHost);
}

bool NPoFogReplayBehavior::after_submit(SPoFogReplayState &inOutState, SPoFogReplayResources const &resources, VkDevice device,
	SPoFogSceneState const &fogState, SPoFogNetState const &netState)
{
	using namespace NPoFogReplayPrivate;
	if (!inOutState.mFrameUploaded)
	{
		return inOutState.mDone;
	}
	vkDeviceWaitIdle(device);
	SReadbackLayout const rb = readback_layout(fogState, netState);
	uint8_t const *pBase = static_cast<uint8_t const *>(resources.mpReadback);
	size_t const hw = fogState.mHalfExtent.width, hh = fogState.mHalfExtent.height;
	size_t const w = fogState.mExtent.width, h = fogState.mExtent.height;
	size_t const wp = netState.mLevelPaddedWidth[0];
	char prefix[32];
	std::snprintf(prefix, sizeof(prefix), "f%04u_", inOutState.mFrame);
	std::filesystem::path const out = inOutState.mOutDir;
	auto strip = [&](VkDeviceSize offset)
		{
			std::vector<uint16_t> v(hw * hh * 16);
			uint16_t const *p = reinterpret_cast<uint16_t const *>(pBase + offset);
			for (size_t y = 0; y < hh; ++y)
			{
				std::memcpy(&v[y * hw * 16], &p[y * wp * 16], hw * 16 * 2);
			}
			return v;
		};
	std::vector<uint16_t> x = strip(rb.mX);
	std::vector<uint16_t> head = strip(rb.mHead);
	write_npy_f16(out / (std::string(prefix) + "x.npy"), x.data(), { hh, hw, 16 });
	write_npy_f16(out / (std::string(prefix) + "head.npy"), head.data(), { hh, hw, 16 });
	write_npy_f16(out / (std::string(prefix) + "warped.npy"), reinterpret_cast<uint16_t const *>(pBase + rb.mWarped), { hh, hw, 4 });
	write_npy_f16(out / (std::string(prefix) + "history.npy"), reinterpret_cast<uint16_t const *>(pBase + rb.mHistory), { hh, hw, 4 });
	write_npy_f16(out / (std::string(prefix) + "hidden.npy"), reinterpret_cast<uint16_t const *>(pBase + rb.mHidden), { hh, hw, 4 });
	std::vector<uint16_t> depthHalf(hw * hh);
	uint16_t const *pDepthHalf = reinterpret_cast<uint16_t const *>(pBase + rb.mDepthHalf);
	for (size_t i = 0; i < depthHalf.size(); ++i) depthHalf[i] = pDepthHalf[i * 4];
	write_npy_f16(out / (std::string(prefix) + "depth_half.npy"), depthHalf.data(), { hh, hw });
	write_npy_f16(out / (std::string(prefix) + "fog_full.npy"), reinterpret_cast<uint16_t const *>(pBase + rb.mFogFull), { h, w, 4 });
	std::printf("[Replay] frame %u written\n", inOutState.mFrame);
	std::fflush(stdout);
	++inOutState.mFrame;
	if (inOutState.mFrame >= inOutState.mFrames)
	{
		inOutState.mActive = false;
		inOutState.mDone = true;
		std::printf("[Replay] DONE: %u frames -> %s\n", inOutState.mFrames, inOutState.mOutDir.c_str());
		std::fflush(stdout);
	}
	return inOutState.mDone;
}
