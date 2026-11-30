#pragma once

/* Neural fog denoiser / upscaler passes (Pass 2 reprojection, Pass 3 U-Net, KPCN reconstruction).
*
*	Per frame, after the 1-spp fog pass and before the composite (all compute, half resolution):
*	  reproject   fog_reproject.slang  -> warped history, current half-res depth, network input X (16 ch)
*	  e1 .. d2    fog_net_layer.slang  -> one dispatch per layer, NHWC half feature buffers
*	  tail        fog_net_layer.slang (FUSE_TAIL) -> layer d1 + head + KPCN in one dispatch: history[cur]
*	              (denoised, half res), hidden[cur]. PO_FOG_UNFUSED=1 instead runs d1 and head as layers and
*	              then fog_kpcn.slang.
*	The composite then bilateral-upsamples history[cur] to full resolution (PoFogScene).
*	The temporal-accumulation baseline runs reproject + kpcn (MODE_TEMPORAL) without the network.
*
*	Weights: training/export/fog_unet.bin (+ .layers.txt) loaded at start-up into a device-local SSBO
*	(PO_FOG_WEIGHTS=<path prefix> overrides). The layer shader variant is chosen from PoGpuCaps:
*	cooperative matrices when a 16x16x16 fp16 -> fp32 subgroup shape exists, scalar fp16 otherwise.
*
*	Synchronisation: every dispatch is separated by a synchronization2 memory barrier
*	(compute writes -> compute reads/writes). All feature tensors are buffers and all images involved
*	stay in VK_IMAGE_LAYOUT_GENERAL, so global memory barriers are sufficient.
*/

#include "PoGlfw.h"
#include "PoFogScene.h"
#include "PoGpuCaps.h"
#include "PoGpuTimer.h"

#include <array>
#include <string>
#include <vector>

struct SPoFogNetSettings
{
	char const *mWeightsPrefix = "../training/export/fog_unet";
	float mBaselineAlpha = 0.1f;
	bool mPerLayerTimers = false;          // PO_FOG_LAYER_TIMERS=1: one GPU timer scope per layer
};

struct SPoFogNetLayer
{
	std::string mName;
	uint32_t mCin = 0, mCout = 0, mCinTiles = 0, mCoutTiles = 0;
	int32_t mDwWeight = -1, mDwBias = -1, mPwWeight = 0, mPwBias = 0;
	// execution
	int mSrc = 0, mDst = 0, mSkip = -1;   // activation buffer indices
	uint32_t mResample = 0;               // 0 same, 1 pool, 2 up
	bool mActivation = true;
};

enum EPoFogNetBuffer : int
{
	NetX = 0, NetE1, NetE2, NetE3, NetD3, NetD2, NetD1, NetHead, NetBufferCount
};

struct SPoFogNetState
{
	bool mLoaded = false;
	bool mUseCoopMat = false;
	std::string mStatus;
	std::vector<SPoFogNetLayer> mLayers;
	std::array<uint32_t, NetBufferCount> mChannels = { 16, 16, 32, 64, 64, 32, 16, 16 };
	std::array<uint32_t, NetBufferCount> mLevel = { 0, 0, 1, 2, 2, 1, 0, 0 };
	std::array<VkExtent2D, 3> mLevelExtent = {};
	std::array<uint32_t, 3> mLevelPaddedWidth = {};
	uint32_t mFramesInFlight = 0;
	uint64_t mLastFrame = ~0ull;           // fog frame counter of the last temporal/neural run
	int mLastMode = -1;
	float mBaselineAlpha = 0.1f;
	bool mPerLayerTimers = false;          // PO_FOG_LAYER_TIMERS=1: one GPU timer scope per layer
	bool mFusedTail = true;                // d1 + head + KPCN in one dispatch (PO_FOG_UNFUSED=1 runs them separately)
	bool mWriteHead = false;               // fused tail: also store the head tensor (replay dumps it)
};

struct SPoFogNetResources
{
	VkBuffer mWeights = VK_NULL_HANDLE;
	VkDeviceMemory mWeightsMemory = VK_NULL_HANDLE;
	std::array<VkBuffer, NetBufferCount> mBuffers = {};
	std::array<VkDeviceMemory, NetBufferCount> mBufferMemory = {};
	std::array<VkDeviceSize, NetBufferCount> mBufferSize = {};

	VkDescriptorSetLayout mReprojectSetLayout = VK_NULL_HANDLE;
	VkDescriptorSetLayout mLayerSetLayout = VK_NULL_HANDLE;
	VkDescriptorSetLayout mKpcnSetLayout = VK_NULL_HANDLE;
	VkPipelineLayout mReprojectLayout = VK_NULL_HANDLE;
	VkPipelineLayout mLayerLayout = VK_NULL_HANDLE;
	VkPipelineLayout mKpcnLayout = VK_NULL_HANDLE;
	VkPipeline mReprojectPipeline = VK_NULL_HANDLE;
	std::array<VkPipeline, 3> mLayerPipelines = {}; // groupshared sized for MAXC = 16 / 32 / 64
	VkPipeline mKpcnPipeline = VK_NULL_HANDLE;
	VkDescriptorPool mPool = VK_NULL_HANDLE;
	std::vector<VkDescriptorSet> mReprojectSets; // [slot * 2 + parity]
	std::vector<VkDescriptorSet> mLayerSets;     // [layer]
	std::vector<VkDescriptorSet> mKpcnSets;      // [slot * 2 + parity]
	// fused tail (layer d1 + head + KPCN): the layer bindings + X, noisy, warped history, history/hidden out, light
	VkDescriptorSetLayout mTailSetLayout = VK_NULL_HANDLE;
	VkPipelineLayout mTailLayout = VK_NULL_HANDLE;
	VkPipeline mTailPipeline = VK_NULL_HANDLE;
	std::vector<VkDescriptorSet> mTailSets;      // [slot * 2 + parity]
};

namespace NPoFogNetBehavior
{
	SPoFogNetState init(SPoFogNetResources &outResources, SPoFogNetSettings const &settings, SPoGpuCaps const &caps,
		VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, VkPipelineCache cache,
		VkCommandPool commandPool, VkQueue queue, SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources,
		char const *pShaderDirectory);
	// Re-creates the size-dependent buffers and rewrites all descriptor sets (fog targets were recreated).
	void resize(SPoFogNetResources &inOutResources, SPoFogNetState &inOutState, VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties,
		SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources);
	void cleanup(SPoFogNetResources &inOutResources, SPoFogNetState &inOutState, VkDevice device);

	// Records reprojection (+ network) + KPCN for EPoFogCompositeSource::Temporal / Neural. No-op otherwise.
	void record(VkCommandBuffer cmd, SPoFogNetState &inOutState, SPoFogNetResources const &resources,
		SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources, uint32_t frameIndex,
		SPoGpuTimerState &timerState, SPoGpuTimerResources const &timerResources);

	void draw_imgui(SPoFogNetState const &state);
}
