#pragma once

/* Froxel volumetric fog: the "modern technique" baseline (Wronski 2014, Hillaire 2015 / Frostbite).
*
*	EPoFogCompositeSource::Froxel. Per simulated frame, after the scene and before the composite (all compute):
*	  inject     fog_froxel.slang csInject     160 x 90 x 64 froxels, exponential depth slices, medium / light / shadow /
*	                                           phase as the ray marcher, jittered depth + temporal reprojection (blend 0.1)
*	  integrate  fog_froxel.slang csIntegrate  front-to-back per column (Hillaire energy-conserving step)
*	  apply      fog_froxel.slang csApply      trilinear lookup at each full-res pixel's depth -> fogFull (normalised)
*	The composite reads fogFull for this source (de-normalises, scene * T + in-scatter).
*
*	The injected volume ping-pongs (history); all froxel images stay in VK_IMAGE_LAYOUT_GENERAL. Descriptor sets:
*	[frameInFlight][depth parity][history parity].
*/

#include "PoGlfw.h"
#include "PoFogScene.h"
#include "PoGpuTimer.h"

#include <array>
#include <vector>

struct SPoFogFroxelSettings
{
	uint32_t mGridX = 160, mGridY = 90, mGridZ = 64;   // must match GRID in fog_froxel.slang
	float mBlend = 0.1f;                               // weight of the new sample in the temporal blend
};

struct SPoFogFroxelState
{
	bool mReady = false;
	uint32_t mFramesInFlight = 0;
	uint32_t mHistoryIndex = 0;            // injected[mHistoryIndex] is written this frame
	uint64_t mLastFrame = ~0ull;           // fog frame counter of the last froxel run
	float mBlend = 0.1f;
};

struct SPoFogFroxelImage
{
	VkImage mImage = VK_NULL_HANDLE;
	VkDeviceMemory mMemory = VK_NULL_HANDLE;
	VkImageView mView = VK_NULL_HANDLE;
};

struct SPoFogFroxelResources
{
	std::array<SPoFogFroxelImage, 2> mInjected;    // rgb in-scatter coefficient, a sigma_t (ping-pong history)
	SPoFogFroxelImage mIntegrated;                 // rgb in-scatter, a transmittance at each slice's far boundary
	VkSampler mClampSampler = VK_NULL_HANDLE;      // linear, clamp to edge
	VkDescriptorSetLayout mSetLayout = VK_NULL_HANDLE;
	VkPipelineLayout mPipelineLayout = VK_NULL_HANDLE;
	VkPipeline mInjectPipeline = VK_NULL_HANDLE;
	VkPipeline mIntegratePipeline = VK_NULL_HANDLE;
	VkPipeline mApplyPipeline = VK_NULL_HANDLE;
	VkDescriptorPool mPool = VK_NULL_HANDLE;
	std::vector<VkDescriptorSet> mSets;            // [(slot * 2 + depthParity) * 2 + historyIndex]
};

namespace NPoFogFroxelBehavior
{
	SPoFogFroxelState init(SPoFogFroxelResources &outResources, SPoFogFroxelSettings const &settings, VkDevice device,
		VkPhysicalDeviceMemoryProperties const &memoryProperties, VkPipelineCache cache, VkCommandPool commandPool, VkQueue queue,
		SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources, char const *pShaderDirectory);
	// The fog's size-dependent targets (scene depth, fogFull) were recreated: rewrite the descriptor sets.
	void resize(SPoFogFroxelResources &inOutResources, SPoFogFroxelState &inOutState, VkDevice device,
		SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources);
	void cleanup(SPoFogFroxelResources &inOutResources, SPoFogFroxelState &inOutState, VkDevice device);

	// Records inject + integrate + apply when the composite source is Froxel (no-op otherwise).
	void record(VkCommandBuffer cmd, SPoFogFroxelState &inOutState, SPoFogFroxelResources const &resources,
		SPoFogSceneState const &fogState, uint32_t frameIndex, SPoGpuTimerState &timerState, SPoGpuTimerResources const &timerResources);
}
