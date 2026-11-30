#pragma once

/* Neural volumetric fog: scene inputs, Pass 1 ray march, composite and present.
*
*	Frame graph (per window, in submission order):
*	  shadow map      depth-only, 2048^2 D32, orthographic light fitted to the scene's bounding sphere
*	  scene           Doug's scene pipelines rendered into internal targets at the internal render
*	                  resolution: colour RGBA16F, motion RG16F (current UV - previous UV), depth D32.
*	                  With MSAA the pass resolves colour/motion (AVERAGE) and depth (SAMPLE_ZERO) into
*	                  single-sample images at vkCmdEndRendering; the single-sample depth is a ping-pong
*	                  pair so the previous frame's depth is always available for reprojection.
*	  fog 1spp        compute, half res: 1-spp ray-marched single scattering -> RGBA16F (rgb, T)
*	  fog reference   compute, full res: progressive accumulation (many spp, more steps) -> RGBA32F sum
*	  composite       compute, full res: scene * T + inScatter (bilinear upsample for now) -> RGBA16F
*	  present         full-screen draw of the final image (or a debug source) into the swapchain's
*	                  MSAA colour target; the ImGui pass draws on top and resolves to the swapchain.
*
*	Internal resolution / MSAA: by default the internal resolution follows the window and the scene uses
*	the device's MSAA count. PO_RES=WxH fixes the internal resolution (benchmarks: 1920x1080, dataset:
*	1280x720) and then defaults the scene to 1x MSAA; PO_MSAA=N overrides the scene sample count.
*
*	All transitions owned here use synchronization2 (vkCmdPipelineBarrier2). Descriptor sets are plain
*	per-pass VkDescriptorSets (no bindless): see the binding tables in shaders/fog/*.slang.
*/

#include "PoGlfw.h"
#include "PoGlm.h"
#include "PoGpuTimer.h"

#include <array>
#include <vector>

// Formats of the scene pass attachments. Doug's scene pipelines are built against these.
inline constexpr VkFormat gk_po_scene_color_format = VK_FORMAT_R16G16B16A16_SFLOAT;
inline constexpr VkFormat gk_po_scene_motion_format = VK_FORMAT_R16G16_SFLOAT;

enum class EPoFogDebugView : int
{
	Final = 0,          // composited image
	Depth,
	Motion,
	Shadow,
	FogInScatter,       // half-res noisy in-scatter (rgb)
	FogTransmittance,   // half-res noisy transmittance (a)
	Count
};

enum class EPoFogCompositeSource : int
{
	None = 0,           // scene only
	Noisy,              // half-res 1-spp fog, bilinear upsample
	Reference,          // progressive full-res reference
	Temporal,           // temporal-accumulation baseline (Pass 2 + fixed alpha) + bilateral upsample
	Neural,             // Pass 2 + recurrent KPCN U-Net + bilateral upsample
	Froxel,             // froxel volume baseline (Wronski 2014 / Hillaire 2015), PoFogFroxel
	Count
};

struct SPoFogMedium
{
	bool mEnabled = true;
	float mBaseDensity = 0.04f;      // homogeneous extinction (1/m)
	float mHeightDensity = 0.5f;     // exponential height fog extinction at the reference height
	float mHeightFalloff = 2.5f;     // 1/m
	float mHeightReference = -0.2f;  // world z
	float mNoiseScale = 2.5f;        // 1/m
	float mNoiseStrength = 0.7f;     // 0 = no noise
	float mNoiseDetail = 0.6f;       // amplitude of a second, ~4.4x higher-frequency noise octave
	float mAnisotropy = 0.55f;       // Henyey-Greenstein g
	glm::vec3 mAlbedo = glm::vec3(0.92f);
	float mAmbient = 0.03f;          // isotropic ambient radiance
	float mMaxDistance = 8.0f;
	uint32_t mSteps = 8;             // noisy 1-spp steps (cheap real-time pass; 4-16)
	uint32_t mReferenceSteps = 128;  // per reference sample
	glm::vec3 mWind = glm::vec3(0.25f, 0.08f, 0.02f);
};

struct SPoFogSceneSettings
{
	uint32_t mShadowMapSize = 2048;
	VkFormat mShadowFormat = VK_FORMAT_D32_SFLOAT;
	VkFormat mMotionFormat = gk_po_scene_motion_format;
	VkFormat mHalfResFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
	VkFormat mReferenceFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
	char const *mShaderDirectory = "shaders/fog/";
	char const *mBlueNoisePath = "textures/blue_noise_128.png";
	uint32_t mReferenceSamplesTarget = 128; // 128 vs 1024 spp verified < 1e-3 relative L1
	uint32_t mReferenceSamplesPerFrame = 8;
};

struct SPoFogLight
{
	glm::vec3 mDirection = glm::normalize(glm::vec3(0.25f, 0.7f, -0.65f)); // direction light travels (world, z up): through the back wall's windows towards the default camera
	glm::vec3 mColor = glm::vec3(1.0f, 0.93f, 0.82f);
	float mIntensity = 6.0f;
};

// std140 layouts shared with shaders/fog/fog_common.slang
struct SPoFogLightUbo
{
	glm::mat4 mLightViewProj;
	glm::vec4 mDirection;
	glm::vec4 mColorIntensity;
	glm::vec4 mSceneSphere;
	glm::vec4 mShadowParams;
};

struct SPoFogFrameUbo
{
	glm::mat4 mInvViewProj;
	glm::vec4 mCameraPosTime;
	glm::vec4 mFullSize;
	glm::vec4 mHalfSize;
	glm::uvec4 mFrame;          // x frame index, y steps, z reference steps, w flags (bit0 fog enabled)
	glm::vec4 mMedium0;
	glm::vec4 mMedium1;
	glm::vec4 mAlbedoAmbient;
	glm::vec4 mWind;
	glm::vec4 mDepthParams;     // x near, y far, w R1 jitter offset
};

struct SPoFogDrawItem
{
	VkBuffer mVertexBuffer = VK_NULL_HANDLE;
	VkBuffer mIndexBuffer = VK_NULL_HANDLE;
	uint32_t mIndexCount = 0;
	glm::mat4 mModel = glm::mat4(1.0f);
	glm::vec3 mBoundsMin = glm::vec3(0.0f); // object space
	glm::vec3 mBoundsMax = glm::vec3(0.0f);
	bool mIsFocus = false;                  // the default mesh (game object 0): camera paths orbit it
};

struct SPoFogImage
{
	VkImage mImage = VK_NULL_HANDLE;
	VkDeviceMemory mMemory = VK_NULL_HANDLE;
	VkImageView mView = VK_NULL_HANDLE;
};

struct SPoFogSceneState
{
	SPoFogLight mLight = {};
	SPoFogMedium mMedium = {};
	EPoFogDebugView mDebugView = EPoFogDebugView::Final;
	EPoFogCompositeSource mCompositeSource = EPoFogCompositeSource::Noisy;
	float mExposure = 1.0f;
	float mDebugDepthContrast = 4.0f;
	float mDebugMotionGain = 400.0f; // motion is per-frame (UV units), tiny at high frame rates
	float mDebugShadowContrast = 1.0f;
	float mDebugFogGain = 2.0f;

	// resolution / formats
	VkExtent2D mWindowExtent = {};
	VkExtent2D mExtent = {};             // internal render resolution
	VkExtent2D mHalfExtent = {};
	bool mFixedResolution = false;       // PO_RES given
	VkSampleCountFlagBits mSceneMsaa = VK_SAMPLE_COUNT_1_BIT;
	VkSampleCountFlagBits mPresentMsaa = VK_SAMPLE_COUNT_1_BIT;
	VkFormat mPresentFormat = VK_FORMAT_UNDEFINED;
	VkFormat mDepthFormat = VK_FORMAT_UNDEFINED;
	uint32_t mFramesInFlight = 0;

	// per frame
	uint64_t mFrameCounter = 0;          // selects the depth ping-pong slot
	uint64_t mSimFrame = 0;              // drives the blue-noise R1 offset
	float mSimTime = 0.0f;
	glm::vec3 mCameraPos = glm::vec3(0.0f);
	glm::mat4 mView = glm::mat4(1.0f);
	glm::mat4 mProj = glm::mat4(1.0f);
	glm::mat4 mViewProj = glm::mat4(1.0f);
	glm::mat4 mPrevViewProj = glm::mat4(1.0f);
	bool mHasPrevViewProj = false;
	bool mHistoryValid = false;
	float mNear = 0.1f;
	float mFar = 10.0f;
	glm::mat4 mLightViewProj = glm::mat4(1.0f);
	glm::vec4 mSceneSphere = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);  // everything drawn (shadow fit)
	glm::vec4 mFocusSphere = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);  // focus draw item (camera paths); whole scene if it is missing
	bool mFocusValid = false;                                     // false: the focus mesh did not load, mFocusSphere = mSceneSphere

	// reference accumulation
	bool mReferenceActive = false;
	uint32_t mReferenceSamples = 0;
	uint32_t mReferenceTarget = 128;
	uint32_t mReferencePerFrame = 8;
};

struct SPoFogSceneResources
{
	// light + shadow
	std::vector<VkBuffer> mLightUbo;
	std::vector<VkDeviceMemory> mLightUboMemory;
	std::vector<void *> mLightUboMapped;
	std::vector<VkBuffer> mFrameUbo;
	std::vector<VkDeviceMemory> mFrameUboMemory;
	std::vector<void *> mFrameUboMapped;
	SPoFogImage mShadowMap;
	VkPipelineLayout mSkyMotionPipelineLayout = VK_NULL_HANDLE;
	VkPipeline mSkyMotionPipeline = VK_NULL_HANDLE;
	VkPipelineLayout mShadowPipelineLayout = VK_NULL_HANDLE;
	VkPipeline mShadowPipeline = VK_NULL_HANDLE;
	SPoFogImage mBlueNoise;
	SPoFogImage mNoiseVolume;            // 64^3 R8 tileable fbm (3D)

	// internal-resolution scene targets
	SPoFogImage mSceneColorMsaa;         // only when scene msaa > 1
	SPoFogImage mSceneColor;             // single-sample RGBA16F
	SPoFogImage mDepthMsaa;              // only when scene msaa > 1
	std::array<SPoFogImage, 2> mDepth;   // single-sample ping-pong: [frame & 1] current
	SPoFogImage mMotionMsaa;             // only when scene msaa > 1
	SPoFogImage mMotion;                 // single-sample RG16F
	SPoFogImage mFinal;                  // composite output RGBA16F (GENERAL)
	SPoFogImage mReferenceAccum;         // RGBA32F sum (GENERAL)

	// half-res storage images (GENERAL)
	SPoFogImage mFogNoisy;
	std::array<SPoFogImage, 2> mHistory;
	std::array<SPoFogImage, 2> mHidden;
	std::array<SPoFogImage, 2> mDepthHalf; // linear depth of the nearest 2x2 texel (.r), ping-pong
	SPoFogImage mWarpedHistory;           // Pass 2 output: reprojected history (zero where disoccluded)
	SPoFogImage mFogFull;                 // upsampled fog before compositing (normalised rgb + T), full res

	VkSampler mPointSampler = VK_NULL_HANDLE;
	VkSampler mLinearSampler = VK_NULL_HANDLE;
	VkSampler mRepeatSampler = VK_NULL_HANDLE; // linear, repeat (noise volume)

	// fog ray march (noisy + reference share one layout)
	VkDescriptorSetLayout mFogSetLayout = VK_NULL_HANDLE;
	VkPipelineLayout mFogPipelineLayout = VK_NULL_HANDLE;
	VkPipeline mFogNoisyPipeline = VK_NULL_HANDLE;
	VkPipeline mFogReferencePipeline = VK_NULL_HANDLE;
	std::vector<VkDescriptorSet> mFogSets; // [frameInFlight * 2 + depthParity]

	// composite
	VkDescriptorSetLayout mCompositeSetLayout = VK_NULL_HANDLE;
	VkPipelineLayout mCompositePipelineLayout = VK_NULL_HANDLE;
	VkPipeline mCompositePipeline = VK_NULL_HANDLE;
	std::vector<VkDescriptorSet> mCompositeSets; // [frameInFlight * 2 + depthParity]

	// present / debug view
	VkDescriptorSetLayout mPresentSetLayout = VK_NULL_HANDLE;
	VkPipelineLayout mPresentPipelineLayout = VK_NULL_HANDLE;
	VkPipeline mPresentPipeline = VK_NULL_HANDLE;
	std::array<VkDescriptorSet, 6> mPresentSets = {}; // final, depth0, depth1, motion, shadow, fogNoisy

	VkDescriptorPool mDescriptorPool = VK_NULL_HANDLE;
};

namespace NPoFogSceneBehavior
{
	SPoFogSceneState init(SPoFogSceneResources &outResources, SPoFogSceneSettings const &settings,
		VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, VkPipelineCache cache,
		VkCommandPool commandPool, VkQueue queue,
		VkExtent2D windowExtent, VkSampleCountFlagBits presentMsaa, VkFormat presentFormat, VkFormat depthFormat, uint32_t framesInFlight);
	void resize(SPoFogSceneResources &inOutResources, SPoFogSceneState &inOutState, SPoFogSceneSettings const &settings,
		VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, VkCommandPool commandPool, VkQueue queue, VkExtent2D windowExtent);
	void cleanup(SPoFogSceneResources &inOutResources, SPoFogSceneState &inOutState, VkDevice device);

	uint32_t current_depth_index(SPoFogSceneState const &state);
	uint32_t previous_depth_index(SPoFogSceneState const &state);

	// CPU side per frame: camera, shadow fit, light + fog UBO upload for this frame-in-flight slot.
	void update_frame(SPoFogSceneState &inOutState, SPoFogSceneResources &resources, SPoFogSceneSettings const &settings,
		uint32_t frameIndex, glm::mat4 const &view, glm::mat4 const &proj, float nearPlane, float farPlane,
		float simTime, uint64_t simFrame, std::vector<SPoFogDrawItem> const &drawItems);

	// GPU side, in submission order:
	void record_shadow_pass(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources, SPoFogSceneSettings const &settings,
		std::vector<SPoFogDrawItem> const &drawItems);
	void begin_scene_rendering(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources,
		VkClearValue const &colorClear, VkClearValue const &depthClear);
	// Camera-reprojection motion for pixels the scene did not cover (call inside the scene pass, after the draws).
	void record_sky_motion(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources);
	void end_scene_rendering(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources);
	// 1-spp fog (if renderNoisy) + 'referenceSamples' reference samples (reset first if asked), each in its own GPU timer scope.
	void record_fog(VkCommandBuffer cmd, SPoFogSceneState &inOutState, SPoFogSceneResources const &resources, uint32_t frameIndex,
		SPoGpuTimerState &timerState, SPoGpuTimerResources const &timerResources,
		bool renderNoisy, uint32_t referenceSamples, bool resetReference);
	// Full-res composite (after the optional temporal / neural passes).
	void record_composite(VkCommandBuffer cmd, SPoFogSceneState &inOutState, SPoFogSceneResources const &resources, uint32_t frameIndex,
		SPoGpuTimerState &timerState, SPoGpuTimerResources const &timerResources);
	// Records 'count' reference samples (used by both the interactive accumulation and capture).
	void record_reference_samples(VkCommandBuffer cmd, SPoFogSceneState &inOutState, SPoFogSceneResources const &resources, uint32_t frameIndex, uint32_t count);
	void record_present(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources,
		VkImageView swapchainMsaaView, VkImageView swapchainResolveView);
	// Advances ping-pong and previous-frame matrices. Call once after recording a new simulated frame.
	void end_frame(SPoFogSceneState &inOutState);

	void reset_reference(SPoFogSceneState &inOutState);
	void draw_imgui(SPoFogSceneState &inOutState);
}
