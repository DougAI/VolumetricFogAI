#pragma once

/* Scene inputs for the neural volumetric fog pipeline.
*
*	Owns everything the fog passes read that is produced by (or alongside) the main scene pass:
*	  - directional light parameters in a per-frame-in-flight UBO
*	  - a depth-only shadow map (D32_SFLOAT, 2048^2, orthographic, fitted to the scene's bounding sphere)
*	  - per-pixel screen-space motion vectors (RG16F, current UV - previous UV), written as the
*	    second colour attachment of the main pass
*	  - single-sample scene depth in a ping-pong pair (current / previous frame) for reprojection
*	  - the half-resolution RGBA16F storage images used by the fog / reprojection / network passes
*	  - a full-screen debug view (depth, motion, shadow map)
*
*	MSAA: the main pass is multisampled. Compute passes need single-sample inputs, so the main pass
*	resolves depth with VK_RESOLVE_MODE_SAMPLE_ZERO_BIT into the ping-pong depth image and resolves the
*	MSAA motion attachment with VK_RESOLVE_MODE_AVERAGE_BIT into the single-sample motion image, both
*	as part of vkCmdEndRendering (no extra copy pass). With msaa == 1 the single-sample images are
*	used directly as attachments.
*
*	All transitions owned here use synchronization2 (vkCmdPipelineBarrier2).
*/

#include "PoGlfw.h"
#include "PoGlm.h"
#include "PoGpuTimer.h"

#include <array>
#include <unordered_map>
#include <vector>

// Format of the main pass's second colour attachment (screen-space motion). The scene pipelines
// (PoVulkanDevice create_dynamic_graphcs_pipeline_from_layouts) are built against it.
inline constexpr VkFormat gk_po_scene_motion_format = VK_FORMAT_R16G16_SFLOAT;

enum class EPoFogDebugView : int
{
	Off = 0,
	Depth,
	Motion,
	Shadow,
	Count
};

struct SPoFogSceneSettings
{
	uint32_t mShadowMapSize = 2048;
	VkFormat mShadowFormat = VK_FORMAT_D32_SFLOAT;
	VkFormat mMotionFormat = gk_po_scene_motion_format;
	VkFormat mHalfResFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
	char const *mShaderDirectory = "shaders/fog/";
};

struct SPoFogLight
{
	glm::vec3 mDirection = glm::normalize(glm::vec3(0.45f, -0.35f, -1.0f)); // direction light travels (world, z up)
	glm::vec3 mColor = glm::vec3(1.0f, 0.93f, 0.82f);
	float mIntensity = 4.0f;
};

// std140 layout shared with the fog shaders (set "LightParams")
struct SPoFogLightUbo
{
	glm::mat4 mLightViewProj;        // world -> light clip (orthographic, y flipped like the camera)
	glm::vec4 mDirection;            // xyz: direction light travels, w: unused
	glm::vec4 mColorIntensity;       // rgb: colour, a: intensity
	glm::vec4 mSceneSphere;          // xyz: centre, w: radius (shadow fit)
	glm::vec4 mShadowParams;         // x: 1/shadowSize, y: depth bias, zw: unused
};

struct SPoFogDrawItem
{
	VkBuffer mVertexBuffer = VK_NULL_HANDLE;
	VkBuffer mIndexBuffer = VK_NULL_HANDLE;
	uint32_t mIndexCount = 0;
	glm::mat4 mModel = glm::mat4(1.0f);
	glm::vec3 mBoundsMin = glm::vec3(0.0f); // object space
	glm::vec3 mBoundsMax = glm::vec3(0.0f);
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
	EPoFogDebugView mDebugView = EPoFogDebugView::Off;
	float mDebugDepthContrast = 4.0f;
	float mDebugMotionGain = 400.0f; // motion is per-frame (UV units), tiny at high frame rates
	float mDebugShadowContrast = 1.0f;

	VkExtent2D mExtent = {};
	VkExtent2D mHalfExtent = {};
	VkSampleCountFlagBits mMsaa = VK_SAMPLE_COUNT_1_BIT;
	VkFormat mColorFormat = VK_FORMAT_UNDEFINED;
	VkFormat mDepthFormat = VK_FORMAT_UNDEFINED;
	uint32_t mFramesInFlight = 0;

	uint64_t mFrameCounter = 0;         // selects the depth ping-pong slot
	glm::mat4 mView = glm::mat4(1.0f);
	glm::mat4 mProj = glm::mat4(1.0f);
	glm::mat4 mViewProj = glm::mat4(1.0f);
	glm::mat4 mPrevViewProj = glm::mat4(1.0f);
	bool mHasPrevViewProj = false;
	bool mHistoryValid = false;         // false after init/resize: previous depth/history content is undefined
	float mNear = 0.1f;
	float mFar = 10.0f;
	glm::mat4 mLightViewProj = glm::mat4(1.0f);
	glm::vec4 mSceneSphere = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
};

struct SPoFogSceneResources
{
	// light + shadow
	std::vector<VkBuffer> mLightUbo;
	std::vector<VkDeviceMemory> mLightUboMemory;
	std::vector<void *> mLightUboMapped;
	SPoFogImage mShadowMap;
	VkPipelineLayout mShadowPipelineLayout = VK_NULL_HANDLE;
	VkPipeline mShadowPipeline = VK_NULL_HANDLE;

	// full-res single-sample scene inputs
	std::array<SPoFogImage, 2> mDepth;   // ping-pong: [frame & 1] = current, [~frame & 1] = previous
	SPoFogImage mMotionMsaa;             // only when msaa > 1
	SPoFogImage mMotion;                 // single-sample RG16F

	// half-res storage images (GENERAL layout)
	SPoFogImage mFogNoisy;               // pass 1 output: rgb radiance, a transmittance
	std::array<SPoFogImage, 2> mHistory; // denoised output ping-pong
	std::array<SPoFogImage, 2> mHidden;  // recurrent hidden state ping-pong

	VkSampler mPointSampler = VK_NULL_HANDLE;
	VkSampler mLinearSampler = VK_NULL_HANDLE;

	// debug view
	VkDescriptorSetLayout mDebugSetLayout = VK_NULL_HANDLE;
	VkDescriptorPool mDebugPool = VK_NULL_HANDLE;
	VkPipelineLayout mDebugPipelineLayout = VK_NULL_HANDLE;
	VkPipeline mDebugPipeline = VK_NULL_HANDLE;
	std::array<VkDescriptorSet, 4> mDebugSets = {}; // depth0, depth1, motion, shadow
};

namespace NPoFogSceneBehavior
{
	SPoFogSceneState init(SPoFogSceneResources &outResources, SPoFogSceneSettings const &settings,
		VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, VkPipelineCache cache,
		VkCommandPool commandPool, VkQueue queue,
		VkExtent2D extent, VkSampleCountFlagBits msaa, VkFormat colorFormat, VkFormat depthFormat, uint32_t framesInFlight);
	void resize(SPoFogSceneResources &inOutResources, SPoFogSceneState &inOutState, SPoFogSceneSettings const &settings,
		VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, VkCommandPool commandPool, VkQueue queue, VkExtent2D extent);
	void cleanup(SPoFogSceneResources &inOutResources, SPoFogSceneState &inOutState, VkDevice device);

	uint32_t current_depth_index(SPoFogSceneState const &state);
	uint32_t previous_depth_index(SPoFogSceneState const &state);

	// CPU side per frame: camera, shadow fit, light UBO upload for this frame-in-flight slot.
	void update_frame(SPoFogSceneState &inOutState, SPoFogSceneResources &resources, SPoFogSceneSettings const &settings,
		uint32_t frameIndex, glm::mat4 const &view, glm::mat4 const &proj, float nearPlane, float farPlane,
		std::vector<SPoFogDrawItem> const &drawItems);

	// GPU side, in submission order:
	void record_shadow_pass(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources, SPoFogSceneSettings const &settings,
		std::vector<SPoFogDrawItem> const &drawItems);
	// Transitions the depth/motion targets, then vkCmdBeginRendering with
	// color0 = scene colour (MSAA, resolved to swapchain), color1 = motion, depth = scene depth (+ resolve).
	void begin_scene_rendering(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources,
		VkImageView colorMsaaView, VkImageView colorResolveView, VkImageView depthMsaaView,
		VkClearValue const &colorClear, VkClearValue const &depthClear);
	// vkCmdEndRendering + transition depth/motion to SHADER_READ_ONLY for fragment/compute reads.
	void end_scene_rendering(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources);
	void record_debug_view(VkCommandBuffer cmd, SPoFogSceneState const &state, SPoFogSceneResources const &resources,
		VkImageView colorMsaaView, VkImageView colorResolveView);
	// Advances ping-pong and previous-frame matrices. Call once after recording.
	void end_frame(SPoFogSceneState &inOutState);

	void draw_imgui(SPoFogSceneState &inOutState);
}
