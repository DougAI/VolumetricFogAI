#pragma once

/* GPU capability query for the neural fog pipeline.
*	Queries (and later enables) the optional features the fog denoiser needs:
*	  - VK_KHR_cooperative_matrix  (tensor-core 1x1 convolutions; RTX 4080 yes, MX550 / Iris Xe no)
*	  - shaderFloat16              (core 1.2, VK_KHR_shader_float16_int8)
*	  - vulkanMemoryModel          (core 1.2, VK_KHR_vulkan_memory_model; required by coop-matrix SPIR-V)
*	Everything is optional: later passes read SPoGpuCaps to pick the CoopMat or scalar code path.
*/

#include "PoGlfw.h"

#include <string>
#include <vector>

struct SPoCoopMatShape
{
	uint32_t mM = 0;
	uint32_t mN = 0;
	uint32_t mK = 0;
	VkComponentTypeKHR mAType = VK_COMPONENT_TYPE_FLOAT16_KHR;
	VkComponentTypeKHR mBType = VK_COMPONENT_TYPE_FLOAT16_KHR;
	VkComponentTypeKHR mCType = VK_COMPONENT_TYPE_FLOAT16_KHR;
	VkComponentTypeKHR mResultType = VK_COMPONENT_TYPE_FLOAT16_KHR;
	VkScopeKHR mScope = VK_SCOPE_SUBGROUP_KHR;
	bool mSaturatingAccumulation = false;
};

struct SPoGpuCaps
{
	std::string mDeviceName;
	uint32_t mApiVersion = 0;
	uint32_t mDriverVersion = 0;
	uint32_t mVendorId = 0;
	uint32_t mSubgroupSize = 0;

	bool mHasCoopMat = false;
	bool mHasFloat16 = false;
	bool mHasMemoryModel = false;
	bool mHasMemoryModelDeviceScope = false;
	bool mHas16BitStorage = false;   // storageBuffer16BitAccess + uniformAndStorageBuffer16BitAccess (half SSBOs)
	bool mHasCoopMat16x16x16 = false; // subgroup fp16 x fp16 -> fp32 16x16x16 entry (the network's tile shape)
	VkShaderStageFlags mCoopMatStages = 0;
	std::vector<SPoCoopMatShape> mCoopMatShapes;

	// timestamps
	bool mTimestampsSupported = false;
	float mTimestampPeriodNs = 1.0f;
	uint32_t mTimestampValidBits = 0;
};

namespace NPoGpuCapsBehavior
{
	// Query everything; graphicsQueueFamily is used for timestampValidBits.
	SPoGpuCaps query(VkInstance instance, VkPhysicalDevice physicalDevice, uint32_t graphicsQueueFamily);

	// True when a subgroup-scope FP16 x FP16 -> {FP16|FP32} MxNxK shape exists.
	bool has_fp16_shape(SPoGpuCaps const &caps, uint32_t m, uint32_t n, uint32_t k, bool fp32Accumulator);

	// Append the device extensions that must be enabled for the supported optional features.
	void append_device_extensions(std::vector<const char *> &inOutExtensions, SPoGpuCaps const &caps);

	char const *component_type_name(VkComponentTypeKHR type);
	char const *scope_name(VkScopeKHR scope);
	void log(SPoGpuCaps const &caps);
}
