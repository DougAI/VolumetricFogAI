#include "PoGpuCaps.h"

#include <cstdio>
#include <cstring>

namespace NPoGpuCapsPrivate
{
	bool has_extension(std::vector<VkExtensionProperties> const &extensions, char const *pName)
	{
		for (VkExtensionProperties const &ext : extensions)
		{
			if (std::strcmp(ext.extensionName, pName) == 0)
			{
				return true;
			}
		}
		return false;
	}
}

SPoGpuCaps NPoGpuCapsBehavior::query(VkInstance instance, VkPhysicalDevice physicalDevice, uint32_t graphicsQueueFamily)
{
	using namespace NPoGpuCapsPrivate;
	SPoGpuCaps caps;

	uint32_t extensionCount = 0;
	vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, nullptr);
	std::vector<VkExtensionProperties> extensions(extensionCount);
	vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extensionCount, extensions.data());
	bool const coopMatExtension = has_extension(extensions, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

	// properties
	VkPhysicalDeviceSubgroupProperties subgroupProps{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
	VkPhysicalDeviceCooperativeMatrixPropertiesKHR coopMatProps{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR };
	if (coopMatExtension)
	{
		subgroupProps.pNext = &coopMatProps;
	}
	VkPhysicalDeviceProperties2 props2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
	props2.pNext = &subgroupProps;
	vkGetPhysicalDeviceProperties2(physicalDevice, &props2);

	caps.mDeviceName = props2.properties.deviceName;
	caps.mApiVersion = props2.properties.apiVersion;
	caps.mDriverVersion = props2.properties.driverVersion;
	caps.mVendorId = props2.properties.vendorID;
	caps.mSubgroupSize = subgroupProps.subgroupSize;
	caps.mCoopMatStages = coopMatProps.cooperativeMatrixSupportedStages;
	caps.mTimestampPeriodNs = props2.properties.limits.timestampPeriod;

	// features
	VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMatFeatures{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
	VkPhysicalDeviceVulkan12Features features12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
	if (coopMatExtension)
	{
		features12.pNext = &coopMatFeatures;
	}
	VkPhysicalDeviceVulkan11Features features11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
	features11.pNext = &features12;
	VkPhysicalDeviceFeatures2 features2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
	features2.pNext = &features11;
	vkGetPhysicalDeviceFeatures2(physicalDevice, &features2);

	caps.mHasFloat16 = features12.shaderFloat16 == VK_TRUE;
	caps.mHasMemoryModel = features12.vulkanMemoryModel == VK_TRUE;
	caps.mHasMemoryModelDeviceScope = features12.vulkanMemoryModelDeviceScope == VK_TRUE;
	caps.mHas16BitStorage = features11.storageBuffer16BitAccess == VK_TRUE && features11.uniformAndStorageBuffer16BitAccess == VK_TRUE;
	// coop-matrix SPIR-V needs the Vulkan memory model; only report it usable when both exist
	caps.mHasCoopMat = coopMatExtension && coopMatFeatures.cooperativeMatrix == VK_TRUE && caps.mHasMemoryModel;

	if (caps.mHasCoopMat)
	{
		auto pfnGetCoopMatProps = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
			vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
		if (pfnGetCoopMatProps != nullptr)
		{
			uint32_t count = 0;
			pfnGetCoopMatProps(physicalDevice, &count, nullptr);
			std::vector<VkCooperativeMatrixPropertiesKHR> shapes(count, VkCooperativeMatrixPropertiesKHR{ VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR });
			pfnGetCoopMatProps(physicalDevice, &count, shapes.data());
			for (VkCooperativeMatrixPropertiesKHR const &s : shapes)
			{
				SPoCoopMatShape shape;
				shape.mM = s.MSize;
				shape.mN = s.NSize;
				shape.mK = s.KSize;
				shape.mAType = s.AType;
				shape.mBType = s.BType;
				shape.mCType = s.CType;
				shape.mResultType = s.ResultType;
				shape.mScope = s.scope;
				shape.mSaturatingAccumulation = s.saturatingAccumulation == VK_TRUE;
				caps.mCoopMatShapes.push_back(shape);
			}
		}
		else
		{
			caps.mHasCoopMat = false;
		}
	}

	caps.mHasCoopMat16x16x16 = caps.mHasCoopMat && has_fp16_shape(caps, 16, 16, 16, true);

	// timestamps
	uint32_t queueFamilyCount = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, nullptr);
	std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
	vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, queueFamilies.data());
	if (graphicsQueueFamily < queueFamilyCount)
	{
		caps.mTimestampValidBits = queueFamilies[graphicsQueueFamily].timestampValidBits;
	}
	caps.mTimestampsSupported = caps.mTimestampValidBits > 0 && caps.mTimestampPeriodNs > 0.0f;

	return caps;
}

bool NPoGpuCapsBehavior::has_fp16_shape(SPoGpuCaps const &caps, uint32_t m, uint32_t n, uint32_t k, bool fp32Accumulator)
{
	VkComponentTypeKHR const accum = fp32Accumulator ? VK_COMPONENT_TYPE_FLOAT32_KHR : VK_COMPONENT_TYPE_FLOAT16_KHR;
	for (SPoCoopMatShape const &s : caps.mCoopMatShapes)
	{
		if (s.mM == m && s.mN == n && s.mK == k && s.mScope == VK_SCOPE_SUBGROUP_KHR &&
			s.mAType == VK_COMPONENT_TYPE_FLOAT16_KHR && s.mBType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
			s.mCType == accum && s.mResultType == accum)
		{
			return true;
		}
	}
	return false;
}

void NPoGpuCapsBehavior::append_device_extensions(std::vector<const char *> &inOutExtensions, SPoGpuCaps const &caps)
{
	// shaderFloat16 and vulkanMemoryModel are core in 1.2 and enabled through VkPhysicalDeviceVulkan12Features,
	// so only the cooperative matrix extension needs to be named explicitly.
	if (caps.mHasCoopMat)
	{
		inOutExtensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
	}
}

char const *NPoGpuCapsBehavior::component_type_name(VkComponentTypeKHR type)
{
	switch (type)
	{
	case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
	case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
	case VK_COMPONENT_TYPE_FLOAT64_KHR: return "f64";
	case VK_COMPONENT_TYPE_SINT8_KHR: return "s8";
	case VK_COMPONENT_TYPE_SINT16_KHR: return "s16";
	case VK_COMPONENT_TYPE_SINT32_KHR: return "s32";
	case VK_COMPONENT_TYPE_SINT64_KHR: return "s64";
	case VK_COMPONENT_TYPE_UINT8_KHR: return "u8";
	case VK_COMPONENT_TYPE_UINT16_KHR: return "u16";
	case VK_COMPONENT_TYPE_UINT32_KHR: return "u32";
	case VK_COMPONENT_TYPE_UINT64_KHR: return "u64";
	default: return "other";
	}
}

char const *NPoGpuCapsBehavior::scope_name(VkScopeKHR scope)
{
	switch (scope)
	{
	case VK_SCOPE_DEVICE_KHR: return "device";
	case VK_SCOPE_WORKGROUP_KHR: return "workgroup";
	case VK_SCOPE_SUBGROUP_KHR: return "subgroup";
	case VK_SCOPE_QUEUE_FAMILY_KHR: return "queuefamily";
	default: return "other";
	}
}

void NPoGpuCapsBehavior::log(SPoGpuCaps const &caps)
{
	std::printf("[GpuCaps] %s  api %u.%u.%u  subgroup %u\n", caps.mDeviceName.c_str(),
		VK_API_VERSION_MAJOR(caps.mApiVersion), VK_API_VERSION_MINOR(caps.mApiVersion), VK_API_VERSION_PATCH(caps.mApiVersion), caps.mSubgroupSize);
	std::printf("[GpuCaps] coopMat=%d (16x16x16 f16->f32: %d) float16=%d 16bitStorage=%d memoryModel=%d (deviceScope=%d) timestamps=%d (%u bits, %.3f ns/tick)\n",
		caps.mHasCoopMat, caps.mHasCoopMat16x16x16, caps.mHasFloat16, caps.mHas16BitStorage, caps.mHasMemoryModel, caps.mHasMemoryModelDeviceScope,
		caps.mTimestampsSupported, caps.mTimestampValidBits, caps.mTimestampPeriodNs);
	for (SPoCoopMatShape const &s : caps.mCoopMatShapes)
	{
		std::printf("[GpuCaps]   coopMat M=%u N=%u K=%u  A=%s B=%s C=%s R=%s scope=%s%s\n", s.mM, s.mN, s.mK,
			component_type_name(s.mAType), component_type_name(s.mBType), component_type_name(s.mCType), component_type_name(s.mResultType),
			scope_name(s.mScope), s.mSaturatingAccumulation ? " saturating" : "");
	}
	if (!caps.mHasCoopMat)
	{
		std::printf("[GpuCaps]   no cooperative matrix support -> scalar fallback path for 1x1 convolutions\n");
	}
	std::fflush(stdout);
}
