#pragma once

#include <slang.h>
#include <slang-com-ptr.h>
#include "PoGLFW.h"
#include "PoMaterial.h"
#include "PoSlangPipelineLayoutBuilder.h"

#include <string>
#include <vector>
#include <filesystem>

enum class EPoShaderFlags : uint8_t
{
	None = 0,
	Vertex = 1 << 0,
	Fragment = 1 << 1,
	Compute = 1 << 2,
	Error = 1 << 3,
	VertexAndFragment = Vertex | Fragment
};

inline bool is_shader_flag_present(uint8_t const container, EPoShaderFlags const flag)
{
	uint8_t const flagAsInt = static_cast<uint8_t>(flag);
	return ((container & flagAsInt) == flagAsInt);
}

inline bool is_shader_flag_present(EPoShaderFlags const container, EPoShaderFlags const flag)
{
	uint8_t const flagAsInt = static_cast<uint8_t>(flag);
	uint8_t const containerAsInt = static_cast<uint8_t>(container);
	return ((containerAsInt & flagAsInt) == flagAsInt);
}

inline bool is_shader_flag_present(EPoShaderFlags const container, uint8_t const flag)
{
	uint8_t const containerAsInt = static_cast<uint8_t>(container);
	return ((containerAsInt & flag) == flag);
}

struct SPoSlangSettings
{
	static int const skMaxShaderModules = 3;
	SlangGlobalSessionDesc mGlobalDescription = SlangGlobalSessionDesc
		{
			/// Size of this struct.
			.structureSize = sizeof(SlangGlobalSessionDesc),

			/// Slang API version.
			.apiVersion = SLANG_API_VERSION,

			/// Specify the oldest Slang language version that any sessions will use.
			.minLanguageVersion = SLANG_LANGUAGE_VERSION_2025,

			/// Whether to enable GLSL support.
			.enableGLSL = false,
		};
	char mSlangDefaultShader[28] = "shaders/simple_shader.slang";
};

struct SPoShaderUpdateInfo
{
	std::filesystem::file_time_type mTime = {};
	int mCurrentGeneration = -1;
	EPoShaderFlags mFlags = EPoShaderFlags::None;
};

struct SPoShaderCollectionState
{
	std::vector<std::filesystem::path> mPaths = {};
	std::vector<SPoShaderUpdateInfo> mUpdateInfo = {};
};

struct SPoSlangState
{
	VkDevice mDevice = VK_NULL_HANDLE;
	SPoShaderCollectionState mShaderCollection = {};
	int mGlobalGeneration = -1;
	VkPhysicalDeviceLimits mLimits = {};
};

struct SPoSlangProgram
{
	Slang::ComPtr<slang::IComponentType> mpComponent = nullptr;
	NPoPipelineLayoutBuilder::SProgramParameters mParameters;
	NPoPipelineLayoutBuilder::SLayoutDescription mDescription;
	std::vector<VkDescriptorSetLayout> mSetLayouts;
	VkPipelineLayout mPipelineLayout = VK_NULL_HANDLE;
	VkPipeline mPipeline = VK_NULL_HANDLE;
};

struct SPoSlangShaderModule
{
	Slang::ComPtr<slang::IModule> mpModule;
	VkShaderModule mVertexShaderModule = VK_NULL_HANDLE;
	VkShaderModule mFragmentShaderModule = VK_NULL_HANDLE;
	VkShaderModule mComputeShaderModule = VK_NULL_HANDLE;
	SPoSlangProgram mGraphicsProgram = {};
	SPoSlangProgram mComputeProgram = {};
};


struct SPoSlangSession
{
	Slang::ComPtr<slang::ISession> mpSessionInstance;
	std::vector<SPoSlangShaderModule> mShaderModules;
};

struct SPoSlangResources
{
	Slang::ComPtr<slang::IGlobalSession> mpGlobalSession;
	SPoSlangSession mGraphicsSession;
};

namespace NPoSlangBehavior
{
	SPoSlangState init(SPoSlangResources &outResources, SPoSlangSettings const &settings, VkDevice device, VkPhysicalDeviceLimits const &limits);
	bool refresh_compute_shader(SPoSlangResources &inOutResources, SPoSlangState &inOutState, char const *slangShaderPath);
	bool refresh_graphics_shader(SPoSlangResources &inOutResources, SPoSlangState &inOutState, char const *slangShaderPath);
	void get_current_compute_shader(VkShaderModule &outCompute, Slang::ComPtr<slang::IComponentType> &pOutCompositeProgram, SPoSlangState const &state, SPoSlangResources &resources, char const *pShaderFile);
	void get_current_graphics_shaders(VkShaderModule &outVertex, VkShaderModule &outFragment, SPoSlangState const &state, SPoSlangResources &resources, char const *pShaderFile);
	void get_current_graphics_layout(VkPipelineLayout &outLayout, SPoSlangState const &state, SPoSlangResources &resources, char const *pShaderFile);
	SPoShaderUpdateInfo const *get_shader_data(SPoSlangShaderModule const *&outPoModule, SPoSlangResources const &resources, SPoSlangState const &state, char const *slangShaderPath);
	void get_current_default_shaders(VkShaderModule &outVertex, VkShaderModule &outFragment, SPoSlangState const &state, SPoSlangResources &resources);
	void cleanup(SPoSlangResources &inOutResources, SPoSlangState &inOutState, SPoSlangSettings const &settings);
}