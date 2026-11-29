#include "PoSlang.h"
#include "PoMaterial.h"

#include <stdexcept>
#include <filesystem>
#include <vector>
#include <slang-cpp-types-core.h>


namespace NPoSlangPrivate
{
	VkShaderModule create_shader_module(VkDevice device, Slang::ComPtr<slang::IBlob> &code)
	{
		VkShaderModuleCreateInfo createInfo{};
		createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
		createInfo.codeSize = code->getBufferSize();
		createInfo.pCode = reinterpret_cast<const uint32_t *>(code->getBufferPointer());
		VkShaderModule shaderModule;
		if (vkCreateShaderModule(device, &createInfo, nullptr, &shaderModule) != VK_SUCCESS)
		{
			throw std::runtime_error("failed to create shader module!");
		}
		return shaderModule;
	}

	int get_index_of_shader(std::vector<std::filesystem::path> const &paths, std::filesystem::path const &path)
	{
		int shaderIndex = 0;
		for (; shaderIndex < paths.size(); ++shaderIndex)
		{
			if (paths[shaderIndex] == path)
			{
				return shaderIndex;
			}
		}
		return -1;
	}

	slang::IModule *load_module(slang::ISession &sessionInstance, char const *slangShaderPath)
	{
		slang::IModule *pSlangModule = nullptr;
		{
			Slang::ComPtr<slang::IBlob> diagnosticBlob;
			pSlangModule = sessionInstance.loadModule(slangShaderPath, diagnosticBlob.writeRef());
			if (diagnosticBlob != nullptr)
			{
				printf("path <%s> load resulted in : %s", slangShaderPath, (char *)diagnosticBlob->getBufferPointer());
			}
			if (pSlangModule == nullptr)
			{
				return nullptr; // error
			}
		}
		return pSlangModule;
	}


	SPoSlangSession create_hot_reload_session(SPoSlangSession const &previousSession, Slang::ComPtr<slang::IGlobalSession> const &pGlobalSession, char const **slangShadersToReload, int const count)
	{
		SPoSlangSession session;

		static char const *const skIncludePaths[] = { "shaders", "shader_cache" };
		static char const *const skProfile = "spirv_1_5";
		slang::TargetDesc targetDescription =
		{
			.format = SLANG_SPIRV,
			.profile = pGlobalSession->findProfile(skProfile),
			.flags = 0,
		};

		slang::CompilerOptionEntry entry
		{
			.name = slang::CompilerOptionName::UseUpToDateBinaryModule,
			.value = slang::CompilerOptionValue{.kind = slang::CompilerOptionValueKind::Int, .intValue0 = 1, .intValue1 = 1}
		};

		slang::SessionDesc instanceSessionDescription = slang::SessionDesc
		{
			/** The size of this structure, in bytes.
			 */
			.structureSize = sizeof(slang::SessionDesc),

			/** Code generation targets to include in the session.
			 */
			.targets = &targetDescription,
			.targetCount = 1,

			/** Flags to configure the session.
			 */
			.flags = slang::kSessionFlags_None,

			/** Default layout to assume for variables with matrix types.
			 */
			.defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_COLUMN_MAJOR,

			/** Paths to use when searching for `#include`d or `import`ed files.
			 */
			.searchPaths = skIncludePaths,
			.searchPathCount = sizeof(skIncludePaths) / sizeof(skIncludePaths[0]),

			.preprocessorMacros = nullptr,
			.preprocessorMacroCount = 0,

			.fileSystem = nullptr,

			.enableEffectAnnotations = false,
			.allowGLSLSyntax = false,

			/** Pointer to an array of compiler option entries, whose size is compilerOptionEntryCount.
			 */
			.compilerOptionEntries = &entry,

			/** Number of additional compiler option entries.
			 */
			.compilerOptionEntryCount = 1,

			/** Whether to skip SPIRV validation.
			 */
			.skipSPIRVValidation = false,
		};
		if (!SLANG_SUCCEEDED(pGlobalSession->createSession(instanceSessionDescription, session.mpSessionInstance.writeRef())))
		{
			throw std::runtime_error("faile to create hot reload session");
		}
		static int const skMaxPathLength = 32768;
		static char spReservedPathMemory[skMaxPathLength] = { 0 };
		static auto writeModuleFunc = [](Slang::ComPtr<slang::IModule> pSlangModule, char const **slangShadersToReload, int const count)
			{
				char const *pPath = pSlangModule->getFilePath();
				for (int i = 0; i < count; ++i)
				{
					int difference = 0;
					for (char const *pA = pPath, *pB = slangShadersToReload[i]; (*pA != '\0' || *pB != '\0') && (*pA != '.' || *pB != '.'); ++pA, ++pB)
					{
						if (*pA != *pB)
						{
							difference = static_cast<int>(*pA - *pB);
							break;
						}
					}
					if (difference == 0)
					{
						return (char const *)(nullptr);
					}
				}
				char const *pChar = pPath;
				for (; *pChar != '.' && *pChar != '\0'; ++pChar);
				int const lengthUpToExtension = static_cast<int>(pChar - pPath);
				for (; pChar >= pPath && *pChar != '/' && *pChar != '\\'; --pChar);
				int const lengthUpToDirectory = 1 + static_cast<int>(pChar - pPath);
				{
					int end = sprintf_s(spReservedPathMemory, skMaxPathLength, "%.*s",
						lengthUpToDirectory, pPath);
					for (char *pPathChar = spReservedPathMemory; *pPathChar != '\0'; ++pPathChar)
					{
						if (*pPathChar == '/')
						{
							std::error_code tmp;
							*pPathChar = '\0';
							std::filesystem::create_directory(spReservedPathMemory, tmp);
							*pPathChar = '/';
						}
					}
					sprintf_s(spReservedPathMemory + end - 1, skMaxPathLength, "/%.*s.slang-module",
						/*std::filesystem::path::preferred_separator,*/
						lengthUpToExtension - lengthUpToDirectory, pPath + lengthUpToDirectory);
				}
				pSlangModule->writeToFile(spReservedPathMemory);
				return pPath;
			};
		for (SPoSlangShaderModule const &poModule : previousSession.mShaderModules)
		{
			if (poModule.mpModule.get() != nullptr)
			{
				writeModuleFunc(poModule.mpModule, slangShadersToReload, count);
			}
		}
		// this session is marked to check whether the binaries are up to date and will load these slangShaders off .slang file since they changed
		for (int i = 0; i < count; ++i)
		{
			load_module(*session.mpSessionInstance, slangShadersToReload[i]);
		}

		return session;
	}

	void cleanup_modules(std::vector<SPoSlangShaderModule> &inOutModules, SPoShaderCollectionState const &collection, VkDevice device)
	{
		for (int shaderIndex = 0; shaderIndex < collection.mPaths.size(); ++shaderIndex)
		{
			SPoSlangShaderModule &poModule = inOutModules[shaderIndex];
			if (poModule.mVertexShaderModule != VK_NULL_HANDLE)
			{
				vkDestroyShaderModule(device, poModule.mVertexShaderModule, nullptr);
				poModule.mVertexShaderModule = VK_NULL_HANDLE;
			}
			if (poModule.mFragmentShaderModule != VK_NULL_HANDLE)
			{
				vkDestroyShaderModule(device, poModule.mFragmentShaderModule, nullptr);
				poModule.mFragmentShaderModule = VK_NULL_HANDLE;
			}
			if (poModule.mComputeShaderModule != VK_NULL_HANDLE)
			{
				vkDestroyShaderModule(device, poModule.mComputeShaderModule, nullptr);
				poModule.mComputeShaderModule = VK_NULL_HANDLE;
			}
			poModule.mGraphicsProgram.mpComponent.setNull();
			poModule.mComputeProgram.mpComponent.setNull();
			poModule.mpModule.setNull();
			if (poModule.mGraphicsProgram.mPipelineLayout != VK_NULL_HANDLE)
			{
				vkDestroyPipelineLayout(device, poModule.mGraphicsProgram.mPipelineLayout, nullptr);
				poModule.mGraphicsProgram.mPipelineLayout = VK_NULL_HANDLE;
			}
			if (poModule.mComputeProgram.mPipelineLayout != VK_NULL_HANDLE)
			{
				vkDestroyPipelineLayout(device, poModule.mComputeProgram.mPipelineLayout, nullptr);
				poModule.mComputeProgram.mPipelineLayout = VK_NULL_HANDLE;
			}
			if (poModule.mGraphicsProgram.mPipeline != VK_NULL_HANDLE)
			{
				vkDestroyPipeline(device, poModule.mGraphicsProgram.mPipeline, nullptr);
				poModule.mGraphicsProgram.mPipeline = VK_NULL_HANDLE;
			}
			if (poModule.mComputeProgram.mPipeline != VK_NULL_HANDLE)
			{
				vkDestroyPipeline(device, poModule.mComputeProgram.mPipeline, nullptr);
				poModule.mComputeProgram.mPipeline = VK_NULL_HANDLE;
			}
			for (int i = 0; i < poModule.mGraphicsProgram.mSetLayouts.size(); ++i)
			{
				vkDestroyDescriptorSetLayout(device, poModule.mGraphicsProgram.mSetLayouts[i], nullptr);
				poModule.mGraphicsProgram.mSetLayouts[i] = VK_NULL_HANDLE;
			}
			for (int i = 0; i < poModule.mComputeProgram.mSetLayouts.size(); ++i)
			{
				vkDestroyDescriptorSetLayout(device, poModule.mComputeProgram.mSetLayouts[i], nullptr);
				poModule.mComputeProgram.mSetLayouts[i] = VK_NULL_HANDLE;
			}
		}
		inOutModules = {};
	}

	void cleanup_module_resources(SPoSlangResources &inOutResources, SPoSlangState &inOutState)
	{
		cleanup_modules(inOutResources.mGraphicsSession.mShaderModules, inOutState.mShaderCollection, inOutState.mDevice);
	}

	void remove_and_swap_shader(SPoSlangState &inOutState, SPoSlangSession &inOutSession, SPoShaderCollectionState &inOutCollection, int const shaderIndex)
	{
		++(inOutState.mGlobalGeneration);
		int const lastIndex = static_cast<int>(inOutSession.mShaderModules.size()) - 1;
		SPoSlangShaderModule &entry = inOutSession.mShaderModules[shaderIndex];
		// cleanup
		{
			if (entry.mComputeShaderModule != VK_NULL_HANDLE)
			{
				vkDestroyShaderModule(inOutState.mDevice, entry.mComputeShaderModule, nullptr);
			}
			if (entry.mVertexShaderModule != VK_NULL_HANDLE)
			{
				vkDestroyShaderModule(inOutState.mDevice, entry.mVertexShaderModule, nullptr);
			}
			if (entry.mFragmentShaderModule != VK_NULL_HANDLE)
			{
				vkDestroyShaderModule(inOutState.mDevice, entry.mFragmentShaderModule, nullptr);
			}
		}
		// end cleanup
		entry = std::move(inOutSession.mShaderModules[lastIndex]);
		inOutCollection.mPaths[shaderIndex] = std::move(inOutCollection.mPaths[lastIndex]);
		inOutCollection.mUpdateInfo[shaderIndex] = std::move(inOutCollection.mUpdateInfo[lastIndex]);
		inOutSession.mShaderModules.pop_back();
		inOutCollection.mPaths.pop_back();
		inOutCollection.mUpdateInfo.pop_back();
	}

	struct SPoShaderProgramParameters
	{
		slang::TypeReflection::Kind mKind;
		std::string mName;
		int mCount = 1;
		// skipping link to next node as it will be a continuous iterator
	};

	void append_parameters_for_program(std::vector<SPoShaderProgramParameters> &inOutParameters, slang::ProgramLayout *pProgram)
	{
		using namespace NPoPipelineLayoutBuilder;
		slang::VariableLayoutReflection *pReflection = pProgram->getGlobalParamsVarLayout();
		std::vector<std::tuple<slang::TypeLayoutReflection *, char const *, int>> hierarchy = {};
		hierarchy.push_back({ pReflection->getTypeLayout(), nullptr, 0 });

		while (pReflection != nullptr)
		{
			char const *pName = pReflection->getName();
			std::get<char const *>(hierarchy.back()) = pName;
			slang::TypeLayoutReflection *pTypeLayout = pReflection->getTypeLayout();
			int count = 1;
			if (pName != nullptr)
			{
				if (pTypeLayout->getKind() == slang::TypeReflection::Kind::Array)
				{
					count = static_cast<int>(pTypeLayout->getElementCount());
					pTypeLayout = pTypeLayout->getElementTypeLayout();
				}
				SPoShaderProgramParameters &parameters = inOutParameters.emplace_back(pTypeLayout->getKind());
				parameters.mCount = count;
				for (int i = 0; i < hierarchy.size() - 1; ++i)
				{
					if (char const *pParentName = std::get<char const *>(hierarchy[i]))
					{
						parameters.mName.append(pParentName);
						parameters.mName.append(".");
					}
				}
				parameters.mName.append(pName);
			}
			switch (pTypeLayout->getKind())
			{
			default:
				while (!hierarchy.empty())
				{
					std::tuple<slang::TypeLayoutReflection *, char const *, int> &pair = hierarchy.back();
					int &nextIndex = std::get<int>(pair);
					slang::TypeLayoutReflection *pParent = std::get<slang::TypeLayoutReflection *>(pair);
					if (nextIndex < static_cast<int>(pParent->getFieldCount()))
					{
						pReflection = pParent->getFieldByIndex(nextIndex);
						++nextIndex;
						hierarchy.push_back({ pReflection->getTypeLayout(), nullptr, 0 });
						break;
					}
					else
					{
						hierarchy.pop_back();
						if (hierarchy.empty())
						{
							pReflection = nullptr;
						}
					}
				}
				// output
				break;
			case slang::TypeReflection::Kind::ConstantBuffer:
			case slang::TypeReflection::Kind::ParameterBlock:
			case slang::TypeReflection::Kind::ShaderStorageBuffer:
			case slang::TypeReflection::Kind::TextureBuffer:
				// element types
				while (!hierarchy.empty())
				{
					std::tuple<slang::TypeLayoutReflection *, char const *, int> &pair = hierarchy.back();
					int &nextIndex = std::get<int>(pair);
					slang::TypeLayoutReflection *pParent = std::get<slang::TypeLayoutReflection *>(pair);
					pReflection = pParent->getElementVarLayout();
					inOutParameters.back().mKind = pReflection->getTypeLayout()->getKind();
					++nextIndex;
					hierarchy.push_back({ pReflection->getTypeLayout(), nullptr, 0 });
					break;
				}
				// output
				break;
			}
		}

		for (SPoShaderProgramParameters &parameter : inOutParameters)
		{
			printf("%s[%d]\n", parameter.mName.c_str(), parameter.mCount);
		}
	}

	struct SPoShaderProgramParametersNode
	{
		SPoShaderProgramParameters mValue;
		std::vector<std::unique_ptr<SPoShaderProgramParametersNode>> mChildren;
	};

	SPoShaderProgramParametersNode build_tree_parameters_for_program(slang::ProgramLayout *pProgram)
	{
		SPoShaderProgramParametersNode rootNode;
		using namespace NPoPipelineLayoutBuilder;
		slang::VariableLayoutReflection *pReflection = pProgram->getGlobalParamsVarLayout();
		std::vector<std::tuple<slang::TypeLayoutReflection *, SPoShaderProgramParametersNode *, int>> hierarchy = {};
		hierarchy.push_back({ pReflection->getTypeLayout(), &rootNode, 0 });


		while (pReflection != nullptr)
		{
			SPoShaderProgramParametersNode *pParentNode = nullptr;
			for (int i = static_cast<int>(hierarchy.size()) - 2; i >= 0; --i)
			{
				pParentNode = std::get<SPoShaderProgramParametersNode *>(hierarchy[i]);
				if (pParentNode != nullptr)
				{
					break;
				}
			}
			char const *pName = pReflection->getName();
			slang::TypeLayoutReflection *pTypeLayout = pReflection->getTypeLayout();
			int count = 1;
			if (pName != nullptr)
			{
				if (pTypeLayout->getKind() == slang::TypeReflection::Kind::Array)
				{
					count = static_cast<int>(pTypeLayout->getElementCount());
					pTypeLayout = pTypeLayout->getElementTypeLayout();
				}
				SPoShaderProgramParameters &parameters = pParentNode->mChildren.emplace_back(std::make_unique<SPoShaderProgramParametersNode>(SPoShaderProgramParameters{ pTypeLayout->getKind()})).get()->mValue;
				parameters.mCount = count;
				parameters.mName.append(pParentNode->mValue.mName);
				if (parameters.mName.length() > 0)
				{
					parameters.mName.append(".");
				}
				parameters.mName.append(pName);
			}
			switch (pTypeLayout->getKind())
			{
			default:
				while (!hierarchy.empty())
				{
					std::tuple<slang::TypeLayoutReflection *, SPoShaderProgramParametersNode *, int> &pair = hierarchy.back();
					int &nextIndex = std::get<int>(pair);
					slang::TypeLayoutReflection *pParent = std::get<slang::TypeLayoutReflection *>(pair);
					if (nextIndex < static_cast<int>(pParent->getFieldCount()))
					{
						pReflection = pParent->getFieldByIndex(nextIndex);
						++nextIndex;
						hierarchy.push_back({ pReflection->getTypeLayout(), nullptr, 0 });
						break;
					}
					else
					{
						hierarchy.pop_back();
						if (hierarchy.empty())
						{
							pReflection = nullptr;
						}
					}
				}
				// output
				break;
			case slang::TypeReflection::Kind::ConstantBuffer:
			case slang::TypeReflection::Kind::ParameterBlock:
			case slang::TypeReflection::Kind::ShaderStorageBuffer:
			case slang::TypeReflection::Kind::TextureBuffer:
				// element types
				while (!hierarchy.empty())
				{
					std::tuple<slang::TypeLayoutReflection *, SPoShaderProgramParametersNode *, int> &pair = hierarchy.back();
					int &nextIndex = std::get<int>(pair);
					slang::TypeLayoutReflection *pParent = std::get<slang::TypeLayoutReflection *>(pair);
					pReflection = pParent->getElementVarLayout();
					++nextIndex;
					if (pName != nullptr)
					{
						pParentNode->mChildren.back()->mValue.mKind = pReflection->getTypeLayout()->getKind();
						hierarchy.push_back({ pReflection->getTypeLayout(), pParentNode->mChildren.back().get(), 0});
					}
					else
					{
						hierarchy.push_back({ pReflection->getTypeLayout(), nullptr, 0 });

					}
					break;
				}
				// output
				break;
			}
		}

		std::vector<std::tuple<SPoShaderProgramParametersNode *, int>> recursiveStack;
		std::tuple<SPoShaderProgramParametersNode *, int> *pCurrent = &recursiveStack.emplace_back(&rootNode, 0);
		SPoShaderProgramParametersNode *pNode = &rootNode;
		while (!recursiveStack.empty())
		{
			pNode = std::get<SPoShaderProgramParametersNode *>(*pCurrent);
			printf("%s[%d]\n", pNode->mValue.mName.c_str(), pNode->mValue.mCount);
			while (!recursiveStack.empty())
			{
				pNode = std::get<SPoShaderProgramParametersNode *>(*pCurrent);
				int &nextIndex = std::get<int>(*pCurrent);
				if (nextIndex < pNode->mChildren.size())
				{
					pNode = pNode->mChildren[nextIndex].get();
					++nextIndex;
					pCurrent = &recursiveStack.emplace_back(pNode, 0);
					break;
				}
				else
				{
					recursiveStack.pop_back();
					if (!recursiveStack.empty())
					{
						pCurrent = &recursiveStack.back();
					}
				}
			}
		}
		return rootNode;
	}

	// depth first search print of parameters in a program
	// TODO : extract the iteration logic so that it doesn't have to be redone everywhere.
	void print_program_reflection_hierarchy(slang::ProgramLayout *pProgram)
	{
		using namespace NPoPipelineLayoutBuilder;
		{
			std::vector<SPoShaderProgramParameters> tempParameters;
			append_parameters_for_program(tempParameters, pProgram);
			build_tree_parameters_for_program(pProgram);
		}
		slang::VariableLayoutReflection *pReflection = pProgram->getGlobalParamsVarLayout();
		std::string output = "";
		std::vector<std::tuple<slang::TypeLayoutReflection *, int>> hierarchy = {};
		hierarchy.push_back({ pReflection->getTypeLayout(), 0 });

		while (pReflection != nullptr)
		{
			char const *pName = pReflection->getName();
			slang::TypeLayoutReflection *pTypeLayout = pReflection->getTypeLayout();
			if (pName != nullptr)
			{
				output.append(hierarchy.size(), '-');
				output.append(pName);
				if (pTypeLayout->getKind() == slang::TypeReflection::Kind::Array)
				{
					int const numElements = static_cast<int>(pTypeLayout->getElementCount());
					char number[13] = { '\0' };
					sprintf_s(number, 12, "[%d]", numElements);
					output.append(number);
					pTypeLayout = pTypeLayout->getElementTypeLayout();
				}
				if (char const *typeName = pTypeLayout->getType()->getName())
				{
					output.append(1, '<');
					output.append(typeName);
					output.append(1, '>');
				}
			}
			switch (pTypeLayout->getKind())
			{
			default:
				while (!hierarchy.empty())
				{
					std::tuple<slang::TypeLayoutReflection *, int> &pair = hierarchy.back();
					int &nextIndex = std::get<int>(pair);
					slang::TypeLayoutReflection *pParent = std::get<slang::TypeLayoutReflection *>(pair);
					if (nextIndex < static_cast<int>(pParent->getFieldCount()))
					{
						pReflection = pParent->getFieldByIndex(nextIndex);
						++nextIndex;
						hierarchy.push_back({ pReflection->getTypeLayout(), 0 });
						break;
					}
					else
					{
						hierarchy.pop_back();
						if (hierarchy.empty())
						{
							pReflection = nullptr;
						}
					}
				}
				// output
				break;
			case slang::TypeReflection::Kind::ConstantBuffer:
			case slang::TypeReflection::Kind::ParameterBlock:
			case slang::TypeReflection::Kind::ShaderStorageBuffer:
			case slang::TypeReflection::Kind::TextureBuffer:
				// element types
				while (!hierarchy.empty())
				{
					std::tuple<slang::TypeLayoutReflection *, int> &pair = hierarchy.back();
					int &nextIndex = std::get<int>(pair);
					slang::TypeLayoutReflection *pParent = std::get<slang::TypeLayoutReflection *>(pair);
					pReflection = pParent->getElementVarLayout();
					if (char const *pInnerTypeName = pReflection->getTypeLayout()->getName())
					{
						output.append(1, '<');
						output.append(pInnerTypeName);
						output.append(1, '>');
					}
					++nextIndex;
					hierarchy.push_back({ pReflection->getTypeLayout(), 0 });
					break;
				}
				// output
				break;
			}
			if (pName != nullptr)
			{
				output.append("\n");
			}
		}
		printf("%s", output.c_str());
	}

	EPoShaderFlags refresh_shader_via_flags(SPoSlangResources &inOutResources, SPoSlangState &inOutState, char const *slangShaderPath)
	{
		using namespace NPoSlangBehavior;
		using namespace NPoSlangPrivate;

		uint8_t flags = (uint8_t)EPoShaderFlags::None;
		std::filesystem::path slangShaderFilesystemPath = slangShaderPath;
		SPoSlangSession &poSession = inOutResources.mGraphicsSession;
		SPoShaderCollectionState &collection = inOutState.mShaderCollection;

		int shaderIndex = get_index_of_shader(collection.mPaths, slangShaderFilesystemPath);
		bool isExistingShader = shaderIndex >= 0;
		std::error_code code;
		bool isExistingFile = std::filesystem::exists(slangShaderFilesystemPath, code);
		if (!isExistingFile)
		{
			if (isExistingShader && code.value() == 0)
			{
				EPoShaderFlags const changedFlags = collection.mUpdateInfo[shaderIndex].mFlags;
				remove_and_swap_shader(inOutState, poSession, collection, shaderIndex);
				return changedFlags;
			}
			else
			{
				flags |= static_cast<uint8_t>(EPoShaderFlags::Error);
			}
		}
		std::filesystem::file_time_type latestWriteTime = isExistingFile ? std::filesystem::last_write_time(slangShaderFilesystemPath, code) : std::filesystem::file_time_type();
		if (code.value() != 0)
		{
			return EPoShaderFlags::None; // file error could be timing error, defer doing anything with this until next update
		}
		if (isExistingShader && collection.mUpdateInfo[shaderIndex].mTime == latestWriteTime)
		{
			return EPoShaderFlags::None; // no refresh necessary ie nothing changed
		}

		if (poSession.mpSessionInstance.get() == nullptr)
		{
			poSession = create_hot_reload_session({}, inOutResources.mpGlobalSession, &slangShaderPath, 1);
		}
		// shader is newer so refresh the session to clear cache
		else if (isExistingShader)
		{
			SPoSlangSession oldSession = std::move(poSession);
			SPoShaderCollectionState oldCollection = std::move(collection);
			poSession = create_hot_reload_session(oldSession, inOutResources.mpGlobalSession, &slangShaderPath, 1);
			int const oldGeneration = inOutState.mGlobalGeneration;
			collection = {};
			inOutState.mGlobalGeneration = ((inOutState.mGlobalGeneration / SPoSlangSettings::skMaxShaderModules) + 1) * SPoSlangSettings::skMaxShaderModules;
			EPoShaderFlags resultFlags = EPoShaderFlags::None;
			for (int i = 0; i < oldCollection.mPaths.size(); ++i)
			{
				std::filesystem::path &filePath = oldCollection.mPaths[i];
				std::string s = filePath.string();
				EPoShaderFlags recursiveResult = refresh_shader_via_flags(inOutResources, inOutState, s.c_str());
				if (is_shader_flag_present(recursiveResult, EPoShaderFlags::Error))
				{
					int newIndex = get_index_of_shader(collection.mPaths, s);
					std::swap(poSession.mShaderModules[newIndex], oldSession.mShaderModules[i]);
					collection.mUpdateInfo[newIndex].mFlags = static_cast<EPoShaderFlags>(static_cast<uint8_t>(oldCollection.mUpdateInfo[i].mFlags) | static_cast<uint8_t>(EPoShaderFlags::Error));
				}
				if (filePath == slangShaderFilesystemPath)
				{
					resultFlags = recursiveResult;
				}
			}
			cleanup_modules(oldSession.mShaderModules, oldCollection, inOutState.mDevice);
			return resultFlags;
		}

		slang::ISession &session = *(poSession.mpSessionInstance.get());

		slang::IModule *slangModule = isExistingFile ? load_module(session, slangShaderPath) : nullptr;

		Slang::ComPtr<slang::IEntryPoint> vertexEntryPoint;
		Slang::ComPtr<slang::IEntryPoint> fragmentEntryPoint;
		Slang::ComPtr<slang::IEntryPoint> computeEntryPoint;

		Slang::ComPtr<slang::IBlob> vertexCode;
		Slang::ComPtr<slang::IBlob> fragmentCode;
		Slang::ComPtr<slang::IBlob> computeCode;

		Slang::ComPtr<slang::IComponentType> composedGraphicsProgram;
		Slang::ComPtr<slang::IComponentType> composedComputeProgram;
		if (slangModule == nullptr)
		{
			flags |= static_cast<uint8_t>(EPoShaderFlags::Error);
		}
		else
		{
			// We query for different entry points by names and map and flag them accordingly
			static char const *skVertexEntryName = "vertex";
			static char const *skFragmentEntryName = "fragment";
			static char const *skComputeEntryName = "compute";
			size_t length = 0;
			for (int entryIndex = 0; entryIndex < slangModule->getDefinedEntryPointCount(); ++entryIndex)
			{
				slang::IEntryPoint *pEntryPoint = nullptr;
				slangModule->getDefinedEntryPoint(entryIndex, &pEntryPoint);
				char const *shaderEntryType = pEntryPoint->getFunctionReflection()->findAttributeByName(inOutResources.mpGlobalSession.get(), "shader")->getArgumentValueString(0, &length);
				if (strcmp(shaderEntryType, "vertex") == 0)
				{
					*(vertexEntryPoint.writeRef()) = pEntryPoint;
				}
				else if (strcmp(shaderEntryType, "fragment") == 0)
				{
					*(fragmentEntryPoint.writeRef()) = pEntryPoint;
				}
				else if (strcmp(shaderEntryType, "compute") == 0)
				{
					*(computeEntryPoint.writeRef()) = pEntryPoint;
				}
			}

			// for now one function but will break up
			if (vertexEntryPoint && fragmentEntryPoint)
			{
				// Build out the vertex + fragment program

				std::vector<slang::IComponentType *> componentTypes;
				componentTypes.push_back(slangModule);
				componentTypes.push_back(vertexEntryPoint);
				componentTypes.push_back(fragmentEntryPoint);
				SlangResult result;
				{
					Slang::ComPtr<slang::IBlob> diagnosticBlob;
					result = session.createCompositeComponentType(
						componentTypes.data(),
						componentTypes.size(),
						composedGraphicsProgram.writeRef(),
						diagnosticBlob.writeRef());
					if (diagnosticBlob != nullptr)
					{
						printf("slang compose program diagnostics reported : %s", (char *)diagnosticBlob->getBufferPointer());
					}
					if (!SLANG_SUCCEEDED(result))
					{
						flags |= static_cast<uint8_t>(EPoShaderFlags::Error);
					}
					else
					{
						print_program_reflection_hierarchy(composedGraphicsProgram->getLayout());
						// Well defined slang behavior : the order of entrypoints in the componentTypes will match the order in the composedProgram
						//	This behavior means that we can rely on getEntryPointCode's spirIndex arg to match accordingly
						int spirIndex = 0;
						for (auto spir : { vertexCode.writeRef(), fragmentCode.writeRef() })
						{
							Slang::ComPtr<slang::IBlob> diagnosticBlob;
							result = composedGraphicsProgram->getEntryPointCode(
								spirIndex,
								0,
								spir,
								diagnosticBlob.writeRef()
							);
							spirIndex++;
							if (diagnosticBlob != nullptr)
							{
								printf("slang compose program diagnostics reported : %s", (char *)diagnosticBlob->getBufferPointer());
							}
							if (!SLANG_SUCCEEDED(result))
							{
								flags |= static_cast<uint8_t>(EPoShaderFlags::Error);
								composedGraphicsProgram.setNull();
								break;
							}
						}
						if (SLANG_SUCCEEDED(result))
						{
							flags |= static_cast<uint8_t>(EPoShaderFlags::VertexAndFragment);
						}
					}
				}
			}

			if (computeEntryPoint)
			{
				std::vector<slang::IComponentType *> componentTypes;
				componentTypes.push_back(slangModule);
				componentTypes.push_back(computeEntryPoint);
				SlangResult result;
				{
					Slang::ComPtr<slang::IBlob> diagnosticBlob;
					result = session.createCompositeComponentType(
						componentTypes.data(),
						componentTypes.size(),
						composedComputeProgram.writeRef(),
						diagnosticBlob.writeRef());
					if (diagnosticBlob != nullptr)
					{
						printf("graphics slang compose program diagnostics reported : %s", (char *)diagnosticBlob->getBufferPointer());
					}
				}
				if (!SLANG_SUCCEEDED(result))
				{
					flags |= static_cast<uint8_t>(EPoShaderFlags::Error);
					composedComputeProgram.setNull();
				}
				else
				{
					print_program_reflection_hierarchy(composedComputeProgram->getLayout());
					Slang::ComPtr<slang::IBlob> diagnosticBlob;
					result = composedComputeProgram->getEntryPointCode(
						0,
						0,
						computeCode.writeRef(),
						diagnosticBlob.writeRef()
					);
					if (diagnosticBlob != nullptr)
					{
						printf("compute slang compose program diagnostics reported : %s", (char *)diagnosticBlob->getBufferPointer());
					}
					if (!SLANG_SUCCEEDED(result))
					{
						flags |= static_cast<uint8_t>(EPoShaderFlags::Error);
						composedComputeProgram.setNull();
					}
					else
					{
						flags |= static_cast<uint8_t>(EPoShaderFlags::Compute);
					}
				}
			}
		}

		{
			uint8_t changedFlags = flags;
			if (!isExistingShader)
			{
				poSession.mShaderModules.emplace_back();
				collection.mPaths.push_back(slangShaderFilesystemPath);
				collection.mUpdateInfo.push_back({
					.mTime = latestWriteTime,
					.mCurrentGeneration = 0,
					.mFlags = static_cast<EPoShaderFlags>(flags) });
				shaderIndex = static_cast<int>(poSession.mShaderModules.size() - 1);
			}
			else
			{
				collection.mUpdateInfo[shaderIndex].mTime = latestWriteTime;
				changedFlags = static_cast<uint8_t>(collection.mUpdateInfo[shaderIndex].mFlags) ^ flags;
				collection.mUpdateInfo[shaderIndex].mFlags = static_cast<EPoShaderFlags>(flags);
				if (is_shader_flag_present(flags, EPoShaderFlags::Error))
				{
					return EPoShaderFlags::Error;
				}
				collection.mUpdateInfo[shaderIndex].mCurrentGeneration++;
			}
			++(inOutState.mGlobalGeneration);
			VkShaderModule &vertexModule = poSession.mShaderModules[shaderIndex].mVertexShaderModule;
			VkShaderModule &fragmentModule = poSession.mShaderModules[shaderIndex].mFragmentShaderModule;
			VkShaderModule &computeModule = poSession.mShaderModules[shaderIndex].mComputeShaderModule;
			SPoSlangProgram &graphicsProgram = poSession.mShaderModules[shaderIndex].mGraphicsProgram;
			SPoSlangProgram &computeProgram = poSession.mShaderModules[shaderIndex].mComputeProgram;
			Slang::ComPtr<slang::IComponentType> &pGraphicsProgram = poSession.mShaderModules[shaderIndex].mGraphicsProgram.mpComponent;
			Slang::ComPtr<slang::IComponentType> &pComputeProgram = poSession.mShaderModules[shaderIndex].mComputeProgram.mpComponent;
			if (isExistingShader)
			{
				if (vertexModule != VK_NULL_HANDLE)
				{
					vkDestroyShaderModule(inOutState.mDevice, vertexModule, nullptr);
					vertexModule = VK_NULL_HANDLE;
				}
				if (fragmentModule != VK_NULL_HANDLE)
				{
					vkDestroyShaderModule(inOutState.mDevice, fragmentModule, nullptr);
					fragmentModule = VK_NULL_HANDLE;
				}
				if (computeModule != VK_NULL_HANDLE)
				{
					vkDestroyShaderModule(inOutState.mDevice, computeModule, nullptr);
					computeModule = VK_NULL_HANDLE;
				}
				graphicsProgram.mpComponent.setNull();
				computeProgram.mpComponent.setNull();
			}
			bool const hasVertexShader = is_shader_flag_present(flags, EPoShaderFlags::Vertex);
			if (hasVertexShader)
			{
				vertexModule = create_shader_module(inOutState.mDevice, vertexCode);
			}
			if (is_shader_flag_present(flags, EPoShaderFlags::Fragment))
			{
				fragmentModule = create_shader_module(inOutState.mDevice, fragmentCode);
				if (hasVertexShader)
				{
					graphicsProgram.mDescription = NPoPipelineLayoutBuilder::build_layout_description(graphicsProgram.mParameters, composedGraphicsProgram->getLayout());
					graphicsProgram.mpComponent = std::move(composedGraphicsProgram);
					NPoPipelineLayoutBuilder::build_layouts(graphicsProgram.mSetLayouts, graphicsProgram.mPipelineLayout, inOutState.mDevice, inOutState.mLimits, graphicsProgram.mDescription);
				}
			}
			if (is_shader_flag_present(flags, EPoShaderFlags::Compute))
			{
				computeModule = create_shader_module(inOutState.mDevice, computeCode);
				computeProgram.mDescription = NPoPipelineLayoutBuilder::build_layout_description(computeProgram.mParameters, composedComputeProgram->getLayout());
				computeProgram.mpComponent = std::move(composedComputeProgram);
				NPoPipelineLayoutBuilder::build_layouts(computeProgram.mSetLayouts, computeProgram.mPipelineLayout, inOutState.mDevice, inOutState.mLimits, computeProgram.mDescription);
			}
			poSession.mShaderModules[shaderIndex].mpModule = slangModule;
			flags |= changedFlags;
		}
		return static_cast<EPoShaderFlags>(flags);
	}

}
SPoSlangState NPoSlangBehavior::init(SPoSlangResources &outResources, SPoSlangSettings const &settings, VkDevice device, VkPhysicalDeviceLimits const &limits)
{
	using namespace NPoSlangPrivate;
	SPoSlangState state = {};
	state.mDevice = device;
	state.mLimits = limits;

    auto result = slang::createGlobalSession(&(settings.mGlobalDescription), outResources.mpGlobalSession.writeRef());
    if (!SLANG_SUCCEEDED(result))
    {
	    throw std::runtime_error("failed to setup slang compilation!");
    }

	// TODO : make config that has each shader path
	refresh_graphics_shader(outResources, state, settings.mSlangDefaultShader);

    return state;
}

bool NPoSlangBehavior::refresh_compute_shader(SPoSlangResources &inOutResources, SPoSlangState &inOutState, char const *slangShaderPath)
{
	using namespace NPoSlangPrivate;
	EPoShaderFlags const result = refresh_shader_via_flags(inOutResources, inOutState, slangShaderPath);
	return is_shader_flag_present(static_cast<uint8_t>(result), EPoShaderFlags::Compute);
}

bool NPoSlangBehavior::refresh_graphics_shader(SPoSlangResources &inOutResources, SPoSlangState &inOutState, char const *slangShaderPath)
{
	using namespace NPoSlangPrivate;
	EPoShaderFlags const result = refresh_shader_via_flags(inOutResources, inOutState, slangShaderPath);
	return is_shader_flag_present(static_cast<uint8_t>(result), EPoShaderFlags::VertexAndFragment);
}

void NPoSlangBehavior::get_current_compute_shader(VkShaderModule &outCompute, Slang::ComPtr<slang::IComponentType> &pOutCompositeProgram, SPoSlangState const &state, SPoSlangResources &resources, char const *pShaderFile)
{
	using namespace NPoSlangPrivate;
	int const shaderIndex = get_index_of_shader(state.mShaderCollection.mPaths, pShaderFile);
	bool const isExistingShader = shaderIndex >= 0;
	SPoSlangShaderModule const *poModule;
	if (SPoShaderUpdateInfo const *pUpdateInfo = get_shader_data(poModule, resources, state, pShaderFile))
	{
		if (is_shader_flag_present(pUpdateInfo->mFlags, EPoShaderFlags::Compute))
		{
			outCompute = poModule->mComputeShaderModule;
			pOutCompositeProgram = poModule->mComputeProgram.mpComponent;
			return;
		}
	}
	throw std::runtime_error("failed to get currrent compute shader!");

}

void NPoSlangBehavior::get_current_graphics_shaders(VkShaderModule &outVertex, VkShaderModule &outFragment, SPoSlangState const &state, SPoSlangResources &resources, char const *pShaderFile)
{
	using namespace NPoSlangPrivate;
	int const shaderIndex = get_index_of_shader(state.mShaderCollection.mPaths, pShaderFile);
	bool const isExistingShader = shaderIndex >= 0;
	SPoSlangShaderModule const *poModule;
	if (SPoShaderUpdateInfo const *pUpdateInfo = get_shader_data(poModule, resources, state, pShaderFile))
	{
		if (is_shader_flag_present(pUpdateInfo->mFlags, EPoShaderFlags::VertexAndFragment))
		{
			outVertex = poModule->mVertexShaderModule;
			outFragment = poModule->mFragmentShaderModule;
			return;
		}
	}
	// TODO : add missing shader material so that it is obvious it's not intended to have this
	get_current_default_shaders(outVertex, outFragment, state, resources);
}

void NPoSlangBehavior::get_current_graphics_layout(VkPipelineLayout &outLayout, SPoSlangState const &state, SPoSlangResources &resources, char const *pShaderFile)
{
	using namespace NPoSlangPrivate;
	int const shaderIndex = get_index_of_shader(state.mShaderCollection.mPaths, pShaderFile);
	bool const isExistingShader = shaderIndex >= 0;
	SPoSlangShaderModule const *poModule;
	if (SPoShaderUpdateInfo const *pUpdateInfo = get_shader_data(poModule, resources, state, pShaderFile))
	{
		if (is_shader_flag_present(pUpdateInfo->mFlags, EPoShaderFlags::VertexAndFragment))
		{
			outLayout = poModule->mGraphicsProgram.mPipelineLayout;
			return;
		}
	}
	for (int i = 0; i < state.mShaderCollection.mUpdateInfo.size(); ++i)
	{
		if (is_shader_flag_present(state.mShaderCollection.mUpdateInfo[i].mFlags,
			EPoShaderFlags::VertexAndFragment))
		{
			outLayout = resources.mGraphicsSession.mShaderModules[i].mGraphicsProgram.mPipelineLayout;
			return;
		}
	}
	throw std::runtime_error("failed to get currrent default graphics shaders!");
}

SPoShaderUpdateInfo const *NPoSlangBehavior::get_shader_data(SPoSlangShaderModule const *&outPoModule, SPoSlangResources const &resources, SPoSlangState const &state, char const *pShaderFile)
{
	using namespace NPoSlangPrivate;
	int const shaderIndex = get_index_of_shader(state.mShaderCollection.mPaths, pShaderFile);
	if (shaderIndex >= 0)
	{
		outPoModule = &(resources.mGraphicsSession.mShaderModules[shaderIndex]);
		return &(state.mShaderCollection.mUpdateInfo[shaderIndex]);
	}
	outPoModule = nullptr;
	return nullptr;
}

void NPoSlangBehavior::get_current_default_shaders(VkShaderModule &outVertex, VkShaderModule &outFragment, SPoSlangState const &state, SPoSlangResources &resources)
{
	for (int i = 0; i < state.mShaderCollection.mUpdateInfo.size(); ++i)
	{
		if (is_shader_flag_present(state.mShaderCollection.mUpdateInfo[i].mFlags, 
			EPoShaderFlags::VertexAndFragment))
		{
			outVertex = resources.mGraphicsSession.mShaderModules[i].mVertexShaderModule;
			outFragment = resources.mGraphicsSession.mShaderModules[i].mFragmentShaderModule;
			return;
		}
	}
	throw std::runtime_error("failed to get currrent default graphics shaders!");
}

void NPoSlangBehavior::cleanup(SPoSlangResources &inOutResources, SPoSlangState &inOutState, SPoSlangSettings const &settings)
{
	NPoSlangPrivate::cleanup_modules(inOutResources.mGraphicsSession.mShaderModules, inOutState.mShaderCollection, inOutState.mDevice);
	inOutResources = {};
	inOutState = {};
}

