

#include "PoApp.h"
#include "PoVulkan.h"

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_vulkan.h"
#include <thread>
#include <mutex>
#include <chrono>
#include <random>
#include "PoReflectionDemo.h"

namespace NPoAppPrivate
{
	template <typename t>
	t get_random_t()
	{
		return static_cast<t>(std::rand() / static_cast<t>(RAND_MAX));
	}

	float vec3_dot(glm::vec3 const &a, glm::vec3 const &b)
	{
		return a.x * b.x + a.y * b.y + a.z * b.z;
	}

	float vec3_magnitude(glm::vec3 const &v)
	{
		return sqrtf(vec3_dot(v, v));
	}

	void get_all_files(std::vector<std::string> &inOutFiles, std::filesystem::path baseDirectory, std::string ext)
	{
		std::error_code code;
		if (std::filesystem::exists(baseDirectory, code) && std::filesystem::is_directory(baseDirectory, code))
		{
			if (code.value() != 0)
			{
				inOutFiles = {};
				return;
			}
			for (auto const &entry : std::filesystem::recursive_directory_iterator(baseDirectory, code))
			{
				if (code.value() != 0)
				{
					inOutFiles = {};
					return;
				}
				bool const isRegularFile = std::filesystem::is_regular_file(entry, code);
				if (code.value() != 0)
				{
					inOutFiles = {};
					return;
				}
				if (isRegularFile)
				{
					if (entry.path().extension() == ext)
					{
						inOutFiles.push_back(entry.path().string());
					}
				}
			}
		}
	}

	void tickgui(SPoAppResources &resources, SPoAppState &state, SPoAppSettings const &settings)
	{
		for (SPoVulkanWindowState const &windowState : state.mDevice.mWindowStateVector)
		{
			if (windowState.mFogCapture.mCaptureActive || windowState.mFogReplay.mActive)
			{
				return; // headless capture: no ImGui frames (nothing is presented)
			}
		}
		std::mutex &imGuiGuard = NPoGuiBehavior::get_global_gui_context_lock();
		while (imGuiGuard.try_lock() == false);
		for (int windowIndex = 0; windowIndex < state.mDevice.mWindowStateVector.size(); ++windowIndex)
		{
			ImGui::SetCurrentContext(resources.mDevice.mWindowResourcesVector[windowIndex].mGui.mpContext);
			static bool my_tool_active = true;
			static float my_color[4] = { 1.0, 0.0, 1.0, 1.0 };
			ImGuiIO &io = ImGui::GetIO();
			ImGui_ImplVulkan_NewFrame();
			ImGui_ImplGlfw_NewFrame();
			ImGui::NewFrame();
			SPoVulkanWindowState &windowRenderState = state.mDevice.mWindowStateVector[windowIndex];
			if (my_tool_active)
			{
				// Create a window called "My First Tool", with a menu bar.
				ImGui::Begin("My First Tool", &my_tool_active, ImGuiWindowFlags_MenuBar);
				if (ImGui::BeginMenuBar())
				{
					if (ImGui::BeginMenu("File"))
					{
						if (ImGui::MenuItem("Open..", "Ctrl+O")) { /* Do stuff */ }
						if (ImGui::MenuItem("Save", "Ctrl+S")) { /* Do stuff */ }
						if (ImGui::MenuItem("Close", "Ctrl+W")) { my_tool_active = false; }
						ImGui::EndMenu();
					}
					ImGui::EndMenuBar();
				}
				if (ImGui::CollapsingHeader("model selection"))
				{
					std::vector<std::string> modelFiles;
					std::filesystem::path baseModelDirectory = "models/";
					std::string modelExt = ".obj";
					get_all_files(modelFiles, baseModelDirectory, modelExt);
					for (int modelIndex = 0; modelIndex < modelFiles.size(); ++modelIndex)
					{
						if (NPoMeshBehavior::get_mesh_asset(nullptr, resources.mDevice.mMeshCollection, state.mDevice.mMeshCollection, modelFiles[modelIndex].c_str()) == nullptr)
						{
							NPoMeshBehavior::refresh_mesh_asset(resources.mDevice.mMeshCollection, state.mDevice.mMeshCollection, modelFiles[modelIndex].c_str());
						}
					}
					for (int gameObjectIndex = 0; gameObjectIndex < windowRenderState.mGameObjects.size(); ++gameObjectIndex)
					{
						int modelIndex = -1;
						for (int index = 0; index < modelFiles.size(); ++index)
						{
							if (modelFiles.size())
							{
								if (modelFiles[index] == windowRenderState.mGameObjects[gameObjectIndex].mModel)
								{
									modelIndex = index;
									break;
								}
							}
						}
						if (modelIndex < 0 || modelIndex >= modelFiles.size())
						{
							modelIndex = 0;
							windowRenderState.mGameObjects[gameObjectIndex].mModel = modelFiles[modelIndex];
						}
						static char const *skDefault = "Model Selection Dropdown##";
						char pName[sizeof(skDefault) + 200] = { 0 };
						sprintf_s(pName, sizeof(pName), "%s%d", skDefault, gameObjectIndex);
						if (ImGui::BeginCombo(pName, modelFiles[modelIndex].c_str()))
						{
							for (int i = 0; i < modelFiles.size(); ++i)
							{
								bool const isSelected = modelIndex == i;

								if (ImGui::Selectable(modelFiles[i].c_str(), isSelected))
								{
									modelIndex = i;
									windowRenderState.mGameObjects[gameObjectIndex].mModel = modelFiles[modelIndex];
								}

								if (isSelected)
								{
									ImGui::SetItemDefaultFocus();
								}
							}
							ImGui::EndCombo();
						}
					}
				}
				if (ImGui::CollapsingHeader("texture selection"))
				{
					std::vector<std::string> textureFiles;
					std::filesystem::path baseTextureDirectory = "textures/";
					std::string jpgExt = ".jpg";
					std::string pngExt = ".png";
					get_all_files(textureFiles, baseTextureDirectory, jpgExt);
					get_all_files(textureFiles, baseTextureDirectory, pngExt);
					for (int textureIndex = 0; textureIndex < textureFiles.size(); ++textureIndex)
					{
						NPoTextureBehavior::refresh_texture_asset(resources.mDevice.mTextureCollection, state.mDevice.mTextureCollection, textureFiles[textureIndex].c_str());
					}
					for (int gameObjectIndex = 0; gameObjectIndex < windowRenderState.mGameObjects.size(); ++gameObjectIndex)
					{
						int textureIndex = -1;
						for (int index = 0; index < textureFiles.size(); ++index)
						{
							if (textureFiles.size())
							{
								if (textureFiles[index] == windowRenderState.mGameObjects[gameObjectIndex].mTexture.mTexture)
								{
									textureIndex = index;
									break;
								}
							}
						}
						if (textureIndex < 0 || textureIndex >= textureFiles.size())
						{
							textureIndex = 0;
							windowRenderState.mGameObjects[gameObjectIndex].mTexture.mTexture = textureFiles[textureIndex];
						}
						static char const *skDefault = "Texture Selection Dropdown##";
						char pName[sizeof(skDefault) + 200] = { 0 };
						sprintf_s(pName, sizeof(pName), "%s%d", skDefault, gameObjectIndex);
						if (ImGui::BeginCombo(pName, textureFiles[textureIndex].c_str()))
						{
							for (int i = 0; i < textureFiles.size(); ++i)
							{
								bool const isSelected = textureIndex == i;

								if (ImGui::Selectable(textureFiles[i].c_str(), isSelected))
								{
									textureIndex = i;
									windowRenderState.mGameObjects[gameObjectIndex].mTexture.mTexture = textureFiles[textureIndex];
								}
								if (ImGui::IsItemHovered())
								{
									int matchIndex = static_cast<int>(state.mDevice.mTextureCollection.mPaths.size()) - 1;
									for (; matchIndex >= 0; --matchIndex)
									{
										if (state.mDevice.mTextureCollection.mPaths[matchIndex] == textureFiles[i])
										{
											std::string referencesOutput;
											for (auto &frameIndexState : state.mDevice.mTextureCollection.mTexturesStates[matchIndex])
											{
												referencesOutput.append("generation id\t: \t");
												referencesOutput.append(std::to_string(frameIndexState.mGeneration));
												referencesOutput.append("\treferences\t: \t");
												referencesOutput.append(std::to_string(frameIndexState.mReferences));
												referencesOutput.append("\n\n");
											}
											ImGui::SetTooltip(referencesOutput.c_str());
											break;
										}
									}
								}

								if (isSelected)
								{
									ImGui::SetItemDefaultFocus();
								}
							}
							ImGui::EndCombo();
						}
					}
				}
				if (ImGui::CollapsingHeader("shader selection"))
				{
					std::vector<std::string> shaderFiles;
					std::filesystem::path baseShaderDirectory = "shaders/";
					std::string shaderExt = ".slang";
					get_all_files(shaderFiles, baseShaderDirectory, shaderExt);
					for (int shaderIndex = static_cast<int>(shaderFiles.size()) - 1; shaderIndex >= 0 ; --shaderIndex)
					{
						NPoSlangBehavior::refresh_graphics_shader(resources.mDevice.mSlang, state.mDevice.mSlang, shaderFiles[shaderIndex].c_str());
						SPoSlangShaderModule const *pPoModule;
						SPoShaderUpdateInfo const *pUpdateInfo = NPoSlangBehavior::get_shader_data(pPoModule, resources.mDevice.mSlang, state.mDevice.mSlang, shaderFiles[shaderIndex].c_str());
						if (pUpdateInfo == nullptr || 
							!is_shader_flag_present(pUpdateInfo->mFlags, EPoShaderFlags::VertexAndFragment))
						{
							shaderFiles[shaderIndex] = shaderFiles[shaderFiles.size() - 1];
							shaderFiles.pop_back();
							continue; // warning : removal occurred be careful of invalid memory
						}
					}
					int defaultIndex = 0;
					for (; defaultIndex < shaderFiles.size(); ++defaultIndex)
					{
						if (shaderFiles.size())
						{
							if (shaderFiles[defaultIndex] == settings.mDevice.mSlang.mSlangDefaultShader)
							{
								break;
							}
						}
					}

					if (shaderFiles.size() > 0)
					{
						for (int gameObjectIndex = 0; gameObjectIndex < windowRenderState.mGameObjects.size(); ++gameObjectIndex)
						{
							int shaderIndex = defaultIndex;
							for (int index = 0; index < shaderFiles.size(); ++index)
							{
								if (shaderFiles.size())
								{
									if (shaderFiles[index] == windowRenderState.mGameObjects[gameObjectIndex].mShader)
									{
										shaderIndex = index;
										break;
									}
								}
							}
							if (shaderIndex < 0 || shaderIndex >= shaderFiles.size())
							{
								shaderIndex = 0;
								windowRenderState.mGameObjects[gameObjectIndex].mShader = shaderFiles[shaderIndex];
								NPoSlangBehavior::refresh_graphics_shader(resources.mDevice.mSlang, state.mDevice.mSlang,
									shaderFiles[shaderIndex].c_str());
							}
							static char const *skDefault = "Shader Selection Dropdown##";
							char pName[sizeof(skDefault) + 200] = { 0 };
							sprintf_s(pName, sizeof(pName), "%s%d", skDefault, gameObjectIndex);
							if (ImGui::BeginCombo(pName, shaderFiles[shaderIndex].c_str()))
							{
								for (int i = 0; i < shaderFiles.size(); ++i)
								{
									bool const isSelected = shaderIndex == i;

									if (ImGui::Selectable(shaderFiles[i].c_str(), isSelected))
									{
										shaderIndex = i;
										windowRenderState.mGameObjects[gameObjectIndex].mShader = shaderFiles[shaderIndex];
										NPoSlangBehavior::refresh_graphics_shader(resources.mDevice.mSlang, state.mDevice.mSlang,
											shaderFiles[shaderIndex].c_str());
									}

									if (isSelected)
									{
										ImGui::SetItemDefaultFocus();
									}
								}
								ImGui::EndCombo();
							}
						}
					}
				}
				// Edit a color stored as 4 floats
				ImGui::ColorEdit4("Color", my_color);

				// Generate samples and plot them
				float samples[100];
				for (int n = 0; n < 100; n++)
					samples[n] = sinf(n * 0.2f + static_cast<float>(ImGui::GetTime()) * 1.5f);
				ImGui::PlotLines("Samples", samples, 100);

				// Display contents in a scrolling region
				ImGui::TextColored(ImVec4(1, 1, 0, 1), "Important Stuff");
				ImGui::BeginChild("Scrolling");
				for (int n = 0; n < 50; n++)
					ImGui::Text("%04d: Some text", n);
				ImGui::EndChild();
				ImGui::End();
			}
			{
				// GPU timing overlay, pinned to the top-left of the main window
				ImGuiViewport const *pMainViewport = ImGui::GetMainViewport();
				ImGui::SetNextWindowPos(ImVec2(pMainViewport->WorkPos.x + 10.0f, pMainViewport->WorkPos.y + 10.0f), ImGuiCond_Always);
				ImGui::SetNextWindowViewport(pMainViewport->ID);
				ImGui::SetNextWindowBgAlpha(0.75f);
				ImGuiWindowFlags const overlayFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
					ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove;
				if (ImGui::Begin("GPU timings", nullptr, overlayFlags))
				{
					SPoGpuCaps const &caps = state.mDevice.mGpuCaps;
					ImGui::Text("%s", caps.mDeviceName.c_str());
					ImGui::Text("coopMat %s | fp16 %s | memModel %s", caps.mHasCoopMat ? "yes" : "no",
						caps.mHasFloat16 ? "yes" : "no", caps.mHasMemoryModel ? "yes" : "no");
					ImGui::Text("CPU frame %.2f ms", state.mDeltaTime * 1000.0f);
					NPoGpuTimerBehavior::draw_imgui(windowRenderState.mGpuTimer);
					ImGui::Separator();
					NPoFogSceneBehavior::draw_imgui(windowRenderState.mFogScene);
					NPoFogNetBehavior::draw_imgui(windowRenderState.mFogNet);
					NPoFogCaptureBehavior::draw_imgui(windowRenderState.mFogCapture);
				}
				ImGui::End();
			}
			ImGui::Render();
			if (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable)
			{
				ImGui::UpdatePlatformWindows();
				ImGui::RenderPlatformWindowsDefault();
			}

		}
		imGuiGuard.unlock();
	}

	void run_app_loop(SPoAppState &state, SPoAppResources &resources, bool &shouldExit, SPoAppSettings const &settings)
	{

		++(state.mFrame);
		std::chrono::time_point const currentTime = std::chrono::high_resolution_clock::now();
		state.mDeltaTime = std::chrono::duration<float, std::chrono::seconds::period>(currentTime - state.mCurrentTime).count();
		state.mTimeSinceStart = std::chrono::duration<float, std::chrono::seconds::period>(currentTime - state.mStartTime).count();
		state.mCurrentTime = currentTime;

		// TEST CODE FOR MAKING SURE NO GLOBAL STATE IS CARRYING ACROSS AND OR BEING VIOLATED
		//if (state.mFrame < 5)
		//{
		//	state.mWindows.push_back(NPoWindowBehavior::init(resources.mWindows.emplace_back(), settings.mWindow));
		//	NPoVulkanDeviceBehavior::add_window(resources.mDevice, state.mDevice, settings.mDevice, resources.mWindows.back().mpWindow);
		//}

		for (size_t windowIndex = resources.mWindows.size(); windowIndex > 0; )
		{
			--windowIndex;
			bool const shouldClose = NPoWindowBehavior::should_close(resources.mWindows[windowIndex]);

			state.mShouldExit = state.mShouldExit || (shouldClose && windowIndex == 0);
			if (state.mShouldExit)
			{
				break;
			}
			if (shouldClose)
			{
				vkDeviceWaitIdle(resources.mDevice.mLogicalDevice);
				NPoVulkanDeviceBehavior::close_window(resources.mDevice, state.mDevice, settings.mDevice, resources.mWindows[windowIndex].mpWindow);
				NPoWindowBehavior::cleanup(resources.mWindows[windowIndex], state.mWindows[windowIndex], settings.mWindow);
				size_t const endIndex = resources.mWindows.size() - 1;
				resources.mWindows[windowIndex] = std::move(resources.mWindows[endIndex]);
				state.mWindows[windowIndex] = std::move(state.mWindows[endIndex]);
				resources.mWindows.pop_back();
				state.mWindows.pop_back();
			}
		}
	}

	void run_game_loop(SPoAppState &state, SPoAppResources &resources, bool const shouldExit, SPoAppSettings const &settings)
	{
		srand(static_cast<unsigned int>(time(nullptr)));

		for (int i = 0; i < state.mGames.size(); ++i)
		{
			SPoGameState &gameState = state.mGames[i];

			// tick game state
		}

		for (int i = 0; i < state.mGames.size(); ++i)
		{
			SPoGameState const &gameState = state.mGames[i];
			SPoWindowState &windowState = state.mWindows[i];
			// copy game state into window state for rendering
		}
	}

	void run_render_loop(SPoAppState &state, SPoAppResources &resources, bool const shouldExit, SPoAppSettings const &settings)
	{
		if (state.mFrame % 50 == 0)
		{
			std::vector<std::filesystem::path> copyOfPaths = state.mDevice.mSlang.mShaderCollection.mPaths;
			for (auto path : copyOfPaths)
			{
				std::string strpath = path.string();
				NPoSlangBehavior::refresh_graphics_shader(resources.mDevice.mSlang, state.mDevice.mSlang, strpath.c_str());
			}
			NPoMeshBehavior::refresh_mesh_asset(resources.mDevice.mMeshCollection, state.mDevice.mMeshCollection, settings.mDevice.mMeshCollection.mMesh.mDefaultPath.c_str());
		}
		// we have two options. I think the sanest thing is to...
		// have every window cache it's imgui commands and then flush each batch at render
		NPoVulkanDeviceBehavior::draw_window_frames(resources.mDevice, state.mDevice, settings.mDevice);
	}
}


void NPoAppBehavior::run(SPoAppResources &resources, SPoAppState &state, SPoAppSettings const &settings)
{
	bool &shouldExit = state.mShouldExit;
	SPoWindowResizeCommand &resizeCommand = state.mResizeCommand;
	int &frame = state.mFrame;

	auto getPrimaryWindowFunc = [&]() -> SPoWindowResources &
		{
			for (int i = 0; i < resources.mWindows.size(); ++i)
			{
				if (i == 0)
				{
					return resources.mWindows[i];
				}
			}
			throw std::runtime_error("No primary window found!");
		};
	switch (state.mPhase)
	{
	case EPoAppPhase::Initializing:
	{
		state.mVulkan = NPoVulkanBehavior::init(resources.mVulkan, settings.mVulkan);

		state.mWindows.push_back(NPoWindowBehavior::init(resources.mWindows.emplace_back(), settings.mWindow));
		GLFWwindow *pWindow = resources.mWindows.back().mpWindow;
		state.mDevice = NPoVulkanDeviceBehavior::init(resources.mDevice, settings.mDevice, resources.mVulkan.mInstance, pWindow);
		state.mStartTime = std::chrono::high_resolution_clock::now();
		resizeCommand.mpResources = &resources.mDevice;
		resizeCommand.mpSettings = &settings.mDevice;
		resizeCommand.mpState = &state.mDevice;
		glfwSetWindowUserPointer(pWindow, &resizeCommand);
		if (NPoSlangBehavior::refresh_compute_shader(resources.mDevice.mSlang, state.mDevice.mSlang, "shaders/parameter_block_demo.slang"))
		{
			using namespace NPoPipelineLayoutBuilder;
			using namespace NPoReflectionDemo;
			using namespace NPoShaderCursor;
			VkPhysicalDeviceProperties deviceProperties;
			vkGetPhysicalDeviceProperties(state.mDevice.mPhysicalDevice, &deviceProperties);

			VkShaderModule computeModule;
			Slang::ComPtr<slang::IComponentType> compositeProgram;
			NPoSlangBehavior::get_current_compute_shader(computeModule, compositeProgram, state.mDevice.mSlang, resources.mDevice.mSlang, "shaders/parameter_block_demo.slang");


			SProgramParameters programParameters;
			SLayoutDescription description = build_layout_description(programParameters, compositeProgram->getLayout());
			CPipelineLayouts pipelineLayoutBuilder = CPipelineLayouts::CreatePipelineLayouts(resources.mDevice.mLogicalDevice, deviceProperties.limits, description);
			NPoReflectionDemo::run_demo(resources.mDevice, state.mDevice, settings.mDevice, description, pipelineLayoutBuilder, programParameters, computeModule);

		}
	}

	state.mPhase = EPoAppPhase::Looping;
	break;
	case EPoAppPhase::Looping:
	{
		glfwPollEvents();
		NPoAppPrivate::run_app_loop(state, resources, shouldExit, settings);
		if (state.mShouldExit)
		{
			state.mPhase = EPoAppPhase::CleaningUp;
		}
		else
		{
			NPoAppPrivate::tickgui(resources, state, const_cast<SPoAppSettings &>(settings));
			NPoAppPrivate::run_game_loop(state, resources, shouldExit, settings);
			NPoAppPrivate::run_render_loop(state, resources, shouldExit, settings);
		}

	}
	break;
	case EPoAppPhase::CleaningUp:

		vkDeviceWaitIdle(resources.mDevice.mLogicalDevice);

		glfwSetWindowUserPointer(getPrimaryWindowFunc().mpWindow, nullptr);

		NPoVulkanDeviceBehavior::cleanup(resources.mDevice, state.mDevice, settings.mDevice);

		for (size_t i = resources.mWindows.size(); i > 0;)
		{
			--i;
			NPoWindowBehavior::cleanup(resources.mWindows[i], state.mWindows[i], settings.mWindow);
		}

		NPoVulkanBehavior::cleanup(resources.mVulkan, state.mVulkan, settings.mVulkan);
		state.mPhase = EPoAppPhase::ShutDown;
		break;
	}
}
