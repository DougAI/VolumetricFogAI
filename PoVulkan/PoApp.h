#pragma once

#include "PoWindow.h"
#include "PoVulkan.h"
#include "PoVulkanDevice.h"
#include "PoGame.h"

#include <chrono>
#include <mutex>

struct SPoWindowResizeCommand
{
	struct SPoVulkanDeviceSettings const *mpSettings = nullptr;
	struct SPoVulkanDeviceResources *mpResources = nullptr;
	struct SPoVulkanDeviceState *mpState = nullptr;
};

enum class EPoAppPhase
{
	Initializing,
	Looping,
	CleaningUp,
	ShutDown,
};

struct SPoAppSettings
{
	SPoWindowSettings mWindow;
	SPoVulkanSettings mVulkan;
	SPoVulkanDeviceSettings mDevice;
};

struct SPoAppState
{
	EPoAppPhase mPhase = EPoAppPhase::Initializing;
	int mFrame = 0;
	std::vector<SPoGameState> mGames;
	std::vector<SPoWindowState> mWindows;
	SPoVulkanState mVulkan;
	SPoVulkanDeviceState mDevice;
	bool mShouldExit = false;
	SPoWindowResizeCommand mResizeCommand = {};
	std::chrono::time_point<std::chrono::steady_clock> mStartTime = {};
	std::chrono::time_point<std::chrono::steady_clock> mCurrentTime = {};
	float mTimeSinceStart = 0.0f;
	float mDeltaTime = 0.0f;
};

struct SPoAppResources
{
	std::vector<SPoWindowResources> mWindows;
	SPoVulkanResources mVulkan = {};
	SPoVulkanDeviceResources mDevice = {};
};

namespace NPoAppBehavior
{
	void run(SPoAppResources &inOutResources, SPoAppState &inOutState, SPoAppSettings const &settings);
}