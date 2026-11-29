#pragma once

/* GPU timestamp profiler.
*	One VkQueryPool per window, partitioned into one slice per frame in flight.
*	Usage per frame (frameIndex = the frame-in-flight slot):
*	  after vkWaitForFences(frame fence): collect(...)       -> reads the slot's previous results
*	  at the start of the command buffer: begin_frame(...)   -> resets the slot's queries
*	  around work:                        int s = begin_scope(...); ...; end_scope(..., s);
*	Results are exposed as named scopes in milliseconds (last value + exponential moving average).
*/

#include "PoGlfw.h"

#include <array>
#include <vector>

struct SPoGpuTimerSettings
{
	static constexpr uint32_t skMaxScopes = 32;
	float mSmoothing = 0.05f; // EMA weight of the newest sample
	uint32_t mLogEveryNFrames = 240; // 0 disables the stdout log
};

struct SPoGpuTimerScopeResult
{
	char const *mpName = nullptr; // must point at a string literal / static storage
	double mLastMs = 0.0;
	double mAverageMs = 0.0;
};

struct SPoGpuTimerFrameSlot
{
	uint32_t mQueryCount = 0;
	std::array<char const *, SPoGpuTimerSettings::skMaxScopes> mScopeNames = {};
	bool mHasPendingResults = false;
};

struct SPoGpuTimerState
{
	bool mEnabled = false;
	uint32_t mFramesInFlight = 0;
	double mTimestampPeriodNs = 1.0;
	uint64_t mValidMask = ~0ull;
	std::vector<SPoGpuTimerFrameSlot> mSlots;
	int mCurrentSlot = -1;
	uint64_t mCollectCount = 0;
	std::vector<SPoGpuTimerScopeResult> mResults; // stable order of first appearance
};

struct SPoGpuTimerResources
{
	VkQueryPool mQueryPool = VK_NULL_HANDLE;
};

namespace NPoGpuTimerBehavior
{
	SPoGpuTimerState init(SPoGpuTimerResources &outResources, VkDevice device, uint32_t framesInFlight,
		bool timestampsSupported, float timestampPeriodNs, uint32_t timestampValidBits);
	void cleanup(SPoGpuTimerResources &inOutResources, SPoGpuTimerState &inOutState, VkDevice device);

	// Call after the slot's fence has been waited on. Non-blocking (no WAIT flag).
	void collect(SPoGpuTimerState &inOutState, SPoGpuTimerResources const &resources, VkDevice device, uint32_t frameIndex, SPoGpuTimerSettings const &settings);
	// Call at the beginning of the command buffer for this slot, outside any rendering scope.
	void begin_frame(SPoGpuTimerState &inOutState, SPoGpuTimerResources const &resources, VkCommandBuffer cmd, uint32_t frameIndex);
	// Returns a scope id (or -1 when disabled / out of queries).
	int begin_scope(SPoGpuTimerState &inOutState, SPoGpuTimerResources const &resources, VkCommandBuffer cmd, char const *pStaticName);
	void end_scope(SPoGpuTimerState &inOutState, SPoGpuTimerResources const &resources, VkCommandBuffer cmd, int scopeId);

	// Draws the timing table inside the current ImGui window.
	void draw_imgui(SPoGpuTimerState const &state);
}
