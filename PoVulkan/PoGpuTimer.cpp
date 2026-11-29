#include "PoGpuTimer.h"

#include "imgui.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace NPoGpuTimerPrivate
{
	constexpr uint32_t gk_queries_per_slot = SPoGpuTimerSettings::skMaxScopes * 2;

	SPoGpuTimerScopeResult &find_or_add(std::vector<SPoGpuTimerScopeResult> &results, char const *pName)
	{
		for (SPoGpuTimerScopeResult &r : results)
		{
			if (r.mpName == pName || std::strcmp(r.mpName, pName) == 0)
			{
				return r;
			}
		}
		SPoGpuTimerScopeResult &r = results.emplace_back();
		r.mpName = pName;
		return r;
	}
}

SPoGpuTimerState NPoGpuTimerBehavior::init(SPoGpuTimerResources &outResources, VkDevice device, uint32_t framesInFlight,
	bool timestampsSupported, float timestampPeriodNs, uint32_t timestampValidBits)
{
	using namespace NPoGpuTimerPrivate;
	SPoGpuTimerState state;
	state.mFramesInFlight = framesInFlight;
	state.mSlots.resize(framesInFlight);
	state.mTimestampPeriodNs = timestampPeriodNs;
	state.mValidMask = timestampValidBits >= 64 ? ~0ull : ((1ull << timestampValidBits) - 1ull);
	state.mEnabled = timestampsSupported && framesInFlight > 0;
	if (!state.mEnabled)
	{
		return state;
	}

	VkQueryPoolCreateInfo info{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
	info.queryType = VK_QUERY_TYPE_TIMESTAMP;
	info.queryCount = gk_queries_per_slot * framesInFlight;
	if (vkCreateQueryPool(device, &info, nullptr, &outResources.mQueryPool) != VK_SUCCESS)
	{
		throw std::runtime_error("failed to create timestamp query pool!");
	}
	return state;
}

void NPoGpuTimerBehavior::cleanup(SPoGpuTimerResources &inOutResources, SPoGpuTimerState &inOutState, VkDevice device)
{
	if (inOutResources.mQueryPool != VK_NULL_HANDLE)
	{
		vkDestroyQueryPool(device, inOutResources.mQueryPool, nullptr);
	}
	inOutResources = {};
	inOutState = {};
}

void NPoGpuTimerBehavior::collect(SPoGpuTimerState &inOutState, SPoGpuTimerResources const &resources, VkDevice device, uint32_t frameIndex, SPoGpuTimerSettings const &settings)
{
	using namespace NPoGpuTimerPrivate;
	if (!inOutState.mEnabled || frameIndex >= inOutState.mSlots.size())
	{
		return;
	}
	SPoGpuTimerFrameSlot &slot = inOutState.mSlots[frameIndex];
	if (!slot.mHasPendingResults || slot.mQueryCount == 0)
	{
		return;
	}
	slot.mHasPendingResults = false;

	// [value, availability] pairs, 64-bit each
	uint64_t data[gk_queries_per_slot * 2] = {};
	uint32_t const queryCount = slot.mQueryCount * 2;
	VkResult const result = vkGetQueryPoolResults(device, resources.mQueryPool, frameIndex * gk_queries_per_slot, queryCount,
		sizeof(data), data, sizeof(uint64_t) * 2, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
	if (result != VK_SUCCESS && result != VK_NOT_READY)
	{
		return;
	}

	for (uint32_t scope = 0; scope < slot.mQueryCount; ++scope)
	{
		uint64_t const *pBegin = &data[(scope * 2 + 0) * 2];
		uint64_t const *pEnd = &data[(scope * 2 + 1) * 2];
		if (pBegin[1] == 0 || pEnd[1] == 0)
		{
			continue; // not available
		}
		uint64_t const ticks = ((pEnd[0] & inOutState.mValidMask) - (pBegin[0] & inOutState.mValidMask)) & inOutState.mValidMask;
		double const ms = static_cast<double>(ticks) * inOutState.mTimestampPeriodNs * 1e-6;
		SPoGpuTimerScopeResult &r = find_or_add(inOutState.mResults, slot.mScopeNames[scope]);
		r.mAverageMs = (r.mLastMs == 0.0 && r.mAverageMs == 0.0) ? ms : (r.mAverageMs + (ms - r.mAverageMs) * settings.mSmoothing);
		r.mLastMs = ms;
	}

	// periodic stdout log so scripted benchmark runs can scrape timings without the UI
	if (settings.mLogEveryNFrames > 0 && (++inOutState.mCollectCount % settings.mLogEveryNFrames) == 0)
	{
		std::printf("[GpuTimer]");
		for (SPoGpuTimerScopeResult const &r : inOutState.mResults)
		{
			std::printf(" %s=%.4fms", r.mpName, r.mAverageMs);
		}
		std::printf("\n");
		std::fflush(stdout);
	}
}

void NPoGpuTimerBehavior::begin_frame(SPoGpuTimerState &inOutState, SPoGpuTimerResources const &resources, VkCommandBuffer cmd, uint32_t frameIndex)
{
	using namespace NPoGpuTimerPrivate;
	inOutState.mCurrentSlot = -1;
	if (!inOutState.mEnabled || frameIndex >= inOutState.mSlots.size())
	{
		return;
	}
	inOutState.mCurrentSlot = static_cast<int>(frameIndex);
	SPoGpuTimerFrameSlot &slot = inOutState.mSlots[frameIndex];
	slot.mQueryCount = 0;
	slot.mHasPendingResults = false;
	vkCmdResetQueryPool(cmd, resources.mQueryPool, frameIndex * gk_queries_per_slot, gk_queries_per_slot);
}

int NPoGpuTimerBehavior::begin_scope(SPoGpuTimerState &inOutState, SPoGpuTimerResources const &resources, VkCommandBuffer cmd, char const *pStaticName)
{
	using namespace NPoGpuTimerPrivate;
	if (inOutState.mCurrentSlot < 0)
	{
		return -1;
	}
	SPoGpuTimerFrameSlot &slot = inOutState.mSlots[inOutState.mCurrentSlot];
	if (slot.mQueryCount >= SPoGpuTimerSettings::skMaxScopes)
	{
		return -1;
	}
	int const scope = static_cast<int>(slot.mQueryCount++);
	slot.mScopeNames[scope] = pStaticName;
	uint32_t const query = inOutState.mCurrentSlot * gk_queries_per_slot + scope * 2;
	vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, resources.mQueryPool, query);
	return scope;
}

void NPoGpuTimerBehavior::end_scope(SPoGpuTimerState &inOutState, SPoGpuTimerResources const &resources, VkCommandBuffer cmd, int scopeId)
{
	using namespace NPoGpuTimerPrivate;
	if (inOutState.mCurrentSlot < 0 || scopeId < 0)
	{
		return;
	}
	SPoGpuTimerFrameSlot &slot = inOutState.mSlots[inOutState.mCurrentSlot];
	uint32_t const query = inOutState.mCurrentSlot * gk_queries_per_slot + scopeId * 2 + 1;
	vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, resources.mQueryPool, query);
	slot.mHasPendingResults = true;
}

void NPoGpuTimerBehavior::draw_imgui(SPoGpuTimerState const &state)
{
	if (!state.mEnabled)
	{
		ImGui::TextUnformatted("GPU timestamps not supported");
		return;
	}
	if (ImGui::BeginTable("gpu_timings", 3, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit))
	{
		ImGui::TableSetupColumn("scope");
		ImGui::TableSetupColumn("ms (avg)");
		ImGui::TableSetupColumn("ms (last)");
		ImGui::TableHeadersRow();
		for (SPoGpuTimerScopeResult const &r : state.mResults)
		{
			ImGui::TableNextRow();
			ImGui::TableSetColumnIndex(0); ImGui::TextUnformatted(r.mpName);
			ImGui::TableSetColumnIndex(1); ImGui::Text("%.3f", r.mAverageMs);
			ImGui::TableSetColumnIndex(2); ImGui::Text("%.3f", r.mLastMs);
		}
		ImGui::EndTable();
	}
}
