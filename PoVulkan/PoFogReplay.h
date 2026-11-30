#pragma once

/* Replay / dump mode for validating the in-engine neural passes against PyTorch.
*
*	PO_REPLAY=<capture>/seq_XXXX  PO_REPLAY_OUT=<dir>  [PO_REPLAY_FRAMES=8] [PO_REPLAY_MODE=4 (neural) | 3 (temporal)]
*	(requires PO_RES to match the capture resolution)
*
*	For each captured frame the engine skips the shadow / scene / 1-spp passes and instead uploads the
*	captured inputs (noisy half-res fog, full-res linear depth -> D32 NDC depth, full-res motion, light
*	intensity), runs Pass 2 + U-Net + KPCN + composite exactly as in the live renderer, copies every
*	stage back and writes them as float16 .npy:
*	  fNNNN_x.npy          [h, w, 16]  network input (Pass 2 output)
*	  fNNNN_head.npy       [h, w, 16]  network head
*	  fNNNN_warped.npy     [h, w, 4]   warped history
*	  fNNNN_history.npy    [h, w, 4]   blended half-res result (next frame's history)
*	  fNNNN_hidden.npy     [h, w, 4]   new hidden state
*	  fNNNN_depth_half.npy [h, w]      engine half-res linear depth
*	  fNNNN_fog_full.npy   [H, W, 4]   bilateral-upsampled output (normalised rgb + T)
*	training/compare_engine.py runs the PyTorch model on the same frames and compares stage by stage.
*
*	PO_REPLAY=live [PO_REPLAY_PRIME=120]: no upload. The live renderer runs as configured (window size,
*	PO_CAMERA_PATH, PO_FOG_COMPOSITE) and the same stages are dumped for PO_REPLAY_FRAMES frames after the warm-up.
*	For debugging the live path (e.g. NaN in the recurrent state). Frames are written synchronously, so the real-time
*	camera moves further between dumped frames than at the normal frame rate.
*/

#include "PoGlfw.h"
#include "PoFogScene.h"
#include "PoFogNet.h"

#include <string>
#include <vector>

struct SPoFogReplayState
{
	bool mActive = false;
	bool mDone = false;
	bool mFrameUploaded = false;   // this loop iteration replays a frame
	bool mLive = false;            // PO_REPLAY=live: no upload, dump the live renderer's stages after a warm-up
	std::string mSequenceDir;
	std::string mOutDir;
	uint32_t mFrames = 8;
	uint32_t mFrame = 0;
	int mPrimeFrames = 3;
	float mIntensity = 1.0f;
	EPoFogCompositeSource mMode = EPoFogCompositeSource::Neural;
};

struct SPoFogReplayResources
{
	VkBuffer mUpload = VK_NULL_HANDLE;
	VkDeviceMemory mUploadMemory = VK_NULL_HANDLE;
	void *mpUpload = nullptr;
	VkBuffer mReadback = VK_NULL_HANDLE;
	VkDeviceMemory mReadbackMemory = VK_NULL_HANDLE;
	void *mpReadback = nullptr;
};

namespace NPoFogReplayBehavior
{
	SPoFogReplayState init(SPoFogReplayResources &outResources, VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties,
		SPoFogSceneState const &fogState, SPoFogNetState const &netState);
	void cleanup(SPoFogReplayResources &inOutResources, SPoFogReplayState &inOutState, VkDevice device);

	// CPU: loads the next captured frame into the upload buffer and configures the fog state.
	// Returns true when this loop iteration replays a frame.
	bool begin_frame(SPoFogReplayState &inOutState, SPoFogReplayResources &resources, SPoFogSceneState &inOutFogState);
	void record_upload(VkCommandBuffer cmd, SPoFogReplayState const &state, SPoFogReplayResources const &resources,
		SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources);
	void record_readback(VkCommandBuffer cmd, SPoFogReplayState const &state, SPoFogReplayResources const &resources,
		SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources, SPoFogNetState const &netState, SPoFogNetResources const &netResources);
	// After the submit: waits idle, writes the .npy files. Returns true when the replay is finished.
	bool after_submit(SPoFogReplayState &inOutState, SPoFogReplayResources const &resources, VkDevice device,
		SPoFogSceneState const &fogState, SPoFogNetState const &netState);
}
