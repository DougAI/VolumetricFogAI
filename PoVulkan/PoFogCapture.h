#pragma once

/* Frame driver for the fog demo: simulation clock, scripted camera paths, randomised fog
*	sequences and the training-data capture mode.
*
*	Interactive: the sim clock follows real time (frozen while the reference accumulates); the camera
*	is Doug's fixed view or one of the scripted paths (ImGui / PO_CAMERA_PATH=0..4, PO_CAMERA_SEED).
*
*	Capture (PO_CAPTURE=<dir>, PO_CAPTURE_SEQS=N, PO_CAPTURE_LEN=16, PO_CAPTURE_SPP=1024,
*	PO_CAPTURE_SEED=1, PO_CAPTURE_SPP_PER_FRAME=32): deterministic clock (dt = 1/60 per sim frame).
*	Each sequence gets a random camera path + fog/light parameters. Frame -1 is a warm-up so frame 0
*	has valid motion/history. For every saved frame the renderer:
*	  1. renders the scene + 1-spp half-res fog once,
*	  2. accumulates PO_CAPTURE_SPP full-res reference samples over several loop iterations without
*	     advancing the simulation (scene passes skipped, depth ping-pong not flipped),
*	  3. copies noisy fog, depth, motion and the reference (plus a half-spp snapshot for the
*	     convergence estimate) to a host buffer, waits idle and writes .npy files (float16).
*
*	Output layout: <dir>/seq_XXXX/{params.json, fNNNN_<name>.npy}
*	  noisy        [H/2, W/2, 4]  rgb in-scatter, a transmittance (1 spp, blue-noise jitter)
*	  depth        [H,   W]       linear view-space depth (distance along the view axis; far for sky)
*	  depth_half   [H/2, W/2]     linear depth of the nearest surface in each 2x2 footprint
*	  motion       [H,   W,   2]  current UV - previous UV
*	  reference    [H,   W,   4]  mean of PO_CAPTURE_SPP samples (rgb in-scatter, a transmittance)
*	  froxel       [H,   W,   4]  only with PO_FOG_COMPOSITE=5: froxel baseline (normalised rgb * 8 / intensity, a T)
*	PO_CAPTURE_ONLY=3,9,...: capture only these sequence indices (seeding is per sequence, so they reproduce a full run).
*	Temporal histories (froxel volume) restart at each new sequence.
*/

#include "PoGlfw.h"
#include "PoGlm.h"
#include "PoFogScene.h"

#include <cstdint>
#include <string>
#include <vector>

enum class EPoCameraPath : int
{
	Fixed = 0,   // Doug's original view
	Orbit,
	Dolly,
	Strafe,
	FastPan,
	Count
};

struct SPoCameraPathParams
{
	EPoCameraPath mPath = EPoCameraPath::Fixed;
	uint32_t mSeed = 1;
	float mRadius = 2.0f;
	float mHeight = 0.5f;
	float mSpeed = 0.5f;     // rad/s (orbit, pan) or m/s (dolly, strafe)
	float mPhase = 0.0f;     // start angle
	float mTimeOffset = 0.0f;
	float mFovDegrees = 75.0f;
};

// What the renderer should do this loop iteration.
struct SPoFogFramePlan
{
	glm::mat4 mView = glm::mat4(1.0f);
	float mFovDegrees = 90.0f;
	float mSimTime = 0.0f;
	uint64_t mSimFrame = 0;
	bool mRenderScene = true;        // shadow + scene + 1-spp fog
	bool mResetReference = false;
	uint32_t mReferenceSamples = 0;  // full-res reference samples to add this iteration
	bool mAdvance = true;            // flip depth ping-pong / previous matrices after this iteration
	bool mSnapshot = false;          // copy the reference accumulation (convergence estimate)
	bool mReadback = false;          // copy all outputs; written to disk after the submit
};

struct SPoFogCaptureSettings
{
	float mFixedDt = 1.0f / 60.0f;
};

struct SPoFogCaptureState
{
	// camera paths orbit a fixed sphere latched after a couple of warm-up frames (the scene's AABB-based
	// sphere changes as objects animate, which would make the camera wobble)
	glm::vec4 mCameraSphere = glm::vec4(0.0f);
	uint32_t mPrimeFrames = 2;

	// interactive
	SPoCameraPathParams mInteractiveCamera = {};
	bool mPauseClock = false;
	double mSimTime = 0.0;
	uint64_t mSimFrame = 0;

	// capture
	bool mCaptureActive = false;
	bool mCaptureDone = false;
	std::string mDirectory;
	uint32_t mSequences = 4;
	uint32_t mLength = 16;
	uint32_t mSpp = 128;
	uint32_t mSnapshotSpp = 64;      // convergence snapshot (PO_CAPTURE_SNAPSHOT_SPP, default spp/2)
	uint32_t mSppPerIteration = 32;
	uint32_t mBaseSeed = 1;
	uint32_t mSequence = 0;
	int32_t mFrame = -1;             // -1 = warm-up
	bool mAccumulating = false;
	SPoCameraPathParams mCamera = {};
	SPoFogMedium mMedium = {};
	SPoFogLight mLight = {};
	std::string mFrameLog;           // per-frame json entries of the current sequence

	// statistics
	double mStartSeconds = 0.0;
	double mSequenceStartSeconds = 0.0;
	uint64_t mBytesWritten = 0;
	uint32_t mFramesWritten = 0;
	std::vector<double> mConvergence;    // per frame: rel. L1 difference spp/2 vs spp (rgb)
	std::vector<double> mConvergenceT;   // same for transmittance
	bool mPendingReadback = false;
	bool mFinishPending = false;      // every sequence was already on disk (resume)
	bool mAborted = false;            // refused to capture (focus mesh missing); exits without writing
	std::vector<uint32_t> mOnly;      // PO_CAPTURE_ONLY=3,9,...: capture only these sequence indices (others are skipped)
	bool mCaptureFroxel = false;      // PO_FOG_COMPOSITE=5 at start-up: also run and write the froxel baseline
	uint32_t mSkipped = 0;
	uint32_t mCapturedSequences = 0;
	bool mPendingSnapshot = false;
};

struct SPoFogCaptureResources
{
	VkBuffer mReadback = VK_NULL_HANDLE;
	VkDeviceMemory mReadbackMemory = VK_NULL_HANDLE;
	void *mpReadbackMapped = nullptr;
	VkDeviceSize mReadbackSize = 0;
	bool mReadbackCoherent = true;
};

namespace NPoFogCaptureBehavior
{
	SPoFogCaptureState init(SPoFogCaptureResources &outResources, SPoFogCaptureSettings const &settings,
		VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, SPoFogSceneState const &fogState);
	void cleanup(SPoFogCaptureResources &inOutResources, SPoFogCaptureState &inOutState, VkDevice device);

	glm::mat4 camera_view(SPoCameraPathParams const &params, glm::vec4 const &sceneSphere, float time);
	SPoCameraPathParams random_camera(uint32_t seed, EPoCameraPath path, glm::vec4 const &sceneSphere);

	// Decides the camera / clock / work for this loop iteration and applies capture parameters to fogState.
	SPoFogFramePlan plan_frame(SPoFogCaptureState &inOutState, SPoFogCaptureSettings const &settings, SPoFogSceneState &inOutFogState, float realDt);
	// Records the copies requested by the plan (after the fog passes).
	void record_readback(VkCommandBuffer cmd, SPoFogFramePlan const &plan, SPoFogCaptureState &inOutState, SPoFogCaptureResources const &resources,
		SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources);
	// After the frame was submitted: waits for the GPU and writes files if a readback was recorded.
	// Returns true when the capture has finished (the app should exit).
	bool after_submit(SPoFogCaptureState &inOutState, SPoFogCaptureResources const &resources, VkDevice device,
		SPoFogFramePlan const &plan, SPoFogSceneState const &fogState);

	void draw_imgui(SPoFogCaptureState &inOutState);
}
