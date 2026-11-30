#include "PoFogCapture.h"
#include "PoVulkanDevice.h"

#include "imgui.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

namespace NPoFogCapturePrivate
{
	std::string get_env(char const *pName)
	{
		char buffer[512] = {};
		size_t length = 0;
		if (getenv_s(&length, buffer, sizeof(buffer), pName) != 0)
		{
			return {};
		}
		return std::string(buffer);
	}

	uint32_t env_uint(char const *pName, uint32_t fallback)
	{
		std::string const value = get_env(pName);
		return value.empty() ? fallback : static_cast<uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
	}

	double now_seconds()
	{
		return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
	}

	VkDeviceSize align_up(VkDeviceSize value, VkDeviceSize alignment)
	{
		return (value + alignment - 1) / alignment * alignment;
	}

	// readback buffer sections
	struct SLayout
	{
		VkDeviceSize mNoisy = 0, mDepth = 0, mMotion = 0, mReference = 0, mSnapshot = 0, mFroxel = 0, mTotal = 0;
	};

	SLayout layout_for(SPoFogSceneState const &fogState)
	{
		VkDeviceSize const full = static_cast<VkDeviceSize>(fogState.mExtent.width) * fogState.mExtent.height;
		VkDeviceSize const half = static_cast<VkDeviceSize>(fogState.mHalfExtent.width) * fogState.mHalfExtent.height;
		SLayout layout;
		layout.mNoisy = 0;
		layout.mDepth = align_up(layout.mNoisy + half * 8, 256);
		layout.mMotion = align_up(layout.mDepth + full * 4, 256);
		layout.mReference = align_up(layout.mMotion + full * 4, 256);
		layout.mSnapshot = align_up(layout.mReference + full * 16, 256);
		layout.mFroxel = align_up(layout.mSnapshot + full * 16, 256);
		layout.mTotal = align_up(layout.mFroxel + full * 8, 256);
		return layout;
	}

	// IEEE 754 binary32 -> binary16, round to nearest even
	uint16_t float_to_half(float value)
	{
		uint32_t x;
		std::memcpy(&x, &value, sizeof(x));
		uint32_t const sign = (x >> 16) & 0x8000u;
		uint32_t const exponent = (x >> 23) & 0xffu;
		uint32_t mantissa = x & 0x7fffffu;
		if (exponent == 0xffu)
		{
			return static_cast<uint16_t>(sign | 0x7c00u | (mantissa ? 0x200u : 0u));
		}
		int const e = static_cast<int>(exponent) - 127 + 15;
		if (e >= 31)
		{
			return static_cast<uint16_t>(sign | 0x7c00u);
		}
		if (e <= 0)
		{
			if (e < -10)
			{
				return static_cast<uint16_t>(sign);
			}
			mantissa |= 0x800000u;
			uint32_t const shift = static_cast<uint32_t>(14 - e);
			uint32_t h = mantissa >> shift;
			uint32_t const remainder = mantissa & ((1u << shift) - 1u);
			uint32_t const halfway = 1u << (shift - 1u);
			if (remainder > halfway || (remainder == halfway && (h & 1u)))
			{
				++h;
			}
			return static_cast<uint16_t>(sign | h);
		}
		uint32_t h = (static_cast<uint32_t>(e) << 10) | (mantissa >> 13);
		uint32_t const remainder = mantissa & 0x1fffu;
		if (remainder > 0x1000u || (remainder == 0x1000u && (h & 1u)))
		{
			++h; // may carry into the exponent (correct rounding, up to inf)
		}
		return static_cast<uint16_t>(sign | h);
	}

	// NumPy .npy v1.0 writer for little-endian float16 arrays
	uint64_t write_npy_f16(std::filesystem::path const &path, uint16_t const *pData, std::vector<size_t> const &shape)
	{
		std::ostringstream header;
		header << "{'descr': '<f2', 'fortran_order': False, 'shape': (";
		size_t count = 1;
		for (size_t i = 0; i < shape.size(); ++i)
		{
			header << shape[i] << (shape.size() == 1 ? "," : (i + 1 < shape.size() ? ", " : ""));
			count *= shape[i];
		}
		header << "), }";
		std::string text = header.str();
		size_t const preamble = 10; // magic(6) + version(2) + header length(2)
		size_t const padded = ((preamble + text.size() + 1 + 63) / 64) * 64;
		text.append(padded - preamble - text.size() - 1, ' ');
		text.push_back('\n');

		std::ofstream file(path, std::ios::binary);
		char const magic[8] = { '\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0 };
		file.write(magic, sizeof(magic));
		uint16_t const headerLength = static_cast<uint16_t>(text.size());
		file.write(reinterpret_cast<char const *>(&headerLength), sizeof(headerLength));
		file.write(text.data(), static_cast<std::streamsize>(text.size()));
		file.write(reinterpret_cast<char const *>(pData), static_cast<std::streamsize>(count * sizeof(uint16_t)));
		return preamble + text.size() + count * sizeof(uint16_t);
	}

	float linearize(float d, float n, float f)
	{
		return n * f / (f - d * (f - n));
	}

	char const *path_name(EPoCameraPath path)
	{
		switch (path)
		{
		case EPoCameraPath::Orbit: return "orbit";
		case EPoCameraPath::Dolly: return "dolly";
		case EPoCameraPath::Strafe: return "strafe";
		case EPoCameraPath::FastPan: return "fast_pan";
		default: return "fixed";
		}
	}

	std::string mat_json(glm::mat4 const &m)
	{
		std::ostringstream s;
		s.precision(9);
		s << "[";
		for (int c = 0; c < 4; ++c)
		{
			for (int r = 0; r < 4; ++r)
			{
				s << m[c][r] << ((c == 3 && r == 3) ? "" : ", ");
			}
		}
		s << "]";
		return s.str();
	}

	std::string vec3_json(glm::vec3 const &v)
	{
		std::ostringstream s;
		s.precision(9);
		s << "[" << v.x << ", " << v.y << ", " << v.z << "]";
		return s.str();
	}

	void randomize_sequence(SPoFogCaptureState &inOutState, glm::vec4 const &sceneSphere)
	{
		uint32_t const seed = inOutState.mBaseSeed * 7919u + inOutState.mSequence * 104729u + 1u;
		std::mt19937 rng(seed);
		std::uniform_real_distribution<float> u(0.0f, 1.0f);
		auto range = [&](float a, float b) { return a + (b - a) * u(rng); };

		EPoCameraPath const path = static_cast<EPoCameraPath>(1 + (inOutState.mSequence % 4)); // cycle orbit/dolly/strafe/pan
		inOutState.mCamera = NPoFogCaptureBehavior::random_camera(seed, path, sceneSphere);

		SPoFogMedium &m = inOutState.mMedium;
		m = SPoFogMedium{};
		m.mBaseDensity = range(0.0f, 0.12f);
		m.mHeightDensity = range(0.2f, 1.2f);
		m.mHeightFalloff = range(1.0f, 4.0f);
		m.mHeightReference = range(-0.5f, 0.3f);
		m.mNoiseScale = range(1.5f, 4.0f);
		m.mNoiseStrength = range(0.3f, 0.9f);
		m.mNoiseDetail = range(0.2f, 0.9f);
		m.mAnisotropy = range(0.2f, 0.8f);
		m.mAlbedo = glm::vec3(range(0.8f, 0.98f));
		m.mAmbient = range(0.01f, 0.08f);
		m.mWind = glm::vec3(range(-0.5f, 0.5f), range(-0.5f, 0.5f), range(-0.1f, 0.1f));

		SPoFogLight &l = inOutState.mLight;
		// light mostly travels towards +y so the back wall / pillars cast shafts across the scene
		float const azimuth = 1.5707963f + range(-1.1f, 1.1f);
		float const elevation = range(0.35f, 1.2f); // radians below the horizon
		l.mDirection = glm::normalize(glm::vec3(std::cos(azimuth) * std::cos(elevation), std::sin(azimuth) * std::cos(elevation), -std::sin(elevation)));
		l.mColor = glm::vec3(1.0f, range(0.85f, 1.0f), range(0.7f, 0.95f));
		l.mIntensity = range(4.0f, 10.0f);
	}

	std::string sequence_dir(SPoFogCaptureState const &state)
	{
		char name[32];
		std::snprintf(name, sizeof(name), "seq_%04u", state.mSequence);
		return (std::filesystem::path(state.mDirectory) / name).string();
	}

	void write_sequence_json(SPoFogCaptureState const &state, SPoFogSceneState const &fogState)
	{
		SPoFogMedium const &m = state.mMedium;
		SPoCameraPathParams const &c = state.mCamera;
		std::ofstream json(std::filesystem::path(sequence_dir(state)) / "params.json");
		json.precision(9);
		json << "{\n";
		json << "  \"sequence\": " << state.mSequence << ",\n";
		json << "  \"resolution\": [" << fogState.mExtent.width << ", " << fogState.mExtent.height << "],\n";
		json << "  \"half_resolution\": [" << fogState.mHalfExtent.width << ", " << fogState.mHalfExtent.height << "],\n";
		json << "  \"dt\": " << (1.0 / 60.0) << ",\n";
		json << "  \"camera_sphere\": [" << state.mCameraSphere.x << ", " << state.mCameraSphere.y << ", " << state.mCameraSphere.z << ", " << state.mCameraSphere.w << "],\n";
		json << "  \"near\": " << fogState.mNear << ", \"far\": " << fogState.mFar << ",\n";
		json << "  \"reference_spp\": " << state.mSpp << ", \"reference_steps\": " << m.mReferenceSteps << ", \"noisy_steps\": " << m.mSteps << ",\n";
		json << "  \"camera\": {\"path\": \"" << path_name(c.mPath) << "\", \"seed\": " << c.mSeed << ", \"radius\": " << c.mRadius
			<< ", \"height\": " << c.mHeight << ", \"speed\": " << c.mSpeed << ", \"phase\": " << c.mPhase
			<< ", \"time_offset\": " << c.mTimeOffset << ", \"fov_deg\": " << c.mFovDegrees << "},\n";
		json << "  \"medium\": {\"base_density\": " << m.mBaseDensity << ", \"height_density\": " << m.mHeightDensity
			<< ", \"height_falloff\": " << m.mHeightFalloff << ", \"height_reference\": " << m.mHeightReference
			<< ", \"noise_scale\": " << m.mNoiseScale << ", \"noise_strength\": " << m.mNoiseStrength << ", \"noise_detail\": " << m.mNoiseDetail
			<< ", \"anisotropy\": " << m.mAnisotropy << ", \"albedo\": " << vec3_json(m.mAlbedo)
			<< ", \"ambient\": " << m.mAmbient << ", \"max_distance\": " << m.mMaxDistance << ", \"wind\": " << vec3_json(m.mWind) << "},\n";
		json << "  \"light\": {\"direction\": " << vec3_json(state.mLight.mDirection) << ", \"color\": " << vec3_json(state.mLight.mColor)
			<< ", \"intensity\": " << state.mLight.mIntensity << "},\n";
		json << "  \"files\": {\"noisy\": \"[H/2,W/2,4] f16\", \"depth\": \"[H,W] f16 linear\", \"depth_half\": \"[H/2,W/2] f16 linear (nearest of 2x2)\", "
			<< "\"motion\": \"[H,W,2] f16 currUV-prevUV\", \"reference\": \"[H,W,4] f16 mean\"},\n";
		json << "  \"frames\": [\n" << state.mFrameLog << "\n  ]\n";
		json << "}\n";
	}
}

// =================================================================================================
SPoFogCaptureState NPoFogCaptureBehavior::init(SPoFogCaptureResources &outResources, SPoFogCaptureSettings const &settings,
	VkDevice device, VkPhysicalDeviceMemoryProperties const &memoryProperties, SPoFogSceneState const &fogState)
{
	using namespace NPoFogCapturePrivate;
	SPoFogCaptureState state;
	state.mCaptureFroxel = fogState.mCompositeSource == EPoFogCompositeSource::Froxel;
	std::string const path = get_env("PO_CAMERA_PATH");
	if (!path.empty())
	{
		int const p = std::atoi(path.c_str());
		if (p >= 0 && p < static_cast<int>(EPoCameraPath::Count))
		{
			state.mInteractiveCamera = random_camera(env_uint("PO_CAMERA_SEED", 1), static_cast<EPoCameraPath>(p), fogState.mSceneSphere);
		}
	}

	state.mDirectory = get_env("PO_CAPTURE");
	if (state.mDirectory.empty())
	{
		return state;
	}
	state.mSequences = std::max(1u, env_uint("PO_CAPTURE_SEQS", 4));
	state.mLength = std::max(1u, env_uint("PO_CAPTURE_LEN", 16));
	state.mSpp = std::max(2u, env_uint("PO_CAPTURE_SPP", 128));
	state.mSnapshotSpp = std::clamp(env_uint("PO_CAPTURE_SNAPSHOT_SPP", state.mSpp / 2), 1u, state.mSpp - 1);
	state.mSppPerIteration = std::max(1u, env_uint("PO_CAPTURE_SPP_PER_FRAME", 32));
	state.mBaseSeed = env_uint("PO_CAPTURE_SEED", 1);
	{
		std::stringstream only(get_env("PO_CAPTURE_ONLY"));
		std::string item;
		while (std::getline(only, item, ','))
		{
			if (!item.empty())
			{
				state.mOnly.push_back(static_cast<uint32_t>(std::stoul(item)));
			}
		}
	}

	SLayout const layout = layout_for(fogState);
	// npy sizes per saved frame (float16): noisy + depth + depth_half + motion + reference
	VkDeviceSize const full = static_cast<VkDeviceSize>(fogState.mExtent.width) * fogState.mExtent.height;
	VkDeviceSize const half = static_cast<VkDeviceSize>(fogState.mHalfExtent.width) * fogState.mHalfExtent.height;
	VkDeviceSize const bytesPerFrame = (half * 4 + full + half + full * 2 + full * 4) * 2;
	VkDeviceSize const totalBytes = bytesPerFrame * state.mSequences * state.mLength;
	std::error_code error;
	std::filesystem::create_directories(state.mDirectory, error);
	std::filesystem::space_info const space = std::filesystem::space(state.mDirectory, error);
	std::printf("[Capture] %s: %u sequences x %u frames, %u spp (%u per iteration), %ux%u\n", state.mDirectory.c_str(), state.mSequences, state.mLength,
		state.mSpp, state.mSppPerIteration, fogState.mExtent.width, fogState.mExtent.height);
	std::printf("[Capture] %.2f MB per frame, %.2f GB total, %.1f GB free\n", bytesPerFrame / 1048576.0, totalBytes / 1073741824.0,
		error ? -1.0 : space.available / 1073741824.0);
	std::fflush(stdout);
	if (!error && space.available < totalBytes * 2)
	{
		std::printf("[Capture] not enough free disk space (need 2x margin) - capture disabled\n");
		std::fflush(stdout);
		return state;
	}

	// host-visible readback buffer (cached when available)
	outResources.mReadbackSize = layout.mTotal;
	try
	{
		NPoVulkanDeviceBehavior::create_buffer(outResources.mReadback, outResources.mReadbackMemory, device, layout.mTotal, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, memoryProperties);
	}
	catch (...)
	{
		NPoVulkanDeviceBehavior::create_buffer(outResources.mReadback, outResources.mReadbackMemory, device, layout.mTotal, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memoryProperties);
	}
	vkMapMemory(device, outResources.mReadbackMemory, 0, layout.mTotal, 0, &outResources.mpReadbackMapped);

	state.mCaptureActive = true;
	state.mSequence = 0;
	// keep the machine and display awake for long captures (reset when the capture ends)
	SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED);
	state.mFrame = -1;
	state.mStartSeconds = now_seconds();
	return state;
}

void NPoFogCaptureBehavior::cleanup(SPoFogCaptureResources &inOutResources, SPoFogCaptureState &inOutState, VkDevice device)
{
	if (inOutState.mCaptureActive || inOutState.mCaptureDone)
	{
		SetThreadExecutionState(ES_CONTINUOUS);
	}
	if (inOutResources.mReadback != VK_NULL_HANDLE)
	{
		vkUnmapMemory(device, inOutResources.mReadbackMemory);
		vkDestroyBuffer(device, inOutResources.mReadback, nullptr);
		vkFreeMemory(device, inOutResources.mReadbackMemory, nullptr);
	}
	inOutResources = {};
	inOutState = {};
}

// =================================================================================================
// camera paths
// =================================================================================================
SPoCameraPathParams NPoFogCaptureBehavior::random_camera(uint32_t seed, EPoCameraPath path, glm::vec4 const &sceneSphere)
{
	std::mt19937 rng(seed * 2654435761u + static_cast<uint32_t>(path));
	std::uniform_real_distribution<float> u(0.0f, 1.0f);
	auto range = [&](float a, float b) { return a + (b - a) * u(rng); };
	(void)sceneSphere;
	float const r = 1.0f; // radius / height are stored relative to the scene radius (scaled in camera_view)
	SPoCameraPathParams p;
	p.mPath = path;
	p.mSeed = seed;
	p.mPhase = range(0.0f, 6.2831853f);
	p.mTimeOffset = range(0.0f, 20.0f);
	p.mFovDegrees = range(65.0f, 85.0f);
	// dolly / strafe / pan stay on the open +y side of the test scene (pillars and wall are at -y)
	if (path != EPoCameraPath::Orbit)
	{
		p.mPhase = range(0.25f, 0.75f) * 3.14159265f;
	}
	switch (path)
	{
	case EPoCameraPath::Orbit:
		p.mRadius = r * range(1.3f, 1.75f); // stays inside the pillar row (y = -2.24) for any angle
		p.mHeight = r * range(0.05f, 0.8f);
		p.mSpeed = range(0.4f, 1.2f) * (u(rng) < 0.5f ? -1.0f : 1.0f);
		break;
	case EPoCameraPath::Dolly:
		p.mRadius = r * range(2.0f, 2.6f);
		p.mHeight = r * range(0.1f, 0.6f);
		p.mSpeed = range(0.6f, 1.6f);
		break;
	case EPoCameraPath::Strafe:
		p.mRadius = r * range(1.6f, 2.2f);
		p.mHeight = r * range(0.1f, 0.6f);
		p.mSpeed = range(0.6f, 1.6f) * (u(rng) < 0.5f ? -1.0f : 1.0f);
		break;
	case EPoCameraPath::FastPan:
		p.mRadius = r * range(1.6f, 2.2f);
		p.mHeight = r * range(0.1f, 0.6f);
		p.mSpeed = range(1.5f, 3.0f) * (u(rng) < 0.5f ? -1.0f : 1.0f);
		break;
	default:
		break;
	}
	return p;
}

glm::mat4 NPoFogCaptureBehavior::camera_view(SPoCameraPathParams const &p, glm::vec4 const &sceneSphere, float time)
{
	glm::vec3 const up(0.0f, 0.0f, 1.0f);
	glm::vec3 const c(sceneSphere);
	float const r = std::max(sceneSphere.w, 0.5f);
	float const t = time; // sim time already includes the path's time offset
	SPoCameraPathParams scaled = p;
	scaled.mRadius = p.mRadius * r;
	scaled.mHeight = p.mHeight * r;
	glm::vec3 const toCamera(std::cos(p.mPhase), std::sin(p.mPhase), 0.0f);
	glm::vec3 const side = glm::normalize(glm::cross(up, toCamera));
	switch (p.mPath)
	{
	case EPoCameraPath::Orbit:
	{
		float const a = p.mPhase + p.mSpeed * t;
		glm::vec3 const eye = c + glm::vec3(std::cos(a) * scaled.mRadius, std::sin(a) * scaled.mRadius, scaled.mHeight);
		return glm::lookAt(eye, c, up);
	}
	case EPoCameraPath::Dolly:
	{
		// ping-pong between 0.55 and 1.0 of the start radius
		float const span = 0.45f * scaled.mRadius;
		float const s = std::fmod(p.mSpeed * t, 2.0f * span);
		float const dist = scaled.mRadius - (s < span ? s : 2.0f * span - s);
		glm::vec3 const eye = c + toCamera * dist + glm::vec3(0.0f, 0.0f, scaled.mHeight);
		return glm::lookAt(eye, c, up);
	}
	case EPoCameraPath::Strafe:
	{
		float const span = 1.2f * r;
		float const s = std::fmod(p.mSpeed * t + 4.0f * span, 4.0f * span); // triangle wave in [-span, span]
		float const offset = (s < 2.0f * span ? s : 4.0f * span - s) - span;
		glm::vec3 const eye = c + toCamera * scaled.mRadius + side * offset + glm::vec3(0.0f, 0.0f, scaled.mHeight);
		return glm::lookAt(eye, eye - toCamera, up);
	}
	case EPoCameraPath::FastPan:
	{
		glm::vec3 const eye = c + toCamera * scaled.mRadius + glm::vec3(0.0f, 0.0f, scaled.mHeight);
		float const yaw = 0.6f * std::sin(p.mSpeed * t);
		glm::vec3 const forward = -toCamera * std::cos(yaw) + side * std::sin(yaw);
		return glm::lookAt(eye, eye + forward, up);
	}
	default:
		return glm::lookAt(glm::vec3(0.0f, 2.0f, 0.0f), glm::vec3(0.0f), up); // Doug's original camera
	}
}

// =================================================================================================
// per frame
// =================================================================================================
SPoFogFramePlan NPoFogCaptureBehavior::plan_frame(SPoFogCaptureState &inOutState, SPoFogCaptureSettings const &settings, SPoFogSceneState &inOutFogState, float realDt)
{
	using namespace NPoFogCapturePrivate;
	SPoFogFramePlan plan;

	if (inOutState.mPrimeFrames > 0)
	{
		// let the renderer compute the scene bounds before any camera path is evaluated
		--inOutState.mPrimeFrames;
		plan.mView = camera_view(SPoCameraPathParams{}, glm::vec4(0.0f, 0.0f, 0.0f, 1.0f), 0.0f);
		return plan;
	}
	if (inOutState.mCameraSphere.w <= 0.0f)
	{
		if (inOutState.mCaptureActive && !inOutFogState.mFocusValid)
		{
			// without the focus mesh the paths orbit the whole scene (the 16 x 16 test slab), which puts the cameras
			// beyond the far plane: every frame would be fog over empty sky
			std::printf("[Capture] ERROR: focus mesh (game object 0, the default .obj in models/) is not loaded; refusing to capture\n");
			std::fflush(stdout);
			inOutState.mFinishPending = true;
			inOutState.mAborted = true;
			plan.mView = camera_view(SPoCameraPathParams{}, glm::vec4(0.0f, 0.0f, 0.0f, 1.0f), 0.0f);
			return plan;
		}
		inOutState.mCameraSphere = inOutFogState.mFocusSphere;
		std::printf("[Capture] camera sphere centre (%.3f, %.3f, %.3f) radius %.3f\n", inOutState.mCameraSphere.x, inOutState.mCameraSphere.y,
			inOutState.mCameraSphere.z, inOutState.mCameraSphere.w);
	}

	if (!inOutState.mCaptureActive)
	{
		// interactive: real-time clock, frozen while the reference accumulates or paused
		bool const frozen = inOutFogState.mReferenceActive || inOutState.mPauseClock;
		if (!frozen)
		{
			inOutState.mSimTime += realDt;
			++inOutState.mSimFrame;
		}
		plan.mSimTime = static_cast<float>(inOutState.mSimTime);
		plan.mSimFrame = inOutState.mSimFrame;
		plan.mView = camera_view(inOutState.mInteractiveCamera, inOutState.mCameraSphere, plan.mSimTime);
		plan.mFovDegrees = inOutState.mInteractiveCamera.mPath == EPoCameraPath::Fixed ? 90.0f : inOutState.mInteractiveCamera.mFovDegrees;
		if (inOutFogState.mReferenceActive && inOutFogState.mReferenceSamples < inOutFogState.mReferenceTarget)
		{
			plan.mReferenceSamples = std::min(inOutFogState.mReferencePerFrame, inOutFogState.mReferenceTarget - inOutFogState.mReferenceSamples);
		}
		return plan;
	}

	// ---- capture
	if (inOutState.mFrame == -1 && !inOutState.mAccumulating)
	{
		// resumable: sequences whose params.json exists were completed by an earlier run
		while (inOutState.mSequence < inOutState.mSequences && (std::filesystem::exists(std::filesystem::path(sequence_dir(inOutState)) / "params.json")
			|| (!inOutState.mOnly.empty() && std::find(inOutState.mOnly.begin(), inOutState.mOnly.end(), inOutState.mSequence) == inOutState.mOnly.end())))
		{
			std::printf("[Capture] sequence %u already complete, skipping\n", inOutState.mSequence);
			++inOutState.mSequence;
			++inOutState.mSkipped;
		}
		std::fflush(stdout);
		if (inOutState.mSequence >= inOutState.mSequences)
		{
			inOutState.mFinishPending = true;
			plan.mRenderScene = false;
			plan.mAdvance = false;
			return plan;
		}
		// new sequence: randomise and apply parameters; temporal histories (froxel volume) restart at the cut
		randomize_sequence(inOutState, inOutFogState.mSceneSphere);
		inOutFogState.mHistoryValid = false;
		inOutState.mFrameLog.clear();
		inOutState.mSequenceStartSeconds = now_seconds();
		std::error_code error;
		std::filesystem::create_directories(sequence_dir(inOutState), error);
	}
	inOutFogState.mMedium = inOutState.mMedium;
	inOutFogState.mLight = inOutState.mLight;
	// the capture drives the reference directly; with PO_FOG_COMPOSITE=5 the froxel baseline also runs (froxel.npy)
	inOutFogState.mCompositeSource = inOutState.mCaptureFroxel ? EPoFogCompositeSource::Froxel : EPoFogCompositeSource::Reference;
	inOutFogState.mReferenceActive = false;
	inOutFogState.mReferenceTarget = inOutState.mSpp;

	// deterministic clock: sequence s, frame f -> t = f * dt (the camera path adds its own offset)
	uint64_t const simFrame = static_cast<uint64_t>(inOutState.mSequence) * 1000ull + static_cast<uint64_t>(inOutState.mFrame + 1);
	// per-sequence time offset so object animation / noise phase differ between sequences
	plan.mSimTime = inOutState.mCamera.mTimeOffset + static_cast<float>((inOutState.mFrame + 1) * settings.mFixedDt);
	plan.mSimFrame = simFrame;
	plan.mView = camera_view(inOutState.mCamera, inOutState.mCameraSphere, plan.mSimTime);
	plan.mFovDegrees = inOutState.mCamera.mFovDegrees;

	if (!inOutState.mAccumulating)
	{
		// render iteration: scene + 1-spp fog; warm-up frames advance immediately
		plan.mRenderScene = true;
		plan.mResetReference = true;
		if (inOutState.mFrame < 0)
		{
			plan.mAdvance = true;
			plan.mReferenceSamples = 0;
			++inOutState.mFrame;
			return plan;
		}
		plan.mReferenceSamples = std::min(inOutState.mSppPerIteration, inOutState.mSpp);
		plan.mAdvance = false;
		inOutState.mAccumulating = true;
	}
	else
	{
		plan.mRenderScene = false;
		plan.mAdvance = false;
		uint32_t const remaining = inOutState.mSpp - inOutFogState.mReferenceSamples;
		plan.mReferenceSamples = std::min(inOutState.mSppPerIteration, remaining);
	}

	uint32_t const before = plan.mResetReference ? 0u : inOutFogState.mReferenceSamples;
	uint32_t const after = before + plan.mReferenceSamples;
	uint32_t const halfSpp = inOutState.mSnapshotSpp;
	// the snapshot must land exactly on spp/2: split the iteration there
	if (before < halfSpp && after >= halfSpp)
	{
		plan.mReferenceSamples = halfSpp - before;
		plan.mSnapshot = true;
	}
	else if (after >= inOutState.mSpp)
	{
		plan.mReadback = true;
		plan.mAdvance = true; // next iteration renders the next simulated frame
	}
	return plan;
}

void NPoFogCaptureBehavior::record_readback(VkCommandBuffer cmd, SPoFogFramePlan const &plan, SPoFogCaptureState &inOutState, SPoFogCaptureResources const &resources,
	SPoFogSceneState const &fogState, SPoFogSceneResources const &fogResources)
{
	using namespace NPoFogCapturePrivate;
	if (!plan.mSnapshot && !plan.mReadback)
	{
		return;
	}
	SLayout const layout = layout_for(fogState);
	VkExtent3D const full{ fogState.mExtent.width, fogState.mExtent.height, 1 };
	VkExtent3D const half{ fogState.mHalfExtent.width, fogState.mHalfExtent.height, 1 };
	auto copy = [&](VkImage image, VkImageLayout layoutNow, VkImageAspectFlags aspect, VkExtent3D extent, VkDeviceSize offset)
		{
			VkBufferImageCopy region{};
			region.bufferOffset = offset;
			region.imageSubresource = { aspect, 0, 0, 1 };
			region.imageExtent = extent;
			vkCmdCopyImageToBuffer(cmd, image, layoutNow, resources.mReadback, 1, &region);
		};
	// The fog passes' barriers already make the storage images (GENERAL) visible to COPY reads.
	if (plan.mSnapshot)
	{
		copy(fogResources.mReferenceAccum.mImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT, full, layout.mSnapshot);
		inOutState.mPendingSnapshot = true;
	}
	if (plan.mReadback)
	{
		copy(fogResources.mReferenceAccum.mImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT, full, layout.mReference);
		copy(fogResources.mFogNoisy.mImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT, half, layout.mNoisy);
		if (fogState.mCompositeSource == EPoFogCompositeSource::Froxel)
		{
			// froxel baseline output for this sim frame (fogFull, normalised rgb + T, written when the scene rendered)
			copy(fogResources.mFogFull.mImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT, full, layout.mFroxel);
		}

		// depth + motion live in SHADER_READ_ONLY_OPTIMAL: go through TRANSFER_SRC_OPTIMAL and back
		VkImage const depth = fogResources.mDepth[NPoFogSceneBehavior::current_depth_index(fogState)].mImage;
		auto barrier = [&](VkImage image, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to,
			VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
			{
				VkImageMemoryBarrier2 b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
				b.srcStageMask = srcStage; b.srcAccessMask = srcAccess; b.dstStageMask = dstStage; b.dstAccessMask = dstAccess;
				b.oldLayout = from; b.newLayout = to;
				b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				b.image = image; b.subresourceRange = { aspect, 0, 1, 0, 1 };
				return b;
			};
		VkPipelineStageFlags2 const readers = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		std::array<VkImageMemoryBarrier2, 2> toSrc = {
			barrier(depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				readers, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT),
			barrier(fogResources.mMotion.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				readers, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT),
		};
		VkDependencyInfo dependency{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dependency.imageMemoryBarrierCount = static_cast<uint32_t>(toSrc.size());
		dependency.pImageMemoryBarriers = toSrc.data();
		vkCmdPipelineBarrier2(cmd, &dependency);
		copy(depth, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_DEPTH_BIT, full, layout.mDepth);
		copy(fogResources.mMotion.mImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, full, layout.mMotion);
		std::array<VkImageMemoryBarrier2, 2> toRead = {
			barrier(depth, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_NONE, readers | VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
			barrier(fogResources.mMotion.mImage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
				VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_NONE, readers | VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
		};
		dependency.pImageMemoryBarriers = toRead.data();
		vkCmdPipelineBarrier2(cmd, &dependency);
		inOutState.mPendingReadback = true;
	}
	// make the copies visible to the host after the fence/idle wait
	VkMemoryBarrier2 host{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	host.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
	host.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
	host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
	VkDependencyInfo hostDependency{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	hostDependency.memoryBarrierCount = 1;
	hostDependency.pMemoryBarriers = &host;
	vkCmdPipelineBarrier2(cmd, &hostDependency);
}

bool NPoFogCaptureBehavior::after_submit(SPoFogCaptureState &inOutState, SPoFogCaptureResources const &resources, VkDevice device,
	SPoFogFramePlan const &plan, SPoFogSceneState const &fogState)
{
	using namespace NPoFogCapturePrivate;
	if (!inOutState.mCaptureActive)
	{
		return false;
	}
	if (inOutState.mAborted)
	{
		inOutState.mCaptureActive = false;
		inOutState.mCaptureDone = true;
		return true;
	}
	if (inOutState.mFinishPending)
	{
		std::printf("[Capture] DONE: all %u sequences complete (%u skipped as already captured, %u frames written this run)\n",
			inOutState.mSequences, inOutState.mSkipped, inOutState.mFramesWritten);
		std::fflush(stdout);
		inOutState.mCaptureActive = false;
		inOutState.mCaptureDone = true;
		SetThreadExecutionState(ES_CONTINUOUS);
		return true;
	}
	if (plan.mSnapshot && inOutState.mPendingSnapshot)
	{
		// nothing to do on the CPU yet: the snapshot stays in the readback buffer until the final copy
		inOutState.mPendingSnapshot = false;
	}
	if (!(plan.mReadback && inOutState.mPendingReadback))
	{
		return false;
	}
	inOutState.mPendingReadback = false;
	vkDeviceWaitIdle(device);

	SLayout const layout = layout_for(fogState);
	uint8_t const *pBase = static_cast<uint8_t const *>(resources.mpReadbackMapped);
	uint32_t const w = fogState.mExtent.width, h = fogState.mExtent.height;
	uint32_t const hw = fogState.mHalfExtent.width, hh = fogState.mHalfExtent.height;
	float const n = fogState.mNear, f = fogState.mFar;

	char prefix[32];
	std::snprintf(prefix, sizeof(prefix), "f%04d_", inOutState.mFrame);
	std::filesystem::path const dir = sequence_dir(inOutState);
	uint64_t bytes = 0;

	// noisy: already RGBA16F
	bytes += write_npy_f16(dir / (std::string(prefix) + "noisy.npy"), reinterpret_cast<uint16_t const *>(pBase + layout.mNoisy), { hh, hw, 4 });

	// depth (D32 -> linear view depth, f16) + half-res nearest-of-2x2
	float const *pDepth = reinterpret_cast<float const *>(pBase + layout.mDepth);
	std::vector<uint16_t> depth(static_cast<size_t>(w) * h);
	for (size_t i = 0; i < depth.size(); ++i)
	{
		depth[i] = float_to_half(linearize(pDepth[i], n, f));
	}
	bytes += write_npy_f16(dir / (std::string(prefix) + "depth.npy"), depth.data(), { h, w });
	std::vector<uint16_t> depthHalf(static_cast<size_t>(hw) * hh);
	for (uint32_t y = 0; y < hh; ++y)
	{
		for (uint32_t x = 0; x < hw; ++x)
		{
			float d = 1.0f;
			for (uint32_t dy = 0; dy < 2; ++dy)
			{
				for (uint32_t dx = 0; dx < 2; ++dx)
				{
					uint32_t const sx = std::min(2 * x + dx, w - 1), sy = std::min(2 * y + dy, h - 1);
					d = std::min(d, pDepth[static_cast<size_t>(sy) * w + sx]);
				}
			}
			depthHalf[static_cast<size_t>(y) * hw + x] = float_to_half(linearize(d, n, f));
		}
	}
	bytes += write_npy_f16(dir / (std::string(prefix) + "depth_half.npy"), depthHalf.data(), { hh, hw });

	// motion: already RG16F
	bytes += write_npy_f16(dir / (std::string(prefix) + "motion.npy"), reinterpret_cast<uint16_t const *>(pBase + layout.mMotion), { h, w, 2 });

	// reference: RGBA32F sum -> mean (f16); convergence vs. the spp/2 snapshot
	float const *pRef = reinterpret_cast<float const *>(pBase + layout.mReference);
	float const *pSnap = reinterpret_cast<float const *>(pBase + layout.mSnapshot);
	float const invFull = 1.0f / static_cast<float>(inOutState.mSpp);
	float const invHalf = 1.0f / static_cast<float>(inOutState.mSnapshotSpp);
	std::vector<uint16_t> reference(static_cast<size_t>(w) * h * 4);
	double diffRgb = 0.0, sumRgb = 0.0, diffT = 0.0, sumT = 0.0;
	for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i)
	{
		for (int c = 0; c < 4; ++c)
		{
			float const full = pRef[i * 4 + c] * invFull;
			float const halfMean = pSnap[i * 4 + c] * invHalf;
			reference[i * 4 + c] = float_to_half(full);
			if (c < 3) { diffRgb += std::abs(full - halfMean); sumRgb += std::abs(full); }
			else { diffT += std::abs(full - halfMean); sumT += std::abs(full); }
		}
	}
	bytes += write_npy_f16(dir / (std::string(prefix) + "reference.npy"), reference.data(), { h, w, 4 });
	if (fogState.mCompositeSource == EPoFogCompositeSource::Froxel)
	{
		bytes += write_npy_f16(dir / (std::string(prefix) + "froxel.npy"), reinterpret_cast<uint16_t const *>(pBase + layout.mFroxel), { h, w, 4 });
	}
	double const relRgb = sumRgb > 0.0 ? diffRgb / sumRgb : 0.0;
	double const relT = sumT > 0.0 ? diffT / sumT : 0.0;
	inOutState.mConvergence.push_back(relRgb);
	inOutState.mConvergenceT.push_back(relT);

	// per-frame json entry (camera matrices etc.)
	std::ostringstream entry;
	entry.precision(9);
	entry << (inOutState.mFrameLog.empty() ? "" : ",\n") << "    {\"frame\": " << inOutState.mFrame << ", \"time\": " << plan.mSimTime
		<< ", \"sim_frame\": " << plan.mSimFrame << ", \"rel_l1_snapshot_vs_full_rgb\": " << relRgb << ", \"rel_l1_snapshot_vs_full_T\": " << relT
		<< ", \"view\": " << mat_json(fogState.mView) << ", \"proj\": " << mat_json(fogState.mProj)
		<< ", \"prev_view_proj\": " << mat_json(fogState.mPrevViewProj) << "}";
	inOutState.mFrameLog += entry.str();

	inOutState.mBytesWritten += bytes;
	++inOutState.mFramesWritten;
	double const elapsed = now_seconds() - inOutState.mStartSeconds;
	std::printf("[Capture] seq %u frame %d: %.2f MB, rel L1(%u vs %u spp) rgb %.4f T %.5f, elapsed %.1fs\n", inOutState.mSequence, inOutState.mFrame,
		bytes / 1048576.0, inOutState.mSnapshotSpp, inOutState.mSpp, relRgb, relT, elapsed);
	std::fflush(stdout);

	// advance
	inOutState.mAccumulating = false;
	++inOutState.mFrame;
	if (inOutState.mFrame >= static_cast<int32_t>(inOutState.mLength))
	{
		write_sequence_json(inOutState, fogState);
		++inOutState.mCapturedSequences;
		double const perSequence = elapsed / inOutState.mCapturedSequences;
		uint32_t const remaining = inOutState.mSequences - inOutState.mSequence - 1;
		std::printf("[Capture] sequence %u/%u done in %.1fs | %u frames, %.2f GB written this run | ETA %.1f min\n", inOutState.mSequence + 1, inOutState.mSequences,
			now_seconds() - inOutState.mSequenceStartSeconds, inOutState.mFramesWritten, inOutState.mBytesWritten / 1073741824.0, remaining * perSequence / 60.0);
		std::fflush(stdout);
		inOutState.mFrame = -1;
		++inOutState.mSequence;
		if (inOutState.mSequence >= inOutState.mSequences)
		{
			double meanRgb = 0.0, meanT = 0.0;
			for (double v : inOutState.mConvergence) meanRgb += v;
			for (double v : inOutState.mConvergenceT) meanT += v;
			meanRgb /= std::max<size_t>(1, inOutState.mConvergence.size());
			meanT /= std::max<size_t>(1, inOutState.mConvergenceT.size());
			std::printf("[Capture] DONE: %u frames, %.2f MB (%.2f MB/frame), %.1fs (%.2fs/frame), mean rel L1 %u vs %u spp: rgb %.4f T %.5f\n",
				inOutState.mFramesWritten, inOutState.mBytesWritten / 1048576.0, inOutState.mBytesWritten / 1048576.0 / std::max(1u, inOutState.mFramesWritten),
				elapsed, elapsed / std::max(1u, inOutState.mFramesWritten), inOutState.mSnapshotSpp, inOutState.mSpp, meanRgb, meanT);
			std::fflush(stdout);
			inOutState.mCaptureActive = false;
			inOutState.mCaptureDone = true;
			SetThreadExecutionState(ES_CONTINUOUS);
			return true;
		}
	}
	return false;
}

void NPoFogCaptureBehavior::draw_imgui(SPoFogCaptureState &inOutState)
{
	if (inOutState.mCaptureActive)
	{
		ImGui::Text("CAPTURE seq %u/%u frame %d/%u -> %s", inOutState.mSequence + 1, inOutState.mSequences, inOutState.mFrame,
			inOutState.mLength, inOutState.mDirectory.c_str());
		return;
	}
	static char const *sPaths[] = { "fixed", "orbit", "dolly", "strafe", "fast pan" };
	int path = static_cast<int>(inOutState.mInteractiveCamera.mPath);
	bool changed = ImGui::Combo("camera", &path, sPaths, IM_ARRAYSIZE(sPaths));
	int seed = static_cast<int>(inOutState.mInteractiveCamera.mSeed);
	changed |= ImGui::InputInt("camera seed", &seed);
	if (changed)
	{
		inOutState.mInteractiveCamera = random_camera(static_cast<uint32_t>(std::max(seed, 0)), static_cast<EPoCameraPath>(path), glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
	}
	ImGui::Checkbox("pause clock", &inOutState.mPauseClock);
	ImGui::SameLine();
	ImGui::Text("t = %.2f s", inOutState.mSimTime);
}
