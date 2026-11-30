// Shared constants for the neural fog passes (must match training/dataset.py + training/model.py).
module fog_net_common;

public static const float RADIANCE_EXPOSURE = 8.0;        // rgb_n = rgb * exposure / lightIntensity
public static const float FAR_PLANE = 10.0;
public static const float MOTION_INPUT_SCALE = 1.0 / 16.0; // half-res pixels -> network input
public static const float MOTION_LIMIT_PX = 64.0;          // larger (or non-finite) motion = camera cut: disoccluded, zero motion
public static const float DISOCCLUSION_THRESHOLD = 0.05;   // relative depth difference
public static const float UPSAMPLE_DEPTH_SIGMA = 0.05;     // bilateral upsample relative depth tolerance
public static const float LEAKY_SLOPE = 0.1;
public static const uint NET_CHANNELS = 16;                // network input / head channels

public float tonemap(float x)
{
    return log(1.0 + max(x, 0.0)); // log1p
}

public float linearize_depth(float d, float n, float f)
{
    return n * f / (f - d * (f - n));
}

// NHWC feature buffers: element (x, y, c) of a tensor with C channels and padded width Wp
public uint nhwc_index(uint x, uint y, uint c, uint paddedWidth, uint channels)
{
    return (y * paddedWidth + x) * channels + c;
}
