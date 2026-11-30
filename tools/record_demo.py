"""Record a demo video of PoVulkan's neural fog mode (Windows only).

Launches the Release build with the neural composite and a scripted camera path, sizes the window to the
requested client area, keeps the window topmost (without taking focus) and grabs its client area from the screen
(PrintWindow returns stale frames for a Vulkan swapchain), then encodes an H.264 MP4 at constant frame rate with the ffmpeg binary bundled in
imageio-ffmpeg (frames are resampled by their capture timestamps).

    python tools/record_demo.py --out eval/demo_neural.mp4 --seconds 25 --path 1

Requires: pip install imageio imageio-ffmpeg numpy
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
PW_RENDERFULLCONTENT = 2
# 64-bit handles / pointers: declare the signatures so ctypes does not truncate them to int
_H = ctypes.c_void_p
user32.GetDC.restype = _H
user32.GetDC.argtypes = [_H]
user32.ReleaseDC.argtypes = [_H, _H]
user32.PrintWindow.argtypes = [_H, _H, ctypes.c_uint]
user32.GetClientRect.argtypes = [_H, ctypes.POINTER(wt.RECT)]
user32.SetWindowPos.argtypes = [_H, _H, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
user32.GetWindowLongW.argtypes = [_H, ctypes.c_int]
user32.ClientToScreen.argtypes = [_H, ctypes.POINTER(wt.POINT)]
gdi32.CreateCompatibleDC.restype = _H
gdi32.CreateCompatibleDC.argtypes = [_H]
gdi32.CreateCompatibleBitmap.restype = _H
gdi32.CreateCompatibleBitmap.argtypes = [_H, ctypes.c_int, ctypes.c_int]
gdi32.SelectObject.restype = _H
gdi32.SelectObject.argtypes = [_H, _H]
gdi32.GetDIBits.argtypes = [_H, _H, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
gdi32.DeleteObject.argtypes = [_H]
gdi32.DeleteDC.argtypes = [_H]


def find_window(pid: int, timeout: float = 60.0) -> int:
    found = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def callback(hwnd, _):
        owner = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    end = time.time() + timeout
    while time.time() < end:
        found.clear()
        user32.EnumWindows(callback, 0)
        if found:
            return found[0]
        time.sleep(0.2)
    raise RuntimeError("engine window not found")


def set_client_size(hwnd: int, width: int, height: int):
    rect = wt.RECT(0, 0, width, height)
    style = user32.GetWindowLongW(hwnd, -16)
    ex_style = user32.GetWindowLongW(hwnd, -20)
    user32.AdjustWindowRectEx(ctypes.byref(rect), style, False, ex_style)
    # HWND_TOPMOST without activation: the client area stays visible for the screen grab, focus is not taken
    user32.SetWindowPos(hwnd, ctypes.c_void_p(-1), 40, 40, rect.right - rect.left, rect.bottom - rect.top, 0x0010)  # NOACTIVATE


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                ("biBitCount", wt.WORD), ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
                ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD)]


def grab_screen(hwnd: int) -> np.ndarray:
    """Screen pixels of the window's client area (the window is kept topmost while recording). Unlike
    PrintWindow this sees the presented Vulkan swapchain image."""
    from PIL import ImageGrab
    rect = wt.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    origin = wt.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(origin))
    box = (origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom)
    return np.asarray(ImageGrab.grab(bbox=box, all_screens=True).convert("RGB"))


def grab(hwnd: int) -> np.ndarray:
    rect = wt.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    w, h = rect.right, rect.bottom
    hdc = user32.GetDC(hwnd)
    mem = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    gdi32.SelectObject(mem, bmp)
    user32.PrintWindow(hwnd, mem, 1 | PW_RENDERFULLCONTENT)   # client area only
    info = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
    buf = np.empty((h, w, 4), dtype=np.uint8)
    gdi32.GetDIBits(mem, bmp, 0, h, buf.ctypes.data, ctypes.byref(info), 0)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(mem)
    user32.ReleaseDC(hwnd, hdc)
    return buf[..., 2::-1].copy()   # BGRA -> RGB


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None, help="repository root to run (default: this checkout)")
    parser.add_argument("--exe", default="x64/Release/PoVulkan.exe")
    parser.add_argument("--out", default="eval/demo_neural.mp4")
    parser.add_argument("--seconds", type=float, default=25.0)
    parser.add_argument("--warmup", type=float, default=4.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--size", default="1280x720", help="window client size")
    parser.add_argument("--path", default="1", help="PO_CAMERA_PATH (1 orbit, 2 dolly, 3 strafe, 4 fast pan)")
    parser.add_argument("--capture", default="screen", choices=["screen", "printwindow"],
                        help="screen: topmost window + screen grab (sees the swapchain); printwindow: may return stale frames")
    parser.add_argument("--composite", default="4", help="PO_FOG_COMPOSITE (4 neural, 3 temporal, 1 noisy, 2 reference)")
    args = parser.parse_args()

    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    import imageio.v2 as imageio

    root = Path(args.root) if args.root else Path(__file__).resolve().parents[1]
    env = dict(os.environ, PO_FOG_COMPOSITE=args.composite, PO_CAMERA_PATH=args.path)
    for k in ("PO_RES", "PO_REPLAY", "PO_CAPTURE", "PO_FOG_SCALAR", "PO_FOG_LAYER_TIMERS"):
        env.pop(k, None)
    proc = subprocess.Popen([str(root / args.exe)], cwd=root / "PoVulkan", env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        hwnd = find_window(proc.pid)
        width, height = (int(v) for v in args.size.split("x"))
        set_client_size(hwnd, width, height)
        time.sleep(args.warmup)
        frames, stamps = [], []
        start = time.perf_counter()
        while time.perf_counter() - start < args.seconds:
            t0 = time.perf_counter()
            frames.append(grab_screen(hwnd) if args.capture == "screen" else grab(hwnd))
            stamps.append(t0 - start)
            time.sleep(max(0.0, 1.0 / args.fps - (time.perf_counter() - t0)))
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    shape = frames[0].shape
    frames = [f for f in frames if f.shape == shape]
    stamps = np.array(stamps[:len(frames)])
    print(f"captured {len(frames)} frames in {stamps[-1]:.1f}s ({len(frames) / max(stamps[-1], 1e-6):.1f} fps), {shape[1]}x{shape[0]}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out, fps=args.fps, codec="libx264", quality=8, macro_block_size=8,
                                ffmpeg_params=["-pix_fmt", "yuv420p"])
    for t in np.arange(0.0, stamps[-1], 1.0 / args.fps):
        writer.append_data(frames[int(np.searchsorted(stamps, t, side="right")) - 1])
    writer.close()
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
