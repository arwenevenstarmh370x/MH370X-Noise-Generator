
"""
import numpy as np


def sep_gaussian_2d(img: np.ndarray, sigma: float) -> np.ndarray:
    """Pure-NumPy separable 1D Gaussian convolution with reflective boundaries."""
    rad = int(np.ceil(3.5 * sigma))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()

    pad_y = np.pad(img, ((rad, rad), (0, 0)), mode="reflect")
    pass_y = sum(kernel[i] * pad_y[i : i + img.shape[0], :] for i in range(len(kernel)))

    pad_x = np.pad(pass_y, ((0, 0), (rad, rad)), mode="reflect")
    return sum(kernel[i] * pad_x[:, i : i + img.shape[1]] for i in range(len(kernel)))


def bilinear_chroma_upsample_2x(img: np.ndarray) -> np.ndarray:
    """Pure-NumPy 2x bilinear upsampler aligned to half-pixel chroma centers."""
    h0, w0 = img.shape
    gy = np.clip((np.arange(2 * h0) + 0.5) * 0.5 - 0.5, 0.0, h0 - 1.0001)
    gx = np.clip((np.arange(2 * w0) + 0.5) * 0.5 - 0.5, 0.0, w0 - 1.0001)
    y0, x0 = np.floor(gy).astype(int), np.floor(gx).astype(int)
    wy, wx = (gy - y0)[:, None], (gx - x0)[None, :]

    top = (1.0 - wx) * img[y0[:, None], x0[None, :]] + wx * img[y0[:, None], x0[None, :] + 1]
    bot = (1.0 - wx) * img[y0[:, None] + 1, x0[None, :]] + wx * img[y0[:, None] + 1, x0[None, :] + 1]
    return (1.0 - wy) * top + wy * bot


def generate_cleanroom_frame(
    video_frame: int = 0,
    seed: int = 0,
    frame_offset: int = 36,
    textbook_pair_order: bool = False,
) -> np.ndarray:
    """Synthesizes the 960x720 4:3 active chroma grain field directly in NumPy."""
    m1, m2 = 2147483563, 2147483399
    a1, a2 = 40014, 40692
    ndiv = 1 + (m1 - 1) // 32

    # Only evaluate the 46 horizontal strips covering the 4:3 active viewport (x = 240..1680)
    rows = np.arange(1080, dtype=np.int64)[:, None]
    strips = np.arange(7, 53, dtype=np.int64)[None, :]
    lattice_addr = (65536 * rows + 32 * strips + 16777473) ^ (int(seed) ^ int(video_frame + frame_offset))

    s1 = np.maximum(np.abs(lattice_addr.ravel()), 1)
    s2 = s1.copy()
    n_gen = s1.size

    # 64-bit modular LCG warm-up into 32-entry Bays-Durham shuffle table
    table = np.empty((n_gen, 32), dtype=np.int64)
    for step in range(39, -1, -1):
        s1 = (s1 * a1) % m1
        if step < 32:
            table[:, step] = s1
    y_state = table[:, 0].copy()
    idx = np.arange(n_gen)

    # Fixed functional batch of 96 uniform pairs -> select first 48 inside unit disk
    n_tries = 96
    u_pairs = np.empty((n_gen, n_tries, 2), dtype=np.float64)
    for t in range(n_tries):
        for c in range(2):
            s1 = (s1 * a1) % m1
            s2 = (s2 * a2) % m2
            slot = y_state // ndiv
            y_state = table[idx, slot] - s2
            table[idx, slot] = s1
            y_state = np.where(y_state < 1, y_state + (m1 - 1), y_state)
            u_pairs[:, t, c] = np.minimum(y_state / m1, 1.0 - 1.2e-7)

    v1 = 2.0 * u_pairs[:, :, 0] - 1.0
    v2 = 2.0 * u_pairs[:, :, 1] - 1.0
    r2 = v1 * v1 + v2 * v2
    valid = (r2 > 0.0) & (r2 < 1.0)
    pick = np.argsort(~valid, axis=1, kind="stable")[:, :48]

    g_idx = idx[:, None]
    r2_sel = r2[g_idx, pick]
    fac = np.sqrt(-2.0 * np.log(r2_sel) / r2_sel)

    draws = np.empty((n_gen, 96), dtype=np.float64)
    first, second = (v2, v1) if textbook_pair_order else (v1, v2)
    draws[:, 0::2] = first[g_idx, pick] * fac
    draws[:, 1::2] = second[g_idx, pick] * fac

    # Project 3 channels and fold 3x3 blocks directly into the 360x480 chroma grid
    strip_rgb = draws.reshape(1080, 46, 32, 3)
    mono_1080 = (strip_rgb @ np.array([0.38, 0.29, 0.33])).reshape(1080, 1472)[:, 16:1456]
    chroma_480 = -mono_1080.reshape(360, 3, 480, 3).mean(axis=(1, 3))

    smooth_480 = sep_gaussian_2d(chroma_480, sigma=4.1)
    up_960 = bilinear_chroma_upsample_2x(smooth_480)
    bandpass = up_960 - sep_gaussian_2d(up_960, sigma=45.0)

    norm = (bandpass - bandpass.mean()) / (bandpass.std() + 1e-8)
    return np.clip(128.0 + 45.0 * norm, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    import cv2
    img = generate_cleanroom_frame(video_frame=0, seed=0, frame_offset=36)
    cv2.imwrite("flavor1_cleanroom_960x720.png", img)
    print("Saved flavor1_cleanroom_960x720.png:", img.shape)