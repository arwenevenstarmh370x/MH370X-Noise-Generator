import numpy as np


def sep_gaussian_2d(img: np.ndarray, sigma: float) -> np.ndarray:
    rad = int(np.ceil(3.5 * sigma))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    pad_y = np.pad(img, ((rad, rad), (0, 0)), mode="reflect")
    pass_y = sum(kernel[i] * pad_y[i : i + img.shape[0], :] for i in range(len(kernel)))
    pad_x = np.pad(pass_y, ((0, 0), (rad, rad)), mode="reflect")
    return sum(kernel[i] * pad_x[:, i : i + img.shape[1]] for i in range(len(kernel)))


def bilinear_upsample_2x(img: np.ndarray) -> np.ndarray:
    h0, w0 = img.shape
    gy = np.clip((np.arange(2 * h0, dtype=np.float32) + 0.5) * 0.5 - 0.5, 0.0, h0 - 1.0001)
    gx = np.clip((np.arange(2 * w0, dtype=np.float32) + 0.5) * 0.5 - 0.5, 0.0, w0 - 1.0001)
    y0, x0 = np.floor(gy).astype(int), np.floor(gx).astype(int)
    wy, wx = (gy - y0)[:, None], (gx - x0)[None, :]
    top = (1.0 - wx) * img[y0[:, None], x0[None, :]] + wx * img[y0[:, None], x0[None, :] + 1]
    bot = (1.0 - wx) * img[y0[:, None] + 1, x0[None, :]] + wx * img[y0[:, None] + 1, x0[None, :] + 1]
    return (1.0 - wy) * top + wy * bot


def generate_integer_chroma_grain(
    video_frame: int = 0,
    seed: int = 0,
    frame_offset: int = 36,
    one_bit_signs: bool = False,
) -> np.ndarray:
    m1, m2 = 2147483563, 2147483399
    a1, a2 = 40014, 40692
    ndiv = 1 + (m1 - 1) // 32
    shift_div = m1 // 32768
    r_lim = 16384
    r_lim2 = r_lim * r_lim
    strips = np.arange(7, 53, dtype=np.int64)[None, :]
    mono_1080 = np.empty((1080, 1440), dtype=np.float32)

    for r0 in range(0, 1080, 270):
        rows = np.arange(r0, r0 + 270, dtype=np.int64)[:, None]
        addr = (65536 * rows + 32 * strips + 16777473) ^ (int(seed) ^ int(video_frame + frame_offset))
        s1 = np.maximum(np.abs(addr.ravel()), 1)
        s2 = s1.copy()
        n_gen = s1.size

        table = np.empty((n_gen, 32), dtype=np.int64)
        for step in range(39, -1, -1):
            s1 = (s1 * a1) % m1
            if step < 32:
                table[:, step] = s1
        y_state = table[:, 0].copy()
        idx = np.arange(n_gen)

        iy_pairs = np.empty((n_gen, 88, 2), dtype=np.int64)
        for t in range(88):
            for c in range(2):
                s1 = (s1 * a1) % m1
                s2 = (s2 * a2) % m2
                slot = y_state // ndiv
                y_state = table[idx, slot] - s2
                table[idx, slot] = s1
                y_state = np.where(y_state < 1, y_state + (m1 - 1), y_state)
                iy_pairs[:, t, c] = y_state

        d1 = (iy_pairs[:, :, 0] - (m1 // 2)) // shift_div
        d2 = (iy_pairs[:, :, 1] - (m1 // 2)) // shift_div
        r2 = d1 * d1 + d2 * d2
        valid = (r2 > 0) & (r2 < r_lim2)
        pick = np.argsort(~valid, axis=1, kind="stable")[:, :48]
        g_idx = idx[:, None]
        d1_s, d2_s, r2_s = d1[g_idx, pick], d2[g_idx, pick], r2[g_idx, pick]

        vals = np.empty((n_gen, 96), dtype=np.int64)
        if one_bit_signs:
            vals[:, 0::2] = np.where(d1_s >= 0, 1, -1)
            vals[:, 1::2] = np.where(d2_s >= 0, 1, -1)
        else:
            w_int = (1024 * (r_lim2 - r2_s)) // (r2_s + (r_lim2 // 32))
            vals[:, 0::2] = (d1_s * w_int) // r_lim
            vals[:, 1::2] = (d2_s * w_int) // r_lim

        pix_sum = vals.reshape(270, 46, 32, 3).sum(axis=3).reshape(270, 1472)[:, 16:1456]
        mono_1080[r0 : r0 + 270] = pix_sum.astype(np.float32)

    chroma_480 = -mono_1080.reshape(360, 3, 480, 3).mean(axis=(1, 3))
    smooth_480 = sep_gaussian_2d(chroma_480, sigma=4.1)
    up_960 = bilinear_upsample_2x(smooth_480)
    band = up_960 - sep_gaussian_2d(up_960, sigma=45.0)
    norm = (band - band.mean()) / (band.std() + 1e-8)
    return np.clip(128.0 + 45.0 * norm, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    import cv2
    out = generate_integer_chroma_grain(video_frame=0, seed=0, frame_offset=36)
    cv2.imwrite("integer_only_grain_frame0_960x720.png", out)
    print("Saved integer_only_grain_frame0_960x720.png:", out.shape)
