"""
Flavor 2: Truly Independent PRNG (64-bit PCG64) + Identical Chroma Bandpass Pipeline.
Contains no ran2 LCG constants and no coordinate-lattice seeding.
"""
import numpy as np
from flavor1_cleanroom_lattice import sep_gaussian_2d, bilinear_chroma_upsample_2x


def generate_independent_pcg64_frame(seed: int = 2026) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))

    # Continuous 1080p 4:3 3-channel Gaussian draw with no 32-px row restarts
    raw_1080 = rng.standard_normal((1080, 1440, 3))
    mono_1080 = raw_1080 @ np.array([0.38, 0.29, 0.33])
    chroma_480 = -mono_1080.reshape(360, 3, 480, 3).mean(axis=(1, 3))

    smooth_480 = sep_gaussian_2d(chroma_480, sigma=4.1)
    up_960 = bilinear_chroma_upsample_2x(smooth_480)
    bandpass = up_960 - sep_gaussian_2d(up_960, sigma=45.0)

    norm = (bandpass - bandpass.mean()) / (bandpass.std() + 1e-8)
    return np.clip(128.0 + 45.0 * norm, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    import cv2
    img = generate_independent_pcg64_frame(seed=2026)
    cv2.imwrite("flavor2_independent_pcg64_960x720.png", img)
    print("Saved flavor2_independent_pcg64_960x720.png:", img.shape)