"""
Flavor 3: Labeled Single-Frame Overfitting Control using 64-bit PCG64.
Demonstrates how fitting low-frequency spatial weights forces unrelated PCG64 noise
to overlay-match a single target frame, while dropping to ~0 on an out-of-sample frame.
"""
import cv2
import numpy as np
from flavor1_cleanroom_lattice import sep_gaussian_2d, bilinear_chroma_upsample_2x


def fit_pcg64_basis_to_single_frame(
    target_gray_960x720: np.ndarray,
    seed: int = 2026,
    n_layers: int = 12,
    grid_modes: int = 6,
) -> tuple[np.ndarray, float, float]:
    rng = np.random.Generator(np.random.PCG64(seed))
    target_480 = cv2.resize(target_gray_960x720.astype(np.float64), (480, 360), interpolation=cv2.INTER_AREA)
    target_zero = target_480 - target_480.mean()

    yy, xx = np.mgrid[0:360, 0:480].astype(np.float64)
    spatial_modes = [
        np.cos(np.pi * ky * yy / 360.0) * np.cos(np.pi * kx * xx / 480.0)
        for ky in range(grid_modes)
        for kx in range(grid_modes)
    ]

    # Build basis from pure PCG64 bandpass noise layers
    basis_cols = []
    unseen_cols = []
    for _ in range(n_layers):
        layer_a = sep_gaussian_2d(rng.standard_normal((360, 480)), sigma=4.1)
        layer_a -= sep_gaussian_2d(layer_a, sigma=30.0)

        layer_b = sep_gaussian_2d(rng.standard_normal((360, 480)), sigma=4.1)
        layer_b -= sep_gaussian_2d(layer_b, sigma=30.0)

        for mode in spatial_modes:
            basis_cols.append((layer_a * mode).ravel())
            unseen_cols.append((layer_b * mode).ravel())

    design_mat = np.column_stack(basis_cols)
    weights, _, _, _ = np.linalg.lstsq(design_mat, target_zero.ravel(), rcond=1e-3)

    fitted_480 = (design_mat @ weights).reshape(360, 480)
    unseen_480 = (np.column_stack(unseen_cols) @ weights).reshape(360, 480)

    up_fit = bilinear_chroma_upsample_2x(fitted_480)
    up_fit -= sep_gaussian_2d(up_fit, sigma=45.0)
    norm = (up_fit - up_fit.mean()) / (up_fit.std() + 1e-8)
    out_u8 = np.clip(128.0 + 45.0 * norm, 0, 255).astype(np.uint8)

    r_in_sample = float(np.corrcoef(out_u8.ravel().astype(np.float64), target_gray_960x720.ravel())[0, 1])
    r_out_sample = float(np.corrcoef(unseen_480.ravel(), target_zero.ravel())[0, 1])
    return out_u8, r_in_sample, r_out_sample


if __name__ == "__main__":
    target = cv2.imread("drone_frame0_grain_960x720.png", cv2.IMREAD_GRAYSCALE)
    matched, r_fit, r_next = fit_pcg64_basis_to_single_frame(target)
    cv2.imwrite("flavor3_labeled_pcg64_fit_960x720.png", matched)
    print(f"PCG64 Fitted Frame 0 Overlay r = {r_fit:+.3f} | Out-of-sample Next-Frame r = {r_next:+.3f}")