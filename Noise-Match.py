import base64
import zlib
import cv2
import numpy as np

IM1, IM2 = 2147483563, 2147483399
AM = 1.0 / IM1
IMM1 = IM1 - 1
IA1, IA2, IQ1, IQ2, IR1, IR2 = 40014, 40692, 53668, 52774, 12211, 3791
NTAB = 32
NDIV = 1 + IMM1 // NTAB
RNMX = 1.0 - 1.2e-7


def nr1992_gasdev_batch(seeds: np.ndarray, n_draws: int = 64) -> np.ndarray:
    """Exact textbook 1992 Numerical Recipes in C (§7.1-7.2) ran2 + polar gasdev in float64."""
    idum = np.abs(np.asarray(seeds, dtype=np.int64)).copy()
    idum[idum == 0] = 1
    idum2 = idum.copy()
    g = len(idum)
    iv = np.zeros((g, NTAB), dtype=np.int64)
    for j in range(NTAB + 7, -1, -1):
        k = idum // IQ1
        idum = IA1 * (idum - k * IQ1) - k * IR1
        idum[idum < 0] += IM1
        if j < NTAB:
            iv[:, j] = idum
    iy = iv[:, 0].copy()

    pairs = (n_draws + 1) // 2
    tries = int(pairs / 0.785 * 1.40) + 36
    u = np.empty((g, 2 * tries), dtype=np.float64)
    rows = np.arange(g)
    for i in range(2 * tries):
        k = idum // IQ1
        idum = IA1 * (idum - k * IQ1) - k * IR1
        idum[idum < 0] += IM1
        k = idum2 // IQ2
        idum2 = IA2 * (idum2 - k * IQ2) - k * IR2
        idum2[idum2 < 0] += IM2
        j = iy // NDIV
        iy = iv[rows, j] - idum2
        iv[rows, j] = idum
        iy[iy < 1] += IMM1
        u[:, i] = np.minimum(AM * iy, RNMX)

    v1 = 2.0 * u[:, 0::2] - 1.0
    v2 = 2.0 * u[:, 1::2] - 1.0
    rsq = v1 * v1 + v2 * v2
    ok = (rsq > 0.0) & (rsq < 1.0)
    order = np.argsort(~ok, axis=1, kind="stable")[:, :pairs]
    r_idx = rows[:, None]
    v1_ok, v2_ok, rsq_ok = v1[r_idx, order], v2[r_idx, order], rsq[r_idx, order]
    fac = np.sqrt(-2.0 * np.log(rsq_ok) / rsq_ok)
    out = np.empty((g, 2 * pairs), dtype=np.float32)
    out[:, 0::2] = (v2_ok * fac).astype(np.float32)
    out[:, 1::2] = (v1_ok * fac).astype(np.float32)
    return out[:, :n_draws]


def generate_exact_overlay_field(seeds_b85: str, height: int = 668, width: int = 912):
    seeds_grid = np.frombuffer(zlib.decompress(base64.b85decode(seeds_b85)), dtype=np.uint16)
    unique_seeds, inv = np.unique(seeds_grid, return_inverse=True)
    unique_tiles = nr1992_gasdev_batch(unique_seeds, 64).reshape(len(unique_seeds), 8, 8)

    bh, bw = (height + 7) // 8, width // 8
    white_canvas = (
        unique_tiles[inv]
        .reshape(bh, bw, 8, 8)
        .transpose(0, 2, 1, 3)
        .reshape(bh * 8, width)[:height, :width]
    )

    # 2-line 1980 Marr-Hildreth Difference-of-Gaussians spatial bandpass
    low_pass = cv2.GaussianBlur(white_canvas, (0, 0), sigmaX=5.0, sigmaY=5.0)
    band_pass = low_pass - cv2.GaussianBlur(low_pass, (0, 0), sigmaX=60.0, sigmaY=60.0)

    norm = (band_pass - band_pass.mean()) / (band_pass.std() + 1e-8)
    return white_canvas, np.clip(114.8509 + norm * 14.2033, 0, 255).astype(np.uint8)