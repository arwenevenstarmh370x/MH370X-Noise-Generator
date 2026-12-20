import math
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


class NumericalRecipes1992:
    """
    Pure 1992 Numerical Recipes in C (2nd Ed., Press et al., pp. 282-290):
      - Section 7.1: ran2() combined L'Ecuyer (1988) LCG + Bays-Durham (1976) 32-slot shuffle
      - Section 7.2: gasdev() Marsaglia (1962) polar Box-Muller Gaussian deviate
    """
    IM1 = 2147483563
    IM2 = 2147483399
    AM = 1.0 / IM1
    IMM1 = IM1 - 1
    IA1 = 40014
    IA2 = 40692
    IQ1 = 53668
    IQ2 = 52774
    IR1 = 12211
    IR2 = 3791
    NTAB = 32
    NDIV = 1 + IMM1 // NTAB
    EPS = 1.2e-7
    RNMX = 1.0 - EPS

    def __init__(self, idum: int = -1992):
        # Negative idum initializes the generator state and 32-entry shuffle table iv[]
        self.idum = -idum if idum < 0 else (idum if idum > 0 else 1)
        self.idum2 = self.idum
        self.iv = [0] * self.NTAB

        for j in range(self.NTAB + 7, -1, -1):
            k = self.idum // self.IQ1
            self.idum = self.IA1 * (self.idum - k * self.IQ1) - k * self.IR1
            if self.idum < 0:
                self.idum += self.IM1
            if j < self.NTAB:
                self.iv[j] = self.idum

        self.iy = self.iv[0]
        self.iset = 0
        self.gset = 0.0

    def ran2(self) -> float:
        k = self.idum // self.IQ1
        self.idum = self.IA1 * (self.idum - k * self.IQ1) - k * self.IR1
        if self.idum < 0:
            self.idum += self.IM1

        k = self.idum2 // self.IQ2
        self.idum2 = self.IA2 * (self.idum2 - k * self.IQ2) - k * self.IR2
        if self.idum2 < 0:
            self.idum2 += self.IM2

        j = self.iy // self.NDIV
        self.iy = self.iv[j] - self.idum2
        self.iv[j] = self.idum
        if self.iy < 1:
            self.iy += self.IMM1

        temp = self.AM * self.iy
        return self.RNMX if temp > self.RNMX else temp

    def gasdev(self) -> float:
        if self.iset == 0:
            while True:
                v1 = 2.0 * self.ran2() - 1.0
                v2 = 2.0 * self.ran2() - 1.0
                rsq = v1 * v1 + v2 * v2
                if 0.0 < rsq < 1.0:
                    break
            fac = math.sqrt(-2.0 * math.log(rsq) / rsq)
            self.gset = v1 * fac
            self.iset = 1
            return v2 * fac
        else:
            self.iset = 0
            return self.gset

    def gasdev_field(self, height: int, width: int) -> np.ndarray:
        total = height * width
        buf = np.empty(total, dtype=np.float32)
        for i in range(total):
            buf[i] = self.gasdev()
        return buf.reshape((height, width))


def generate_pure_nr1992_mottled_field(
    height: int = 668,
    width: int = 1174,
    seed: int = -1992,
    sigma_x: float = 10.5,
    sigma_y: float = 6.8,
    sigma_high: float = 60.0,
    mean_luma: float = 115.0,
    std_luma: float = 14.15,
) -> np.ndarray:
    """
    Mode A (100% Blind Forward Synthesis):
    Generates uncorrelated white Gaussian noise purely from 1992 NR `ran2` + `gasdev`
    and applies a 1980 Marr-Hildreth Difference-of-Gaussians spatial bandpass filter.
    """
    rng = NumericalRecipes1992(idum=seed)
    white = rng.gasdev_field(height, width)

    low_pass = cv2.GaussianBlur(white, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)
    band_pass = low_pass - cv2.GaussianBlur(low_pass, (0, 0), sigmaX=sigma_high, sigmaY=sigma_high)

    norm = (band_pass - band_pass.mean()) / (band_pass.std() + 1e-8)
    return np.clip(mean_luma + norm * std_luma, 0, 255).astype(np.uint8)


def extract_and_deblock_flir_background(
    video_path: str,
    frame_idx: int = 25,
    seed: int = -1992,
):
    """
    Mode B (Direct FLIR Plane Removal + NR1992 Hole Fill + DoG Macroblock Smoothing):
    Uses ONLY the original FLIR plane frame, strips the plane/orb/HUD/contrail, fills
    masked holes with 1992 NR `gasdev` band-limited grain, and melts 8x8 H.264 blocks.
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_idx}")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    A = gray[:668, 148:1060].copy()  # Active 4:3 FLIR picture area (668 x 912)

    # 1. MAD foreground mask (isolates plane, orb, HUD brackets/crosshair)
    med = float(np.median(A))
    mad = float(np.median(np.abs(A - med)))
    fg_mask = (A > med + 2.5 * 1.4826 * mad).astype(np.uint8)
    fg_mask = cv2.dilate(fg_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    bg_mask = (fg_mask == 0)

    # 2. Telea (2004) PDE inpainting + smooth horizontal contrail plume detrending
    inpainted = cv2.inpaint(A, fg_mask, inpaintRadius=15, flags=cv2.INPAINT_TELEA)
    wy = np.exp(-0.5 * ((np.arange(668)[:, None] - 195.0) / 32.0) ** 2)
    wx = 1.0 / (1.0 + np.exp(-(np.arange(912)[None, :] - 600.0) / 25.0))
    w_plume = (wy * wx).astype(np.float32)

    plume_excess = np.maximum(0.0, cv2.GaussianBlur(inpainted - med, (0, 0), sigmaX=40, sigmaY=16))
    detrended = A * (1 - fg_mask) + inpainted * fg_mask - w_plume * plume_excess

    # 3. Fill ONLY the masked plane/HUD holes using 1992 NR `ran2` + `gasdev`
    rng = NumericalRecipes1992(idum=seed)
    nr_white = rng.gasdev_field(A.shape[0], A.shape[1])
    hole_grain = cv2.GaussianBlur(nr_white, (0, 0), sigmaX=4.5, sigmaY=4.5)
    hole_grain = (hole_grain - hole_grain.mean()) / hole_grain.std() * float(detrended[bg_mask].std())

    alpha = cv2.GaussianBlur(fg_mask.astype(np.float32), (0, 0), sigmaX=5.0, sigmaY=5.0)
    local_base = cv2.GaussianBlur(inpainted - w_plume * plume_excess, (0, 0), sigmaX=18.0, sigmaY=18.0)
    plane_free_flir = np.clip(detrended * (1.0 - alpha) + (local_base + hole_grain) * alpha, 0, 255)

    # 4. Marr-Hildreth (1980) DoG bandpass (melts 8x8 H.264 blocks into organic blobs)
    lp = cv2.GaussianBlur(plane_free_flir, (0, 0), sigmaX=5.0, sigmaY=5.0)
    bp = lp - cv2.GaussianBlur(lp, (0, 0), sigmaX=60.0, sigmaY=60.0)
    deblocked_blobs = np.clip(bp / bp.std() * 14.2 + 115.4, 0, 255)

    return A, bg_mask, plane_free_flir.astype(np.uint8), deblocked_blobs.astype(np.uint8)


if __name__ == "__main__":
    # 1. Pure blind 1992 NR synthesis (no input video pixels touched)
    blind_blobs = generate_pure_nr1992_mottled_field()
    cv2.imwrite("pure_nr1992_blobs.png", blind_blobs)

    # 2. Direct FLIR plane-removed background + DoG macroblock smoothing
    A, bg_mask, plane_free, deblocked = extract_and_deblock_flir_background("buk05DCyLWGgI8B3.mp4", 25)
    cv2.imwrite("flir_plane_removed.png", plane_free)
    cv2.imwrite("flir_deblocked_blobs.png", deblocked)

    _, ssim_map = ssim(plane_free.astype(np.float32), A, data_range=255, full=True)
    pix_sim = (1.0 - np.mean(np.abs(plane_free[bg_mask].astype(np.float32) - A[bg_mask])) / 255.0) * 100
    print(f"Plane-free FLIR vs Original bg -> SSIM: {ssim_map[bg_mask].mean()*100:.2f}%, Pixel Sim: {pix_sim:.2f}%")
