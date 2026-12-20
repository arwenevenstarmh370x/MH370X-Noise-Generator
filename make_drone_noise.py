"""Drone frame noise, made with no Adobe software: one file, Python + numpy + OpenCV (+ ffmpeg only to read the video).

  python3 make_drone_noise.py --video drone.mp4 --frame 0 --out outdir

Every stage is textbook code or plain arithmetic:
  1. Frame number    F = video frame + 36                                   (addition)
  2. Seed            for each row y and each 32-px strip starting at x:
                     S = (RandomSeed XOR F) XOR (((y+256) << 16) OR ((x+256) AND 0xFFE0) OR 1)
                                                                            (XOR, shift, AND, OR on integers)
  3. Random numbers  ran2, Numerical Recipes in C (1992), p.282, started at -S   (textbook)
  4. Bell curve      gasdev polar method, same book p.289; 3 values per pixel     (textbook)
  5. Add channels    grain = R + G + B                                      (addition)
  6. Shrink to 2/3   average each 3x3 block of the 1920x1080 layer into 1 color-plane pixel  (averaging)
  7. Blur            Gaussian, sigma 4 color px (8 video px)                (standard filter)
  8. Sign            multiply by -1                                         (multiplication)
Scoring (only needs the video): frame minus the median of frames 0-240 (scene removed), Cb plane, same band-pass
on both, Pearson correlation. Controls: the same picture made for frame number F+1.
"""
import argparse, os, subprocess
import numpy as np, cv2
IM1,IM2=2147483563,2147483399
AM=np.float32(1.0/IM1); IMM1=IM1-1
IA1,IA2,IQ1,IQ2,IR1,IR2=40014,40692,53668,52774,12211,3791
NTAB=32; NDIV=1+IMM1//NTAB
RNMX=np.float32(1.0-1.2e-7)

class Ran2:
    def __init__(self,seeds):
        idum=np.abs(np.asarray(seeds,np.int64)); idum[idum<1]=1   # *idum = -(*idum)
        self.idum2=idum.copy(); self.iv=np.zeros((len(idum),NTAB),np.int64)
        for j in range(NTAB+7,-1,-1):
            k=idum//IQ1; idum=IA1*(idum-k*IQ1)-k*IR1; idum=np.where(idum<0,idum+IM1,idum)
            if j<NTAB: self.iv[:,j]=idum
        self.iy=self.iv[:,0].copy(); self.idum=idum; self.r=np.arange(len(idum))
    def next(self):
        k=self.idum//IQ1; self.idum=IA1*(self.idum-k*IQ1)-k*IR1; self.idum=np.where(self.idum<0,self.idum+IM1,self.idum)
        k=self.idum2//IQ2; self.idum2=IA2*(self.idum2-k*IQ2)-k*IR2; self.idum2=np.where(self.idum2<0,self.idum2+IM2,self.idum2)
        j=self.iy//NDIV; self.iy=self.iv[self.r,j]-self.idum2; self.iv[self.r,j]=self.idum
        self.iy=np.where(self.iy<1,self.iy+IMM1,self.iy)
        t=AM*self.iy.astype(np.float32); return np.minimum(t,RNMX)

def gaussians(seeds,n,nr_order=False):
    """n Gaussian values per generator (polar method). Generators that reject draw again, like the book's do-while."""
    g=Ran2(seeds); G=len(seeds); out=np.empty((G,n)); have=np.zeros(G,int)
    while (have<n).any():
        v1=2.0*g.next().astype(np.float64)-1.0; v2=2.0*g.next().astype(np.float64)-1.0
        # note: generators that are already full keep drawing; that does not change their earlier output
        v1=v1.astype(np.float32).astype(np.float64); v2=v2.astype(np.float32).astype(np.float64)
        rsq=v1*v1+v2*v2; ok=(rsq<1.0)&(rsq>0.0)&(have<n)
        fac=np.sqrt(-2.0*np.log(np.where(ok,rsq,0.5))/np.where(ok,rsq,0.5))
        a,b=(v2*fac,v1*fac) if nr_order else (v1*fac,v2*fac)
        idx=np.nonzero(ok)[0]
        for val in (a,b):
            m=idx[have[idx]<n]; out[m,have[m]]=val[m]; have[m]+=1
    return out

def layer(frame_index,random_seed=0,W=1920,H=1080,scale=1.0,nr_order=False):
    """Raw layer (H,W,3). scale multiplies each Gaussian (the plug-in uses 0.5 then x2 = 1)."""
    s=int(random_seed)^int(frame_index)
    ys=np.arange(H)[:,None]; xs=np.arange(0,W,32)[None,:]
    seeds=(s^(((ys+256)<<16)|((xs+256)&0xFFE0)|1)).ravel()
    v=gaussians(seeds,96,nr_order)*scale
    return v.reshape(H,W//32,32,3).reshape(H,W,3)

def picture(video_frame, random_seed=0, offset=36):
    L = layer(video_frame + offset, random_seed)                      # stages 1-4
    g = L.sum(2).reshape(360, 3, 640, 3).mean(axis=(1, 3))            # stages 5-6
    return -cv2.GaussianBlur(g.astype(np.float32), (0, 0), 4.0)       # stages 7-8

def read_cb(video, n):
    W, H = 1280, 720; fs = W*H*3//2
    p = subprocess.Popen(['ffmpeg','-v','error','-i',video,'-frames:v',str(n),'-f','rawvideo','-pix_fmt','yuv420p','-'],
                         stdout=subprocess.PIPE)
    out = np.empty((n, H//2, W//2), np.float32)
    for i in range(n):
        b = np.frombuffer(p.stdout.read(fs), np.uint8); out[i] = b[W*H:W*H*5//4].reshape(H//2, W//2)
    return out

def ncc(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a*b).sum() / np.sqrt((a*a).sum()*(b*b).sum()))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--video', required=True); ap.add_argument('--frame', type=int, default=0)
    ap.add_argument('--out', default='out'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    f = a.frame
    U = read_cb(a.video, 241); resid = U[f] - np.median(U, 0)
    ours, ctrl = picture(f), picture(f, offset=37)
    G = lambda x, s: cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)
    sl = (slice(5, 355), slice(81, 559))                               # picture area, color-plane px
    print('frame %d, whole picture area, blotch band (2-8 color px):' % f)
    print('  ours %.3f   control F+1 %.3f' % (ncc((G(ours,2)-G(ours,8))[sl], (G(resid,2)-G(resid,8))[sl]),
                                              ncc((G(ctrl,2)-G(ctrl,8))[sl], (G(resid,2)-G(resid,8))[sl])))
    # the window of the 2025 flip video: video px x 507, y 91, 384 x 399, shown 1066 x 1106
    X = ((507 + (np.arange(1066)+0.5)*384/1066)/2 - 0.5).astype(np.float32)
    Y = ((91 + (np.arange(1106)+0.5)*399/1106)/2 - 0.5).astype(np.float32)
    MX, MY = np.meshgrid(X, Y)
    def win(img):
        w = cv2.remap(G(resid*0+img, 0.01), MX, MY, cv2.INTER_CUBIC); w = w - G(w, 55)
        return w
    D, O, C = win(G(resid, 4.0)), win(ours), win(ctrl)
    c = (slice(60, -60), slice(60, -60))
    print('flip window: ours %.3f   control F+1 %.3f' % (ncc(O[c], D[c]), ncc(C[c], D[c])))
    def to8(x): x = (x - x.mean())/x.std(); return np.clip(128 + 45*x, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(a.out, 'frame%d_drone_noise.png' % f), to8(D))
    cv2.imwrite(os.path.join(a.out, 'frame%d_ours.png' % f), to8(O))
    cv2.imwrite(os.path.join(a.out, 'frame%d_control.png' % f), to8(C))
    cv2.imwrite(os.path.join(a.out, 'frame%d_overlay.png' % f), np.dstack([np.zeros_like(to8(D)), to8(O), to8(D)]))
    full = to8(ours); cv2.imwrite(os.path.join(a.out, 'frame%d_ours_full.png' % f), cv2.resize(full, (1280, 720)))
    vw = cv2.VideoWriter(os.path.join(a.out, 'frame%d_flip.mp4' % f), cv2.VideoWriter_fourcc(*'mp4v'), 2, (1066, 1106), False)
    for img in [to8(D), to8(O)] * 4: vw.write(img)
    vw.release()

if __name__ == '__main__':
    main()
