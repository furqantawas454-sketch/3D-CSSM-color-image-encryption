# Step 8: own attacks (worst case: the attacker reuses one nonce), ablation and robustness
import numpy as np, json, os
from skimage.metrics import structural_similarity as ssim
from common import *
from cipher import encrypt, decrypt, schedule, KEY, NONCE
OUT = "out/"; os.makedirs(OUT, exist_ok=True)
R = {}
P = load("Peppers_256"); S = schedule(KEY, P.shape); C = encrypt(P, sched=S)
L = P.size

# ---- A1: codebook (position-wise substitution) attack with 256 chosen constant images
T = np.empty((256, L), np.uint8)
for t in range(256):
    T[t] = encrypt(np.full(P.shape, t, np.uint8), sched=S).ravel()
pred = T[P.ravel(), np.arange(L)]
R["codebook_attack"] = {"match_percent": float(100*np.mean(pred == C.ravel())), "random_guess_percent": 100/256}
# the same attack on a cipher with no feedback (permutation + keystream XOR only) succeeds completely
def weak(I):
    return (np.bitwise_xor(I.ravel(), S["k1"]))
Tw = np.stack([weak(np.full(P.shape, t, np.uint8)) for t in range(256)])
R["codebook_attack_on_xor_only"] = float(100*np.mean(Tw[P.ravel(), np.arange(L)] == weak(P)))

# ---- A2: chosen-plaintext localisation (one-voxel differences reveal nothing about positions)
rr = np.random.default_rng(5); first = []; last = []; npc = []
for t in range(50):
    P2 = P.copy(); i, j, c = rr.integers(0, 256), rr.integers(0, 256), rr.integers(0, 3)
    P2[i, j, c] ^= 1 << int(rr.integers(0, 8))
    D = (encrypt(P2, sched=S) != C).ravel(); idx = np.flatnonzero(D)
    first.append(int(idx.min())); last.append(int(idx.max())); npc.append(100*D.mean())
R["one_voxel_chosen"] = {"first_diff_max": int(max(first)), "last_diff_min": int(min(last)), "L": L,
                         "npcr_mean": float(np.mean(npc)), "npcr_min": float(np.min(npc))}

# ---- A3: known-plaintext difference attack: C xor C0 (all-zero image) does not reveal P
C0 = encrypt(np.zeros_like(P), sched=S)
guess = np.bitwise_xor(C, C0)
R["xor_with_zero_cipher"] = {"npcr_vs_plain": npcr_uaci(P, guess)[0], "corr_with_plain": float(np.corrcoef(P.ravel(), guess.ravel())[0, 1])}

# ---- A4: statistical distance between the ciphers of two related images under a reused nonce
P3 = P.copy(); P3[-1, -1, 2] ^= 1; C3 = encrypt(P3, sched=S)
X = np.bitwise_xor(C, C3)
R["related_xor"] = {"entropy": [entropy(X[..., c]) for c in range(3)], "chi2": [chisq(X[..., c]) for c in range(3)]}
print(json.dumps(R, indent=1))

# ---- ablation
def stats(enc_fn, key_like=None):
    Cc = enc_fn(P); npc = []; ua = []
    r = np.random.default_rng(11)
    for t in range(30):
        P2 = P.copy(); i, j, c = r.integers(0, 256), r.integers(0, 256), r.integers(0, 3)
        P2[i, j, c] = (int(P2[i, j, c]) + 1) % 256
        a, b = npcr_uaci(Cc, enc_fn(P2)); npc.append(a); ua.append(b)
    T2 = np.stack([enc_fn(np.full(P.shape, t, np.uint8)).ravel() for t in range(256)])
    cb = float(100*np.mean(T2[P.ravel(), np.arange(L)] == Cc.ravel()))
    return {"npcr_mean": float(np.mean(npc)), "npcr_min": float(np.min(npc)), "uaci_mean": float(np.mean(ua)),
            "corr_H": float(np.mean([abs(corr_all(Cc[..., c])["H"]) for c in range(3)])),
            "entropy": float(np.mean([entropy(Cc[..., c]) for c in range(3)])), "codebook_match": cb}
AB = {"full": stats(lambda I: encrypt(I, sched=S)),
      "no_permutation": stats(lambda I: encrypt(I, sched=S, use_perm=False)),
      "no_backward_pass": stats(lambda I: encrypt(I, sched=S, use_backward=False)),
      "no_perturbation": stats(lambda I: encrypt(I, sched=Snp)) if (Snp := schedule(KEY, P.shape, NONCE, perturb=False)) else None}
R["ablation"] = AB
print(json.dumps(AB, indent=1))

# ---- robustness (Peppers 512): noise and cropping on the cipher image
P5 = load("Peppers_512"); S5 = schedule(KEY, P5.shape); C5 = encrypt(P5, sched=S5)
def psnr(a, b):
    m = np.mean((a.astype(float) - b.astype(float))**2); return float("inf") if m == 0 else float(10*np.log10(255**2/m))
rob = {}; outs = {}
r = np.random.default_rng(21)
for dens in (0.001, 0.005, 0.01, 0.05):
    Cn = C5.copy(); m = r.random(C5.shape[:2]) < dens; ch = r.integers(0, 3, C5.shape[:2])
    vals = np.where(r.random(C5.shape[:2]) < 0.5, 0, 255).astype(np.uint8)
    Cn[m, ch[m]] = vals[m]
    D = decrypt(Cn, sched=S5); rob[f"sp_{dens}"] = {"psnr": psnr(P5, D), "ssim": float(ssim(P5, D, channel_axis=2))}; outs[f"sp_{dens}"] = D
for var in (0.0001, 0.001):
    Cn = np.clip(C5.astype(float) + r.normal(0, np.sqrt(var)*255, C5.shape), 0, 255).astype(np.uint8)
    D = decrypt(Cn, sched=S5); rob[f"gauss_{var}"] = {"psnr": psnr(P5, D), "ssim": float(ssim(P5, D, channel_axis=2))}; outs[f"gauss_{var}"] = D
for frac, sz in (("1/16", 128), ("1/4", 256)):
    Cn = C5.copy(); Cn[:sz, :sz, :] = 0
    D = decrypt(Cn, sched=S5); rob[f"crop_{frac}"] = {"psnr": psnr(P5, D), "ssim": float(ssim(P5, D, channel_axis=2))}; outs[f"crop_{frac}"] = D
R["robustness"] = rob
print(json.dumps(rob, indent=1))
np.savez_compressed(OUT + "robust_imgs.npz", **{k.replace("/", "_"): v for k, v in outs.items()})
json.dump(R, open(OUT + "attacks.json", "w"), indent=1)
