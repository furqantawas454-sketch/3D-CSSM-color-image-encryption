# Step 7: security and performance analysis of the 3D-CSSM colour cipher
import numpy as np, json, time, os, platform, subprocess
from scipy.stats import norm, chi2
from common import *
from PIL import Image
from cipher import encrypt, decrypt, schedule, KEY, NONCE
OUT = "out/"; os.makedirs(OUT, exist_ok=True)
R = {}

def critical(MN, F=255):
    out = {}
    for al in (0.05, 0.01, 0.001):
        n = (F - norm.ppf(1-al)*np.sqrt(F/MN)) / (F+1) * 100      # Wu et al. (2011)
        mu = (F+2)/(3*F+3)*100
        sg = np.sqrt((F+2)*(F*F+2*F+3)/(18*(F+1)**2*MN*F))*100
        q = norm.ppf(al/2)
        out[str(al)] = {"N": n, "U_lo": mu+q*sg, "U_hi": mu-q*sg}
    return out
R["npcr_uaci_critical"] = {"256": critical(256*256), "512": critical(512*512)}

def local_entropy(ch, k=30, TB=1936, seed=0):
    rng = np.random.default_rng(seed); v = ch.ravel(); nb = v.size // TB
    idx = rng.choice(nb, size=k, replace=False)
    return float(np.mean([entropy(v[i*TB:(i+1)*TB]) for i in idx]))
rng = np.random.default_rng(12345)
mc = [np.mean([entropy(rng.integers(0, 256, 1936, dtype=np.uint8)) for _ in range(30)]) for _ in range(3000)]
R["local_entropy_mc"] = {"mean": float(np.mean(mc)), "lo_0.05": float(np.percentile(mc, 2.5)), "hi_0.05": float(np.percentile(mc, 97.5)),
                         "lo_0.001": float(np.percentile(mc, 0.05)), "hi_0.001": float(np.percentile(mc, 99.95))}
R["chi2_crit_0.05"] = float(chi2.ppf(0.95, 255)); R["chi2_crit_0.01"] = float(chi2.ppf(0.99, 255))

cache = {}; SCH = {}
for size in (256, 512):
    SCH[size] = S = schedule(KEY, (size, size, 3))
    for n in NAMES:
        P = load(f"{n}_{size}"); C = encrypt(P, sched=S); D = decrypt(C, sched=S)
        assert (D == P).all()
        cache[(n, size)] = (P, C)
        r = {"lossless": True}
        for tag, I in (("plain", P), ("cipher", C)):
            r[tag] = {"entropy": [entropy(I[..., c]) for c in range(3)],
                      "local_entropy": [local_entropy(I[..., c], seed=c) for c in range(3)],
                      "chi2": [chisq(I[..., c]) for c in range(3)],
                      "corr": [corr_all(I[..., c]) for c in range(3)],
                      "cross_channel": {"RG": float(np.corrcoef(I[..., 0].ravel(), I[..., 1].ravel())[0, 1]),
                                        "RB": float(np.corrcoef(I[..., 0].ravel(), I[..., 2].ravel())[0, 1]),
                                        "GB": float(np.corrcoef(I[..., 1].ravel(), I[..., 2].ravel())[0, 1])}}
        rr = np.random.default_rng(7); NP = []; UA = []; per_ch = []; BD = []
        for t in range(100):
            P2 = P.copy(); i, j, c = rr.integers(0, size), rr.integers(0, size), rr.integers(0, 3)
            P2[i, j, c] = (int(P2[i, j, c]) + 1) % 256
            C2 = encrypt(P2, sched=S)
            a, b = npcr_uaci(C, C2); NP.append(a); UA.append(b); BD.append(bit_diff(C, C2))
            per_ch.append([npcr_uaci(C[..., k], C2[..., k])[0] for k in range(3)])
        r["npcr"] = {"mean": float(np.mean(NP)), "min": float(np.min(NP)), "max": float(np.max(NP))}
        r["uaci"] = {"mean": float(np.mean(UA)), "min": float(np.min(UA)), "max": float(np.max(UA))}
        r["bitdiff"] = {"mean": float(np.mean(BD)), "min": float(np.min(BD))}
        r["npcr_per_channel"] = np.mean(per_ch, axis=0).tolist()
        R[f"{n}_{size}"] = r
        print(n, size, "done", flush=True)

# ---- key sensitivity (Peppers 512): change each key component by a tiny amount
P, C = cache[("Peppers", 512)]
DELTA = {"x0": 1e-15, "y0": 1e-15, "z0": 1e-15, "a": 1e-14, "b": 1e-14, "c": 1e-14, "d": 1e-15}
ks = {}
for k, (nm, dl) in enumerate(DELTA.items()):
    K2 = list(KEY); K2[k] += dl; K2 = tuple(K2)
    C2 = encrypt(P, K2); D2 = decrypt(C, K2)
    e = npcr_uaci(C, C2); d = npcr_uaci(P, D2)
    ks[nm] = {"delta": dl, "enc_npcr": e[0], "enc_uaci": e[1], "enc_bits": bit_diff(C, C2), "dec_npcr": d[0], "dec_uaci": d[1],
              "dec_entropy": float(np.mean([entropy(D2[..., c]) for c in range(3)]))}
    if nm == "x0": np.save(OUT + "ks_C2.npy", C2); np.save(OUT + "ks_D2.npy", D2)
    print(nm, ks[nm])
R["key_sensitivity"] = ks
# key space from the tested resolutions
dom = {"x0": 1, "y0": 1, "z0": 1, "a": 97, "b": 97, "c": 97, "d": 0.25}
R["key_space"] = {"log2": float(sum(np.log2(dom[k]/DELTA[k]) for k in DELTA)),
                  "per_component_log2": {k: float(np.log2(dom[k]/DELTA[k])) for k in DELTA}}
print("key space log2", R["key_space"]["log2"])
# nonce sensitivity and fresh nonces
P256 = load("Peppers_256"); C256 = encrypt(P256); nb = []
for b in range(0, 128, 8):
    N2 = bytearray(NONCE); N2[b // 8] ^= 1 << (b % 8); C2 = encrypt(P256, nonce=bytes(N2))
    nb.append(npcr_uaci(C256, C2) + (bit_diff(C256, C2),))
nb = np.array(nb); R["nonce_sensitivity"] = {"npcr_mean": float(nb[:, 0].mean()), "npcr_min": float(nb[:, 0].min()),
                                             "uaci_mean": float(nb[:, 1].mean()), "bits_mean": float(nb[:, 2].mean())}
# random keys: tiny change in a random component (Peppers 256)
rr = np.random.default_rng(99); kb = []
for t in range(100):
    K1 = (rr.uniform(0.01, 0.99), rr.uniform(0.01, 0.99), rr.uniform(0.01, 0.99), rr.uniform(3, 100), rr.uniform(3, 100),
          rr.uniform(3, 100), rr.uniform(0.05, 0.3))
    j = int(rr.integers(0, 7)); K2 = list(K1); K2[j] += list(DELTA.values())[j]
    kb.append(npcr_uaci(encrypt(P256, K1), encrypt(P256, tuple(K2))))
kb = np.array(kb); R["key_sensitivity_random"] = {"npcr_mean": float(kb[:, 0].mean()), "npcr_min": float(kb[:, 0].min()),
                                                  "uaci_mean": float(kb[:, 1].mean())}

# ---- special images
S512 = SCH[512]; sp = {}
grad = np.tile(np.arange(512, dtype=np.uint16)[None, :, None]//2, (512, 1, 3)).astype(np.uint8)
chk = ((np.indices((512, 512)).sum(0)//32) % 2 * 255).astype(np.uint8)[..., None].repeat(3, 2)
for nm, I in (("black", np.zeros((512, 512, 3), np.uint8)), ("white", np.full((512, 512, 3), 255, np.uint8)),
              ("gradient", grad), ("checkerboard", chk)):
    Cs = encrypt(I, sched=S512); assert (decrypt(Cs, sched=S512) == I).all()
    sp[nm] = {"entropy": [entropy(Cs[..., c]) for c in range(3)], "chi2": [chisq(Cs[..., c]) for c in range(3)],
              "corr": [corr_all(Cs[..., c]) for c in range(3)]}
    np.save(OUT + f"special_{nm}.npy", Cs); np.save(OUT + f"special_{nm}_plain.npy", I)
B1 = np.zeros((512, 512, 3), np.uint8); B2 = B1.copy(); B2[0, 0, 0] = 1
sp["black_1px_npcr_uaci"] = npcr_uaci(encrypt(B1, sched=S512), encrypt(B2, sched=S512))
R["special"] = sp

# ---- speed
spd = {}
big = np.array(Image.open("imgs/Kodim23_1024.png").convert("RGB").resize((2048, 2048), Image.BICUBIC))
for nm, I in (("256x256", load("Peppers_256")), ("512x512", load("Peppers_512")), ("1024x1024", load("Kodim23_1024")), ("2048x2048", big)):
    Ts = []; Td = []; Tk = []
    for _ in range(3):
        t0 = time.perf_counter(); L = schedule(KEY, I.shape); Tk.append(time.perf_counter() - t0)
    encrypt(I, sched=L)
    for _ in range(3):
        t0 = time.perf_counter(); Cx = encrypt(I, sched=L); t1 = time.perf_counter(); Dx = decrypt(Cx, sched=L); t2 = time.perf_counter()
        Ts.append(t1 - t0); Td.append(t2 - t1)
    assert (Dx == I).all()
    spd[nm] = {"sched_s": float(np.mean(Tk)), "enc_s": float(np.mean(Ts)), "dec_s": float(np.mean(Td)),
               "MBps": float(I.size/(np.mean(Ts) + np.mean(Tk))/2**20), "total_s": float(np.mean(Tk) + np.mean(Ts))}
    print(nm, spd[nm])
cpu = subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout.strip()
R["speed"] = spd; R["platform"] = {"cpu": cpu, "python": platform.python_version(), "numpy": np.__version__}
json.dump(R, open(OUT + "security.json", "w"), indent=1)
np.savez_compressed(OUT + "ciphers.npz", **{f"{n}_{s}_C": cache[(n, s)][1] for (n, s) in cache})
print("ALL DONE")
