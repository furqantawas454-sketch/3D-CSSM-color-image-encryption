# Step 0: quick check -- encrypt and decrypt Peppers (512x512) and print a few measures
import numpy as np, time
from common import load, entropy, corr_all, npcr_uaci
from cipher import encrypt, decrypt, schedule, KEY, NONCE
P = load("Peppers_512")
S = schedule(KEY, P.shape, NONCE); C = encrypt(P, sched=S)          # warm-up (JIT compile)
t = time.perf_counter(); S = schedule(KEY, P.shape, NONCE); t_s = time.perf_counter() - t
t = time.perf_counter(); C = encrypt(P, sched=S); t_e = time.perf_counter() - t
D = decrypt(C, sched=S)
print("Lossless decryption :", bool((D == P).all()))
print("Key schedule time   : %.4f s" % t_s)
print("Encryption time     : %.4f s" % t_e)
print("Cipher entropy      : %.4f" % np.mean([entropy(C[..., c]) for c in range(3)]))
for c, n in enumerate("RGB"): print("Corr. horizontal %s  : %+.4f" % (n, corr_all(C[..., c])["H"]))
P2 = P.copy(); P2[100, 200, 1] ^= 1
print("NPCR / UACI (%%)     : %.4f / %.4f" % npcr_uaci(C, encrypt(P2, sched=S)))
# error propagation: change one cipher byte and count the wrong values after decryption (bound: 17)
rng = np.random.default_rng(7); bad = []
for _ in range(200):
    i, j, c = rng.integers(16, 496), rng.integers(0, 512), rng.integers(0, 3)
    C2 = C.copy(); C2[i, j, c] ^= np.uint8(rng.integers(1, 256))
    bad.append(int((decrypt(C2, sched=S) != P).sum()))
print("Wrong values per damaged cipher byte (200 trials): min %d, mean %.1f, max %d" % (min(bad), np.mean(bad), max(bad)))
