# Step 6: finite-precision behaviour. The map is run with every state variable rounded to N bits
# after each shear. Without perturbation the orbit must fall into a cycle; we measure transient and
# cycle lengths (Brent's algorithm). With the key-driven perturbation, we count distinct states visited.
import numpy as np, json, os, time
from numba import njit
from common import *
OUT = "out/"; os.makedirs(OUT, exist_ok=True)
R = {}

@njit(cache=True)
def qstep(X, Y, Z, a, b, c, d, N):
    """One iteration on the N-bit grid (states are integers in [0, 2^N))."""
    M = 2.0**N
    x = X/M; y = Y/M; z = Z/M
    x = (x + a*y + d*np.sin(TP*z)) % 1.0; X = int(x*M) % (1 << N); x = X/M
    y = (y + b*z + d*np.sin(TP*x)) % 1.0; Y = int(y*M) % (1 << N); y = Y/M
    z = (z + c*x + d*np.sin(TP*y)) % 1.0; Z = int(z*M) % (1 << N)
    return X, Y, Z

@njit(cache=True)
def hstep(X, Y, Z, N):
    """Quantised generalised Henon map (dissipative reference), state mapped from [-2.5, 2.5]."""
    M = 2.0**N
    x = X/M*5 - 2.5; y = Y/M*5 - 2.5; z = Z/M*5 - 2.5
    x, y, z = 1.76 - y*y - 0.1*z, x, y
    X = min(max(int((x + 2.5)/5*M), 0), (1 << N) - 1); Y = min(max(int((y + 2.5)/5*M), 0), (1 << N) - 1)
    Z = min(max(int((z + 2.5)/5*M), 0), (1 << N) - 1)
    return X, Y, Z

@njit(cache=True)
def brent_h(X0, Y0, Z0, N, cap):
    power = 1; lam = 1
    TX, TY, TZ = X0, Y0, Z0
    HX, HY, HZ = hstep(X0, Y0, Z0, N); steps = 0
    while enc(TX, TY, TZ, N) != enc(HX, HY, HZ, N):
        if power == lam:
            TX, TY, TZ = HX, HY, HZ; power *= 2; lam = 0
        HX, HY, HZ = hstep(HX, HY, HZ, N); lam += 1; steps += 1
        if steps > cap: return -1
    return lam

@njit(cache=True)
def enc(X, Y, Z, N):
    return (X << (2*N)) | (Y << N) | Z

@njit(cache=True)
def brent(X0, Y0, Z0, p, N, cap):
    """Returns (cycle length, transient length); (-1, -1) if no cycle within cap steps."""
    a, b, c, d = p[0], p[1], p[2], p[3]
    power = 1; lam = 1
    TX, TY, TZ = X0, Y0, Z0
    HX, HY, HZ = qstep(X0, Y0, Z0, a, b, c, d, N)
    steps = 0
    while enc(TX, TY, TZ, N) != enc(HX, HY, HZ, N):
        if power == lam:
            TX, TY, TZ = HX, HY, HZ; power *= 2; lam = 0
        HX, HY, HZ = qstep(HX, HY, HZ, a, b, c, d, N); lam += 1; steps += 1
        if steps > cap: return -1, -1
    # transient
    TX, TY, TZ = X0, Y0, Z0; HX, HY, HZ = X0, Y0, Z0
    for i in range(lam): HX, HY, HZ = qstep(HX, HY, HZ, a, b, c, d, N)
    mu = 0
    while enc(TX, TY, TZ, N) != enc(HX, HY, HZ, N):
        TX, TY, TZ = qstep(TX, TY, TZ, a, b, c, d, N); HX, HY, HZ = qstep(HX, HY, HZ, a, b, c, d, N); mu += 1
    return lam, mu

@njit(cache=True)
def distinct_curve(X, Y, Z, p, N, T, perturb, seed, m=16):
    """Number of distinct (X,Y,Z) states seen after t = 2^k steps, k = 0..log2(T)."""
    a, b, c, d = p[0], p[1], p[2], p[3]
    seen = np.zeros(1 << (3*N), np.uint8); cnt = 0; out = []; nxt = 1; u = np.uint64(seed)
    for t in range(1, T + 1):
        X, Y, Z = qstep(X, Y, Z, a, b, c, d, N)
        if perturb and (t % m == 0):
            u = u * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            X = (X + int(u >> np.uint64(64 - N//2))) % (1 << N)     # offset below 2^(N/2) grid steps
        e = enc(X, Y, Z, N)
        if seen[e] == 0: seen[e] = 1; cnt += 1
        if t == nxt: out.append(cnt); nxt *= 2
    return np.array(out)

rng = np.random.default_rng(3)
R["cycles"] = {}
for N in (5, 6, 7, 8):
    L, Mu = [], []
    t0 = time.time()
    for r in range(20):
        X0, Y0, Z0 = [int(v) for v in rng.integers(0, 1 << N, 3)]
        lam, mu = brent(X0, Y0, Z0, P0, N, 1 << 28)
        L.append(lam); Mu.append(mu)
    L = np.array(L); Mu = np.array(Mu)
    HL = []
    for r in range(20):
        X0, Y0, Z0 = [int(v) for v in rng.integers(0, 1 << N, 3)]
        HL.append(brent_h(X0, Y0, Z0, N, 1 << 28))
    R["cycles"][N] = {"cycle_mean": float(L.mean()), "cycle_min": int(L.min()), "cycle_max": int(L.max()),
                      "transient_mean": float(Mu.mean()), "state_space_log2": 3*N,
                      "random_map_expect": float(np.sqrt(np.pi*2.0**(3*N)/8)),
                      "random_perm_expect": float((2.0**(3*N) + 1)/2), "henon_cycle_mean": float(np.mean(HL)), "henon_cycle_max": int(np.max(HL))}
    print(N, R["cycles"][N], "%.1fs" % (time.time() - t0))

# distinct states with and without perturbation (N = 8 and 10)
R["distinct"] = {}
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5))
for k, N in enumerate((6, 8)):
    T = 1 << (3*N + 2)
    ax = axs[k]
    for perturb, col, lab in ((False, C2, "no perturbation"), (True, C1, "with perturbation")):
        cur = distinct_curve(1, 2, 3, P0, N, T, perturb, 12345)
        t = 2.0**np.arange(len(cur))
        ax.loglog(t, cur, "-o", ms=2, lw=0.9, color=col, label=lab)
        R["distinct"][f"{N}_{perturb}"] = {"T": T, "distinct_final": int(cur[-1]), "fraction_of_space": float(cur[-1]/2**(3*N))}
    ax.axhline(2.0**(3*N), color="k", ls="--", lw=0.6, label="state-space size $2^{%d}$" % (3*N))
    ax.set_xlabel("iterations $t$"); ax.set_ylabel("distinct states visited")
    ax.set_title(f"({chr(97+k)}) $N={N}$ bits per variable", fontsize=8); ax.legend(fontsize=6)
fig.tight_layout(); savefig(fig, "fig_precision")
print(R["distinct"])
json.dump(R, open(OUT + "precision.json", "w"), indent=1)
