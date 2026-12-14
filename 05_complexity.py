# Step 5: complexity of the 3D-CSSM output -- spectral entropy (SE), permutation entropy (PE) and
# C0 complexity as 3D surfaces over the a-b and c-d planes, sample entropy (SampEn), and the 0-1 test.
import numpy as np, json, os, math
from numba import njit
from common import *
OUT = "out/"; os.makedirs(OUT, exist_ok=True)
R = {}
NS = 5000   # sequence length

def spectral_entropy(x):
    X = np.fft.fft(x - x.mean()); n = len(x)//2
    p = np.abs(X[:n])**2; p = p/p.sum(); p = p[p > 0]
    return float(-(p*np.log(p)).sum()/np.log(n))

@njit(cache=True)
def _pe_counts(x, m):
    n = x.size - m + 1; codes = np.zeros(n, np.int64)
    for i in range(n):
        w = x[i:i+m]; o = np.argsort(w); c = 0
        for j in range(m): c = c*m + o[j]
        codes[i] = c
    return codes
def perm_entropy(x, m=4):
    _, cnt = np.unique(_pe_counts(x, m), return_counts=True); p = cnt/cnt.sum()
    return float(-(p*np.log(p)).sum()/np.log(math.factorial(m)))

def c0(x, r=5.0):
    x = x - x.mean()
    X = np.fft.fft(x); G = np.mean(np.abs(X)**2)
    Y = np.where(np.abs(X)**2 > r*G, X, 0); y = np.fft.ifft(Y).real
    return float(np.sum(np.abs(x - y)**2)/np.sum(np.abs(x)**2))

def zero_one(x, nc=100, seed=0):
    """Gottwald-Melbourne 0-1 test (correlation method); returns median K and one (p, q) path."""
    rng = np.random.default_rng(seed); N = len(x); n = np.arange(1, N+1); ncut = N//10; K = []
    path = None
    for c in rng.uniform(np.pi/5, 4*np.pi/5, nc):
        p = np.cumsum(x*np.cos(c*n)); q = np.cumsum(x*np.sin(c*n))
        if path is None: path = (p, q)
        M = np.array([np.mean((p[j:]-p[:-j])**2 + (q[j:]-q[:-j])**2) for j in range(1, ncut+1)])
        D = M - (np.mean(x)**2)*(1 - np.cos(c*np.arange(1, ncut+1)))/(1 - np.cos(c))
        K.append(np.corrcoef(np.arange(1, ncut+1), D)[0, 1])
    return float(np.median(K)), path

@njit(cache=True)
def sample_entropy(x, m=2, rf=0.2):
    """SampEn(m, r) with r = rf * std(x) and the Chebyshev distance (Richman and Moorman)."""
    r = rf*np.std(x); n = x.size; B = 0; A = 0
    for i in range(n - m):
        for j in range(i + 1, n - m):
            ok = True
            for k in range(m):
                if abs(x[i+k] - x[j+k]) > r:
                    ok = False; break
            if ok:
                B += 1
                if abs(x[i+m] - x[j+m]) <= r: A += 1
    return -np.log(A/B) if A > 0 and B > 0 else np.inf

def measures(x):
    return spectral_entropy(x), perm_entropy(x), c0(x)

# ---- against each parameter
NP_ = 150; CPX = {}
for k, pn in enumerate(PNAMES):
    lo, hi = RANGES[pn]; v = np.linspace(lo, hi, NP_)
    P = np.tile(P0, (NP_, 1)); P[:, k] = v
    vals = np.array([measures(orbit(S0, p, NS)[:, 0]) for p in P])
    CPX[pn] = (v, vals)
    R[pn] = {"SE_min": float(vals[:, 0].min()), "PE_min": float(vals[:, 1].min()), "C0_min": float(vals[:, 2].min()),
             "SE_mean": float(vals[:, 0].mean()), "PE_mean": float(vals[:, 1].mean()), "C0_mean": float(vals[:, 2].mean())}
    print(pn, R[pn])
# ---- 3D surfaces of SE, PE and C0 over the a-b and c-d planes (same layout as Figs. 4 and 6)
n_c = 40
def c_grid(r):
    t = np.linspace(0, 1, n_c)
    return r[0] + (r[1] - r[0])*t**2 if r[1] > 1 else np.linspace(*r, n_c)
CPL = (("a", "b", (0, 100), (0, 100)), ("c", "d", (0, 100), (0, 1)))
CS = {}
for p1, p2, r1, r2 in CPL:
    v1 = c_grid(r1); v2 = c_grid(r2); G1, G2 = np.meshgrid(v1, v2, indexing="ij"); M = np.zeros((n_c, n_c, 3))
    for i in range(n_c):
        for j in range(n_c):
            p = P0.copy(); p[PNAMES.index(p1)] = G1[i, j]; p[PNAMES.index(p2)] = G2[i, j]
            M[i, j] = measures(orbit(S0, p, NS)[:, 0])
    CS[p1 + p2] = (G1, G2, M)
    kd = np.ones(G1.shape, bool)
    for q, G in zip(p1 + p2, (G1, G2)):
        lo, hi = (0.05, 0.3) if q == "d" else (3, 100); kd &= (G >= lo) & (G <= hi)
    R["plane_" + p1 + p2] = {LBL_: {"min_all": float(M[..., t].min()), "min_keydomain": float(M[..., t][kd].min()),
                                    "mean_keydomain": float(M[..., t][kd].mean())} for t, LBL_ in enumerate(("SE", "PE", "C0"))}
    print(p1 + p2, R["plane_" + p1 + p2])
LBL = ["SE", "PE", "C0"]; CMAPS = ("Blues", "Oranges", "Greens")
fig = plt.figure(figsize=(W2, 8.6))
for i in range(3):
    for j, (p1, p2, r1, r2) in enumerate(CPL):
        G1, G2, M = CS[p1 + p2]; Z = M[..., i]
        ax = fig.add_subplot(3, 2, 2*i + j + 1, projection="3d")
        ax.plot_surface(G1, G2, Z, cmap=CMAPS[i], vmin=0.55, vmax=1.02, rstride=1, cstride=1, lw=0.15,
                        edgecolor=(0, 0, 0, 0.06), antialiased=True, rasterized=True)
        ax.plot([r1[0], r1[1], r1[1], r1[0], r1[0]], [r2[0], r2[0], r2[1], r2[1], r2[0]], 1.0, color="k", lw=0.7, ls="--")
        ax.set_xlim(*r1); ax.set_ylim(*r2); ax.set_zlim(0.5, 1.02)
        ax.set_xlabel(f"${p1}$", labelpad=-4, fontsize=11); ax.set_ylabel(f"${p2}$", labelpad=-4, fontsize=11)
        ax.zaxis.set_rotate_label(False); ax.set_zlabel(LBL[i], labelpad=-2, rotation=0, fontsize=9)
        ax.tick_params(labelsize=6, pad=-2); ax.view_init(24, -58)
        fx = ", ".join(f"${q}={P0[PNAMES.index(q)]:g}$" for q in PNAMES if q not in (p1, p2))
        ax.set_title(f"({chr(97 + 2*i + j)}) {LBL[i]} vs ${p1}$ and ${p2}$  ({fx})", fontsize=8.5, pad=2)
fig.subplots_adjust(left=0.0, right=0.96, bottom=0.02, top=0.98, wspace=0.05, hspace=0.12)
savefig(fig, "fig_complexity")

# ---- 0-1 test and comparison with classic maps
def logistic(n, r=4.0, x=0.3):
    o = np.empty(n)
    for i in range(1000 + n):
        x = r*x*(1 - x)
        if i >= 1000: o[i-1000] = x
    return o
def sine(n, r=1.0, x=0.3):
    o = np.empty(n)
    for i in range(1000 + n):
        x = r*np.sin(np.pi*x)
        if i >= 1000: o[i-1000] = x
    return o
def henon3d(n):
    x, y, z = 0.1, 0.1, 0.1; o = np.empty(n)
    for i in range(1000 + n):
        x, y, z = 1.76 - y*y - 0.1*z, x, y
        if i >= 1000: o[i-1000] = x
    return o
seqs = {"Logistic ($r=4$)": logistic(NS), "Sine ($r=1$)": sine(NS), "3D Hénon (Baier–Klein)": henon3d(NS),
        "3D-CSSM, $x$": orbit(S0, P0, NS)[:, 0], "3D-CSSM, $y$": orbit(S0, P0, NS)[:, 1], "3D-CSSM, $z$": orbit(S0, P0, NS)[:, 2]}
R["compare"] = {}
for name, x in seqs.items():
    se, pe, cc = measures(x); K, _ = zero_one(x[:3000]); sa = float(sample_entropy(x[:2000].astype(np.float64)))
    R["compare"][name] = {"SE": se, "PE": pe, "C0": cc, "SampEn": sa, "K": K}
print(R["compare"])
K, (p, q) = zero_one(orbit(S0, P0, 3000)[:, 0])
fig, ax = plt.subplots(figsize=(W1, 2.6))
ax.plot(p, q, lw=0.4, color=C1); ax.set_xlabel("$p_c(n)$"); ax.set_ylabel("$q_c(n)$")
ax.set_title(f"0–1 test: $(p_c,q_c)$ path for $x$, $K={K:.4f}$", fontsize=8)
fig.tight_layout(); savefig(fig, "fig_se_01")
R["K_default"] = K
json.dump(R, open(OUT + "complexity.json", "w"), indent=1)
