# Step 4: initial-value behaviour (multistability check) and uniformity of the invariant measure,
# compared with a dissipative 3D map (generalised Henon map of Baier and Klein).
import numpy as np, json, os
from scipy.stats import chi2
from numba import njit
from common import *
OUT = "out/"; os.makedirs(OUT, exist_ok=True)
R = {}

# ---- Lyapunov spectrum and bifurcation against each initial value
NI = 300
fig, axs = plt.subplots(2, 3, figsize=(W2, 3.9))
@njit(cache=True)
def le_ic(k, v, p, n):
    out = np.empty((v.size, 3))
    for i in range(v.size):
        s = np.array([0.1234, 0.5678, 0.9012]); s[k] = v[i]
        out[i] = lyap(p, s, n)
    return out
@njit(cache=True)
def bif_ic(k, v, p, keep):
    out = np.empty((v.size, keep, 3))
    for i in range(v.size):
        s = np.array([0.1234, 0.5678, 0.9012]); s[k] = v[i]
        out[i] = orbit(s, p, keep, 500)
    return out
R["ic"] = {}
for k in range(3):
    v = np.linspace(0.001, 0.999, NI)
    le = le_ic(k, v, P0, 3000); B = bif_ic(k, np.linspace(0.001, 0.999, 1200), P0, 100)
    R["ic"][VNAMES[k] + "0"] = {"l1_min": float(le[:, 0].min()), "l1_max": float(le[:, 0].max()),
                                "l2_min": float(le[:, 1].min()), "l2_max": float(le[:, 1].max()),
                                "l1_std": float(le[:, 0].std()), "l2_std": float(le[:, 1].std())}
    ax = axs[0, k]
    ax.plot(np.repeat(np.linspace(0.001, 0.999, 1200), 100), B[:, :, 0].ravel(), ".", color=C1, alpha=0.25, ms=0.6, mew=0, rasterized=True)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel(f"${VNAMES[k]}_0$"); ax.set_ylabel("$x$")
    ax.set_title(f"({chr(97+k)}) $x$ vs ${VNAMES[k]}_0$", fontsize=8)
    ax = axs[1, k]
    for i in range(3): ax.plot(v, le[:, i], color=[C1, C2, C3][i], lw=0.8, label=f"$\\lambda_{VNAMES[i]}$")
    ax.axhline(0, color="k", lw=0.5, ls="--"); ax.set_xlim(0, 1); ax.set_xlabel(f"${VNAMES[k]}_0$")
    ax.set_title(f"({chr(100+k)}) spectrum vs ${VNAMES[k]}_0$", fontsize=8)
    if k == 0: ax.legend(fontsize=6, loc="center right", framealpha=0.9)
fig.tight_layout(); savefig(fig, "fig_ic")
print(R["ic"])

# ---- coexisting orbits from four initial states (3D)
ICS = [(0.1, 0.2, 0.3), (0.7, 0.1, 0.5), (0.33, 0.66, 0.99), (0.9, 0.9, 0.05)]
fig = plt.figure(figsize=(W1*1.25, 3.0)); ax = fig.add_subplot(111, projection="3d")
for k, s in enumerate(ICS):
    o = orbit(np.array(s), P0, 1500, 0)
    ax.scatter(o[:, 0], o[:, 1], o[:, 2], s=0.8, lw=0, color=[C1, C2, C3, C4][k], label=f"$\\mathbf{{s}}_0={s}$", rasterized=True)
ax.set_xlabel("$x$", labelpad=-6); ax.set_ylabel("$y$", labelpad=-6); ax.set_zlabel("$z$", labelpad=-6)
ax.tick_params(labelsize=6, pad=-2); ax.legend(fontsize=5.5, loc="upper left", markerscale=6, framealpha=0.9)
fig.tight_layout(); savefig(fig, "fig_coexist")

# ---- invariant measure: 3D-CSSM versus a dissipative 3D map
@njit(cache=True)
def henon3d(n, skip=1000):
    """Generalised Henon map (Baier-Klein): x' = 1.76 - y^2 - 0.1 z, y' = x, z' = y."""
    x, y, z = 0.1, 0.1, 0.1; out = np.empty((n, 3))
    for i in range(skip + n):
        x, y, z = 1.76 - y*y - 0.1*z, x, y
        if i >= skip: out[i - skip, 0] = x; out[i - skip, 1] = y; out[i - skip, 2] = z
    return out
N = 1_000_000; NB = 16
oc = orbit(S0, P0, N); oh = henon3d(N)
oh = (oh - oh.min(0))/(oh.max(0) - oh.min(0) + 1e-12)
def cube_counts(o):
    idx = np.minimum((o*NB).astype(int), NB-1)
    return np.bincount(idx[:, 0]*NB*NB + idx[:, 1]*NB + idx[:, 2], minlength=NB**3).reshape(NB, NB, NB)
cc, ch = cube_counts(oc), cube_counts(oh)
E = N/NB**3
R["uniform"] = {"cssm_chi2_3d": float(((cc-E)**2/E).sum()), "henon_chi2_3d": float(((ch-E)**2/E).sum()),
                "df_3d": NB**3-1, "crit_3d_0.05": float(chi2.ppf(0.95, NB**3-1)),
                "cssm_empty_voxels": int((cc == 0).sum()), "henon_empty_voxels": int((ch == 0).sum())}
for i, vn in enumerate(VNAMES):
    h = np.bincount(np.minimum((oc[:, i]*100).astype(int), 99), minlength=100); e = N/100
    R["uniform"][f"chi2_{vn}_100bins"] = float(((h-e)**2/e).sum())
R["uniform"]["crit_1d_0.05"] = float(chi2.ppf(0.95, 99))
print(R["uniform"])
fig = plt.figure(figsize=(W2, 2.9))
g = (np.arange(NB) + 0.5)/NB; X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
for k, (cnt, tag) in enumerate(((cc, "(a) 3D-CSSM (conservative)"), (ch, "(b) 3D Hénon map (dissipative)"))):
    ax = fig.add_subplot(1, 3, k+1, projection="3d")
    m = cnt.ravel() > 0
    sc = ax.scatter(X.ravel()[m], Y.ravel()[m], Z.ravel()[m], c=(cnt.ravel()[m]/E), cmap="viridis", vmin=0, vmax=2,
                    s=3 + 4*np.minimum(cnt.ravel()[m]/E, 3), lw=0, alpha=0.8, rasterized=True)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0, 1)
    ax.set_xlabel("$x$", labelpad=-6); ax.set_ylabel("$y$", labelpad=-6); ax.set_zlabel("$z$", labelpad=-6)
    ax.tick_params(labelsize=6, pad=-2); ax.set_title(tag, fontsize=8)
cax = fig.add_axes([0.12, 0.08, 0.42, 0.025])
cb = fig.colorbar(sc, cax=cax, orientation="horizontal"); cb.set_label("voxel count / mean count", fontsize=7); cb.ax.tick_params(labelsize=6)
ax = fig.add_subplot(1, 3, 3)
for i in range(3):
    h = np.histogram(oc[:, i], bins=50, range=(0, 1))[0]/(N/50)
    ax.step(np.linspace(0, 1, 50), h, where="post", color=[C1, C2, C3][i], lw=0.8, label=f"${VNAMES[i]}$")
ax.set_ylim(0.9, 1.1); ax.set_xlabel("state value"); ax.set_ylabel("count / mean"); ax.legend(fontsize=6, ncol=3)
ax.yaxis.set_label_position("right"); ax.yaxis.tick_right()
ax.set_title("(c) 3D-CSSM marginal histograms", fontsize=8)
fig.subplots_adjust(wspace=0.35, bottom=0.25); savefig(fig, "fig_uniform")
json.dump(R, open(OUT + "ic_uniform.json", "w"), indent=1)
