# Step 3: two-parameter analysis -- largest Lyapunov exponent and dynamics type over all six
# parameter planes. The figure shows the four planes that are not already in Fig. 6 (a-c, b-c, a-d, b-d).
import numpy as np, json, os
from matplotlib.colors import ListedColormap
from common import *
OUT = "out/"; os.makedirs(OUT, exist_ok=True)
R = {}
N = 100
def plane(i, j, ri, rj, n=N, it=1500):
    vi = np.linspace(*ri, n); vj = np.linspace(*rj, n)
    P = np.tile(P0, (n*n, 1)); A, B = np.meshgrid(vi, vj, indexing="ij")
    P[:, i] = A.ravel(); P[:, j] = B.ravel()
    le = lyap_sweep(P, S0, it).reshape(n, n, 3)
    return vi, vj, le
def dtype(le):
    t = np.zeros(le.shape[:2], int)                    # 0 regular, 1 chaotic, 2 hyperchaotic
    t[le[..., 0] > 0.01] = 1; t[(le[..., 0] > 0.01) & (le[..., 1] > 0.01)] = 2
    return t
PL = [("a", "b", (0, 100), (0, 100)), ("a", "c", (0, 100), (0, 100)), ("b", "c", (0, 100), (0, 100)),
      ("a", "d", (0, 100), (0, 1)), ("b", "d", (0, 100), (0, 1)), ("c", "d", (0, 100), (0, 1))]
SHOW = ("ac", "bc", "ad", "bd")
res = {}
for pi, pj, ri, rj in PL:
    res[pi+pj] = plane(PNAMES.index(pi), PNAMES.index(pj), ri, rj)
    t = dtype(res[pi+pj][2])
    R[pi+pj] = {"frac_hyper": float((t == 2).mean()), "frac_chaos": float((t == 1).mean()), "frac_regular": float((t == 0).mean()),
                "min_l1": float(res[pi+pj][2][..., 0].min())}
    print(pi+pj, R[pi+pj])
fig, axs = plt.subplots(1, 4, figsize=(W2, 2.0))
for k, key in enumerate(SHOW):
    pi, pj = key; vi, vj, le = res[key]
    ax = axs[k]
    im = ax.pcolormesh(vi, vj, le[..., 0].T, cmap="viridis", vmin=0, vmax=6, shading="auto", rasterized=True)
    ax.set_xlabel(f"${pi}$"); ax.set_ylabel(f"${pj}$", labelpad=1)
    ax.set_title(f"({chr(97+k)}) $\\lambda_x$ over ${pi}$–${pj}$", fontsize=8)
    ax.tick_params(labelsize=7)
fig.tight_layout(rect=(0, 0, 0.93, 1))
cax = fig.add_axes([0.94, 0.25, 0.012, 0.6])
cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=6); cb.set_label("$\\lambda_x$", fontsize=8)
savefig(fig, "fig_le_planes")
json.dump(R, open(OUT + "planes.json", "w"), indent=1)
