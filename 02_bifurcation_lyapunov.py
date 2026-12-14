# Step 2: 3D bifurcation clouds (every state variable over the a-b and c-d planes) and the full
# Lyapunov spectrum against every parameter. The other parameters stay at their default values.
import numpy as np, json, os
from common import *
OUT = "out/"; os.makedirs(OUT, exist_ok=True)
R = {}
NL = 600                      # sweep points for the Lyapunov plots
LE = {}
for k, pn in enumerate(PNAMES):
    lo, hi = RANGES[pn]
    v = np.linspace(lo, hi, NL); P = np.tile(P0, (NL, 1)); P[:, k] = v
    LE[pn] = (v, lyap_sweep(P, S0, 3000))
    le = LE[pn][1]
    hyper = le[:, 1] > 0.01
    R[pn] = {"range": [lo, hi], "min_l1": float(le[:, 0].min()), "max_l1": float(le[:, 0].max()),
             "min_l2": float(le[:, 1].min()), "frac_hyper": float(hyper.mean()),
             "hyper_from": float(v[hyper].min()) if hyper.any() else None,
             "first_non_hyper_above_2": float(v[(~hyper) & (v >= 2)].min()) if ((~hyper) & (v >= 2)).any() else None,
             "max_abs_sum": float(np.abs(le.sum(1)).max())}
    print(pn, R[pn])

# Lyapunov spectrum as 3D surfaces over the a-b and c-d planes (same layout as the bifurcation figure).
# The coupling axes use a grid that is denser near 0, where the exponents change fastest.
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable
n_le = 64
def le_grid(r):
    t = np.linspace(0, 1, n_le)
    return r[0] + (r[1] - r[0])*t**2 if r[1] > 1 else np.linspace(*r, n_le)
LE_PLANES = (("a", "b", (0, 100), (0, 100)), ("c", "d", (0, 100), (0, 1)))
LEP = {}
for p1, p2, r1, r2 in LE_PLANES:
    v1 = le_grid(r1); v2 = le_grid(r2); G1, G2 = np.meshgrid(v1, v2, indexing="ij"); P = np.tile(P0, (n_le*n_le, 1))
    P[:, PNAMES.index(p1)] = G1.ravel(); P[:, PNAMES.index(p2)] = G2.ravel()
    LEP[p1 + p2] = (G1, G2, lyap_sweep(P, S0, 4000).reshape(n_le, n_le, 3))
norm = TwoSlopeNorm(vmin=-11.5, vcenter=0.0, vmax=6.0); cmap = plt.get_cmap("RdBu_r")
fig = plt.figure(figsize=(W2, 9.4))
for i, vn in enumerate(VNAMES):
    for j, (p1, p2, r1, r2) in enumerate(LE_PLANES):
        G1, G2, L = LEP[p1 + p2]; Z = L[:, :, i]
        ax = fig.add_subplot(3, 2, 2*i + j + 1, projection="3d")
        ax.plot_surface(G1, G2, Z, facecolors=cmap(norm(Z)), rstride=1, cstride=1, lw=0.15,
                        edgecolor=(0, 0, 0, 0.06), antialiased=True, shade=False, rasterized=True)
        ax.plot_surface(G1, G2, 0*Z, color="0.25", alpha=0.12, lw=0, rasterized=True)          # the plane lambda = 0
        ax.plot([r1[0], r1[1], r1[1], r1[0], r1[0]], [r2[0], r2[0], r2[1], r2[1], r2[0]], 0, color="k", lw=0.8, ls="--")
        ax.set_xlim(*r1); ax.set_ylim(*r2); ax.set_zlim(*((-12, 1) if i == 2 else (-2, 6.5)))
        ax.set_xlabel(f"${p1}$", labelpad=-4, fontsize=11); ax.set_ylabel(f"${p2}$", labelpad=-4, fontsize=11)
        ax.zaxis.set_rotate_label(False); ax.set_zlabel(f"$\\lambda_{VNAMES[i]}$", labelpad=-3, rotation=0, fontsize=11)
        ax.tick_params(labelsize=6, pad=-2); ax.view_init(24, -58)
        fx = ", ".join(f"${q}={P0[PNAMES.index(q)]:g}$" for q in PNAMES if q not in (p1, p2))
        ax.set_title(f"({chr(97 + 2*i + j)}) $\\lambda_{vn}$ vs ${p1}$ and ${p2}$  ({fx})", fontsize=8.5, pad=2)
fig.subplots_adjust(left=0.0, right=0.96, bottom=0.07, top=0.98, wspace=0.05, hspace=0.12)
cax = fig.add_axes([0.25, 0.035, 0.5, 0.012])
cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
cb.set_ticks([-10, -5, 0, 2, 4, 6]); cb.ax.tick_params(labelsize=7)
cb.set_label("Lyapunov exponent: red = positive (chaos), white = 0, blue = negative", fontsize=8)
savefig(fig, "fig_le_grid")
for k, (G1, G2, L) in LEP.items():
    kd = np.ones(G1.shape, bool)
    for q, G in zip(k, (G1, G2)):
        lo, hi = (0.05, 0.3) if q == "d" else (3, 100); kd &= (G >= lo) & (G <= hi)
    R[f"plane_{k}"] = {"min_l1_keydomain": float(L[:, :, 0][kd].min()), "min_l2_keydomain": float(L[:, :, 1][kd].min()),
                       "max_abs_sum": float(np.abs(L.sum(2)).max())}
    print(k, R[f"plane_{k}"])


# 3D bifurcation clouds: every state variable over two parameter planes, (a, b) and (c, d).
# For each grid point we discard 500 iterations and keep the next 12 values of x, y and z.
n, keep = 80, 12
PLANES = (("a", "b", (0, 100), (0, 100)), ("c", "d", (0, 100), (0, 1)))
CL = {}
for p1, p2, r1, r2 in PLANES:
    v1 = np.linspace(*r1, n); v2 = np.linspace(*r2, n)
    G1, G2 = np.meshgrid(v1, v2, indexing="ij"); P = np.tile(P0, (n*n, 1))
    P[:, PNAMES.index(p1)] = G1.ravel(); P[:, PNAMES.index(p2)] = G2.ravel()
    CL[p1 + p2] = (np.repeat(G1.ravel(), keep), np.repeat(G2.ravel(), keep), bif_sweep(P, S0, keep, 500))
CMAPS = ("Blues", "Oranges", "Greens")
fig = plt.figure(figsize=(W2, 8.4))
for i, vn in enumerate(VNAMES):
    for j, (p1, p2, r1, r2) in enumerate(PLANES):
        X1, X2, B = CL[p1 + p2]; val = B[:, :, i].ravel()
        ax = fig.add_subplot(3, 2, 2*i + j + 1, projection="3d")
        ax.scatter(X1, X2, val, c=val, cmap=CMAPS[i], vmin=-0.7, vmax=1.0, s=0.12, lw=0, rasterized=True)
        ax.set_xlim(*r1); ax.set_ylim(*r2); ax.set_zlim(0, 1)
        ax.set_xlabel(f"${p1}$", labelpad=-4); ax.set_ylabel(f"${p2}$", labelpad=-4)
        ax.zaxis.set_rotate_label(False); ax.set_zlabel(f"${vn}$", labelpad=-5, rotation=0)
        ax.tick_params(labelsize=6, pad=-2); ax.view_init(22, -58)
        ax.set_title(f"({chr(97 + 2*i + j)}) ${vn}$ over the ${p1}$–${p2}$ plane", fontsize=8, pad=0)
fig.subplots_adjust(left=0.0, right=0.97, bottom=0.02, top=0.98, wspace=0.02, hspace=0.12)
savefig(fig, "fig_bif_grid")

# zoom on the small-coupling corner a, b in [0, 3]: all three variables
v = np.linspace(0, 3, n); G1, G2 = np.meshgrid(v, v, indexing="ij"); P = np.tile(P0, (n*n, 1))
P[:, 0] = G1.ravel(); P[:, 1] = G2.ravel(); B = bif_sweep(P, S0, keep, 500)
fig = plt.figure(figsize=(W2, 2.5))
for i, vn in enumerate(VNAMES):
    val = B[:, :, i].ravel(); ax = fig.add_subplot(1, 3, i + 1, projection="3d")
    ax.scatter(np.repeat(G1.ravel(), keep), np.repeat(G2.ravel(), keep), val, c=val, cmap=CMAPS[i], vmin=-0.7, vmax=1.0,
               s=0.12, lw=0, rasterized=True)
    ax.set_xlim(0, 3); ax.set_ylim(0, 3); ax.set_zlim(0, 1)
    ax.set_xlabel("$a$", labelpad=-5); ax.set_ylabel("$b$", labelpad=-5)
    ax.zaxis.set_rotate_label(False); ax.set_zlabel(f"${vn}$", labelpad=-6, rotation=0)
    ax.tick_params(labelsize=6, pad=-2); ax.view_init(22, -58); ax.set_title(f"({chr(97+i)}) ${vn}$, zoom $a,b\\in[0,3]$", fontsize=8, pad=0)
fig.subplots_adjust(left=0.0, right=0.95, bottom=0.03, top=0.95, wspace=0.18)
savefig(fig, "fig_bif3d")

# numerical check for periodic windows: 3000 values per parameter, 300 kept iterations after 2000 discarded.
# A periodic orbit would give few distinct values and repeat with some period T.
PER = {}
for k, pn in enumerate(PNAMES):
    lo, hi = RANGES[pn]; v = np.linspace(lo, hi, 3001)[1:]; P = np.tile(P0, (v.size, 1)); P[:, k] = v
    B = bif_sweep(P, S0, 300, 2000)
    nd = min(len(np.unique(np.round(B[m, :, i], 4))) for m in range(v.size) for i in range(3))
    mis = min(np.max(np.abs(B[m, T:T+100, i] - B[m, :100, i])) for m in range(v.size) for i in range(3) for T in range(1, 101))
    PER[pn] = {"min_distinct_of_300": int(nd), "min_mismatch_period_le_100": float(mis)}
    print("periodicity check", pn, PER[pn])
R["periodicity_check"] = PER

# spectrum at the default parameters (long run) and Kaplan-Yorke dimension
le0 = lyap(P0, S0, 200000)
R["default"] = {"le": le0.tolist(), "sum": float(le0.sum()), "ky": ky_dim(le0)}
# a few parameter sets for the comparison table
R["sets"] = {}
for p in ([2., 2., 2., 0.05], [4.2, 5.7, 6.3, 0.15], [20., 30., 40., 0.2], [100., 100., 100., 0.3]):
    l = lyap(np.array(p), S0, 50000); R["sets"][str(p)] = {"le": l.tolist(), "ky": ky_dim(l)}
print(R["default"]); print(R["sets"])
json.dump(R, open(OUT + "bif_le.json", "w"), indent=1)
