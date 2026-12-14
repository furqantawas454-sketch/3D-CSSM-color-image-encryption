# Step 1: basic dynamics of 3D-CSSM -- phase portraits (3D and projections), time series,
# sensitivity to initial conditions, volume preservation check, fixed points and their stability.
import numpy as np, json, os
from common import *
OUT = "out/"; os.makedirs(OUT, exist_ok=True)
R = {}

# ---- phase portraits: three parameter sets
SETS = [("Default $(a,b,c,d)=(4.2,5.7,6.3,0.15)$", P0),
        ("$(a,b,c,d)=(40,70,90,0.3)$", np.array([40., 70., 90., 0.3])),
        ("Weak coupling $(0.2,0.2,0.2,0.05)$", np.array([0.2, 0.2, 0.2, 0.05]))]
fig = plt.figure(figsize=(W2, 4.6))
for k, (lab, p) in enumerate(SETS):
    o = orbit(S0, p, 6000)
    ax = fig.add_subplot(2, 3, k+1, projection="3d")
    ax.scatter(o[:, 0], o[:, 1], o[:, 2], c=np.arange(len(o)), cmap="viridis", s=0.4, lw=0, rasterized=True)
    ax.set_xlabel("$x$", labelpad=-6); ax.set_ylabel("$y$", labelpad=-6); ax.set_zlabel("$z$", labelpad=-6)
    ax.tick_params(labelsize=6, pad=-2); ax.set_title(f"({chr(97+k)}) " + lab, fontsize=8)
    ax.view_init(22, 35)
    ax2 = fig.add_subplot(2, 3, k+4)
    ax2.scatter(o[:, 0], o[:, 1], s=0.3, c=C1, lw=0, rasterized=True)
    ax2.set_xlabel("$x$"); ax2.set_ylabel("$y$"); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.set_aspect("equal")
    ax2.set_title(f"({chr(100+k)}) $x$–$y$ projection", fontsize=8)
fig.tight_layout(); savefig(fig, "fig_phase")

# ---- time series and sensitivity to initial conditions
o1 = orbit(S0, P0, 120, skip=0)
s2 = S0.copy(); s2[0] += 1e-10
o2 = orbit(s2, P0, 120, skip=0)
dist = np.sqrt(((o1 - o2)**2).sum(1))
nsep = int(np.argmax(dist > 0.1))
R["sensitivity"] = {"delta0": 1e-10, "first_n_dist_gt_0.1": nsep}
fig = plt.figure(figsize=(W2, 2.5))
ax = fig.add_subplot(1, 2, 1)
ax.plot(o1[:60, 0], "-o", ms=2, lw=0.8, color=C1, label="$x_0$")
ax.plot(o2[:60, 0], "-s", ms=2, lw=0.8, color=C2, label="$x_0+10^{-10}$")
ax.set_xlabel("$n$"); ax.set_ylabel("$x_n$"); ax.set_ylim(-0.02, 1.3); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.legend(loc="upper center", ncol=2, fontsize=7, framealpha=0.95)
ax.set_title("(a) time series of $x$", fontsize=8)
ax = fig.add_subplot(1, 2, 2)
ax.semilogy(np.maximum(dist, 1e-17), color=C3, lw=1)
ax.set_xlabel("$n$"); ax.set_ylabel("$\\|\\mathbf{s}_n-\\tilde{\\mathbf{s}}_n\\|$")
ax.set_title("(b) separation of the two orbits", fontsize=8)
fig.tight_layout(); savefig(fig, "fig_sensitivity")

# ---- volume preservation: det J along an orbit
o = orbit(S0, P0, 100000)
dets = np.array([np.linalg.det(jac(*o[i], *P0)) for i in range(0, 100000, 10)])
R["detJ"] = {"max_abs_dev": float(np.max(np.abs(dets - 1))), "n_points": int(dets.size)}

# ---- fixed points: Newton from a grid of starts on the torus
def G(s, p):
    """Residual F(s) - s, wrapped to (-1/2, 1/2]. It is computed from the map itself, so points on the
    edge of the unit cube (such as the origin) are handled exactly as in the cipher."""
    a, b, c, d = p
    f = np.array(step(s[0], s[1], s[2], a, b, c, d))
    return (f - s + 0.5) % 1.0 - 0.5
def DG(s, p):
    return jac(s[0], s[1], s[2], *p) - np.eye(3)
def fixed_points(p, ng=24):
    found = []
    g = np.arange(ng)/ng                       # grid includes the cube edges
    for x in g:
        for y in g:
            for z in g:
                s = np.array([x, y, z])
                for it in range(30):
                    v = G(s, p)                                # residual modulo 1
                    try: s = s - np.linalg.solve(DG(s, p), v)
                    except np.linalg.LinAlgError: break
                    s = s % 1.0
                    if np.abs(v).max() < 1e-13: break
                v = G(s, p)
                if np.abs(v).max() < 1e-11:
                    if not any(np.abs(((s - f + 0.5) % 1) - 0.5).max() < 1e-7 for f in found): found.append(s)
    return found
fps = fixed_points(P0)
rows = []
for f in fps:
    ev = np.linalg.eigvals(jac(*f, *P0))
    mods = np.sort(np.abs(ev))[::-1]
    rows.append({"x": float(f[0]), "y": float(f[1]), "z": float(f[2]), "eig": [str(np.round(e, 4)) for e in ev],
                 "moduli": mods.tolist(), "n_unstable": int((mods > 1).sum())})
R["fixed_points"] = {"count": len(rows), "min_abs_modulus_minus_1": float(min(abs(m-1) for r in rows for m in r["moduli"])),
                     "n_unstable_hist": {str(k): sum(r["n_unstable"] == k for r in rows) for k in range(4)},
                     "examples": rows[:6]}
print("fixed points:", len(rows), R["fixed_points"]["n_unstable_hist"])
json.dump(R, open(OUT + "dynamics.json", "w"), indent=1)
print(json.dumps({k: v for k, v in R.items() if k != "fixed_points"}, indent=1))
