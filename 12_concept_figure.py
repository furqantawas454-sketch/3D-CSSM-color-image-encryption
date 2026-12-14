# Step 12: explanatory figure for the Preliminaries -- a shear on the unit torus, and a
# conservative versus a dissipative map acting on a small square of initial states.
import numpy as np
from common import *
n = 400
u = (np.arange(n) + 0.5)/n; X, Y = np.meshgrid(u, u)
img = np.zeros((n, n, 3)); img[..., 0] = X; img[..., 1] = Y; img[..., 2] = 0.6
ring = (np.abs(np.hypot(X-0.5, Y-0.5) - 0.3) < 0.03); img[ring] = [0, 0, 0]
def shear_x(im, a):
    out = np.empty_like(im)
    for i in range(n):                       # row i has y = u[i]
        out[i] = np.roll(im[i], int(round(a*u[i]*n)) % n, axis=0)
    return out
def shear_y(im, b):
    return np.transpose(shear_x(np.transpose(im, (1, 0, 2)), b), (1, 0, 2))
fig, axs = plt.subplots(1, 5, figsize=(W2, 1.75))
panels = [(img, "(a) unit square"), (shear_x(img, 1.6), "(b) $x\\leftarrow x+1.6y$"), (shear_y(shear_x(img, 1.6), 1.3), "(c) then $y\\leftarrow y+1.3x$")]
for k, (I, t) in enumerate(panels):
    axs[k].imshow(I, origin="lower", extent=(0, 1, 0, 1)); axs[k].set_xticks([0, 1]); axs[k].set_yticks([0, 1])
    axs[k].set_title(t, fontsize=7.5); axs[k].tick_params(labelsize=6)
r = np.random.default_rng(1); P = 0.45 + 0.1*r.random((3000, 2))
c = P.copy()
for it in range(6):
    x = (c[:, 0] + 2.3*c[:, 1] + 0.1*np.sin(TP*c[:, 1])) % 1; y = (c[:, 1] + 1.7*x + 0.1*np.sin(TP*x)) % 1; c = np.c_[x, y]
axs[3].scatter(P[:, 0], P[:, 1], s=0.5, color=C2, lw=0); axs[3].scatter(c[:, 0], c[:, 1], s=0.5, color=C1, lw=0)
axs[3].set_xlim(0, 1); axs[3].set_ylim(0, 1); axs[3].set_aspect("equal"); axs[3].set_title("(d) conservative, 6 steps", fontsize=7.5)
h = np.c_[-0.2 + 0.1*r.random(3000), -0.2 + 0.1*r.random(3000)]; h0 = h.copy()
for it in range(30):
    h = np.c_[1 - 1.4*h[:, 0]**2 + h[:, 1], 0.3*h[:, 0]]
axs[4].scatter(h0[:, 0], h0[:, 1], s=0.5, color=C2, lw=0); axs[4].scatter(h[:, 0], h[:, 1], s=0.5, color=C1, lw=0)
axs[4].set_xlim(-1.5, 1.5); axs[4].set_ylim(-0.5, 0.5); axs[4].set_title("(e) dissipative (Hénon), 30 steps", fontsize=7.5)
for ax in axs[3:]: ax.tick_params(labelsize=6)
fig.tight_layout(); savefig(fig, "fig_concept")
