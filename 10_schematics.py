# Step 10: schematic of the lattice-twin voxel permutation on a small 6 x 6 x 3 cube
import numpy as np
from common import *
H, W = 6, 6
rng = np.random.default_rng(4)
T1 = rng.integers(0, H, (W, 3)); T2 = rng.integers(0, W, (H, 3)); T3 = rng.integers(0, 3, (H, W)); k1, k2, k3 = 4, 5, 0
cmap = plt.get_cmap("viridis")
lab = np.arange(H*W*3).reshape(H, W, 3)            # voxel identity
def draw(ax, L, title):
    filled = np.ones((H, W, 3), bool)
    col = cmap(L / (H*W*3 - 1)); col[..., 3] = 0.95
    ax.voxels(filled, facecolors=col, edgecolor=(0, 0, 0, 0.25), linewidth=0.2)
    ax.set_xlabel("row $i$", labelpad=-8); ax.set_ylabel("column $j$", labelpad=-8); ax.set_zlabel("")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([0.5, 1.5, 2.5]); ax.set_zticklabels(["R", "G", "B"], fontsize=6); ax.tick_params(axis="z", pad=-3)
    ax.set_box_aspect((H, W, 3*1.3)); ax.view_init(24, -58); ax.set_title(title, fontsize=8)
I, J, Ch = np.meshgrid(np.arange(H), np.arange(W), np.arange(3), indexing="ij"); I, J, Ch = I.ravel(), J.ravel(), Ch.ravel()
steps = []
L = lab.copy(); steps.append((L.copy(), "(a) original voxel cube"))
I2 = (I + k1*J + T1[J, Ch]) % H; N = np.empty_like(L); N[I2, J, Ch] = L[I, J, Ch]; L = N
steps.append((L.copy(), "(b) after the $i$-shear"))
J2 = (J + k2*Ch + T2[I, Ch]) % W; N = np.empty_like(L); N[I, J2, Ch] = L[I, J, Ch]; L = N
steps.append((L.copy(), "(c) after the $j$-shear"))
C2 = (Ch + k3*I + T3[I, J]) % 3; N = np.empty_like(L); N[I, J, C2] = L[I, J, Ch]; L = N
steps.append((L.copy(), "(d) after the channel shear"))
fig = plt.figure(figsize=(W2, 2.2))
for k, (Lk, t) in enumerate(steps):
    ax = fig.add_subplot(1, 4, k+1, projection="3d"); draw(ax, Lk, t)
fig.subplots_adjust(wspace=0.02, left=0, right=1); savefig(fig, "fig_voxel_perm")
print("ok")
