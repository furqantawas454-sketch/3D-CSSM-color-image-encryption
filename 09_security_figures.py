# Step 9: figures for the encryption results and the security analysis (needs out/ from steps 7 and 8)
import numpy as np, json, os
from common import *
from cipher import encrypt, decrypt, schedule, KEY
OUT = "out/"
Z = np.load(OUT + "ciphers.npz")

# ---- plain / cipher / decrypted grid
fig, axs = plt.subplots(3, 4, figsize=(W2, 5.5))
for j, n in enumerate(NAMES):
    P = load(f"{n}_512"); C = Z[f"{n}_512_C"]; D = decrypt(C, sched=schedule(KEY, P.shape))
    for i, (I, t) in enumerate(((P, "plain"), (C, "cipher"), (D, "decrypted"))):
        axs[i, j].imshow(I); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        axs[i, j].set_title(f"({chr(97 + 4*i + j)}) {n}, {t}", fontsize=8)
fig.tight_layout()
fig.savefig("figs/fig_enc_grid.jpg", dpi=300, pil_kwargs={"quality": 92}); plt.close(fig)

# ---- special images
fig, axs = plt.subplots(2, 4, figsize=(W2, 3.8))
for j, n in enumerate(("black", "white", "gradient", "checkerboard")):
    Pp = np.load(OUT + f"special_{n}_plain.npy"); Cc = np.load(OUT + f"special_{n}.npy")
    for i, (I, t) in enumerate(((Pp, "plain"), (Cc, "cipher"))):
        axs[i, j].imshow(I, vmin=0, vmax=255); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        axs[i, j].set_title(f"({chr(97 + 4*i + j)}) {n}, {t}", fontsize=8)
fig.tight_layout(); fig.savefig("figs/fig_special.jpg", dpi=300, pil_kwargs={"quality": 92}); plt.close(fig)

# ---- 2D histograms (Peppers and Baboon)
fig, axs = plt.subplots(2, 4, figsize=(W2, 3.6))
for r, n in enumerate(("Peppers", "Baboon")):
    P = load(f"{n}_512"); C = Z[f"{n}_512_C"]
    for k, (I, t) in enumerate(((P, "plain"), (C, "cipher"))):
        ax = axs[r, 2*k]; ax.imshow(I); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"({chr(97+4*r+2*k)}) {n}, {t}", fontsize=8)
        ax = axs[r, 2*k+1]
        for c in range(3):
            h = np.bincount(I[..., c].ravel(), minlength=256)
            ax.fill_between(np.arange(256), h, step="mid", color=RGBC[c], alpha=0.35, lw=0)
            ax.plot(np.arange(256), h, color=RGBC[c], lw=0.5, drawstyle="steps-mid")
        ax.set_xlim(0, 255); ax.set_title(f"({chr(97+4*r+2*k+1)}) histogram", fontsize=8); ax.tick_params(labelsize=6)
        if k == 1: ax.set_ylim(0, 1.6*h.max())
fig.tight_layout(); savefig(fig, "fig_hist")

# ---- 3D histograms: value x channel bars, plain vs cipher (Peppers 512)
P = load("Peppers_512"); C = Z["Peppers_512_C"]
fig = plt.figure(figsize=(W2, 2.9))
for k, (I, t) in enumerate(((P, "(a) plain Peppers"), (C, "(b) cipher image"))):
    ax = fig.add_subplot(1, 2, k+1, projection="3d")
    for c in range(3):
        h = np.bincount(I[..., c].ravel(), minlength=256).reshape(64, 4).sum(1)
        ax.bar(np.arange(64)*4, h, zs=c, zdir="y", width=4, color=RGBC[c], alpha=0.85, edgecolor="none")
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["R", "G", "B"])
    ax.set_xlabel("pixel value", labelpad=-4); ax.zaxis.set_rotate_label(False); ax.set_zlabel("count", labelpad=-2, rotation=90)
    ax.tick_params(labelsize=6, pad=-2); ax.view_init(25, -60); ax.set_title(t, fontsize=8)
fig.tight_layout(); savefig(fig, "fig_hist3d")

# ---- RGB colour-cube scatter and 3D adjacent-pixel scatter
rng = np.random.default_rng(0)
idx = rng.choice(512*512, 6000, replace=False)
fig = plt.figure(figsize=(W2, 5.2))
for k, (I, t) in enumerate(((P, "plain"), (C, "cipher"))):
    v = I.reshape(-1, 3)[idx]
    ax = fig.add_subplot(2, 2, k+1, projection="3d")
    ax.scatter(v[:, 0], v[:, 1], v[:, 2], c=v/255.0, s=1.2, lw=0, rasterized=True)
    ax.set_xlabel("R", labelpad=-6); ax.set_ylabel("G", labelpad=-6); ax.set_zlabel("B", labelpad=-6)
    ax.tick_params(labelsize=6, pad=-2); ax.set_title(f"({chr(97+k)}) RGB cube, {t} Peppers", fontsize=8)
    g = I[..., 1].astype(int); ii = rng.integers(0, 511, 5000); jj = rng.integers(0, 511, 5000)
    ax = fig.add_subplot(2, 2, k+3, projection="3d")
    ax.scatter(g[ii, jj], g[ii, jj+1], g[ii+1, jj], s=1.0, lw=0, color=C1 if k == 0 else C2, rasterized=True)
    ax.set_xlabel("$p(i,j)$", labelpad=-5); ax.set_ylabel("$p(i,j{+}1)$", labelpad=-5); ax.set_zlabel("$p(i{+}1,j)$", labelpad=-5)
    ax.tick_params(labelsize=6, pad=-2); ax.set_title(f"({chr(99+k)}) neighbours, G channel, {t}", fontsize=8)
fig.tight_layout(); savefig(fig, "fig_scatter3d")

# ---- adjacent-pixel correlation (H, V, D) for all three channels: R, G and B on separate planes
fig = plt.figure(figsize=(W2, 4.6))
for r, (I, t) in enumerate(((P, "plain"), (C, "cipher"))):
    ii = rng.integers(0, 511, 3000); jj = rng.integers(0, 511, 3000)
    for k, (dn, di, dj, zl) in enumerate((("horizontal", 0, 1, "$p(i,j{+}1)$"), ("vertical", 1, 0, "$p(i{+}1,j)$"),
                                         ("diagonal", 1, 1, "$p(i{+}1,j{+}1)$"))):
        ax = fig.add_subplot(2, 3, 3*r + k + 1, projection="3d")
        for c in range(3):
            g = I[..., c].astype(int)
            ax.scatter(g[ii, jj], np.full(ii.size, c), g[ii + di, jj + dj], s=0.35, lw=0, color=RGBC[c], rasterized=True)
        ax.set_xlim(0, 255); ax.set_zlim(0, 255); ax.set_ylim(-0.3, 2.3); ax.set_xticks([0, 128, 255])
        ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["R", "G", "B"])
        ax.set_xlabel("$p(i,j)$", labelpad=-5)
        ax.zaxis.set_rotate_label(False); ax.set_zlabel(zl, labelpad=-3, rotation=90); ax.set_box_aspect((1, 1.7, 1), zoom=0.92)
        ax.tick_params(labelsize=6, pad=-2); ax.view_init(16, -32)
        ax.set_title(f"({chr(97+3*r+k)}) {t}, {dn}", fontsize=8, pad=0)
fig.subplots_adjust(left=0.0, right=0.97, bottom=0.02, top=0.95, wspace=0.15, hspace=0.02)
savefig(fig, "fig_corr")

# ---- key sensitivity: images and 3D difference surface
C2 = np.load(OUT + "ks_C2.npy"); D2 = np.load(OUT + "ks_D2.npy")
fig = plt.figure(figsize=(W2, 2.6))
for k, (I, t) in enumerate(((C, "(a) $C_1$ (key $K$)"), (C2, "(b) $C_2$ ($x_0+10^{-15}$)"), (D2, "(c) $C_1$ decrypted with $K'$"))):
    ax = fig.add_subplot(1, 4, k+1); ax.imshow(I); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=7)
ax = fig.add_subplot(1, 4, 4, projection="3d")
Dm = np.abs(C.astype(int) - C2.astype(int))[:64, :64, 0]
X, Y = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
ax.plot_surface(X, Y, Dm, cmap="viridis", linewidth=0, antialiased=False, rasterized=True)
ax.set_xlabel("$i$", labelpad=-6); ax.set_ylabel("$j$", labelpad=-6); ax.tick_params(labelsize=5, pad=-2)
ax.set_title("(d) $|C_1-C_2|$, R, $64{\\times}64$ corner", fontsize=7)
fig.tight_layout(); fig.savefig("figs/fig_keysens.jpg", dpi=300, pil_kwargs={"quality": 92}); plt.close(fig)

# ---- robustness
RI = np.load(OUT + "robust_imgs.npz"); A = json.load(open(OUT + "attacks.json"))["robustness"]
keys = [("sp_0.001", "S&P 0.001"), ("sp_0.01", "S&P 0.01"), ("sp_0.05", "S&P 0.05"), ("crop_1_16", "crop 1/16"), ("crop_1_4", "crop 1/4")]
fig, axs = plt.subplots(1, 5, figsize=(W2, 1.8))
for k, (kk, t) in enumerate(keys):
    axs[k].imshow(RI[kk]); axs[k].set_xticks([]); axs[k].set_yticks([])
    ps = A[kk.replace("1_16", "1/16").replace("1_4", "1/4")]["psnr"]
    axs[k].set_title(f"({chr(97+k)}) {t}\nPSNR {ps:.1f} dB", fontsize=7)
fig.tight_layout(); fig.savefig("figs/fig_robust.jpg", dpi=300, pil_kwargs={"quality": 92}); plt.close(fig)
print("figures done")
