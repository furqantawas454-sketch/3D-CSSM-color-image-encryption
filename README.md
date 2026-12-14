# 3D conservative sine-shear map (3D-CSSM) and colour image encryption

This is the code for the paper **"A Three-Dimensional Conservative Sine-Shear Hyperchaotic Map and Its Application to Colour Image Encryption"** by Furqan Ahmad.

## The map

One iteration applies three shears on the unit torus:

```
x <- (x + a*y + d*sin(2*pi*z)) mod 1
y <- (y + b*z + d*sin(2*pi*x)) mod 1      (uses the new x)
z <- (z + c*x + d*sin(2*pi*y)) mod 1      (uses the new x and y)
```

Each line is a shear, so the map is exactly invertible and keeps volume (det J = 1). Its Lyapunov exponents therefore always sum to zero, and the uniform distribution is invariant. In all our tests the map is hyperchaotic over the whole key domain, which is a, b, c in [3, 100] and d in [0.05, 0.3].

## The cipher

- **Key:** (x0, y0, z0, a, b, c, d), about 2^356 distinct keys. Every image also gets a fresh public 128-bit **nonce**.
- **Keystream:** the map is iterated with a tiny key-driven perturbation every 16 steps. This guarantees a period of at least 16·2^64.
- **Lattice-twin voxel permutation:** the H×W×3 image is treated as a cube of voxels. It is scrambled by two rounds of integer shears on (row, column, channel), which are provably bijective and move values between channels.
- **Diffusion:** a forward pass, then a backward pass, of self-synchronising cipher feedback. Each output byte depends on a keyed hash of the previous eight outputs. One changed plain value changes the whole cipher image, while one damaged cipher byte spoils at most 17 decrypted values.

## Setup

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

## Quick check

```bash
python 00_quick_check.py
```

Expected output (times depend on the machine):

```
Lossless decryption : True
Key schedule time   : 0.1165 s
Encryption time     : 0.1601 s
Cipher entropy      : 7.9993
Corr. horizontal R  : -0.0004
Corr. horizontal G  : -0.0009
Corr. horizontal B  : -0.0029
NPCR / UACI (%)     : 99.6096 / 33.4401
Wrong values per damaged cipher byte (200 trials): min 16, mean 17.0, max 17
```

## Using the cipher

```python
import os
from cipher import encrypt, decrypt, schedule
key = (0.1234567890123, 0.5678901234567, 0.9012345678901, 4.2, 5.7, 6.3, 0.15)
nonce = os.urandom(16)                     # public; never reuse with the same key
S = schedule(key, image.shape, nonce)      # once per key, nonce and image size
C = encrypt(image, sched=S)                # image: uint8 array (H, W, 3)
P = decrypt(C, sched=S)
```

## Full reproduction

Run the scripts in numbered order, or run `./run_all.sh`. The whole run takes about 10 minutes on one core. Results go to `out/`, figures to `figs/` (vector PDF and 600 dpi PNG), and LaTeX tables to `tables/`.

| Script | Produces (paper numbering) |
|---|---|
| `common.py` | the map, its Jacobian, Lyapunov spectrum (QR method), plot style, image measures |
| `cipher.py` | key schedule, keystream, voxel permutation, diffusion, encryption and decryption |
| `00_quick_check.py` | quick sanity check |
| `01_dynamics.py` | Fig. 2 (phase portraits), Fig. 3 (sensitivity), Table 1 (fixed points), det J check |
| `02_bifurcation_lyapunov.py` | Fig. 4 (3D bifurcation clouds over the a-b and c-d planes), Fig. 5 (zoom on small a, b), Fig. 6 (3D Lyapunov surfaces over the a-b and c-d planes), Table 2, periodic-window check |
| `03_parameter_planes.py` | Fig. 7 (largest exponent over the a-c, b-c, a-d and b-d planes), Table 3 (all six planes) |
| `04_initial_uniformity.py` | Fig. 8 (initial values), Fig. 9 (coexisting orbits), Fig. 10 (uniformity) |
| `05_complexity.py` | Fig. 11 (3D surfaces of SE, PE, C0), Fig. 12 (0-1 test), Table 4 (with sample entropy) |
| `06_precision.py` | Fig. 13 and Table 5 (finite precision) |
| `07_security.py` | key space, key sensitivity, histograms, chi-square, correlation, entropy, NPCR/UACI, special images, speed |
| `08_attacks_ablation_robustness.py` | own attacks, ablation, noise and cropping |
| `09_security_figures.py` | Figs. 16-23 (encryption results, histograms, 3D views, key sensitivity, robustness) |
| `10_schematics.py` | Fig. 15 (voxel permutation) |
| `11_tables.py` | every LaTeX table and `numbers.tex` |
| `12_concept_figure.py` | Fig. 1 (shears; conservative vs dissipative) |

Figure 14 (the block diagram) is drawn in TikZ inside the LaTeX source.

## Test images

The `imgs/` folder holds Peppers, Baboon and Airplane (USC-SIPI), Fruits (scikit-image) and Kodim23 (Kodak), at the sizes used in the paper. The 2048×2048 image used for timing is Kodim23 enlarged by bicubic interpolation inside `07_security.py`.

## Note

Claude (Anthropic) helped write this code. The author checked the code and results.
