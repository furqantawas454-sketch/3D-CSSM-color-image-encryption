# Common settings: the proposed 3D conservative sine-shear map (3D-CSSM), its Jacobian,
# Lyapunov exponents, plot style and basic image measures.
import numpy as np, matplotlib, os
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit, prange
from PIL import Image

TP = 2*np.pi
# default parameters (a, b, c, d) and initial state (x0, y0, z0)
P0 = np.array([4.2, 5.7, 6.3, 0.15])
S0 = np.array([0.1234, 0.5678, 0.9012])
PNAMES = ["a", "b", "c", "d"]
VNAMES = ["x", "y", "z"]
# parameter sweep ranges used in the bifurcation and Lyapunov analysis
RANGES = {"a": (0.0, 100.0), "b": (0.0, 100.0), "c": (0.0, 100.0), "d": (0.0, 1.0)}

plt.rcParams.update({
 "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
 "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 8,
 "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
 "axes.linewidth": 0.8, "savefig.dpi": 600, "savefig.bbox": "tight", "figure.dpi": 150})
C1, C2, C3, C4, C5 = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"   # Okabe-Ito
RGBC = ["#CC3311", "#009E73", "#0077BB"]
W2 = 7.16   # double-column width (inches)
W1 = 3.5    # single-column width
NAMES = ["Peppers", "Baboon", "Airplane", "Fruits"]

def savefig(fig, name, out="figs/", png=True):
    os.makedirs(out, exist_ok=True)
    fig.savefig(out + name + ".pdf", dpi=300)   # raster parts of vector figures at 300 dpi
    if png: fig.savefig(out + name + ".png", dpi=600)
    plt.close(fig)

# ---------------------------------------------------------------- the map
@njit(cache=True)
def step(x, y, z, a, b, c, d):
    """One iteration of 3D-CSSM: three shears, each a measure-preserving circle rotation."""
    x = (x + a*y + d*np.sin(TP*z)) % 1.0
    y = (y + b*z + d*np.sin(TP*x)) % 1.0
    z = (z + c*x + d*np.sin(TP*y)) % 1.0
    return x, y, z

@njit(cache=True)
def jac(x, y, z, a, b, c, d):
    """Jacobian of one iteration at (x, y, z); det = 1 everywhere."""
    x1 = (x + a*y + d*np.sin(TP*z)) % 1.0
    y1 = (y + b*z + d*np.sin(TP*x1)) % 1.0
    J1 = np.eye(3); J1[0, 1] = a; J1[0, 2] = d*TP*np.cos(TP*z)
    J2 = np.eye(3); J2[1, 0] = d*TP*np.cos(TP*x1); J2[1, 2] = b
    J3 = np.eye(3); J3[2, 0] = c; J3[2, 1] = d*TP*np.cos(TP*y1)
    return np.ascontiguousarray(J3 @ np.ascontiguousarray(J2 @ J1))

@njit(cache=True)
def orbit(s0, p, n, skip=1000):
    x, y, z = s0[0], s0[1], s0[2]
    for i in range(skip): x, y, z = step(x, y, z, p[0], p[1], p[2], p[3])
    out = np.empty((n, 3))
    for i in range(n):
        x, y, z = step(x, y, z, p[0], p[1], p[2], p[3]); out[i, 0] = x; out[i, 1] = y; out[i, 2] = z
    return out

@njit(cache=True)
def lyap(p, s0, n=3000, skip=300):
    """Full Lyapunov spectrum (lambda_x >= lambda_y >= lambda_z) by the QR (Benettin) method."""
    x, y, z = s0[0], s0[1], s0[2]
    for i in range(skip): x, y, z = step(x, y, z, p[0], p[1], p[2], p[3])
    Q = np.eye(3); acc = np.zeros(3)
    for i in range(n):
        J = jac(x, y, z, p[0], p[1], p[2], p[3])
        x, y, z = step(x, y, z, p[0], p[1], p[2], p[3])
        Q, R = np.linalg.qr(np.ascontiguousarray(J @ Q))
        for j in range(3):
            acc[j] += np.log(abs(R[j, j]))
    return np.sort(acc/n)[::-1]

@njit(parallel=True, cache=True)
def lyap_sweep(P, s0, n=3000):
    """P: (m,4) array of parameter sets. Returns (m,3) spectra."""
    out = np.empty((P.shape[0], 3))
    for i in prange(P.shape[0]):
        out[i] = lyap(P[i], s0, n)
    return out

@njit(parallel=True, cache=True)
def bif_sweep(P, s0, keep=150, skip=500):
    out = np.empty((P.shape[0], keep, 3))
    for i in prange(P.shape[0]):
        out[i] = orbit(s0, P[i], keep, skip)
    return out

def ky_dim(le):
    """Kaplan-Yorke dimension from a sorted spectrum."""
    s = 0.0
    for j, l in enumerate(le):
        if s + l < 0: return j + s/abs(l)
        s += l
    return float(len(le))

# ---------------------------------------------------------------- image helpers
def load(name):
    return np.array(Image.open(f"imgs/{name}.png").convert("RGB"))

def npcr_uaci(a, b):
    a = a.astype(np.int16); b = b.astype(np.int16)
    return float(100*np.mean(a != b)), float(100*np.mean(np.abs(a-b))/255)

def entropy(ch):
    h = np.bincount(ch.ravel(), minlength=256)/ch.size; h = h[h > 0]
    return float(-(h*np.log2(h)).sum())

def corr_all(ch):
    ch = ch.astype(float)
    pairs = {"H": (ch[:, :-1], ch[:, 1:]), "V": (ch[:-1, :], ch[1:, :]), "D": (ch[:-1, :-1], ch[1:, 1:])}
    return {k: float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) for k, (a, b) in pairs.items()}

def chisq(ch):
    o = np.bincount(ch.ravel(), minlength=256); e = ch.size/256
    return float(((o-e)**2/e).sum())

def bit_diff(a, b):
    return float(np.unpackbits(np.bitwise_xor(a, b).ravel()).mean())
