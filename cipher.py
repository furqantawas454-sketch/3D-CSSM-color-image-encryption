# Proposed colour image cipher based on 3D-CSSM.
#   key   : (x0, y0, z0, a, b, c, d)  -- initial state and parameters of the map (secret)
#   nonce : 16 public random bytes, fresh for every image (never reuse with the same key)
# Steps: perturbed 3D-CSSM keystream -> lattice-twin voxel permutation (2 rounds)
#        -> forward and backward cross-channel diffusion.
import numpy as np, struct
from numba import njit
from common import step

KEY = (0.1234567890123, 0.5678901234567, 0.9012345678901, 4.2, 5.7, 6.3, 0.15)
NONCE = bytes(range(16))
ROUNDS = 2          # permutation rounds
M_PERT = 16         # perturbation period (iterations)
SKIP = 1000         # transient iterations


def check_key(key):
    x0, y0, z0, a, b, c, d = key
    assert all(0 < v < 1 for v in (x0, y0, z0)), "x0, y0, z0 must lie in (0,1)"
    assert all(3 <= v <= 100 for v in (a, b, c)), "a, b, c must lie in [3,100]"
    assert 0.05 <= d <= 0.3, "d must lie in [0.05,0.3]"

def init(key, nonce):
    """Effective initial state and perturbation seed from the secret key and the public nonce."""
    check_key(key)
    t = struct.unpack("<4I", nonce)
    s = np.array([(key[i] + 0.5*t[i]/2**32) % 1.0 for i in range(3)])
    s[s == 0] = 0.5
    kb = np.frombuffer(struct.pack("<7d", *key), dtype=np.uint64)
    seed = (int(t[3]) * 0x9E3779B97F4A7C15) % 2**64
    for w in kb: seed = ((seed ^ int(w)) * 6364136223846793005 + 1442695040888963407) % 2**64
    seed = np.uint64(seed)
    return s, np.array(key[3:7], dtype=np.float64), seed

@njit(cache=True)
def keystream(s, p, seed, n, perturb=True, skip=SKIP, m=M_PERT):
    """n iterations of the perturbed map. Returns (n,3) uint32 words: floor(2^32 * state) of x, y, z.
    Every m iterations a tiny key- and nonce-dependent offset (< 2^-30) is added to x (anti-degradation)."""
    x, y, z = s[0], s[1], s[2]; a, b, c, d = p[0], p[1], p[2], p[3]
    u = seed
    out = np.empty((n, 3), dtype=np.uint32)
    for i in range(skip + n):
        x, y, z = step(x, y, z, a, b, c, d)
        if perturb and (i % m == 0):
            u = u * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            x = (x + float(u >> np.uint64(34)) * 2.0**-60) % 1.0
        if i >= skip:
            k = i - skip
            out[k, 0] = np.uint32(int(x * 4294967296.0) & 0xFFFFFFFF)
            out[k, 1] = np.uint32(int(y * 4294967296.0) & 0xFFFFFFFF)
            out[k, 2] = np.uint32(int(z * 4294967296.0) & 0xFFFFFFFF)
    return out

def schedule(key, shape, nonce=NONCE, perturb=True):
    """All keyed tables for one image size: permutation tables and diffusion keystreams."""
    H, W, Cc = shape; L = H*W*Cc
    s, p, seed = init(key, nonce)
    need = ROUNDS*(3*W + 3*H + H*W) + 3*L + 4   # 32-bit words
    n_it = need//3 + 2
    ks = keystream(s, p, seed, n_it, perturb).ravel().astype(np.uint64)
    pos = 0
    def take(k):
        nonlocal pos
        v = ks[pos:pos+k]; pos += k; return v
    tabs = []
    kap = (int(p[0]) % H, int(p[1]) % W, int(p[2]) % 3)   # linear shear coefficients (twin of a, b, c)
    for r in range(ROUNDS):
        T1 = (take(3*W) % H).astype(np.int64).reshape(W, 3)
        T2 = (take(3*H) % W).astype(np.int64).reshape(H, 3)
        T3 = (take(H*W) % 3).astype(np.int64).reshape(H, W)
        tabs.append((T1, T2, T3))
    words = take(3*L + 4)
    k1 = (words[:L] & 255).astype(np.uint8)            # forward XOR bytes
    k2 = (words[L:2*L] & 255).astype(np.uint8)         # backward XOR bytes
    rot = (words[2*L:3*L] & 7).astype(np.uint8)        # rotation amounts
    rot2 = ((words[2*L:3*L] >> np.uint64(8)) & 7).astype(np.uint8)
    iv = (np.uint64(int(words[3*L]) | (int(words[3*L+1]) << 32)), np.uint64(int(words[3*L+2]) | (int(words[3*L+3]) << 32)))
    return {"shape": shape, "kap": kap, "tabs": tabs, "k1": k1, "k2": k2, "rot": rot, "rot2": rot2, "iv": iv}

# ---------------------------------------------------------------- lattice-twin permutation
def _grid(H, W):
    I, J, Ch = np.meshgrid(np.arange(H), np.arange(W), np.arange(3), indexing="ij")
    return I.ravel(), J.ravel(), Ch.ravel()

def perm_forward(img, S):
    """Each round: i <- i + k1 j + T1[j,ch] (mod H); j <- j + k2 ch + T2[i,ch] (mod W); ch <- ch + k3 i + T3[i,j] (mod 3).
    Every update is a shear (it changes one coordinate by an amount that depends only on the others), so it is a bijection."""
    H, W, _ = img.shape; k1, k2, k3 = S["kap"]
    I, J, Ch = _grid(H, W); out = img
    for T1, T2, T3 in S["tabs"]:
        I2 = (I + k1*J + T1[J, Ch]) % H
        J2 = (J + k2*Ch + T2[I2, Ch]) % W
        C2 = (Ch + k3*I2 + T3[I2, J2]) % 3
        new = np.empty_like(out); new[I2, J2, C2] = out[I, J, Ch]; out = new
    return out

def perm_inverse(img, S):
    H, W, _ = img.shape; k1, k2, k3 = S["kap"]
    I2, J2, C2 = _grid(H, W); out = img
    for T1, T2, T3 in reversed(S["tabs"]):
        Ch = (C2 - k3*I2 - T3[I2, J2]) % 3
        J = (J2 - k2*Ch - T2[I2, Ch]) % W
        I = (I2 - k1*J - T1[J, Ch]) % H
        new = np.empty_like(out); new[I, J, Ch] = out[I2, J2, C2]; out = new
    return out

# ---------------------------------------------------------------- diffusion
@njit(cache=True)
def _rotl(v, r):
    return ((v << r) | (v >> (8 - r))) & 255

@njit(cache=True)
def _rotr(v, r):
    return ((v >> r) | (v << (8 - r))) & 255

MULT = np.uint64(0x9E3779B97F4A7C15)

@njit(cache=True)
def _h(s, kw):
    """Keyed 8-bit hash of the 64-bit register that holds the last eight cipher bytes."""
    return int(((s ^ kw) * MULT) >> np.uint64(56))

@njit(cache=True)
def _pass_enc(v, k, rot, iv, rev):
    """One self-synchronising cipher-feedback pass. s holds the last eight output bytes."""
    L = v.size; out = np.empty(L, np.uint8); s = np.uint64(iv); kw = np.uint64(iv) * MULT
    for t in range(L):
        n = L - 1 - t if rev else t
        c = _rotl(((int(v[n]) + _h(s, kw)) & 255) ^ int(k[n]), int(rot[n]))
        out[n] = c; s = (s << np.uint64(8)) | np.uint64(c)
    return out

@njit(cache=True)
def _pass_dec(c, k, rot, iv, rev):
    L = c.size; out = np.empty(L, np.uint8); s = np.uint64(iv); kw = np.uint64(iv) * MULT
    for t in range(L):
        n = L - 1 - t if rev else t
        cn = int(c[n])
        out[n] = ((_rotr(cn, int(rot[n])) ^ int(k[n])) - _h(s, kw)) & 255
        s = (s << np.uint64(8)) | np.uint64(cn)
    return out

@njit(cache=True)
def diffuse(v, k1, k2, rot, rot2, iv1, iv2):
    """Forward then backward cipher-feedback pass over the flattened (i, j, channel) sequence:
    c_n = ROTL(((v_n + h(c_{n-1}, ..., c_{n-8})) mod 256) XOR k_n, r_n), h = keyed hash of the last eight outputs.
    A cipher byte error therefore damages at most nine bytes per pass on decryption (self-synchronising)."""
    return _pass_enc(_pass_enc(v, k1, rot, iv1, False), k2, rot2, iv2, True)

@njit(cache=True)
def forward_only(v, k1, rot, iv1):
    """Ablation only: the forward pass without the backward pass."""
    return _pass_enc(v, k1, rot, iv1, False)

@njit(cache=True)
def undiffuse(c, k1, k2, rot, rot2, iv1, iv2):
    return _pass_dec(_pass_dec(c, k2, rot2, iv2, True), k1, rot, iv1, False)

# ---------------------------------------------------------------- top level
def encrypt(img, key=KEY, nonce=NONCE, sched=None, use_perm=True, use_backward=True):
    S = sched if sched is not None else schedule(key, img.shape, nonce)
    v = perm_forward(img, S) if use_perm else img
    v = v.reshape(-1)
    if use_backward:
        c = diffuse(v, S["k1"], S["k2"], S["rot"], S["rot2"], S["iv"][0], S["iv"][1])
    else:   # ablation: forward pass only
        c = forward_only(v, S["k1"], S["rot"], S["iv"][0])
    return c.reshape(img.shape)

def decrypt(cimg, key=KEY, nonce=NONCE, sched=None):
    S = sched if sched is not None else schedule(key, cimg.shape, nonce)
    v = undiffuse(cimg.reshape(-1), S["k1"], S["k2"], S["rot"], S["rot2"], S["iv"][0], S["iv"][1])
    return perm_inverse(v.reshape(cimg.shape), S)
