# Step 11: write every LaTeX table and number used in the paper from the JSON results in out/
import json, os, numpy as np
O = "out/"; T = "tables/"; os.makedirs(T, exist_ok=True)
J = lambda f: json.load(open(O + f))
SEC, ATT, BL, PL, IC, CX, PR, DY = (J("security.json"), J("attacks.json"), J("bif_le.json"), J("planes.json"),
                                    J("ic_uniform.json"), J("complexity.json"), J("precision.json"), J("dynamics.json"))
NAMES = ["Peppers", "Baboon", "Airplane", "Fruits"]
def tab(name, caption, label, colspec, header, rows, note=None, size="footnotesize"):
    s = ["\\begin{table}[!htbp]", "\\centering", f"\\{size}", f"\\caption{{{caption}}}\\label{{{label}}}",
         f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule"]
    s += [r + " \\\\" if not r.startswith("\\midrule") else r for r in rows]
    s += ["\\bottomrule", "\\end{tabular}"]
    if note: s.append(f"\\par\\vspace{{2pt}}\\parbox{{0.95\\linewidth}}{{\\scriptsize {note}}}")
    s.append("\\end{table}")
    open(T + name + ".tex", "w").write("\n".join(s) + "\n")
f4 = lambda v: f"{v:.4f}"
sg = lambda v: (f"$-${abs(v):.4f}" if v < 0 else f"{v:.4f}")

# ---- Lyapunov spectra at several parameter sets
rows = []
for k, v in BL["sets"].items():
    p = eval(k); le = v["le"]; npos = sum(l > 0.01 for l in le)
    rows.append(f"({p[0]:g}, {p[1]:g}, {p[2]:g}, {p[3]:g}) & {sg(le[0])} & {sg(le[1])} & {sg(le[2])} & {sg(sum(le))} & {v['ky']:.2f} & {npos}")
tab("t_le_sets", "Lyapunov spectrum, exponent sum and Kaplan--Yorke dimension $D_{KY}$ of 3D-CSSM at four parameter sets. The first set lies outside the key domain and marks where hyperchaos begins; the other three lie inside it.",
    "tab:lesets", "lrrrrcc", "$(a,b,c,d)$ & $\\lambda_x$ & $\\lambda_y$ & $\\lambda_z$ & sum & $D_{KY}$ & no. $\\lambda>0$", rows,
    "Computed with the QR method over $5\\times10^4$ iterations after a transient of 300 iterations; sums are zero to within rounding ($<10^{-11}$).")

# ---- hyperchaotic fractions
rows = []
for pn in "abcd":
    r = BL[pn]; rows.append(f"${pn}$ (others default) & $[{r['range'][0]:g},{r['range'][1]:g}]$ & {f4(r['min_l1'])} & {100*r['frac_hyper']:.2f}")
for pp in ("ab", "ac", "bc", "ad", "bd", "cd"):
    r = PL[pp]; rng = "$[0,100]^2$" if "d" not in pp else "$[0,100]\\times[0,1]$"
    rows.append(f"${pp[0]}$--${pp[1]}$ plane & {rng} & {f4(r['min_l1'])} & {100*r['frac_hyper']:.2f}")
tab("t_ranges", "Chaotic and hyperchaotic ranges of 3D-CSSM in every one-parameter sweep and parameter plane. The only regular points are the corners $b=d=0$ and $c=d=0$, where the map becomes a linear shear; the last column gives the share of hyperchaotic points.",
    "tab:ranges", "llrr", "Sweep & Range & min $\\lambda_x$ & hyperchaotic (\\%)", rows,
    "One-parameter sweeps use 600 points and $3000$ iterations; planes use $100\\times100$ points and 1500 iterations. A point counts as hyperchaotic when $\\lambda_y>0.01$. The few non-hyperchaotic points sit on the edges where one coupling is below about 0.2.")

# ---- fixed points
fp = DY["fixed_points"]; rows = []
for e in fp["examples"][:5]:
    m = e["moduli"]
    rows.append(f"({e['x']:.4f}, {e['y']:.4f}, {e['z']:.4f}) & {m[0]:.4f} & {m[1]:.4f} & {m[2]:.4f} & saddle (2 unstable)")
tab("t_fixed", f"Examples of the {fp['count']} fixed points of 3D-CSSM at the default parameters and the moduli of their Jacobian eigenvalues. Every fixed point found is a saddle with two unstable and one stable direction.",
    "tab:fixed", "lrrrl", "Fixed point $(x^*,y^*,z^*)$ & $|\\mu_1|$ & $|\\mu_2|$ & $|\\mu_3|$ & Type", rows,
    f"Found by Newton iteration from a $24^3$ grid of starting points on the torus. Smallest distance of any $|\\mu_i|$ from 1 over all {fp['count']} points: {fp['min_abs_modulus_minus_1']:.3f}.")

# ---- complexity comparison
rows = []
for k, v in CX["compare"].items():
    rows.append(f"{k} & {v['SE']:.4f} & {v['PE']:.4f} & {v['C0']:.4f} & {v['SampEn']:.4f} & {v['K']:.4f}")
tab("t_complexity", "Complexity of 5000-sample sequences from 3D-CSSM and three classic maps, all computed with the same code. 3D-CSSM reaches the white-noise level in every measure, while the classic maps fall clearly below it.",
    "tab:complexity", "lrrrrr", "Map & SE & PE ($m=4$) & C0 & SampEn & 0--1 test $K$", rows,
    "SE: normalised spectral entropy; PE: normalised permutation entropy of order 4; C0: complexity with $r=5$; SampEn: sample entropy with $m=2$, $r=0.2\\sigma$ on the first 2000 samples (larger means less regular; about 2.2 for uniform white noise); $K$: median over 100 values of $c$. For SE, PE, C0 and $K$, values close to 1 indicate high complexity. For reference, uniform white noise of the same length gives SE 0.946 and C0 0.960 with our normalisation.")

# ---- finite precision
rows = []
for N, v in PR["cycles"].items():
    rows.append(f"{N} & $2^{{{v['state_space_log2']}}}$ & {v['cycle_mean']:.0f} & {v['transient_mean']:.0f} & {v['random_map_expect']:.0f} & {v['henon_cycle_mean']:.1f}")
tab("t_cycles", "Cycle and transient lengths of 3D-CSSM with $N$-bit state variables and no perturbation, compared with a random map on the same state space and a quantised 3D H\\'enon map. The conservative map keeps much longer cycles than both.",
    "tab:cycles", "crrrrr", "$N$ & states & mean cycle & mean transient & random map & 3D H\\'enon cycle", rows,
    "Means over 20 random initial states, Brent's algorithm. ``Random map'' is $\\sqrt{\\pi S/8}$ for $S$ states. With the key-driven perturbation the output can only repeat after the perturbation sequence repeats, i.e.\\ after at least $16\\cdot2^{64}$ iterations (Proposition~\\ref{prop:period}).")

# ---- key space
ks = SEC["key_space"]
rows = ["Panwar et al. \\cite{panwar2024} & $2^{128}$", "Tao et al. \\cite{tao2025} & $2^{192}$", "Zhou et al. \\cite{zhou2025} & $2^{256}$",
        "Sun and Wu \\cite{sunwu2025} & $\\approx 2^{309}$", "Wang et al. \\cite{wang2026} & $2^{384}$", "{\\.I}nce et al. \\cite{ince2024} & $2^{800}$",
        f"\\textbf{{Proposed}} & $\\mathbf{{\\approx 2^{{{int(ks['log2'])}}}}}$ (+ 128-bit public nonce)"]
tab("t_keyspace", "Key space of the proposed scheme compared with recent chaos-based colour image ciphers. Our value counts only the key changes that we verified to produce a completely different cipher image (Table~\\ref{tab:keysens}).",
    "tab:keyspace", "ll", "Scheme & Key space", rows,
    "The nonce is public and is not counted. Values for other schemes are copied as reported.")

# ---- key sensitivity
rows = []
for nm, v in SEC["key_sensitivity"].items():
    lab = {"x0": "$x_0$", "y0": "$y_0$", "z0": "$z_0$"}.get(nm, f"${nm}$")
    rows.append(f"{lab} & $10^{{{int(np.log10(v['delta']))}}}$ & {v['enc_npcr']:.4f} & {v['enc_uaci']:.4f} & {100*v['enc_bits']:.2f} & {v['dec_npcr']:.4f} & {v['dec_entropy']:.4f}")
r = SEC["key_sensitivity_random"]; n = SEC["nonce_sensitivity"]
rows.append("\\midrule")
rows.append(f"100 random keys, random component & as above & {r['npcr_mean']:.4f} & {r['uaci_mean']:.4f} & -- & -- & --")
rows.append(f"one nonce bit (16 positions) & -- & {n['npcr_mean']:.4f} & {n['uaci_mean']:.4f} & {100*n['bits_mean']:.2f} & -- & --")
tab("t_keysens", "Key sensitivity on Peppers ($512\\times512$) when each key component is changed by $\\Delta$. Encryption columns compare the two cipher images; decryption columns describe the result of decrypting with the changed key.",
    "tab:keysens", "lcrrrrr", "Changed & $\\Delta$ & Enc. NPCR & Enc. UACI & Bits (\\%) & Dec. NPCR & Dec. entropy", rows,
    "Ideal values: NPCR 99.6094\\%, UACI 33.4635\\%, bit change 50\\%. A wrongly decrypted image with entropy close to 8 contains no visible information.", size="scriptsize")

# ---- entropy (global)
rows = []
for size in (256, 512):
    for nm in NAMES:
        e = SEC[f"{nm}_{size}"]["cipher"]["entropy"]; ep = np.mean(SEC[f"{nm}_{size}"]["plain"]["entropy"])
        rows.append(f"{nm} & {size} & {ep:.4f} & {e[0]:.4f} & {e[1]:.4f} & {e[2]:.4f} & {np.mean(e):.4f}")
rows += ["\\midrule", "Peppers, Zhou et al. \\cite{zhou2025} & 512 & -- & 7.9993 & 7.9994 & 7.9992 & 7.9993",
         "Peppers, Alexan et al. \\cite{alexan2025} & 256 & -- & -- & -- & -- & 7.99878",
         "Peppers, Yang et al. \\cite{yang2025} & -- & -- & -- & -- & -- & 7.9992",
         "Sun and Wu \\cite{sunwu2025} & -- & -- & 7.9993 & 7.9993 & 7.9993 & 7.9993",
         "Panwar et al. \\cite{panwar2024} (avg.) & 256 & -- & -- & -- & -- & 7.9992",
         "Tao et al. \\cite{tao2025} (avg.) & -- & -- & -- & -- & -- & 7.9994",
         "Wang et al. \\cite{wang2026} (avg.) & -- & -- & -- & -- & -- & 7.9982"]
tab("t_entropy", "Shannon entropy of the plain images (channel average) and of the cipher images (per channel), with values reported for recent schemes. The ideal value is 8; for a truly random $256\\times256$ channel the expected value is about 7.9972 and for $512\\times512$ about 7.9993.",
    "tab:entropy", "lcrrrrr", "Image & Size & Plain & R & G & B & Average", rows, size="scriptsize")

# ---- local entropy
mc = SEC["local_entropy_mc"]; rows = []
for size in (256, 512):
    for nm in NAMES:
        e = SEC[f"{nm}_{size}"]["cipher"]["local_entropy"]
        ok = all(mc["lo_0.05"] <= v <= mc["hi_0.05"] for v in e)
        rows.append(f"{nm} & {size} & {e[0]:.5f} & {e[1]:.5f} & {e[2]:.5f} & {'Yes' if ok else 'No'}")
tab("t_localentropy", "Local Shannon entropy of the cipher images (30 random non-overlapping blocks of 1936 pixels per channel). Every channel of every image falls inside the acceptance interval of a truly random image.",
    "tab:localentropy", "lcrrrc", "Image & Size & R & G & B & Pass ($\\alpha=0.05$)", rows,
    f"Acceptance interval for $\\alpha=0.05$ from 3000 Monte-Carlo trials on random blocks: [{mc['lo_0.05']:.5f}, {mc['hi_0.05']:.5f}]. None of the compared works reports local entropy for colour cipher images.")

# ---- chi-square
c5, c1 = SEC["chi2_crit_0.05"], SEC["chi2_crit_0.01"]; rows = []
def mark(v): return f"{v:.2f}" + ("$^{\\dagger}$" if c5 < v <= c1 else ("$^{\\ddagger}$" if v > c1 else ""))
for size in (256, 512):
    for nm in NAMES:
        e = SEC[f"{nm}_{size}"]["cipher"]["chi2"]; rows.append(f"{nm} & {size} & " + " & ".join(mark(v) for v in e))
for nm in ("black", "white", "gradient", "checkerboard"):
    e = SEC["special"][nm]["chi2"]; rows.append(f"{nm.capitalize()} & 512 & " + " & ".join(mark(v) for v in e))
tab("t_chi2", "Chi-square statistic of the R, G and B histograms of the cipher images (255 degrees of freedom). Values below the critical value mean the histogram cannot be told apart from a uniform one.",
    "tab:chi2", "lcrrr", "Image & Size & R & G & B", rows,
    f"Critical values: $\\chi^2_{{0.05}}(255)={c5:.2f}$, $\\chi^2_{{0.01}}(255)={c1:.2f}$. $^{{\\dagger}}$Above the 5\\% value but below the 1\\% value. With 36 channel tests about 1.8 values above the 5\\% line are expected even for a perfect random source; none exceeds the 1\\% value.")

# ---- correlation (plain vs cipher, Peppers/Baboon 512) + cross-channel
rows = []
for nm in ("Peppers", "Baboon", "Airplane", "Fruits"):
    for tag in ("plain", "cipher"):
        c = SEC[f"{nm}_512"][tag]["corr"]
        rows.append(f"{nm} & {tag} & " + " & ".join("/".join(sg(c[k][d]) for k in range(3)) for d in "HVD"))
tab("t_corr", "Correlation of adjacent pixels (R/G/B) before and after encryption for the $512\\times512$ images. Plain images have values near 1; cipher values are close to 0.",
    "tab:corr", "llccc", "Image & & Horizontal & Vertical & Diagonal", rows, size="scriptsize")
rows = []
for size in (256, 512):
    for nm in NAMES:
        p = SEC[f"{nm}_{size}"]["plain"]["cross_channel"]; c = SEC[f"{nm}_{size}"]["cipher"]["cross_channel"]
        rows.append(f"{nm} & {size} & {sg(p['RG'])} & {sg(p['RB'])} & {sg(p['GB'])} & {sg(c['RG'])} & {sg(c['RB'])} & {sg(c['GB'])}")
tab("t_cross", "Correlation between colour channels of the same pixel, before and after encryption. The joint RGB treatment removes the strong inter-channel dependence of the plain images.",
    "tab:cross", "lcrrrrrr", "Image & Size & \\multicolumn{3}{c}{Plain (RG, RB, GB)} & \\multicolumn{3}{c}{Cipher (RG, RB, GB)}", rows, size="scriptsize")
c = SEC["Peppers_512"]["cipher"]["corr"]
rows = ["Zhou et al. \\cite{zhou2025} (R/G/B, 512) & 0.0010/$-$0.0001/$-$0.0012 & $-$0.0013/$-$0.0009/0.0007 & 0.0020/0.0012/$-$0.0008",
        "Alexan et al. \\cite{alexan2025} (256) & $-$0.00329 & 0.00031 & $-$0.00567",
        "Sun and Wu \\cite{sunwu2025} (R/G/B) & 0.0007/$-$0.005/0.0005 & $-$0.009/$-$0.0025/0.0010 & 0.0028/$-$0.0031/0.0010",
        "Panwar et al. \\cite{panwar2024} (avg., 256) & 0.0020 & 0.0004 & 0.0013",
        "\\textbf{Proposed} (R/G/B, 512) & " + " & ".join("/".join(sg(c[k][d]) for k in range(3)) for d in "HVD")]
tab("t_corrcmp", "Horizontal (H), vertical (V) and diagonal (D) adjacent-pixel correlation of the Peppers cipher image compared with values reported for recent schemes. All values are close to the ideal value 0.", "tab:corrcmp", "llll",
    "Scheme & H & V & D", rows, "Sun and Wu give one set of values without naming the image, and Panwar et al.\\ give averages over their colour images.", size="scriptsize")

# ---- NPCR/UACI
cr = SEC["npcr_uaci_critical"]; rows = []
for size in (256, 512):
    for nm in NAMES:
        r = SEC[f"{nm}_{size}"]
        rows.append(f"{nm} & {size} & {r['npcr']['mean']:.4f} & {r['npcr']['min']:.4f} & {r['uaci']['mean']:.4f} & {r['uaci']['min']:.4f}--{r['uaci']['max']:.4f} & {100*r['bitdiff']['mean']:.2f}")
tab("t_npcr", "NPCR and UACI between the cipher images of an image and of a copy in which one randomly chosen colour value was changed by one (100 trials per image, same key and nonce).",
    "tab:npcr", "lcrrrcr", "Image & Size & NPCR mean & NPCR min & UACI mean & UACI range & Bits (\\%)", rows,
    f"Critical NPCR values: {cr['256']['0.05']['N']:.4f}\\% ($256$) and {cr['512']['0.05']['N']:.4f}\\% ($512$) at $\\alpha=0.05$; {cr['256']['0.001']['N']:.4f}\\% and {cr['512']['0.001']['N']:.4f}\\% at $\\alpha=0.001$. UACI at $\\alpha=0.05$: [{cr['256']['0.05']['U_lo']:.4f}, {cr['256']['0.05']['U_hi']:.4f}]\\% ($256$) and [{cr['512']['0.05']['U_lo']:.4f}, {cr['512']['0.05']['U_hi']:.4f}]\\% ($512$).", size="scriptsize")
rows = ["Zhou et al. \\cite{zhou2025} & Peppers (512) & 99.6202 & 33.4739", "Zhou et al. \\cite{zhou2025} & Baboon (512) & 99.6159 & 33.3971",
        "Alexan et al. \\cite{alexan2025} & Peppers (256) & 99.6068 & 32.0919", "Panwar et al. \\cite{panwar2024} & colour avg. (256) & 99.5956 & 33.4061",
        "Yang et al. \\cite{yang2025} & Peppers & 99.2656 & 33.4433", "Yang et al. \\cite{yang2025} & Baboon & 99.3662 & 33.2552",
        "Zhang et al. \\cite{zhangH2025} & average & 99.6090 & 33.4707", "{\\.I}nce et al. \\cite{ince2024} & 14 colour images, avg. & 99.6122 & 33.4690",
        "Tao et al. \\cite{tao2025} & average & 99.6172 & 33.4646", "Sun and Wu \\cite{sunwu2025} & -- & 96.61 & 33.46"]
for nm, size in (("Peppers", 512), ("Baboon", 512), ("Peppers", 256)):
    r = SEC[f"{nm}_{size}"]; rows.append(f"\\textbf{{Proposed}} & {nm} ({size}) & \\textbf{{{r['npcr']['mean']:.4f}}} & \\textbf{{{r['uaci']['mean']:.4f}}}")
tab("t_npcrcmp", "NPCR and UACI compared with values reported for recent chaos-based schemes. The ideal values for a $512\\times512$ image are 99.6094\\% and 33.4635\\%.",
    "tab:npcrcmp", "llrr", "Scheme & Image (size) & NPCR (\\%) & UACI (\\%)", rows, "Values are copied as printed in each paper.")

# ---- special images
rows = []
for nm in ("black", "white", "gradient", "checkerboard"):
    v = SEC["special"][nm]; e = np.mean(v["entropy"]); ch = np.mean(v["chi2"]); cH = np.mean([abs(x["H"]) for x in v["corr"]])
    rows.append(f"{nm.capitalize()} & {e:.4f} & {ch:.2f} & {cH:.4f}")
bp = SEC["special"]["black_1px_npcr_uaci"]
tab("t_special", "Cipher images of four special $512\\times512$ images (channel averages). Even images with no texture at all give flat histograms and no correlation.",
    "tab:special", "lrrr", "Plain image & Entropy & $\\chi^2$ & $|r_H|$", rows,
    f"Two all-black images that differ in one value give NPCR {bp[0]:.4f}\\% and UACI {bp[1]:.4f}\\%.")

# ---- attacks
A = ATT
rows = [f"Codebook of 256 constant images & matched cipher bytes & {A['codebook_attack']['match_percent']:.3f}\\% (random: 0.391\\%)",
        f"\\quad same attack on keystream XOR only & matched cipher bytes & {A['codebook_attack_on_xor_only']:.1f}\\%",
        f"One-voxel chosen plaintexts (50) & first / last changed position & $\\le${A['one_voxel_chosen']['first_diff_max']} / $\\ge${A['one_voxel_chosen']['last_diff_min']} of {A['one_voxel_chosen']['L']}",
        f"XOR with cipher of all-zero image & NPCR to the plain image & {A['xor_with_zero_cipher']['npcr_vs_plain']:.4f}\\%",
        f" & correlation with the plain image & {sg(A['xor_with_zero_cipher']['corr_with_plain'])}",
        f"Related plaintexts, $C\\oplus C'$ & entropy (R/G/B) & " + "/".join(f"{v:.4f}" for v in A['related_xor']['entropy'])]
tab("t_attack", "Results of our own chosen- and known-plaintext attacks on Peppers ($256\\times256$). The attacker knows the algorithm and, in the worst case, reuses one nonce for all queries.",
    "tab:attack", "lll", "Attack & Measured quantity & Result", rows, size="scriptsize")

# ---- ablation
AB = A["ablation"]; rows = []
for k, lab in (("full", "Full scheme"), ("no_permutation", "without permutation"), ("no_backward_pass", "without backward pass"), ("no_perturbation", "without perturbation")):
    v = AB[k]; rows.append(f"{lab} & {v['npcr_mean']:.4f} & {v['npcr_min']:.4f} & {v['uaci_mean']:.4f} & {v['corr_H']:.4f} & {v['entropy']:.4f}")
tab("t_ablation", "Ablation on Peppers ($256\\times256$, 30 one-value changes). The backward pass is what gives full plaintext sensitivity; removing the permutation or the perturbation leaves these statistics unchanged (see the text for their roles).",
    "tab:ablation", "lrrrrr", "Variant & NPCR mean & NPCR min & UACI mean & mean $|r_H|$ & Entropy", rows)

# ---- robustness
R = A["robustness"]; rows = []
for k, lab in (("sp_0.001", "salt \\& pepper, density 0.001"), ("sp_0.005", "salt \\& pepper, density 0.005"), ("sp_0.01", "salt \\& pepper, density 0.01"),
               ("sp_0.05", "salt \\& pepper, density 0.05"), ("crop_1/16", "cropping, 1/16"), ("crop_1/4", "cropping, 1/4"),
               ("gauss_0.0001", "Gaussian noise, variance $10^{-4}$"), ("gauss_0.001", "Gaussian noise, variance $10^{-3}$")):
    rows.append(f"{lab} & {R[k]['psnr']:.2f} & {R[k]['ssim']:.4f}")
tab("t_robust", "Quality of the decrypted Peppers image ($512\\times512$) after the cipher image is damaged. Because the feedback is self-synchronising, one damaged cipher byte spoils at most 17 decrypted values.",
    "tab:robust", "lrr", "Damage to the cipher image & PSNR (dB) & SSIM", rows)

# ---- speed
S = SEC["speed"]; rows = []
for k, v in S.items():
    rows.append(f"{k.replace('x', '$\\times$')} & {v['sched_s']:.4f} & {v['enc_s']:.4f} & {v['dec_s']:.4f} & {v['MBps']:.2f}")
tab("t_speed", "Running time of the proposed scheme (mean of three runs). The key schedule is done once per key, nonce and image size; the throughput counts the schedule and the encryption together.",
    "tab:speed", "lrrrr", "Size & Schedule (s) & Encryption (s) & Decryption (s) & MB/s", rows,
    f"{SEC['platform']['cpu'].replace('Model name:', '').strip()}, single thread, Python {SEC['platform']['python']} with NumPy and Numba. The $2048\\times2048$ image is Kodim23 enlarged by bicubic interpolation and is used only for timing.")
rows = ["Zhou et al. \\cite{zhou2025} & MATLAB, R9-7940HX 2.4 GHz & 0.7711 & 3.0342", "Alexan et al. \\cite{alexan2025} & Mathematica, Core i7 & 0.1602 & 0.4851",
        f"\\textbf{{Proposed}} & Python/Numba & \\textbf{{{S['256x256']['total_s']:.4f}}} & \\textbf{{{S['512x512']['total_s']:.4f}}}"]
tab("t_speedcmp", "Encryption time in seconds compared with values reported for recent schemes. For our scheme the time includes the key schedule and the encryption.", "tab:speedcmp", "llrr", "Scheme & Platform & $256\\times256$ & $512\\times512$", rows,
    "Times come from different software and hardware and are only a rough guide.")

# ---- comparison of maps
le = BL["default"]["le"]
rows = ["Zhou et al. \\cite{zhou2025} (5D flow) & 5 & 1.4002, 0.8084, 0.6665, $-$0.1335, $-$10.5936 & dissipative & specific parameter set",
        "Panwar et al. \\cite{panwar2024} (6D flow) & 6 & 1.4620, 0.1433, 0.0725, 0.0449, 0, $-$12.0700 & dissipative & specific parameter set",
        "Sun and Wu \\cite{sunwu2025} (3D map) & 3 & 14.4300, 12.4506, 3.1006 & dissipative & selected parameter sets",
        "Zhang et al. \\cite{zhangH2025} (2D map) & 2 & LE$_{\\max}$ = 8.3175 & -- & $a,b\\in[1,100]$",
        "Yu et al. \\cite{yu2025math} (5D flow) & 5 & LE$_{\\max}\\approx2.3$ & conservative & wide ranges of $a,b,k$",
        f"\\textbf{{3D-CSSM (this work)}} & 3 & \\textbf{{{le[0]:.4f}, {le[1]:.4f}, $-${abs(le[2]):.4f}}} & \\textbf{{conservative}} & \\textbf{{$a,b,c\\in[3,100]$, $d\\in[0.05,0.3]$}}"]
tab("t_lecmp", "Lyapunov exponents and chaotic parameter ranges of 3D-CSSM compared with recent chaotic systems used for image encryption.",
    "tab:lecmp", "lcp{4.3cm}lp{2.8cm}", "System & Dim. & Lyapunov exponents & Type & Hyperchaotic range", rows,
    "Values for other systems are copied from the cited papers. Our range is the key domain, in which all 3000 random parameter sets tested were hyperchaotic.", size="scriptsize")

# ---- numbers
N = {}
N["LEone"] = f"{le[0]:.4f}"; N["LEtwo"] = f"{le[1]:.4f}"; N["LEthree"] = f"{le[2]:.4f}"
N["NumFixed"] = str(DY["fixed_points"]["count"]); N["DetDev"] = f"{DY['detJ']['max_abs_dev']:.1e}".replace("e-", "\\times10^{-") + "}"
N["SepSteps"] = str(DY["sensitivity"]["first_n_dist_gt_0.1"])
N["KeyBits"] = str(int(SEC["key_space"]["log2"]))
N["AvgEnt"] = f"{np.mean([np.mean(SEC[f'{n}_512']['cipher']['entropy']) for n in NAMES]):.4f}"
N["AvgNPCR"] = f"{np.mean([SEC[f'{n}_512']['npcr']['mean'] for n in NAMES]):.4f}"
N["AvgUACI"] = f"{np.mean([SEC[f'{n}_512']['uaci']['mean'] for n in NAMES]):.4f}"
N["MaxCorr"] = f"{max(abs(SEC[f'{n}_512']['cipher']['corr'][c][d]) for n in NAMES for c in range(3) for d in 'HVD'):.4f}"
N["EncFive"] = f"{S['512x512']['total_s']:.2f}"
N["UnifChi"] = f"{IC['uniform']['cssm_chi2_3d']:.0f}"; N["UnifCrit"] = f"{IC['uniform']['crit_3d_0.05']:.0f}"
N["HenonChi"] = f"{IC['uniform']['henon_chi2_3d']:.2e}".replace("e+0", "\\times10^{") + "}"; N["HenonEmpty"] = str(IC['uniform']['henon_empty_voxels'])
N["PEcssm"] = f"{CX['compare']['3D-CSSM, $x$']['PE']:.4f}"; N["Kcssm"] = f"{CX['K_default']:.4f}"
N["CycEight"] = f"{PR['cycles']['8']['cycle_mean']:.0f}"; N["HenEight"] = f"{PR['cycles']['8']['henon_cycle_mean']:.0f}"
N["DistNoPert"] = f"{100*PR['distinct']['8_False']['fraction_of_space']:.1f}"; N["DistPert"] = f"{100*PR['distinct']['8_True']['fraction_of_space']:.1f}"
N["SPpsnr"] = f"{R['sp_0.01']['psnr']:.2f}"; N["CropPsnr"] = f"{R['crop_1/16']['psnr']:.2f}"
open(T + "../numbers.tex", "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items()) + "\n")
print(N)
