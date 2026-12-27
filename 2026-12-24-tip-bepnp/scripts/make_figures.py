"""All paper figures and LaTeX tables are generated here from results/*.json
and results/est/*.npz written by run_benchmark.py / run_ablation.py."""
import sys, os, json, glob, collections, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
OUT = sys.argv[1] if len(sys.argv) > 1 else "paper/figures"
TAB = sys.argv[2] if len(sys.argv) > 2 else "paper/tables"
os.makedirs(OUT, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "savefig.dpi": 150})
OURS = "BE-PnP (ours)"
ACC = "#c0392b"; GREY = "#7f8c8d"; BLUE = "#2c6e9b"


def load(f):
    return json.load(open(f)) if os.path.exists(f) else []


main = load("results/bench_main.json"); noise = load("results/bench_noise.json")
abl = load("results/ablation.json")
METHODS = list(dict.fromkeys(r["method"] for r in main))
KN = {0: "k1 (19$\\times$19)", 3: "k4 (27$\\times$27)"}


def agg(rows, key="psnr"):
    d = collections.defaultdict(list)
    for r in rows:
        d[(r["ds"], r["k"], r["method"])].append(r[key])
    return {kk: (np.mean(v), len(v)) for kk, v in d.items()}


def esc(s):
    return s.replace("&", "\\&").replace("_", "\\_")


# ------------------------------------------------------------------ tables
def table_main():
    P = agg(main, "psnr"); S = agg(main, "ssim")
    cols = sorted({(k[0], k[1]) for k in P}, key=lambda c: (["Set12", "Kodak24", "BSD68"].index(c[0]), c[1]))
    best = {c: max(P[(c[0], c[1], m)][0] for m in METHODS if (c[0], c[1], m) in P) for c in cols}
    L = ["\\begin{table*}[!t]\\centering\\caption{PSNR (dB) / SSIM on the central region, $\\sigma=2.55$, "
         "valid-convolution observations. All 21 methods were re-implemented and run in this study; "
         "$n$ = number of images per column. Best PSNR in bold.}\\label{tab:main}",
         "\\setlength{\\tabcolsep}{3pt}\\scriptsize\\begin{tabular}{l" + "c" * len(cols) + "c}\\toprule",
         "Method & " + " & ".join(f"{c[0]}, {KN[c[1]]}" for c in cols) + " & Avg. PSNR\\\\",
         " & " + " & ".join(f"$n={P[(c[0], c[1], METHODS[0])][1]}$" for c in cols) + " & \\\\\\midrule"]
    for m in METHODS:
        cells = []; av = []
        for c in cols:
            if (c[0], c[1], m) not in P:
                cells.append("--"); continue
            p = P[(c[0], c[1], m)][0]; s = S[(c[0], c[1], m)][0]; av.append(p)
            t = f"{p:.2f}/{s:.3f}"
            cells.append("\\textbf{" + t + "}" if abs(p - best[c]) < 1e-9 else t)
        nm = esc(m) if m != OURS else "\\textbf{BE-PnP (ours)}"
        L.append(nm + " & " + " & ".join(cells) + f" & {np.mean(av):.2f}\\\\")
        if m in ("UnsupWiener", "HyperLap-taper", "PnP-TV-masked"):
            L.append("\\midrule")
    L += ["\\bottomrule\\end{tabular}\\end{table*}"]
    open(f"{TAB}/main.tex", "w").write("\n".join(L))


def table_band():
    B = agg(main, "band"); I = agg(main, "interior")
    sel = ["Wiener-reflect", "Tikh-masked", "TV-reflect", "TV-masked", "HyperLap-taper", "Wiener+BM3D",
           "PnP-BM3D-circ", "PnP-BM3D-reflect", "PnP-BM3D-harmonic", "PnP-NLM-masked", OURS]
    dss = ["Set12", "Kodak24", "BSD68"]
    L = ["\\begin{table}[!t]\\centering\\caption{Boundary band (outer 16 pixels) versus interior PSNR (dB), "
         "averaged over kernels; $\\sigma=2.55$.}\\label{tab:band}\\scriptsize\\setlength{\\tabcolsep}{2.5pt}",
         "\\begin{tabular}{lcccccc}\\toprule & \\multicolumn{2}{c}{Set12} & \\multicolumn{2}{c}{Kodak24} & \\multicolumn{2}{c}{BSD68}\\\\",
         "Method & band & int. & band & int. & band & int.\\\\\\midrule"]
    for m in sel:
        cells = []
        for ds in dss:
            b = [v[0] for kk, v in B.items() if kk[0] == ds and kk[2] == m]
            i = [v[0] for kk, v in I.items() if kk[0] == ds and kk[2] == m]
            cells += [f"{np.mean(b):.2f}" if b else "--", f"{np.mean(i):.2f}" if i else "--"]
        L.append(esc(m) + " & " + " & ".join(cells) + "\\\\")
    L += ["\\bottomrule\\end{tabular}\\end{table}"]
    open(f"{TAB}/band.tex", "w").write("\n".join(L))


def table_noise():
    if not noise:
        return
    P = agg(noise); P0 = agg([r for r in main if r["ds"] == "Set12"])
    L = ["\\begin{table}[!t]\\centering\\caption{Set12 PSNR (dB) at $\\sigma=2.55$ and $\\sigma=7.65$ "
         "(both kernels averaged).}\\label{tab:noise}\\scriptsize",
         "\\begin{tabular}{lccc}\\toprule Method & $\\sigma{=}2.55$ & $\\sigma{=}7.65$ & drop\\\\\\midrule"]
    for m in METHODS:
        a = np.mean([v[0] for kk, v in P0.items() if kk[2] == m]); b = np.mean([v[0] for kk, v in P.items() if kk[2] == m])
        L.append(f"{esc(m)} & {a:.2f} & {b:.2f} & {a - b:.2f}\\\\")
    L += ["\\bottomrule\\end{tabular}\\end{table}"]
    open(f"{TAB}/noise.tex", "w").write("\n".join(L))


def table_ablation():
    v = [r for r in abl if r["kind"] == "var"]
    if not v:
        return
    d = collections.defaultdict(list); t = collections.defaultdict(list)
    for r in v:
        d[r["variant"]].append(r["psnr"]); t[r["variant"]].append(r["time"])
    base = np.mean(d["default"]) if d["default"] else np.nan
    L = ["\\begin{table}[!t]\\centering\\caption{Ablation of BE-PnP on Set12 (seven $256\\times256$ images), "
         "kernel k1, $\\sigma=2.55$. $\\Delta$ is relative to the default "
         "($T{=}8$, $\\lambda{=}0.23$, $\\sigma_1{=}49$, harmonic init., PCG with 30 iterations, BM3D-HT).}"
         "\\label{tab:ablation}\\scriptsize",
         "\\begin{tabular}{lccc}\\toprule Variant & PSNR & $\\Delta$ & time (s)\\\\\\midrule"]
    for k in d:
        L.append(f"{esc(k)} & {np.mean(d[k]):.2f} & {np.mean(d[k]) - base:+.2f} & {np.mean(t[k]):.1f}\\\\")
    L += ["\\bottomrule\\end{tabular}\\end{table}"]
    open(f"{TAB}/ablation.tex", "w").write("\n".join(L))


def table_sweep():
    s = [r for r in abl if r["kind"] == "sweep"]
    if not s:
        return
    d = collections.defaultdict(list)
    for r in s:
        d[(r["method"], r["k"])].append(r["psnr"])
    ms = list(dict.fromkeys(r["method"] for r in s)); ks = sorted({r["k"] for r in s})
    from bepnp.data import load_kernels
    KS = load_kernels()
    L = ["\\begin{table*}[!t]\\centering\\caption{PSNR (dB) for the eight Levin kernels on Set12 ($256\\times256$ images), "
         "$\\sigma=2.55$.}\\label{tab:sweep}\\scriptsize",
         "\\begin{tabular}{l" + "c" * (len(ks) + 1) + "}\\toprule Method & " +
         " & ".join(f"k{k + 1} ({KS[k].shape[0]}$\\times${KS[k].shape[1]})" for k in ks) + " & Avg.\\\\\\midrule"]
    for m in ms:
        vals = [np.mean(d[(m, k)]) if d[(m, k)] else np.nan for k in ks]
        L.append(esc(m) + " & " + " & ".join(f"{x:.2f}" for x in vals) + f" & {np.nanmean(vals):.2f}\\\\")
    L += ["\\bottomrule\\end{tabular}\\end{table*}"]
    open(f"{TAB}/sweep.tex", "w").write("\n".join(L))


def table_runtime():
    T = agg(main, "time")
    L = ["\\begin{table}[!t]\\centering\\caption{Mean run time per image (s, one CPU core, Python) "
         "measured during the main benchmark.}\\label{tab:runtime}\\scriptsize",
         "\\begin{tabular}{lccc}\\toprule Method & Set12 & Kodak24 & BSD68\\\\\\midrule"]
    for m in METHODS:
        c = [np.mean([v[0] for kk, v in T.items() if kk[0] == ds and kk[2] == m] or [np.nan]) for ds in ["Set12", "Kodak24", "BSD68"]]
        L.append(esc(m) + " & " + " & ".join(f"{x:.2f}" for x in c) + "\\\\")
    L += ["\\bottomrule\\end{tabular}\\end{table}"]
    open(f"{TAB}/runtime.tex", "w").write("\n".join(L))


def paper_label(key):
    """Kernel keys in the result files count from 0 (k0, k3); the paper counts from 1 (k1, k4)."""
    return f"k{int(key[1:]) + 1}"


def table_mismatch():
    mm = load("results/mismatch.json"); sp = load("results/spectrum.json")
    if not mm:
        return
    L = ["\\begin{table}[!t]\\centering\\caption{Circular-model mismatch $r=y-\\mathcal{C}(k\\circledast x_c)$ on clean data: "
         "RMSE (gray levels in $[0,255]$), share of $\\|r\\|^2$ in the outer $h$-pixel band and that band's area share. "
         "Bottom: PCG spectrum on a $48\\times48$ crop.}\\label{tab:mismatch}\\scriptsize",
         "\\begin{tabular}{llccc}\\toprule Data & kernel & RMSE & energy in band & band area\\\\\\midrule"]
    for ds in ["Set12", "Kodak24", "BSD68"]:
        for ki in [0, 3]:
            rr = [r for r in mm if r["ds"] == ds and r["k"] == ki]
            L.append(f"{ds} & {KN[ki]} & {255 * np.mean([r['rmse'] for r in rr]):.2f} & "
                     f"{100 * np.mean([r['frac_band'] for r in rr]):.1f}\\% & {100 * np.mean([r['band_area'] for r in rr]):.1f}\\%\\\\")
    if sp:
        L.append("\\midrule kernel & $N$ & band pixels & eig.$\\neq1$ & $\\lambda_{\\min}$\\\\\\midrule")
        for kk, v in sp.items():
            L.append(f"{paper_label(kk)} & {v['n']} & {v['band']} & {v['nonunit']} & {min(v['ev']):.3f}\\\\")
    L += ["\\bottomrule\\end{tabular}\\end{table}"]
    open(f"{TAB}/mismatch.tex", "w").write("\n".join(L))


# ------------------------------------------------------------------ diagrams
def box(ax, x, y, w, h, t, c="#eaf2f8"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=c, ec="k", lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7)


def arrow(ax, a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=0.9))


def fig_architecture():
    fig, ax = plt.subplots(figsize=(7, 2.0)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3)
    box(ax, 0.1, 1.0, 1.4, 1.0, "observation $y$\n(valid conv.,\n$H_y\\times W_y$)", "#fdebd0")
    box(ax, 1.9, 1.0, 1.6, 1.0, "harmonic\nextension\n$z_0$ on $\\Omega_e$")
    box(ax, 3.9, 1.0, 1.9, 1.0, "masked proximal\n$(K^\\top MK+\\gamma_t I)x=b$\nPCG, $P=K^\\top K+\\gamma_t I$")
    box(ax, 6.2, 1.0, 1.6, 1.0, "denoiser\n$z_t=D(x_t;\\sigma_t)$\n(BM3D-HT)")
    box(ax, 8.3, 1.0, 1.5, 1.0, "crop $\\mathcal{C}$\n$\\hat{x}$ on $\\Omega$", "#d5f5e3")
    arrow(ax, (1.5, 1.5), (1.9, 1.5)); arrow(ax, (3.5, 1.5), (3.9, 1.5)); arrow(ax, (5.8, 1.5), (6.2, 1.5)); arrow(ax, (7.8, 1.5), (8.3, 1.5))
    ax.annotate("", xy=(4.85, 2.0), xytext=(7.0, 2.0), arrowprops=dict(arrowstyle="->", lw=0.9, connectionstyle="arc3,rad=0.5"))
    ax.text(5.9, 2.75, "$t\\leftarrow t+1$, $\\sigma_t$ geometric $49/255\\to\\sigma$", ha="center", fontsize=7)
    ax.text(4.85, 0.6, "FFT + diagonal mask only: $O(N\\log N)$ per PCG step", ha="center", fontsize=6.5, color=GREY)
    fig.savefig(f"{OUT}/architecture.pdf", bbox_inches="tight"); plt.close(fig)


def fig_flowchart():
    fig, ax = plt.subplots(figsize=(3.4, 3.6)); ax.axis("off"); ax.set_xlim(0, 4); ax.set_ylim(0, 9)
    steps = ["input $y,k,\\sigma$", "$z\\leftarrow$ harmonic\\_extend$(y)$; $x\\leftarrow z$",
             "$\\gamma_t=\\lambda\\sigma^2/\\sigma_t^2$", "PCG on masked normal eq.\n(warm start $x$)",
             "$z\\leftarrow D(x;\\sigma_t)$", "$t<T$ ?", "output $\\mathcal{C}(z)$"]
    ys = [8.2, 7.0, 5.8, 4.6, 3.4, 2.2, 1.0]
    for s, y in zip(steps, ys):
        box(ax, 0.5, y - 0.4, 3.0, 0.8, s, "#fdebd0" if y in (8.2, 1.0) else "#eaf2f8")
    for a, b in zip(ys[:-1], ys[1:]):
        arrow(ax, (2.0, a - 0.4), (2.0, b + 0.4))
    ax.annotate("", xy=(3.5, 5.8), xytext=(3.5, 2.2), arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.6"))
    ax.text(3.95, 4.0, "yes", fontsize=7); ax.text(2.1, 1.55, "no", fontsize=7)
    fig.savefig(f"{OUT}/flowchart.pdf", bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------ image figures
def est_files():
    return sorted(glob.glob("results/est/*.npz"))


def crop_show(a):
    return np.clip(a, 0, 1)


def fig_visual(f, tag, ms):
    d = np.load(f); n = len(ms) + 1
    fig, axs = plt.subplots(2, (n + 1) // 2, figsize=(7, 3.7))
    axs = axs.ravel()
    x = d["x"]
    items = [("ground truth", x)] + [(m, d[m]) for m in ms if m in d.files]
    for ax, (t, im) in zip(axs, items):
        ax.imshow(crop_show(im), cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
        if t != "ground truth":
            p = 10 * np.log10(1 / np.mean((im - x) ** 2)); t = f"{t}\n{p:.2f} dB"
        ax.set_title(t, fontsize=6.5, color=ACC if OURS in t else "k")
    for ax in axs[len(items):]:
        ax.axis("off")
    fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/vis_{tag}.pdf", bbox_inches="tight"); plt.close(fig)


def fig_error(f, tag, ms):
    d = np.load(f); x = d["x"]
    ms = [m for m in ms if m in d.files]
    fig, axs = plt.subplots(1, len(ms), figsize=(7, 1.9))
    for ax, m in zip(axs, ms):
        im = ax.imshow(np.abs(d[m] - x), cmap="magma", vmin=0, vmax=0.15); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(m, fontsize=6.5, color=ACC if m == OURS else "k")
    fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01)
    fig.savefig(f"{OUT}/err_{tag}.pdf", bbox_inches="tight"); plt.close(fig)


def fig_teaser():
    fs = [f for f in est_files() if "Set12_05" in f] or est_files()
    if not fs:
        return
    d = np.load(fs[0]); x = d["x"]
    ms = ["PnP-BM3D-circ", "PnP-BM3D-reflect", OURS]
    fig, axs = plt.subplots(1, 4, figsize=(7, 2.0))
    axs[0].imshow(np.clip(d["y"], 0, 1), cmap="gray"); axs[0].set_title("observed $y$ (valid conv.)", fontsize=7)
    for ax, m in zip(axs[1:], ms):
        p = 10 * np.log10(1 / np.mean((d[m] - x) ** 2))
        ax.imshow(np.clip(d[m], 0, 1), cmap="gray", vmin=0, vmax=1); ax.set_title(f"{m}: {p:.2f} dB", fontsize=7, color=ACC if m == OURS else "k")
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/teaser.pdf", bbox_inches="tight"); plt.close(fig)


def fig_profile():
    """Mean absolute error as a function of distance to the image border."""
    for ds in ["Set12", "Kodak24", "BSD68"]:
        fs = [f for f in est_files() if os.path.basename(f).startswith(ds)]
        if not fs:
            continue
        fig, ax = plt.subplots(figsize=(3.4, 2.2))
        for m, c in [("PnP-BM3D-circ", GREY), ("PnP-BM3D-reflect", "#e67e22"), ("PnP-BM3D-harmonic", BLUE),
                     ("TV-masked", "#27ae60"), (OURS, ACC)]:
            prof = []
            for f in fs:
                d = np.load(f); x = d["x"]
                if m not in d.files:
                    continue
                e = np.abs(d[m] - x); H, W = e.shape
                ii, jj = np.mgrid[:H, :W]; dist = np.minimum.reduce([ii, jj, H - 1 - ii, W - 1 - jj])
                prof.append([e[dist == r].mean() for r in range(40)])
            if prof:
                ax.semilogy(np.mean(prof, 0) * 255, label=m, color=c, lw=1.4 if m == OURS else 1)
        ax.set_xlabel("distance to border (pixels)"); ax.set_ylabel("MAE (gray levels)")
        ax.set_title(f"{ds}: error vs. distance to border", fontsize=8); ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(f"{OUT}/profile_{ds}.pdf"); plt.close(fig)


def fig_mismatch():
    from bepnp.data import load_set, load_kernels
    from bepnp.ops import valid_blur, crop_c, circ_conv, psf2otf
    KS = load_kernels(); name, x = load_set("Set12")[4]; k = KS[3]
    y = valid_blur(x, k); xc = crop_c(x, k); r = y - circ_conv(xc, psf2otf(k, xc.shape))
    fig, axs = plt.subplots(1, 3, figsize=(7, 2.2))
    axs[0].imshow(xc, cmap="gray"); axs[0].set_title("Set12 image 05 (central region)", fontsize=7)
    axs[1].imshow(k, cmap="gray"); axs[1].set_title("Levin kernel k4 (27$\\times$27)", fontsize=7)
    im = axs[2].imshow(np.abs(r) * 255, cmap="magma"); axs[2].set_title("$|y-\\mathcal{C}(k\\circledast x_c)|$ (gray levels)", fontsize=7)
    fig.colorbar(im, ax=axs[2], fraction=0.046)
    for a in axs:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(f"{OUT}/mismatch.pdf"); plt.close(fig)


# ------------------------------------------------------------------ plots
def fig_gain():
    for ds in ["Set12", "Kodak24", "BSD68"]:
        rr = [r for r in main if r["ds"] == ds]
        if not rr:
            continue
        p = {(r["img"], r["k"], r["method"]): r["psnr"] for r in rr}
        keys = sorted({(r["img"], r["k"]) for r in rr if (r["img"], r["k"], OURS) in p})
        fig, ax = plt.subplots(figsize=(7, 1.9))
        for off, m, c in [(-0.2, "PnP-BM3D-harmonic", BLUE), (0.2, "TV-masked", "#27ae60")]:
            g = [p[(i, k, OURS)] - p[(i, k, m)] for i, k in keys if (i, k, m) in p]
            ax.bar(np.arange(len(g)) + off, g, 0.4, color=c, label=f"ours $-$ {m}")
        ax.axhline(0, color="k", lw=0.6); ax.set_xticks([]); ax.set_ylabel("PSNR gain (dB)")
        ax.set_xlabel("image / kernel case"); ax.legend(fontsize=6); ax.set_title(f"{ds}: per-case gain of BE-PnP", fontsize=8)
        fig.tight_layout(); fig.savefig(f"{OUT}/gain_{ds}.pdf"); plt.close(fig)


def fig_traces():
    t = load("results/traces.json")
    if not t:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.plot(np.arange(1, len(t["psnr_iter"]) + 1), t["psnr_iter"], "o-", color=ACC, ms=3)
    ax.set_xlabel("outer iteration $t$"); ax.set_ylabel("PSNR (dB)"); ax.set_title("BE-PnP convergence (Set12 05, $T=16$)", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/conv_psnr.pdf"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for g, c in [(1e-3, BLUE), (1e-2, "#27ae60"), (1e-1, ACC)]:
        ax.semilogy(t[f"cg_g{g}_pc1"], color=c, label=f"PCG, $\\gamma$={g}")
        ax.semilogy(t[f"cg_g{g}_pc0"], "--", color=c, label=f"CG, $\\gamma$={g}")
    ax.set_xlabel("inner iteration"); ax.set_ylabel("relative residual"); ax.legend(fontsize=5.5, ncol=2)
    ax.set_title("Masked proximal: CG vs. circulant-PCG", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/conv_cg.pdf"); plt.close(fig)


def fig_spectrum():
    sp = load("results/spectrum.json")
    if not sp:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for (kk, v), c in zip(sp.items(), [BLUE, ACC]):
        ax.plot(np.linspace(0, 1, len(v["ev"])), v["ev"], color=c, label=f"{paper_label(kk)}: {v['nonunit']} eig. $\\neq 1$, band {v['band']}")
    ax.set_xlabel("normalised index"); ax.set_ylabel("eigenvalue of $P^{-1}A$"); ax.legend(fontsize=6)
    ax.set_title("Spectrum of the preconditioned operator", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/spectrum.pdf"); plt.close(fig)


def fig_ablation():
    v = [r for r in abl if r["kind"] == "var"]
    if not v:
        return
    d = collections.defaultdict(list)
    for r in v:
        d[r["variant"]].append(r["psnr"])
    base = np.mean(d["default"]); ks = [k for k in d if k != "default"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    vals = [np.mean(d[k]) - base for k in ks]
    ax.barh(range(len(ks)), vals, color=[ACC if x > 0 else BLUE for x in vals])
    ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks, fontsize=6); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("$\\Delta$PSNR vs. default (dB)"); ax.set_title("Ablation (Set12, k1)", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/ablation.pdf"); plt.close(fig)


def fig_sweep():
    s = [r for r in abl if r["kind"] == "sweep"]
    if not s:
        return
    d = collections.defaultdict(list)
    for r in s:
        d[(r["method"], r["k"])].append(r["psnr"])
    ms = list(dict.fromkeys(r["method"] for r in s)); ks = sorted({r["k"] for r in s})
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for m in ms:
        ax.plot([k + 1 for k in ks], [np.mean(d[(m, k)]) for k in ks], "o-", ms=3, lw=1.5 if m == OURS else 0.9,
                color=ACC if m == OURS else None, label=m)
    ax.set_xlabel("Levin kernel index"); ax.set_ylabel("PSNR (dB)"); ax.legend(fontsize=5.5)
    ax.set_title("Kernel sweep (Set12)", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/sweep.pdf"); plt.close(fig)


def fig_runtime():
    P = agg(main); T = agg(main, "time")
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for m in METHODS:
        p = np.mean([v[0] for kk, v in P.items() if kk[2] == m]); t = np.mean([v[0] for kk, v in T.items() if kk[2] == m])
        ax.scatter(t, p, s=14, color=ACC if m == OURS else BLUE)
        ax.annotate(m, (t, p), fontsize=4.5, xytext=(2, 1), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("mean time per image (s)"); ax.set_ylabel("mean PSNR (dB)")
    ax.set_title("Accuracy vs. run time (all main cases)", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/runtime.pdf"); plt.close(fig)


def fig_noise():
    if not noise:
        return
    P0 = agg([r for r in main if r["ds"] == "Set12"]); P1 = agg(noise)
    ms = ["Tikh-masked", "TV-masked", "HyperLap-taper", "Wiener+BM3D", "PnP-BM3D-reflect", "PnP-BM3D-harmonic", "PnP-NLM-masked", OURS]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    a = [np.mean([v[0] for kk, v in P0.items() if kk[2] == m]) for m in ms]
    b = [np.mean([v[0] for kk, v in P1.items() if kk[2] == m]) for m in ms]
    xx = np.arange(len(ms)); ax.bar(xx - 0.2, a, 0.4, label="$\\sigma=2.55$", color=BLUE); ax.bar(xx + 0.2, b, 0.4, label="$\\sigma=7.65$", color=ACC)
    ax.set_xticks(xx); ax.set_xticklabels(ms, rotation=55, ha="right", fontsize=5.5); ax.set_ylim(min(b) - 2, max(a) + 1)
    ax.set_ylabel("PSNR (dB)"); ax.legend(fontsize=6); ax.set_title("Noise level (Set12)", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/noise.pdf"); plt.close(fig)


def fig_band_bars():
    B = agg(main, "band"); I = agg(main, "interior")
    ms = ["Wiener-reflect", "TV-reflect", "TV-masked", "PnP-BM3D-reflect", "PnP-BM3D-harmonic", OURS]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    b = [np.mean([v[0] for kk, v in B.items() if kk[2] == m]) for m in ms]
    i = [np.mean([v[0] for kk, v in I.items() if kk[2] == m]) for m in ms]
    xx = np.arange(len(ms)); ax.bar(xx - 0.2, b, 0.4, label="band", color=GREY); ax.bar(xx + 0.2, i, 0.4, label="interior", color=BLUE)
    ax.set_xticks(xx); ax.set_xticklabels(ms, rotation=45, ha="right", fontsize=5.5); ax.set_ylim(min(b) - 2, max(i) + 1)
    ax.set_ylabel("PSNR (dB)"); ax.legend(fontsize=6); ax.set_title("Band vs. interior (all main cases)", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/band.pdf"); plt.close(fig)


if __name__ == "__main__":
    for f in [table_main, table_band, table_noise, table_ablation, table_sweep, table_runtime, table_mismatch,
              fig_architecture, fig_flowchart, fig_teaser, fig_profile, fig_mismatch, fig_gain, fig_traces,
              fig_spectrum, fig_ablation, fig_sweep, fig_runtime, fig_noise, fig_band_bars]:
        try:
            f()
        except Exception as e:  # keep going so partial results still render
            print("FAILED", f.__name__, e)
    VIS = ["Wiener-reflect", "TV-masked", "HyperLap-taper", "Wiener+BM3D", "PnP-BM3D-reflect",
           "PnP-BM3D-harmonic", "PnP-NLM-masked", OURS]
    ERR = ["TV-masked", "PnP-BM3D-reflect", "PnP-BM3D-harmonic", OURS]
    for f in est_files():
        tag = os.path.basename(f)[:-4].replace(".", "p")
        fig_visual(f, tag, VIS); fig_error(f, tag, ERR)
    print(sorted(os.listdir(OUT)))


# ---------------------------------------------------------------- extra tables/figures
PER = ["TV-masked", "HyperLap-taper", "PnP-BM3D-reflect", "PnP-BM3D-harmonic", "PnP-NLM-masked", OURS]


def table_perimage():
    for ds in ["Set12", "Kodak24", "BSD68"]:
        rr = [r for r in main if r["ds"] == ds]
        if not rr:
            continue
        ks = sorted({r["k"] for r in rr}); p = {(r["img"], r["k"], r["method"]): r["psnr"] for r in rr}
        imgs = sorted({r["img"] for r in rr})
        star = "*" if len(ks) * len(PER) > 6 or ds != "Set12" else ""
        L = [f"\\begin{{table{star}}}[!t]\\centering\\caption{{Per-image PSNR (dB) on {ds}, $\\sigma=2.55$, "
             + ", ".join(KN[k] for k in ks) + ". Best per row in bold.}" + f"\\label{{tab:per{ds}}}\\scriptsize\\setlength{{\\tabcolsep}}{{2.5pt}}"]
        hdr = "\\begin{tabular}{l" + "c" * (len(PER) * len(ks)) + "}\\toprule"
        L.append(hdr)
        if len(ks) > 1:
            L.append(" & " + " & ".join(f"\\multicolumn{{{len(PER)}}}{{c}}{{{KN[k]}}}" for k in ks) + "\\\\")
        short = {"TV-masked": "TV-m", "HyperLap-taper": "HL-t", "PnP-BM3D-reflect": "P-refl", "PnP-BM3D-harmonic": "P-harm",
                 "PnP-NLM-masked": "P-NLM-m", OURS: "Ours"}
        L.append("Image & " + " & ".join(short[m] for _ in ks for m in PER) + "\\\\\\midrule")
        for im in imgs:
            cells = []
            for k in ks:
                vals = [p.get((im, k, m), np.nan) for m in PER]; b = np.nanmax(vals)
                cells += ["\\textbf{%.2f}" % v if v == b else "%.2f" % v for v in vals]
            L.append(esc(im) + " & " + " & ".join(cells) + "\\\\")
        L += ["\\bottomrule\\end{tabular}\\end{table" + star + "}"]
        open(f"{TAB}/per_{ds}.tex", "w").write("\n".join(L))


def table_stats():
    from scipy.stats import wilcoxon
    p = {(r["ds"], r["img"], r["k"], r["method"]): r["psnr"] for r in main}
    cases = sorted({(r["ds"], r["img"], r["k"]) for r in main})
    L = ["\\begin{table}[!t]\\centering\\caption{Paired comparison of BE-PnP with each method over the 72 main cases: "
         "mean PSNR difference, number of cases won, and two-sided Wilcoxon signed-rank $p$-value.}\\label{tab:stats}\\scriptsize",
         "\\begin{tabular}{lccc}\\toprule Method & mean $\\Delta$ (dB) & wins & $p$\\\\\\midrule"]
    for m in METHODS:
        if m == OURS:
            continue
        g = np.array([p[c + (OURS,)] - p[c + (m,)] for c in cases])
        pv = wilcoxon(g).pvalue
        L.append(f"{esc(m)} & {g.mean():+.2f} & {int((g > 0).sum())}/{len(g)} & {pv:.1e}\\\\")
    L += ["\\bottomrule\\end{tabular}\\end{table}"]
    open(f"{TAB}/stats.tex", "w").write("\n".join(L))


def fig_kernels():
    from bepnp.data import load_kernels
    KS = load_kernels()
    fig, axs = plt.subplots(1, 8, figsize=(7, 1.1))
    for i, (a, k) in enumerate(zip(axs, KS)):
        a.imshow(k, cmap="gray"); a.set_title(f"k{i + 1} ({k.shape[0]}$\\times${k.shape[1]})", fontsize=6); a.axis("off")
    fig.tight_layout(pad=0.2); fig.savefig(f"{OUT}/kernels.pdf"); plt.close(fig)


def fig_datasets():
    from bepnp.data import load_set
    fig, axs = plt.subplots(3, 6, figsize=(7, 3.4))
    for row, ds in zip(axs, ["Set12", "Kodak24", "BSD68"]):
        ims = load_set(ds)
        for a, (n, x) in zip(row, ims[::max(1, len(ims) // 6)][:6]):
            a.imshow(x, cmap="gray", vmin=0, vmax=1); a.set_title(f"{ds} {n}", fontsize=6); a.axis("off")
    fig.tight_layout(pad=0.2); fig.savefig(f"{OUT}/datasets.pdf"); plt.close(fig)


if __name__ == "__main__":
    for f in [table_perimage, table_stats, fig_kernels, fig_datasets]:
        try:
            f()
        except Exception as e:
            print("FAILED", f.__name__, e)


def table_padwidth():
    d = load("results/padwidth.json")
    if not d:
        return
    m = collections.defaultdict(list)
    for r in d:
        m[(r["mode"], r["extra"])].append(r["psnr"])
    sw = [r["psnr"] for r in abl if r.get("kind") == "sweep" and r["method"] == OURS and r["k"] == 3]
    ex = sorted({r["extra"] for r in d})
    L = ["\\begin{table}[!t]\\centering\\caption{Padded PnP-BM3D with extra padding width (pixels beyond the kernel half-width), "
         "Set12 ($256\\times256$), kernel k4, $\\sigma=2.55$. BE-PnP on the same observations: %.2f~dB.}\\label{tab:padwidth}\\scriptsize" % np.mean(sw),
         "\\begin{tabular}{l" + "c" * len(ex) + "}\\toprule Padding & " + " & ".join(f"+{e}" for e in ex) + "\\\\\\midrule"]
    for mo in ["reflect", "harmonic"]:
        L.append(f"PnP-BM3D-{mo} & " + " & ".join(f"{np.mean(m[(mo, e)]):.2f}" for e in ex) + "\\\\")
    L += ["\\bottomrule\\end{tabular}\\end{table}"]
    open(f"{TAB}/padwidth.tex", "w").write("\n".join(L))


if __name__ == "__main__":
    table_padwidth()


def fig_ringing():
    d = load("results/ringing.json")
    if not d:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for kk, c, lab in [("k0", BLUE, "k1"), ("k3", ACC, "k4")]:
        ax.loglog(d["gammas"], d[kk]["circ"], "o-", ms=3, color=c, label=f"circular step, {lab}")
        ax.loglog(d["gammas"], np.maximum(d[kk]["exact"], 1e-12), "s--", ms=3, color=c, label=f"masked step, {lab}")
    ax.set_xlabel("penalty $\\gamma$"); ax.set_ylabel("RMSE on $\\Omega$ (gray levels)"); ax.legend(fontsize=5.5)
    ax.set_title("Mismatch error injected by one proximal step", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/ringing.pdf"); plt.close(fig)


if __name__ == "__main__":
    fig_ringing()
