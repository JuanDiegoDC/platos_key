"""Draw the paper's seven figures from the tables in paper/data/ (plain matplotlib).

Every value drawn comes from paper/data/, which scripts/m3x_figdata.py and scripts/m3x_blockj.py write from the saved
runs under results/. Sizes follow the icml2027 style: one column is 3.25 in wide, the full text width 6.75 in. The
figures carry no titles; each figure's message is the first sentence of its caption in paper/main.tex.

Usage:
    python paper/figures/make_figures.py [--data DIR] [--out DIR] [--fmt pdf|png]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

# Colours bound to one meaning across all figures.
BLUE = "#0072B2"     # transfer and the depth template
ORANGE = "#E69F00"   # mutual kNN
PURPLE = "#CC79A7"   # CKA
VERMILION = "#D55E00"  # linear predictivity (directional)
GREY = "#8C8C8C"
DARK = "#333333"
MODEL_COL = {"llama-3.1-8b": "#009E73", "deepseek-7b": "#E69F00", "qwen3-8b": "#56B4E9", "olmo-2-7b": "#8C8C8C"}
SHORT = {"qwen2.5-7b": "Qwen2.5", "mistral-7b-v0.3": "Mistral", "gemma-2-9b": "Gemma-2", "falcon3-7b": "Falcon3",
         "llama-3.1-8b": "Llama-3.1", "olmo-2-7b": "OLMo-2", "deepseek-7b": "DeepSeek", "qwen3-8b": "Qwen3"}


def style() -> None:
    """Text sizes 9 / 8 / 7 pt (titles and labels / legends and notes / ticks), open frame, vector-friendly fonts."""
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular", "savefig.dpi": 400,
        "savefig.bbox": "standard", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.8,
    })


def num(x: float, nd: int = 2) -> str:
    """A number for a text label, with a true minus sign (matplotlib's text() keeps the ASCII hyphen)."""
    return f"{x:.{nd}f}".replace("-", "−")


def letter(ax, s: str, dx: float, dy: float = 1.04) -> None:
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")


def log_ticks(axis, ticks, labels) -> None:
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FixedFormatter(labels))
    axis.set_minor_locator(NullLocator())


# --------------------------------------------------------------------------- Figure 1

def fig_mirror(data: Path, out: Path) -> None:
    """Both directions of Llama-3.1 <-> OLMo-2 and their mutual kNN on one plane."""
    surf = pd.read_csv(data / "surfaces.csv")
    peaks = pd.read_csv(data / "peaks.csv")
    s1 = surf[surf.pair == "llama-3.1-8b__to__olmo-2-7b"]
    s2 = surf[surf.pair == "olmo-2-7b__to__llama-3.1-8b"]
    n_layers = 32  # both models have 32 decoder blocks

    def grid(df, xl, yl, val):
        xs, ys = np.sort(df[xl].unique()), np.sort(df[yl].unique())
        z = np.full((len(ys), len(xs)), np.nan)
        xi, yi = {v: i for i, v in enumerate(xs)}, {v: i for i, v in enumerate(ys)}
        for _, r in df.iterrows():
            z[yi[r[yl]], xi[r[xl]]] = r[val]
        edge = lambda v: np.concatenate([(v + 1) / n_layers - 1 / n_layers, [(v[-1] + 1) / n_layers + 1 / n_layers]])
        return edge(xs), edge(ys), z

    pk = peaks[(peaks.X == "llama-3.1-8b") & (peaks.Y == "olmo-2-7b")].iloc[0]
    p_ab = (pk.XY_peak_depth_X, pk.XY_peak_depth_Y)
    p_ba = (pk.YX_peak_depth_X, pk.YX_peak_depth_Y)
    p_sim = (pk.mknn_raw_peak_depth_X, pk.mknn_raw_peak_depth_Y)
    panels = [("Llama-3.1 → OLMo-2 transfer", grid(s1, "layer_A", "layer_B", "val_transfer_A"), "Blues", "transfer (%)"),
              ("OLMo-2 → Llama-3.1 transfer", grid(s2, "layer_B", "layer_A", "val_transfer_A"), "Blues", "transfer (%)"),
              ("Mutual kNN similarity", grid(s1, "layer_A", "layer_B", "mknn_raw"), "Oranges", "mutual kNN")]
    vmax_t = max(np.nanmax(panels[0][1][2]), np.nanmax(panels[1][1][2]))
    mk = dict(ab=dict(marker="o", s=34), ba=dict(marker="D", s=26), sim=dict(marker="*", s=70))

    fig = plt.figure(figsize=(6.75, 2.6))
    gs = gridspec.GridSpec(1, 8, figure=fig, width_ratios=[1, 0.05, 0.30, 1, 0.05, 0.30, 1, 0.05],
                           left=0.075, right=0.915, top=0.794, bottom=0.176, wspace=0.08)
    axes = [fig.add_subplot(gs[0, i]) for i in (0, 3, 6)]
    caxes = [fig.add_subplot(gs[0, i]) for i in (1, 4, 7)]
    for k, (ax, cax, (ttl, (xe, ye, z), cmap, clab)) in enumerate(zip(axes, caxes, panels)):
        vmin, vmax = (0, vmax_t) if cmap == "Blues" else (np.nanmin(z), np.nanmax(z))
        pc = ax.pcolormesh(xe, ye, z, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat", rasterized=True)
        cb = fig.colorbar(pc, cax=cax)
        cb.set_label(clab, fontsize=8)
        cb.ax.tick_params(labelsize=7)
        cb.outline.set_visible(False)
        ax.plot([0, 1], [0, 1], ls=(0, (3, 3)), lw=0.7, color="#7F7F7F", zorder=2)
        ax.scatter(*p_ab, facecolor="black", edgecolor="white", lw=0.9, zorder=5, **mk["ab"])
        ax.scatter(*p_ba, facecolor="black", edgecolor="white", lw=0.9, zorder=5, **mk["ba"])
        ax.scatter(*p_sim, facecolor="white", edgecolor="black", lw=0.8, zorder=6, **mk["sim"])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("Llama-3.1 relative depth")
        ax.set_ylabel("OLMo-2 relative depth" if k == 0 else "")
        if k > 0:
            ax.set_yticklabels([])
        ax.set_title(ttl, fontsize=8)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.6)
        letter(ax, "abc"[k], dx=-0.12 if k else -0.32)
    h1 = axes[0].scatter([], [], facecolor="black", edgecolor="white", lw=0.9, **mk["ab"], label="Llama-3.1 → OLMo-2 peak")
    h2 = axes[0].scatter([], [], facecolor="black", edgecolor="white", lw=0.9, **mk["ba"], label="OLMo-2 → Llama-3.1 peak")
    h3 = axes[0].scatter([], [], facecolor="white", edgecolor="black", lw=0.8, **mk["sim"], label="similarity peak")
    fig.legend(handles=[h1, h2, h3], loc="upper left", bbox_to_anchor=(0.005, 0.985), ncol=3, handletextpad=0.2,
               columnspacing=1.6, borderaxespad=0.0)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- peaks of all 24 pairs

def fig_peaks(data: Path, out: Path) -> None:
    pairs = pd.read_csv(data / "pairs.csv")
    pairs["label"] = [f"{SHORT[a]} → {SHORT[b]}" for a, b in zip(pairs.donor, pairs.recipient)]
    fig, ax = plt.subplots(figsize=(3.25, 3.7))
    fig.subplots_adjust(left=0.385, right=0.97, top=0.908, bottom=0.1135)
    rows, labels, y, group_y = [], [], 0, {}
    for ms in ["M3", "M2"]:
        d = pairs[pairs.milestone == ms].sort_values("delta", ascending=True)
        group_y[ms] = y
        for _, r in d.iterrows():
            rows.append((y, r)); labels.append(r.label); y += 1
        y += 1.4
    for yy, r in rows:
        ax.plot([r.recipient_peak_depth, r.donor_peak_depth], [yy, yy], color="#B5B5B5", lw=1.2, zorder=1, solid_capstyle="butt")
        ax.scatter(r.recipient_peak_depth, yy, s=20, facecolor="white", edgecolor=BLUE, lw=1.0, zorder=3)
        ax.scatter(r.donor_peak_depth, yy, s=20, facecolor=BLUE, edgecolor=BLUE, lw=1.0, zorder=3)
    ax.set_yticks([yy for yy, _ in rows]); ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0.22, 0.97); ax.set_xticks([0.25, 0.5, 0.75])
    ax.set_xlabel("Relative depth of peak transfer")
    for ms, txt in [("M3", "Milestone 3 (confirmatory)"), ("M2", "Milestone 2 (exploratory)")]:
        ax.text(0.235, group_y[ms] - 1.0, txt, fontsize=8, ha="left", va="center")
    ax.scatter([], [], s=20, facecolor=BLUE, edgecolor=BLUE, lw=1.0, label="donor (read)")
    ax.scatter([], [], s=20, facecolor="white", edgecolor=BLUE, lw=1.0, label="recipient (written)")
    fig.legend(loc="upper left", bbox_to_anchor=(0.02, 0.978), ncol=2, handletextpad=0.1, columnspacing=1.0, borderaxespad=0.0)
    ax.set_ylim(y - 1.4 + 0.6, -1.7)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- correlation with transfer

def fig_rho(data: Path, out: Path) -> None:
    pairs = pd.read_csv(data / "pairs.csv")
    lp = pd.read_csv(data / "direction.csv")[["pair", "rho_lp"]]
    pairs = pairs.merge(lp, on="pair", how="left", validate="one_to_one")
    if pairs.rho_lp.isna().any():
        raise ValueError("direction.csv lacks some pairs of pairs.csv")
    groups = [("rho_T", "Depth\ntemplate", BLUE), ("rho_mknn_raw", "Mutual\nkNN", ORANGE), ("rho_cka_raw", "CKA", PURPLE),
              ("rho_lp", "Linear\npredictivity", VERMILION)]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(3.25, 2.45))
    fig.subplots_adjust(left=0.175, right=0.98, top=0.869, bottom=0.16)
    ax.axhline(0, color="#BDBDBD", lw=0.8, zorder=0)
    step = 1.3  # wide enough that a median label never sits on the previous group's points
    for i, (col, _, colr) in enumerate(groups):
        x0 = i * step
        for ms in ["M2", "M3"]:
            v = pairs.loc[pairs.milestone == ms, col].to_numpy()
            off = -0.2 if ms == "M3" else 0.2
            ax.scatter(x0 + off + rng.uniform(-0.07, 0.07, len(v)), v, s=16,
                       facecolor=colr if ms == "M3" else "white", edgecolor=colr, lw=0.9, zorder=3)
        med = np.median(pairs.loc[pairs.milestone == "M3", col])
        ax.plot([x0 - 0.35, x0 - 0.05], [med, med], color="black", lw=1.6, zorder=4, solid_capstyle="butt")
        ax.text(x0 - 0.37, med, num(med), ha="right", va="center", fontsize=7)
    ax.set_xticks([i * step for i in range(len(groups))]); ax.set_xticklabels([g[1] for g in groups])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-1.0, (len(groups) - 1) * step + 0.45); ax.set_ylim(-0.85, 1.05); ax.set_yticks([-0.5, 0, 0.5, 1.0])
    ax.set_ylabel("Spearman ρ with transfer")
    h1 = ax.scatter([], [], s=16, facecolor="#555555", edgecolor="#555555", lw=0.9, label="Milestone 3 pair")
    h2 = ax.scatter([], [], s=16, facecolor="white", edgecolor="#555555", lw=0.9, label="Milestone 2 pair")
    fig.legend(handles=[h1, h2], loc="upper left", bbox_to_anchor=(0.17, 0.977), ncol=2, handletextpad=0.1,
               columnspacing=1.2, borderaxespad=0.0)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- what the key carries (Block K)

def fig_answer(data: Path, out: Path) -> None:
    """Donor-only facts at map A's selected cells, pooled over the 12 Milestone 3 pairs, and the donor-depth profile."""
    po = pd.read_csv(data / "answer_pooled.csv")
    prof = pd.read_csv(data / "answer_profile.csv")
    pairs = pd.read_csv(data / "pairs.csv")
    shared_med = pairs.loc[pairs.milestone == "M3", "test_transfer"].median()
    sel = po[po.subset == "all"].set_index(["group", "measure"])

    fig = plt.figure(figsize=(3.25, 3.72))
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1, 1], left=0.15, right=0.97, top=0.937, bottom=0.116,
                           hspace=0.46)
    axa, axb = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    bars = [("transfer", "donor's key", BLUE), ("self_swap", "recipient's own key", GREY),
            ("best_control", "best control", "#D9D9D9")]
    groups = [("stored", "stored by the\nrecipient"), ("not_stored", "not stored by\nthe recipient")]
    w = 0.24
    for gi, (g, _) in enumerate(groups):
        for bi, (meas, _, col) in enumerate(bars):
            r = sel.loc[(g, meas)]
            x = gi + (bi - 1) * (w + 0.03)
            axa.bar(x, r.pct, width=w, color=col, edgecolor="none", zorder=2)
            if np.isfinite(r.lo):
                axa.plot([x, x], [r.lo, r.hi], color="black", lw=0.8, zorder=3)
            top = r.hi if np.isfinite(r.hi) else r.pct
            axa.text(x, top + 1.2, f"{r.pct:.1f}", ha="center", va="bottom", fontsize=7)
    axa.axhline(shared_med, color=BLUE, lw=0.8, ls=(0, (3, 2)), zorder=1)
    axa.text(1.52, shared_med - 1.5, "facts both models recall (median pair)", ha="right", va="top",
             fontsize=7, color=BLUE)
    axa.set_xticks(range(len(groups))); axa.set_xticklabels([g[1] for g in groups]); axa.tick_params(axis="x", length=0)
    axa.set_xlim(-0.55, 1.55); axa.set_ylim(0, 70); axa.set_yticks([0, 20, 40, 60])
    axa.set_ylabel("Transfer (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in bars]
    axa.legend(handles, [b[1] for b in bars], loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2,
               handlelength=0.9, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.0)
    letter(axa, "a", dx=-0.17, dy=1.02)

    for f, lab, col, ls in [("shared", "both models recall", BLUE, "-"), ("stored", "stored by the recipient", BLUE, (0, (3, 2))),
                            ("not_stored", "not stored by the recipient", DARK, "-")]:
        d = prof[prof.facts == f].sort_values("bin")
        xc = (d.bin_lo + d.bin_hi) / 2
        axb.plot(xc, d.transfer, color=col, ls=ls, lw=1.3, marker="o", ms=2.6, zorder=3, label=lab)
    axb.set_xlim(0, 1.0); axb.set_ylim(0, 80); axb.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); axb.set_yticks([0, 20, 40, 60])
    axb.set_xlabel("Donor relative depth")
    axb.set_ylabel("Transfer (%)")
    axb.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=1.8, handletextpad=0.4, borderaxespad=0.0,
               labelspacing=0.25)
    letter(axb, "b", dx=-0.17, dy=1.02)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- symmetry floor

def fig_floor(data: Path, out: Path) -> None:
    peaks = pd.read_csv(data / "peaks.csv")
    ymax = 0.46
    xx = np.array([0.40, 0.68])
    fig, ax = plt.subplots(figsize=(3.25, 2.62))
    fig.subplots_adjust(left=0.175, right=0.97, top=0.788, bottom=0.178)
    ax.fill_between(xx, 0.15, xx / 2, color="#EFEFEF", lw=0, zorder=0)
    ax.plot(xx, xx / 2, color="black", lw=1.0, zorder=1)
    ax.text(0.425, 0.196, "below D/2: impossible for a\nscore symmetric in the two models", fontsize=7, color="#555555", ha="left", va="top")
    off_scale = []
    for col, colr in [("mknn_raw_miss", ORANGE), ("cka_raw_miss", PURPLE)]:
        for ms in ["M2", "M3"]:
            d = peaks[peaks.milestone == ms]
            inside = d[d[col] <= ymax]
            ax.scatter(inside.D, inside[col], s=20, facecolor=colr if ms == "M3" else "white", edgecolor=colr, lw=0.9, zorder=3)
            off_scale += [(r.D, r[col], colr, ms) for _, r in d[d[col] > ymax].iterrows()]
    for dv, mv, colr, ms in off_scale:
        ax.scatter(dv, ymax - 0.012, marker="^", s=26, facecolor=colr if ms == "M3" else "white", edgecolor=colr, lw=0.9,
                   zorder=3, clip_on=False)
        ax.text(dv - 0.008, ymax - 0.012, f"{mv:.2f} (off scale)", fontsize=7, ha="right", va="center", color="#555555")
    ax.set_xlim(0.40, 0.68); ax.set_ylim(0.15, ymax)
    ax.set_xticks([0.45, 0.55, 0.65]); ax.set_yticks([0.2, 0.3, 0.4])
    ax.set_xlabel("Distance D between the two peaks")
    ax.set_ylabel("Miss of the similarity peak")
    ax.scatter([], [], s=20, facecolor=ORANGE, edgecolor=ORANGE, lw=0.9, label="mutual kNN")
    ax.scatter([], [], s=20, facecolor=PURPLE, edgecolor=PURPLE, lw=0.9, label="CKA")
    ax.scatter([], [], s=20, facecolor="#555555", edgecolor="#555555", lw=0.9, label="Milestone 3")
    ax.scatter([], [], s=20, facecolor="white", edgecolor="#555555", lw=0.9, label="Milestone 2")
    fig.legend(loc="upper left", bbox_to_anchor=(0.01, 0.974), ncol=2, handletextpad=0.05, columnspacing=1.5,
               borderaxespad=0.0, labelspacing=0.3)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- template-picked layers

def fig_template_layers(data: Path, out: Path) -> None:
    pairs = pd.read_csv(data / "pairs.csv")
    pairs["label"] = [f"{SHORT[a]} → {SHORT[b]}" for a, b in zip(pairs.donor, pairs.recipient)]
    d3 = pairs[pairs.milestone == "M3"]
    lo, hi = 18, 56
    fig, ax = plt.subplots(figsize=(3.25, 2.62))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.95, bottom=0.16)
    ax.plot([lo, hi], [lo, hi], color="black", lw=0.9, zorder=1)
    ax.plot([lo + 5, hi], [lo, hi - 5], color="#7F7F7F", lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(50.3, 53.5, "equal", fontsize=7, color="black", rotation=45, rotation_mode="anchor", ha="center", va="bottom")
    ax.text(55.3, 47.7, "−5 pts", fontsize=7, color="#555555", rotation=45, rotation_mode="anchor", ha="center", va="top")
    ax.errorbar(d3.test_transfer, d3.template_test_transfer,
                xerr=[d3.test_transfer - d3.test_lo, d3.test_hi - d3.test_transfer],
                yerr=[d3.template_test_transfer - d3.template_test_lo, d3.template_test_hi - d3.template_test_transfer],
                fmt="none", ecolor="#B5CDE6", elinewidth=0.8, capsize=0, zorder=2)
    ax.scatter(d3.test_transfer, d3.template_test_transfer, s=20, facecolor=BLUE, edgecolor=BLUE, lw=0.8, zorder=3)
    lab_xy = {"Llama-3.1 → Qwen3": (42.0, 34.5), "DeepSeek → Qwen3": (42.0, 21.0)}
    for _, r in d3[(d3.test_transfer - d3.template_test_transfer) > 5].iterrows():
        ax.annotate(r.label, (r.test_transfer, r.template_test_transfer), xytext=lab_xy[r.label], fontsize=7,
                    ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555", shrinkA=1, shrinkB=3))
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xticks([20, 30, 40, 50]); ax.set_yticks([20, 30, 40, 50])
    ax.set_xlabel("Test transfer at the searched layers (%)")
    ax.set_ylabel("At the template's layers (%)")
    ratio = d3.template_test_transfer / d3.test_transfer
    within = int(((d3.test_transfer - d3.template_test_transfer).abs() <= 5).sum())
    ax.text(0.03, 0.97, f"12 Milestone 3 pairs\nmedian ratio {ratio.median():.2f}\n{within} of 12 within 5 points",
            transform=ax.transAxes, ha="left", va="top", fontsize=7)
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------------------- first-token activations

def fig_firsttoken(data: Path, out: Path) -> None:
    pairs = pd.read_csv(data / "pairs.csv")
    first = pd.read_csv(data / "first_token.csv")
    infl = pd.read_csv(data / "inflation.csv")
    prof = pd.read_csv(data / "inflation_profiles.csv")
    m3 = pairs[pairs.milestone == "M3"]
    rec_band = (m3.recipient_peak_depth.min(), m3.recipient_peak_depth.max())
    don_band = (m3.donor_peak_depth.min(), m3.donor_peak_depth.max())
    side = np.where((infl.donor_n_flagged > 0) & (infl.recipient_n_flagged == 0), "donor only",
                    np.where((infl.donor_n_flagged == 0) & (infl.recipient_n_flagged > 0), "recipient only",
                             np.where((infl.donor_n_flagged > 0) & (infl.recipient_n_flagged > 0), "both", "neither")))
    infl = infl.assign(side=side)
    rho_r = spearmanr(infl.recipient_inflation, infl.test_gain_own_cells).correlation
    rho_d = spearmanr(infl.donor_inflation, infl.test_gain_own_cells).correlation
    minuse = prof[prof.in_a_useful_cell].groupby(["pair", "side"]).inflation.min().unstack()
    infl = infl.merge(minuse.rename(columns={"donor": "donor_min_useful", "recipient": "recipient_min_useful"}),
                      left_on="pair", right_index=True)

    fig = plt.figure(figsize=(6.75, 2.3))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.15, 0.92, 1.13], left=0.08, right=0.985, top=0.877,
                           bottom=0.207, wspace=0.45)
    axa, axb, axc = [fig.add_subplot(gs[0, i]) for i in range(3)]

    axa.axvspan(*rec_band, color="#EDEDED", lw=0, zorder=0)
    axa.axvspan(*don_band, color="#EDEDED", lw=0, zorder=0)
    axa.text(np.mean(rec_band), 0.035, "written", ha="center", va="bottom", fontsize=7, color="#555555")
    axa.text(np.mean(don_band), 0.035, "read", ha="center", va="bottom", fontsize=7, color="#555555")
    axa.axhline(1, color="#BDBDBD", lw=0.8, zorder=1)
    for mdl in ["llama-3.1-8b", "deepseek-7b", "qwen3-8b", "olmo-2-7b"]:
        d = first[first.model == mdl].sort_values("depth")
        axa.plot(d.depth, d.ratio_median, color=MODEL_COL[mdl], lw=1.4, zorder=3)
    axa.set_yscale("log"); axa.set_ylim(0.03, 600); axa.set_xlim(0, 1.0)
    log_ticks(axa.yaxis, [0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    axa.set_xticks([0, 0.5, 1])
    axa.set_xlabel("Relative depth"); axa.set_ylabel("First-token norm ratio")
    for mdl, (x, yv, lab) in {"llama-3.1-8b": (0.22, 330, "Llama-3.1 (start token)"), "qwen3-8b": (0.55, 105, "Qwen3"),
                              "deepseek-7b": (0.45, 6.0, "DeepSeek"), "olmo-2-7b": (0.68, 0.45, "OLMo-2")}.items():
        axa.text(x, yv, lab, color=MODEL_COL[mdl], fontsize=7, ha="left", va="center")
    letter(axa, "a", dx=-0.26)

    for ms in ["M2", "M3"]:
        d = infl[infl.milestone == ms]
        axb.scatter(d.recipient_inflation, d.test_gain_own_cells, s=18, facecolor=DARK if ms == "M3" else "white",
                    edgecolor=DARK, lw=0.9, zorder=3)
    axb.axhline(0, color="#BDBDBD", lw=0.8, zorder=0)
    axb.set_xscale("log"); axb.set_xlim(0.8, 30)
    log_ticks(axb.xaxis, [1, 3, 10, 30], ["1", "3", "10", "30"])
    axb.set_ylim(-4, 35)
    axb.set_xlabel("Recipient's key inflation"); axb.set_ylabel("Gain, A minus F (points)")
    axb.text(0.03, 0.97, f"ρ = {num(rho_r)} (recipient)\nρ = {num(rho_d)} (donor)", transform=axb.transAxes, ha="left",
             va="top", fontsize=7)
    letter(axb, "b", dx=-0.30)

    xpos = {"donor": [0, 1.25, 2.5], "recipient": [4.0, 5.25, 6.5]}
    for s, sel in [("donor", "donor only"), ("recipient", "recipient only")]:
        d = infl[infl.side == sel]
        cols3 = [f"{s}_inflation", f"{s}_inflation_at_F_cell", f"{s}_min_useful"]
        for _, r in d.iterrows():
            ys = [r[c] for c in cols3]
            axc.plot(xpos[s], ys, color="#9E9E9E", lw=0.7, zorder=2)
            axc.scatter(xpos[s], ys, s=11, facecolor=DARK if r.milestone == "M3" else "white", edgecolor=DARK, lw=0.8, zorder=3)
        axc.plot(xpos[s], [d[c].median() for c in cols3], color="black", lw=2.0, zorder=4)
    axc.set_yscale("log"); axc.set_ylim(0.8, 45)
    log_ticks(axc.yaxis, [1, 3, 10, 30], ["1", "3", "10", "30"])
    axc.set_xticks(xpos["donor"] + xpos["recipient"])
    axc.set_xticklabels(["A's\ncell", "F's\ncell", "least\nuseful"] * 2, fontsize=7)
    axc.tick_params(axis="x", length=0); axc.set_xlim(-0.6, 7.1)
    axc.text(1.25, 42, "donor side", ha="center", va="top", fontsize=7)
    axc.text(5.25, 42, "recipient side", ha="center", va="top", fontsize=7)
    axc.set_ylabel("Key inflation")
    letter(axc, "c", dx=-0.22)

    h1 = axb.scatter([], [], s=18, facecolor=DARK, edgecolor=DARK, lw=0.9, label="Milestone 3")
    h2 = axb.scatter([], [], s=18, facecolor="white", edgecolor=DARK, lw=0.9, label="Milestone 2")
    fig.legend(handles=[h1, h2], loc="upper right", bbox_to_anchor=(0.985, 1.0), ncol=2, handletextpad=0.1,
               columnspacing=1.0, borderaxespad=0.0)
    fig.savefig(out)
    plt.close(fig)


FIGURES = {"fig1_mirror": fig_mirror, "fig_peaks": fig_peaks, "fig_rho": fig_rho, "fig_floor": fig_floor,
           "fig_template_layers": fig_template_layers, "fig_answer": fig_answer, "fig_firsttoken": fig_firsttoken}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--data", type=Path, default=root / "paper" / "data")
    ap.add_argument("--out", type=Path, default=root / "paper" / "figures")
    ap.add_argument("--fmt", choices=["pdf", "png"], default="pdf")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    for name, fn in FIGURES.items():
        fn(a.data, a.out / f"{name}.{a.fmt}")
        print(f"wrote {a.out / (name + '.' + a.fmt)}")


if __name__ == "__main__":
    main()
