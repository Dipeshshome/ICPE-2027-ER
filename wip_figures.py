#!/usr/bin/env python3
"""Figures of the six-page (Work In Progress) paper, drawn from the result files.

    python reproduce.py --outdir out
    python batch_sensitivity.py --outdir out
    python wip_figures.py --results out --outdir out

Writes fig_wip2_decomposition.pdf, fig_wip3_concurrency.pdf, fig_wip4_growth.pdf,
fig_wip5_uncertainty.pdf and fig_wip6_strategies.pdf. Figure 1 of the paper is
fig5_measurement.pdf from reproduce.py. Plain matplotlib, no other dependency.
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

BASE, MID, SMALL = 8, 7.5, 7
plt.rcParams.update({
    "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE,
    "legend.fontsize": MID, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.titleweight": "normal", "legend.frameon": False, "xtick.direction": "out",
    "ytick.direction": "out", "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "axes.linewidth": 0.8,
})
GREY = "0.35"
OPS = ["A", "B", "C", "D"]
OPLBL = {"A": "OP-A: dedicated,\nstate on accelerator", "B": "OP-B: shared,\nstate evicted",
         "C": "OP-C: shared,\nstate offloaded", "D": "OP-D: shared,\nstate retained"}
OPCOL = {"A": "#1f4e79", "B": "#d9822b", "C": "#7b6bb0", "D": "#3a9e8f"}
ORD = ["Single turn", "Chain of thought", "Extended thinking", "Self-consistency 8",
       "Multi-agent (2x3)", "ReAct loop (12)", "Reflexion (24)"]
COMP = [("E_decode", "Decode (C1)", "#1f4e79"),
        ("E_prefill", "Context re-ingestion (C2)", "#d9822b"),
        ("E_idle", "Reserved idle (C5)", "#f2c57c"),
        ("E_tool", "Tool execution (C4)", "#8c8c8c"),
        ("E_host", "Host overhead (B2)", "#9ecae1"),
        ("E_facility", "Facility (C7)", "#d6d6d6")]
DEC, AGENT = "#1f4e79", "#d9822b"


def fig_decomposition(res):
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.75), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    xmax = res.E_attempt.max() / 1e3 * 1.32
    for ax, op in zip(axes, OPS):
        s = res[res.op == op].set_index("pattern").loc[ORD]
        y = np.arange(len(ORD)); left = np.zeros(len(ORD))
        for col, lab, c in COMP:
            v = s[col].values / 1e3
            ax.barh(y, v, left=left, color=c, height=0.66, label=lab, lw=0)
            left += v
        for yi, (tot, x) in enumerate(zip(left, s.x_single.values)):
            if yi:
                ax.text(tot + xmax * 0.02, yi, f"{x:.0f}×", va="center",
                        fontsize=SMALL, color="0.2")
        ax.set_title(OPLBL[op], fontsize=SMALL + 0.5)
        ax.set_xlim(0, xmax); ax.invert_yaxis() if op == "A" else None
        ax.set_yticks(y); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("kJ per attempt" if op == "A" else "")
    axes[0].set_yticklabels(ORD)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.17),
               handlelength=1.0, columnspacing=1.0, handletextpad=0.4, fontsize=SMALL)
    return fig


def fig_concurrency(bs):
    fig, ax = plt.subplots(figsize=(3.4, 2.55))
    styles = {"constant (paper reference)": ("-", 1.7),
              "AG-05, full system": ((0, (4, 2)), 1.3),
              "ET-04, 512 context": ((0, (1, 1.5)), 1.3)}
    for sc, (ls, lw) in styles.items():
        s = bs[bs.scenario == sc].sort_values("B")
        ax.plot(s.B, s.decode_pct, color=DEC, ls=ls, lw=lw)
        ax.plot(s.B, s.agent_pct, color=AGENT, ls=ls, lw=lw)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16, 32, 64]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.0f}"))
    ax.axvline(16, color=GREY, lw=0.8, ls=(0, (3, 2)))
    ax.text(16 * 1.08, 69, "calibration\nbatch", fontsize=SMALL, color=GREY, va="top")
    ax.set_xlabel("Concurrent requests $B$")
    ax.set_ylabel("Share of trajectory energy (%)")
    ax.set_ylim(0, 70); ax.set_xlim(0.9, 70)
    ax.text(1.25, 69, "agent-specific (C2+C5)", color=AGENT, fontsize=SMALL, va="top")
    ax.text(48, 45, "decode", color=DEC, fontsize=SMALL, ha="center", va="bottom")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color="0.25", ls=ls, lw=lw) for ls, lw in styles.values()]
    ax.legend(hs, ["fixed", "3.2× at $B$=1", "6.31× at $B$=1"],
              title="Per-token energy relative to $B$=16:", title_fontsize=SMALL,
              loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, handlelength=1.8,
              columnspacing=0.9, handletextpad=0.4, fontsize=SMALL)
    ax.set_title("Agent sources lead only at low concurrency")
    return fig


def fig_growth(sc):
    fig, ax = plt.subplots(2, 1, figsize=(3.0, 3.4), sharex=True,
                           gridspec_kw={"height_ratios": [1.5, 1], "hspace": 0.12})
    for op in OPS:
        s = sc[sc.op == op]
        ax[0].plot(s.steps, s.E / 1e3, color=OPCOL[op], lw=1.5,
                   ls="-" if op != "D" else (0, (4, 2)))
        ax[1].plot(s.steps, 100 * s.prefill_share, color=OPCOL[op], lw=1.5,
                   ls="-" if op != "D" else (0, (4, 2)))
    a = sc[sc.op == "A"]; S0 = a.steps.iloc[0]; E0 = a.E.iloc[0] / 1e3
    ax[0].plot(a.steps, E0 * a.steps / S0, color=GREY, lw=0.9, ls=(0, (1, 1.5)))
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_ylabel("kJ per attempt")
    ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    eB = sc[(sc.op == "B") & (sc.steps == 40)].E.iloc[0] / 1e3
    eA = sc[(sc.op == "A") & (sc.steps == 40)].E.iloc[0] / 1e3
    ax[0].text(42, eB, "OP-B, evicted\nexponent 1.40", color=OPCOL["B"], fontsize=SMALL, va="center")
    ax[0].text(42, eA * 0.86, "OP-A, C, D\nexponent 1.06", color=OPCOL["A"], fontsize=SMALL, va="center")
    ax[0].text(2.2, E0 * 4.6, "linear", color=GREY, fontsize=SMALL)
    ax[0].set_title("A retained cache keeps growth near-linear")
    ax[1].set_ylabel("Prefill share (%)")
    ax[1].set_xlabel("Sequential model calls $S$")
    ax[1].xaxis.set_major_locator(FixedLocator([1, 2, 4, 10, 20, 40]))
    ax[1].xaxis.set_minor_locator(NullLocator())
    ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.0f}"))
    ax[1].set_ylim(0, 42)
    return fig


def fig_uncertainty(sens, gr):
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6),
                           gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.45})
    tt = sens.iloc[::-1].reset_index(drop=True); base = sens.base.iloc[0] / 1e3
    for i, row in tt.iterrows():
        c = "#b2182b" if "unanchored" in row.parameter else "#4c92c3"
        ax[0].barh(i, (row.high - row.low) / 1e3, left=row.low / 1e3, color=c, height=0.62)
    ax[0].axvline(base, color="0.25", lw=0.9)
    ax[0].set_yticks(range(len(tt))); ax[0].set_yticklabels(tt.parameter)
    ax[0].tick_params(axis="y", length=0)
    ax[0].set_xscale("log")
    ax[0].xaxis.set_major_locator(FixedLocator([10, 30, 100, 300]))
    ax[0].xaxis.set_minor_locator(NullLocator())
    ax[0].xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.0f}"))
    ax[0].set_xlabel("Energy per successful task (kJ)")
    ax[0].set_title("One at a time, over the declared ranges")
    g = gr[gr.op == "A"].pivot(index="pi", columns="t", values="margin")
    X, Y = np.meshgrid(g.columns.values, g.index.values)
    ax[1].contourf(X, Y, g.values, levels=[-1e4, 0, 1e4], colors=["#e8e8e8", "#f6d3a8"])
    ax[1].contour(X, Y, g.values, levels=[0], colors=AGENT, linewidths=1.2)
    ax[1].set_xscale("log")
    ax[1].xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10]))
    ax[1].xaxis.set_minor_locator(NullLocator())
    ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    ax[1].set_xlabel("Stall per step $t$ (s)"); ax[1].set_ylabel("Idle power $\\pi$ (W)")
    ax[1].plot([2.0], [271.0], marker="o", ms=4.5, mfc="white", mec=DEC, mew=1.3)
    ax[1].text(2.0 * 0.85, 271, "reference", fontsize=SMALL, color=DEC, va="center", ha="right")
    ax[1].text(6.5, 385, "agent sources\nlead decode", fontsize=SMALL, color="#8a4a0f",
               ha="center", va="top")
    ax[1].set_title("Where the ordering flips (OP-A, $B$=16)")
    return fig


def fig_strategies(strat, bed, null, delivered):
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.7),
                           gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.75})
    ys = np.arange(len(strat))
    cols = ["#9ecae1" if inc else "#d6d6d6" for inc in strat.in_cumulative]
    ax[0].barh(ys, strat.saving_alone_pct, color=cols, height=0.6, label="applied alone")
    cu = strat.saving_cumulative_pct
    ax[0].plot(cu[cu.notna()], ys[cu.notna().values], color=DEC, marker="o", ms=3.2,
               lw=1.3, label="cumulative, in order")
    ax[0].axvline(null, color="#b2182b", lw=0.9, ls=(0, (3, 2)))
    ax[0].set_yticks(ys); ax[0].set_yticklabels(strat.strategy)
    ax[0].tick_params(axis="y", length=0); ax[0].invert_yaxis()
    ax[0].set_xlim(-62, 100); ax[0].axvline(0, color="0.6", lw=0.6)
    for i, v in enumerate(strat.saving_alone_pct):
        ax[0].text(-61, i, f"{v:+.0f}%", fontsize=SMALL, color="0.25", va="center", ha="left")
    ax[0].text(null + 1.5, -0.6, f"independent\nnull {null:.0f}%", fontsize=SMALL,
               color="#b2182b", va="top")
    ax[0].set_xlabel("Reduction in energy per attempt (%)")
    ax[0].set_title(f"Seven strategies deliver {delivered:.0f}%, not {null:.0f}%")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=1.3, fontsize=SMALL)
    bb = bed[bed.op == "A"].set_index("pattern").loc[[p for p in ORD if p != "Single turn"]]
    yb = np.arange(len(bb))
    ax[1].barh(yb, bb.k_x, color="#4c92c3", height=0.6)
    ax[1].set_yticks(yb); ax[1].set_yticklabels(bb.index)
    ax[1].tick_params(axis="y", length=0); ax[1].invert_yaxis(); ax[1].set_xscale("log")
    ax[1].xaxis.set_major_locator(FixedLocator([1, 3, 10, 30]))
    ax[1].xaxis.set_minor_locator(NullLocator())
    ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.0f}"))
    for i, v in enumerate(bb.k_x):
        ax[1].text(v * 1.08, i, f"{v:.0f}×", va="center", fontsize=SMALL, color="0.2")
    ax[1].set_xlim(1, 70)
    ax[1].set_xlabel("Success gain needed to break even (×)")
    ax[1].set_title("Gain in success each pattern needs")
    return fig


def make_all(results, outdir):
    rd = lambda f: pd.read_csv(os.path.join(results, f))
    strat = rd("results_strategies.csv")
    sum_alone = strat[strat.in_cumulative].saving_alone_pct
    null = 100 * (1 - np.prod(1 - sum_alone / 100))
    delivered = strat.saving_cumulative_pct.dropna().iloc[-1]
    figs = {
        "fig_wip2_decomposition": fig_decomposition(rd("results_patterns.csv")),
        "fig_wip3_concurrency": fig_concurrency(rd("results_batch_sensitivity.csv")),
        "fig_wip4_growth": fig_growth(rd("results_scaling.csv")),
        "fig_wip5_uncertainty": fig_uncertainty(rd("results_sensitivity.csv"), rd("results_contour.csv")),
        "fig_wip6_strategies": fig_strategies(strat, rd("results_breakeven.csv"), null, delivered),
    }
    os.makedirs(outdir, exist_ok=True)
    for name, fig in figs.items():
        fig.savefig(os.path.join(outdir, name + ".pdf"))
    return figs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="."); ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    for f in make_all(a.results, a.outdir).values():
        plt.close(f)
