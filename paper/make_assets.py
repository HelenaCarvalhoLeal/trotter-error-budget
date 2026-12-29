"""Build every figure, table and number of the paper from the experiment CSVs.

Run from anywhere:  python paper/make_assets.py

Inputs : quantum-compiler/results/*.csv (written by `python -m experiments.*`)
Outputs: paper/numbers.tex (macros used in the text), paper/figures/*.pdf, paper/tables/baselines.tex

The text never contains a hand-typed result: it uses the macros of numbers.tex.
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "quantum-compiler" / "results"
BOUND_FLOOR = 1e-12
C1, C2, GREY = "#257de0", "#f47230", "#666666"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.3})

macros: dict[str, str] = {}
TOOL_MACRO = {"qiskit_O1": "QiskitOne", "qiskit_O2": "QiskitTwo", "qiskit_O3": "QiskitThree",
              "tket_light": "TketLight", "tket_full": "TketFull"}


def put(name: str, value, fmt: str = "{}") -> None:
    macros[name] = fmt.format(value)


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


def load() -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(RESULTS / f"{name}.csv") for name in
            ("bound_tightness", "chain_structure", "chain_observables", "chain_epsilon", "baseline_comparison")}


def tightness_numbers(bt: pd.DataFrame) -> None:
    bt = bt[bt.bound_operator > BOUND_FLOOR].copy()
    bt["worst"] = bt.worst_state / bt.bound_operator
    bt["thermal"] = bt.measured_thermal / bt.bound_operator
    bt["commutator"] = bt.eps_operator / bt.eps_analytic
    bt["frob"] = bt.eps_operator / bt.eps_frobenius
    put("TightRows", len(pd.read_csv(RESULTS / "bound_tightness.csv")))
    for key in ("worst", "thermal"):
        meds = bt.groupby(["order", "observable"])[key].median()
        put(f"Holder{key.capitalize()}Lo", f"{meds.min():.2f}")
        put(f"Holder{key.capitalize()}Hi", f"{meds.max():.2f}")
    put("HolderWorstMax", f"{bt.worst.max():.3f}")
    put("CommutatorMedFirst", f"{bt[bt.order == '1st'].commutator.median():.2f}")
    put("CommutatorMedSecond", f"{bt[bt.order == '2nd'].commutator.median():.2f}")
    put("CommutatorMax", f"{bt.commutator.max():.2f}")
    put("FrobRatio", f"{bt.frob.median():.3f}")
    put("FrobRatioSpread", f"{bt.frob.max() - bt.frob.min():.1e}")
    tot = (bt.measured_thermal / bt.bound_analytic).groupby([bt.order, bt.observable]).median()
    put("TotalThermalLo", f"{tot.min():.2f}")
    put("TotalThermalHi", f"{tot.max():.2f}")
    put("TightTimes", ", ".join(f"{t:g}" for t in sorted(bt.time.unique())))


def chain_numbers(cs: pd.DataFrame, co: pd.DataFrame, ce: pd.DataFrame) -> None:
    put("StructRows", len(cs))
    put("StructMatched", int(cs.matches_prediction.sum()))
    put("StructMaxRandom", f"{cs.random_state_error.max():.1e}")
    put("StructMaxDense", f"{cs.dense_phase_aligned_error.max():.1e}")
    put("FirstOrderMaxGain", f"{cs[cs.order == 1].cost_reduction_pct.max():.1f}")
    ref = cs[(cs.periodic == False) & (cs.bond_order == "sequential") & (cs.order == 2) & (cs.steps == 32)]
    n_min, n_max = int(ref.num_spins.min()), int(ref.num_spins.max())
    put("NMin", n_min)
    put("NMax", n_max)
    put("GainSmallN", f"{ref[ref.num_spins == n_min].cost_reduction_pct.iloc[0]:.1f}")
    put("GainLargeN", f"{ref[ref.num_spins == n_max].cost_reduction_pct.iloc[0]:.1f}")
    eo = cs[(cs.periodic == False) & (cs.bond_order == "even_odd") & (cs.order == 2) & (cs.steps == 32)
            & (cs.num_spins >= 3)]
    put("EvenOddDepth", int(eo.depth_after.iloc[0]))
    put("EvenOddDepthConstant", "yes" if eo.depth_after.nunique() == 1 else "no")
    sq = cs[(cs.periodic == False) & (cs.bond_order == "sequential") & (cs.order == 2) & (cs.steps == 32)
            & (cs.num_spins >= 3)]
    put("SeqDepthLo", int(sq.depth_after.min()))
    put("SeqDepthHi", int(sq.depth_after.max()))
    for label, n in (("Small", n_min), ("Large", n_max)):
        r = co[(co.order == 1) & (co.state == "all_up") & (co.num_spins == n) & (co.bound_analytic > BOUND_FLOOR)]
        put(f"ObsRatioMax{label}", f"{r.ratio_to_bound.max():.2f}")
    put("ObsViolations", int((co.trotter_error > co.bound_analytic * (1 + 1e-9) + 1e-13).sum()))
    put("ObsRows", len(co))
    put("EpsRatioMaxN", int(ce.num_spins.max()))
    for order, name in ((1, "First"), (2, "Second")):
        lo = ce[(ce.order == order) & (ce.num_spins == ce.num_spins.min())].ratio.median()
        hi = ce[(ce.order == order) & (ce.num_spins == ce.num_spins.max())].ratio.median()
        put(f"EpsMed{name}Small", f"{lo:.2f}")
        put(f"EpsMed{name}Large", f"{hi:.2f}")


def quench_numbers() -> None:
    q = pd.read_csv(RESULTS / "quench_observables.csv")
    lin = q[q.observable.isin(["energy", "magnetization_x", "zz_correlation"])]
    put("QuenchRows", len(q))
    put("QuenchAllWithin", "all" if q.within_bound.all() else "not all")
    put("QuenchLinearRows", len(lin))
    put("QuenchCompMax", f"{lin.compilation_error.max():.1e}")
    put("QuenchTrotterMin", f"{lin.trotter_error.min():.1e}")
    put("QuenchTrotterMax", f"{lin.trotter_error.max():.2f}")
    put("QuenchUnitaryMax", f"{q.unitary_phase_aligned_error.max():.1e}")


def sweep_numbers(sw: pd.DataFrame) -> None:
    put("SweepRows", len(sw))
    put("SweepViolations", int((sw.trotter_error > sw.bound_analytic * (1 + 1e-9) + 1e-13).sum()))
    put("SweepStructMatched", int((sw.gates_after == sw.predicted_gates_after).sum()))
    put("SweepMaxAgreement", f"{sw.random_state_error.max():.1e}")
    put("SweepCompMax", f"{sw.compilation_error.max():.1e}")
    put("SweepHMin", f"{sw.h.min():g}")
    put("SweepHMax", f"{sw.h.max():g}")
    put("SweepTMin", f"{sw.t.min():g}")
    put("SweepTMax", f"{sw.t.max():g}")
    put("SweepNMin", int(sw.num_spins.min()))
    put("SweepNMax", int(sw.num_spins.max()))
    use = sw[sw.bound_analytic > BOUND_FLOOR]
    put("SweepMaxRatio", f"{use.ratio_to_bound.max():.2f}")
    for order, name in ((1, "First"), (2, "Second")):
        sub = use[use.order == order]
        put(f"SweepMed{name}", f"{sub.ratio_to_bound.median():.3f}")
        put(f"SweepMax{name}", f"{sub.ratio_to_bound.max():.2f}")
    ht = use.assign(ht=use.h * use.t)
    lo, hi = ht.ht.min(), ht.ht.max()
    put("SweepHtMin", f"{lo:g}")
    put("SweepHtMax", f"{hi:g}")
    put("SweepRatioSmallHt", f"{ht[ht.ht == lo].ratio_to_bound.median():.3f}")
    put("SweepRatioLargeHt", f"{ht[ht.ht == hi].ratio_to_bound.median():.3f}")


def figure_sweep(sw: pd.DataFrame, path: Path) -> None:
    use = sw[(sw.bound_analytic > BOUND_FLOOR) & (sw.state == "all_up")].copy()
    use["ht"] = use.h * use.t
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    for order, color, label in ((1, C1, "1st order"), (2, C2, "2nd order")):
        sub = use[use.order == order]
        ax.scatter(sub.ht, sub.ratio_to_bound, s=3, alpha=0.25, color=color, linewidths=0)
        med = sub.groupby("ht").ratio_to_bound.median()
        ax.plot(med.index, med.values, "o-", ms=3, color=color, label=f"{label}, median")
    ax.set_xscale("log")
    ax.set_xticks([0.125, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.125", "0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlabel("$h\\,t$")
    ax.set_ylabel("error / analytic budget")
    ax.set_title("Chains, $|0\\ldots0\\rangle$, all $N$, $h$, $t$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def approx_numbers(ap: pd.DataFrame) -> None:
    put("ApproxRows", len(ap))
    put("ApproxViolations", int(((ap.measured_error > ap.budget * (1 + 1e-9) + 1e-13)
                                 | (ap.worst_state_error > ap.budget * (1 + 1e-9) + 1e-13)).sum()))
    q = ap.drop_duplicates(["num_spins", "order", "steps", "mode", "bits"])
    put("ApproxBitsMin", int(ap.bits.min()))
    put("ApproxBitsMax", int(ap.bits.max()))
    put("ApproxQuantRatioMax", f"{(q.eps_comp_true / q.eps_comp_analytic).max():.2f}")
    put("ApproxQuantRatioMed", f"{(q.eps_comp_true / q.eps_comp_analytic).median():.2f}")
    raw = q[q["mode"] == "raw"].set_index(["num_spins", "order", "steps", "bits"])
    cmp_ = q[q["mode"] == "compiled"].set_index(["num_spins", "order", "steps", "bits"])
    g = (cmp_.rotations / raw.rotations).groupby(level=["order"]).median()
    put("ApproxRotRatioSecond", f"{g.loc[2]:.2f}")
    put("ApproxRotRatioFirst", f"{g.loc[1]:.2f}")
    for steps in (4, 16, 64):
        sub = q[(q.num_spins == 4) & (q.order == 1) & (q["mode"] == "raw") & (q.steps == steps)].sort_values("bits")
        hit = sub[sub.eps_comp_analytic <= sub.eps_trotter_analytic]
        put(f"CrossFirst{['Four','Sixteen','SixtyFour'][(4,16,64).index(steps)]}", int(hit.bits.iloc[0]))
        sub = q[(q.num_spins == 4) & (q.order == 2) & (q["mode"] == "raw") & (q.steps == steps)].sort_values("bits")
        hit = sub[sub.eps_comp_analytic <= sub.eps_trotter_analytic]
        put(f"CrossSecond{['Four','Sixteen','SixtyFour'][(4,16,64).index(steps)]}", int(hit.bits.iloc[0]))


def table_bits(ap: pd.DataFrame, path: Path) -> None:
    """Bits prescribed by the budget against bits needed (worst state), m_x, N = 4, raw."""
    sub = ap[(ap.observable == "magnetization_x") & (ap.num_spins == 4) & (ap["mode"] == "raw")
             & (ap.state == "all_up")]
    lines = [r"\begin{tabular}{@{}l r r r r r@{}}", r"\toprule",
             r"Order & $n$ & $\delta$ & rule & needed (worst) & needed ($|0\ldots0\rangle$)\\", r"\midrule"]
    for order in (1, 2):
        for steps in (16, 64):
            s = sub[(sub.order == order) & (sub.steps == steps)].sort_values("bits")
            g = int(s.rotations.iloc[0])
            eps_t = float(s.eps_trotter_analytic.iloc[0])
            for delta in (0.1, 0.01):
                if eps_t > delta / 4:
                    rule = "n/a"  # Trotter term alone exceeds delta/4: the rule cannot be met by more bits
                else:
                    rule = str(int(np.ceil(np.log2(2 * np.pi * g / delta))))
                cells = []
                for col in ("worst_state_error", "measured_error"):
                    ok = s[col].values <= delta
                    cells.append(next((str(int(b)) for i, b in enumerate(s.bits.values) if ok[i:].all()), r"$>24$"))
                lines.append(rf"{order} & {steps} & {delta:g} & {rule} & {cells[0]} & {cells[1]}\\")
        if order == 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def figure_approx(ap: pd.DataFrame, path: Path) -> None:
    sub = ap[(ap.observable == "magnetization_x") & (ap.num_spins == 4) & (ap.order == 2)
             & (ap.steps == 16) & (ap["mode"] == "raw") & (ap.state == "all_up")].sort_values("bits")
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    ax.semilogy(sub.bits, sub.budget, "--", color=C1, label="budget $2\\|O\\|(\\varepsilon_T+\\varepsilon_c)$")
    ax.semilogy(sub.bits, sub.worst_state_error, "-.", color=C2, label="worst-state error")
    ax.semilogy(sub.bits, sub.measured_error, "o-", ms=3, color=C2, label="error, $|0\\ldots0\\rangle$")
    floor = float(2 * sub.operator_norm.iloc[0] * sub.eps_trotter_analytic.iloc[0])
    ax.axhline(floor, color=GREY, lw=0.8)
    ax.text(sub.bits.min(), floor * 1.3, "Trotter-only budget", color=GREY, fontsize=6, va="bottom")
    ax.set_xlabel("bits per rotation angle")
    ax.set_ylabel("$|\\langle m_x\\rangle_W-\\langle m_x\\rangle_U|$")
    ax.set_title("$N=4$, 2nd order, $n=16$")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def baseline_numbers(bc: pd.DataFrame) -> pd.DataFrame:
    put("BaseRows", len(bc))
    put("BasePerTool", len(bc) // bc.tool.nunique())
    put("BaseMaxRandom", f"{bc.random_state_error.max():.0e}")
    put("BaseMaxDense", f"{bc.dense_phase_aligned_error.max():.0e}")
    tools = ["ours", "qiskit_O1", "qiskit_O2", "qiskit_O3", "tket_light", "tket_full"]
    wide = {m: bc.pivot_table(index=["num_spins", "periodic", "order", "steps"], columns="tool", values=m)
            for m in ("gates_after", "cx_after", "depth_after", "cost_after")}
    big = wide["gates_after"].index.get_level_values("num_spins") >= 3
    put("BaseCircuitsLarge", int(big.sum()))
    for tool in tools[1:]:
        same = ((wide["gates_after"][tool][big] == wide["gates_after"]["ours"][big])
                & (wide["cx_after"][tool][big] == wide["cx_after"]["ours"][big])).sum()
        put(f"Parity{TOOL_MACRO[tool]}", int(same))
    for tool in ("tket_light", "tket_full"):
        worse = int((bc[bc.tool == tool].cost_after > bc[bc.tool == tool].cost_before).sum())
        put(f"Worse{TOOL_MACRO[tool]}", worse)
    small = bc[(bc.num_spins == 2) & (bc.periodic == False) & (bc.order == 1) & (bc.steps == 32)].set_index("tool")
    put("TwoGatesBefore", int(small.loc["ours", "gates_before"]))
    put("TwoCxBefore", int(small.loc["ours", "cx_before"]))
    put("TwoGatesResynth", int(small.loc["qiskit_O3", "gates_after"]))
    put("TwoCxResynth", int(small.loc["qiskit_O3", "cx_after"]))
    put("TwoDepthResynth", int(small.loc["qiskit_O3", "depth_after"]))
    n2 = bc[bc.num_spins == 2].pivot_table(index=["periodic", "order", "steps"], columns="tool", values="cx_after")
    put("TwoResynthWins", int((n2["qiskit_O3"] < n2["ours"]).sum()))
    put("TwoCircuits", len(n2))
    return bc


def table_baselines(bc: pd.DataFrame, path: Path) -> None:
    names = {"ours": "Ours", "qiskit_O1": "Qiskit O1", "qiskit_O3": "Qiskit O3",
             "tket_light": "tket light", "tket_full": "tket full"}
    lines = [r"\begin{tabular}{@{}l rrr rrr@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{$N=2$} & \multicolumn{3}{c}{$N=12$}\\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             r"Tool & gates & CX & depth & gates & CX & depth\\", r"\midrule"]
    first = bc[(bc.periodic == False) & (bc.order == 2) & (bc.steps == 32)]
    cells = []
    for tool, label in names.items():
        row = [label]
        for n in (2, 12):
            r = first[(first.tool == tool) & (first.num_spins == n)].iloc[0]
            row += [str(int(r.gates_after)), str(int(r.cx_after)), str(int(r.depth_after))]
        cells.append(" & ".join(row) + r"\\")
    before = first[(first.tool == "ours")]
    row = ["Input"]
    for n in (2, 12):
        r = before[before.num_spins == n].iloc[0]
        row += [str(int(r.gates_before)), str(int(r.cx_before)), str(int(r.depth_before))]
    lines += [" & ".join(row) + r"\\", r"\midrule"] + cells + [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def table_sizing(bt: pd.DataFrame, path: Path) -> None:
    """Steps prescribed by the sizing rule against steps actually needed (m_x, h = 0.5, t = 2)."""
    sub = bt[(bt.observable == "magnetization_x") & (bt.h == 0.5) & (bt.time == 2.0)]
    norm = float(sub.operator_norm.iloc[0])
    lines = [r"\begin{tabular}{@{}l r r r r r r@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{steps $n$} & \multicolumn{2}{c}{gates after compiling}\\",
             r"\cmidrule(lr){3-5}\cmidrule(l){6-7}",
             r"Order & $\delta$ & rule & thermal & worst & rule & worst\\", r"\midrule"]
    for order, label in (("1st", "1st"), ("2nd", "2nd")):
        s = sub[sub.order == order].sort_values("steps")
        if order == "1st":
            c = float((s.eps_analytic * s.steps).iloc[0])  # eps = c / n
        else:
            c = float((s.eps_analytic * s.steps**2).iloc[0])  # eps = c / n^2
        for delta in (0.1, 0.03, 0.01):
            if order == "1st":
                rule = int(np.ceil(4 * norm * c / delta))
            else:
                rule = int(np.ceil(np.sqrt(4 * norm * c / delta)))
            cells = []
            for col in ("measured_thermal", "worst_state"):
                ok = s[col].values <= delta
                needed = next((int(n) for i, n in enumerate(s.steps.values) if ok[i:].all()), None)
                cells.append(str(needed) if needed else r"$>64$")
            def gates(n: int) -> str:  # two spins: 5n gates, or 5n + 2 once the half steps are merged
                return str(5 * n if order == "1st" else 5 * n + 2)

            g_worst = gates(int(cells[1])) if cells[1].isdigit() else "$>" + gates(64) + "$"
            lines.append(rf"{label} & {delta:g} & {rule} & {cells[0]} & {cells[1]} & {gates(rule)} & {g_worst}\\")
        if order == "1st":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def figure_tightness(bt: pd.DataFrame, co: pd.DataFrame, path: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    sub = bt[(bt.observable == "magnetization_x") & (bt.h == 0.5) & (bt.time == 2.0)]
    for order, color in (("1st", C1), ("2nd", C2)):
        s = sub[sub.order == order].sort_values("steps")
        a.loglog(s.steps, s.bound_analytic, "--", color=color, label=f"{order}: analytic bound")
        a.loglog(s.steps, s.worst_state, "-.", color=color, label=f"{order}: worst state")
        a.loglog(s.steps, s.measured_thermal.clip(lower=1e-17), "o-", ms=3, color=color, label=f"{order}: thermal state")
    a.set_xlabel("Trotter steps $n$")
    a.set_ylabel(r"$|\langle m_x\rangle_{\mathrm{Trotter}}-\langle m_x\rangle_{\mathrm{exact}}|$")
    a.set_title(r"(a) Two spins, $h=0.5$, $t=2$")
    a.legend(frameon=False, ncol=1, fontsize=6)
    d = co[(co.state == "all_up") & (co.periodic == False) & (co.observable == "magnetization_x")
           & (co.bound_analytic > BOUND_FLOOR)]
    for order, color in ((1, C1), (2, C2)):
        s = d[d.order == order].groupby("num_spins").ratio_to_bound.max()
        b.plot(s.index, s.values, "o-", ms=3, color=color, label=f"{'1st' if order == 1 else '2nd'} order (max over $n$)")
    b.axhline(1.0, color=GREY, lw=0.8)
    b.text(s.index[0], 1.02, "bound", color=GREY, fontsize=6, va="bottom")
    b.set_ylim(0, 1.15)
    b.set_xlabel("Spins $N$")
    b.set_ylabel("measured error / analytic bound")
    b.set_title(r"(b) Open chain, $|0\ldots0\rangle$, $m_x$, $t=1$")
    b.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_gain(cs: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for order, color in ((1, C1), (2, C2)):
        s = cs[(cs.periodic == False) & (cs.bond_order == "sequential") & (cs.order == order)
               & (cs.steps == 32)].sort_values("num_spins")
        ax.plot(s.num_spins, s.cost_reduction_pct, "o-", ms=3, color=color,
                label=f"{'1st' if order == 1 else '2nd'} order")
    ax.set_xlabel("Spins $N$")
    ax.set_ylabel("cost reduction (\\%)")
    ax.set_title("Compiler gain, open chain, $n=32$")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def sci(value: str) -> str:
    """Turn 1.3e-05 into $1.3{\\times}10^{-5}$ for LaTeX."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)e([+-])(\d+)", value)
    if not match:
        return value
    mantissa, sign, exponent = match.groups()
    return rf"${mantissa}{{\times}}10^{{{'-' if sign == '-' else ''}{int(exponent)}}}$"


def write_numbers(path: Path) -> None:
    lines = ["% Generated by make_assets.py from quantum-compiler/results/*.csv. Do not edit."]
    lines += [rf"\newcommand{{\{k}}}{{{sci(v)}}}" for k, v in sorted(macros.items())]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    data = load()
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "tables").mkdir(exist_ok=True)
    tightness_numbers(data["bound_tightness"])
    chain_numbers(data["chain_structure"], data["chain_observables"], data["chain_epsilon"])
    quench_numbers()
    approx = pd.read_csv(RESULTS / "approximate_compilation.csv")
    approx_numbers(approx)
    table_bits(approx, ROOT / "tables" / "bits.tex")
    figure_approx(approx, ROOT / "figures" / "approx.pdf")
    sweep = pd.read_csv(RESULTS / "chain_sweep.csv")
    sweep_numbers(sweep)
    figure_sweep(sweep, ROOT / "figures" / "sweep.pdf")
    bc = baseline_numbers(data["baseline_comparison"])
    table_baselines(bc, ROOT / "tables" / "baselines.tex")
    table_sizing(data["bound_tightness"], ROOT / "tables" / "sizing.tex")
    figure_tightness(data["bound_tightness"], data["chain_observables"], ROOT / "figures" / "tightness.pdf")
    figure_gain(data["chain_structure"], ROOT / "figures" / "gain.pdf")
    write_numbers(ROOT / "numbers.tex")
    print(f"{len(macros)} macros written")


if __name__ == "__main__":
    main()
