"""Helpers for the study "SWAP or shuttle? Noise-aware routing on neutral-atom quantum processors".

NOTICE: this module was generated with AI assistance (Claude, Anthropic) and reviewed by the
group. Its use is documented in the "AI usage" section of the notebook.

Contents
    BASE_ARCH, make_arch      baseline neutral-atom architecture (MQT QMAP JSON format)
    circuit                   benchmark circuits from MQT Bench, decomposed with Qiskit
    run, sweep                compile with the MQT QMAP hybrid mapper and collect metrics
    error_budget, crossover   analysis helpers
    draw_*, plot_*, *_table   figures and tables used in the notebook
"""
import copy, ctypes, itertools, json, logging, os, re, sys, tempfile, time
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch
from qiskit import transpile
from mqt.bench import BenchmarkLevel, get_benchmark
from mqt.core import load
from mqt.qmap.hybrid_mapper import (HybridNAMapper, InitialCircuitMapping,
                                    MapperParameters, NeutralAtomHybridArchitecture)

# ----------------------------------------------------------------------------------------------
# Visual style: palette and typeface of the TFM report (Palatino; teal = qubits,
# warm accent = cost, grey = context)
# ----------------------------------------------------------------------------------------------
BLUE, TEAL, PURPLE, ACCENT = "#285AAF", "#148C78", "#7846A0", "#C8500A"
INK, INK2, GREY, LIGHT = "#1A1A1A", "#5F5F5F", "#A6A6A6", "#E6E6E6"
COLORS = {"SWAP": BLUE, "MOVE": ACCENT, "Hybrid": PURPLE}
MARKERS = {"QFT": "o", "QAOA": "s", "Grover (native)": "^", "Grover (CZ only)": "v"}

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for _f in (Path(__file__).parent / "fonts").glob("*.otf"):  # bundled TeX Gyre Pagella (Palatino clone)
    font_manager.fontManager.addfont(str(_f))
_fonts = {f.name for f in font_manager.fontManager.ttflist}
SERIF = next((f for f in ("TeX Gyre Pagella", "P052", "Palatino Linotype", "Palatino", "URW Palladio L")
              if f in _fonts), "DejaVu Serif")
plt.rcParams.update({
    "font.family": "serif", "font.serif": [SERIF], "mathtext.fontset": "custom",
    "mathtext.rm": SERIF, "mathtext.it": f"{SERIF}:italic", "mathtext.bf": f"{SERIF}:bold",
    "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "legend.fontsize": 9,
    "figure.dpi": 110, "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GREY, "axes.linewidth": 0.8, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": LIGHT, "grid.linewidth": 0.7,
    "lines.linewidth": 1.8, "lines.markersize": 5, "legend.frameon": False,
})
pd.set_option("display.precision", 3)

# ----------------------------------------------------------------------------------------------
# Baseline architecture (MQT QMAP JSON format). Times in µs. CZ fidelity as in [2];
# multi-qubit and transport values are assumptions and are swept in the experiments.
# ----------------------------------------------------------------------------------------------
BASE_ARCH = {
    "name": "rubidium_base",
    "properties": {"nRows": 6, "nColumns": 6, "nAods": 2, "nAodCoordinates": 2,
                   "interQubitDistance": 3, "minimalAodDistance": 0.1,
                   "interactionRadius": 1.5, "blockingFactor": 1},
    "parameters": {
        "nQubits": 16,  # overwritten: loaded atoms = circuit qubits
        "gateTimes": {"none": 0.5, "h": 0.5, "x": 0.5, "z": 0.5, "rx": 0.5, "rz": 0.5,
                      "cz": 0.2, "ccz": 0.4, "cccz": 0.6, "ccccz": 0.8},
        "gateAverageFidelities": {"none": 0.999, "h": 0.999, "x": 0.999, "z": 0.999, "rx": 0.999, "rz": 0.999,
                                  "cz": 0.995, "ccz": 0.98, "cccz": 0.97, "ccccz": 0.96},
        "decoherenceTimes": {"t1": 1e8, "t2": 1.5e6},
        "shuttlingTimes": {"move": 0.55, "aod_move": 0.55, "aod_activate": 20, "aod_deactivate": 20},
        "shuttlingAverageFidelities": {"move": 1, "aod_move": 0.9999, "aod_activate": 0.999, "aod_deactivate": 0.999},
    },
}
STRATEGIES = {"SWAP": (1, 0), "MOVE": (0, 1), "Hybrid": (1, 1)}  # (gate_weight, shuttling_weight)
BASIS = ["rx", "rz", "h", "x", "cz"]


_libc = ctypes.CDLL(None)


@contextmanager
def quiet():
    """Silence the C++ warnings printed by MQT QMAP (they bypass Python's stdout)."""
    sys.stdout.flush(); sys.stderr.flush()
    saved, null = (os.dup(1), os.dup(2)), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1); os.dup2(null, 2)
    try:
        yield
    finally:
        _libc.fflush(None)  # flush C/C++ buffers while output is still redirected
        os.dup2(saved[0], 1); os.dup2(saved[1], 2)
        for fd in (*saved, null):
            os.close(fd)


def make_arch(n_atoms, f_cz=None, f_pick=None, t2=None, r_int=None, f_mcz=None):
    """Baseline architecture with `n_atoms` loaded atoms and optional parameter overrides.
    f_mcz sets the same fidelity for every native multi-qubit gate (CCZ, C3Z, C4Z)."""
    cfg = copy.deepcopy(BASE_ARCH)
    p = cfg["parameters"]
    p["nQubits"] = n_atoms
    if f_cz is not None:
        p["gateAverageFidelities"]["cz"] = f_cz
    if f_mcz is not None:
        p["gateAverageFidelities"].update(ccz=f_mcz, cccz=f_mcz, ccccz=f_mcz)
    if f_pick is not None:
        p["shuttlingAverageFidelities"].update(aod_activate=f_pick, aod_deactivate=f_pick)
    if t2 is not None:
        p["decoherenceTimes"]["t2"] = t2
    if r_int is not None:
        cfg["properties"]["interactionRadius"] = r_int
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:  # QMAP reads files only
        json.dump(cfg, f)
    try:
        return NeutralAtomHybridArchitecture(f.name)
    finally:
        os.unlink(f.name)


@lru_cache(maxsize=None)
def circuit(name, n, seed=None):
    """Benchmark from MQT Bench. Decomposed to the native gate set, except Grover (native),
    whose multi-controlled gates QMAP executes as native C^kZ."""
    if name == "Grover (native)":
        return get_benchmark("grover", level=BenchmarkLevel.ALG, circuit_size=n)
    bench = {"QFT": "qft", "QAOA": "qaoa", "Grover (CZ only)": "grover"}[name]
    kw = {"seed": seed} if seed is not None else {}  # QAOA: seed of the random graph
    qc = get_benchmark(bench, level=BenchmarkLevel.ALG, circuit_size=n, **kw)
    return transpile(qc, basis_gates=BASIS, optimization_level=2, seed_transpiler=1)


@lru_cache(maxsize=None)
def n_multiqubit(name, n, seed=None):
    """Number of gates acting on 3 or more qubits in the circuit given to QMAP (native C^kZ)."""
    qc = circuit(name, n, seed)
    return sum(1 for i in qc.decompose().data if i.operation.num_qubits >= 3) if name == "Grover (native)" else 0


BUDGET = ["Circuit entangling gates", "Single-qubit gates", "Routing gates (SWAP/BRIDGE)",
          "Atom transport", "Idle decoherence"]


def error_budget(aod_qasm, cz_in, res, arch):
    """Split -ln(ESP) into its sources (exact: the ESP is a product of factors)."""
    F = BASE_ARCH["parameters"]["gateAverageFidelities"]
    S = BASE_ARCH["parameters"]["shuttlingAverageFidelities"]
    ops = Counter(l.split()[0].split("(")[0] for l in aod_qasm.splitlines()
                  if l and not l.startswith(("OPENQASM", "include", "qreg", "creg", "//", "barrier", "measure")))
    b = dict.fromkeys(BUDGET, 0.0)
    for op, k in ops.items():
        if op.startswith("aod"):
            b["Atom transport"] += -k * np.log(S[op])
        elif op == "cz":
            b["Circuit entangling gates"] += -cz_in * np.log(F["cz"])
            b["Routing gates (SWAP/BRIDGE)"] += -(k - cz_in) * np.log(F["cz"])
        elif re.fullmatch(r"c+z", op):
            b["Circuit entangling gates"] += -k * np.log(F.get(op, F["none"]))
        else:
            b["Single-qubit gates"] += -k * np.log(F.get(op, F["none"]))
    b["Idle decoherence"] = res["totalIdleTime"] / arch.decoherence_time
    return b


def run(name, n, strategy, seed=None, max_bridge=None, budget=False, **arch_kw):
    """Map and schedule one circuit with one strategy; returns one row of metrics."""
    qc = circuit(name, n, seed)
    params = MapperParameters()
    params.gate_weight, params.shuttling_weight = STRATEGIES[strategy]
    if max_bridge is not None:
        params.max_bridge_distance = max_bridge
    row = dict(circuit=name, n=n, strategy=strategy, seed=seed, max_bridge=max_bridge, **arch_kw)
    with quiet():
        try:
            arch = make_arch(qc.num_qubits, **arch_kw)
            mapper = HybridNAMapper(arch, params)
            t0 = time.perf_counter()
            mapper.map(load(qc), initial_mapping=InitialCircuitMapping.identity)
            stats, res = mapper.get_stats(), mapper.schedule()
            cpu = time.perf_counter() - t0
            aod = mapper.get_mapped_qc_aod_qasm() if budget else None
        except RuntimeError:  # e.g. a multi-qubit gate larger than the interaction radius allows
            return {**row, "ESP": np.nan}
    cz_in = qc.count_ops().get("cz", 0)
    out = {**row, "SWAPs": stats["nSwaps"], "BRIDGEs": stats["nBridges"],
           "Moves": stats["nMoves"] + stats["nPassBy"], "AOD pick-ups": res["nAodActivate"],
           "Added CZ": res["nCZs"] - cz_in, "Multi-qubit gates": n_multiqubit(name, n, seed),
           "Entangling gates": res["nCZs"] + n_multiqubit(name, n, seed), "Time [µs]": res["totalExecutionTime"],
           "Gate fidelity": res["totalGateFidelities"],
           "Decoherence factor": res["totalFidelities"] / res["totalGateFidelities"],
           "ESP": res["totalFidelities"], "Compile [ms]": 1e3 * cpu,
           "Mixed routing": float(stats["nSwaps"] + stats["nBridges"] > 0 and stats["nMoves"] + stats["nPassBy"] > 0)}
    if budget:
        out.update(error_budget(aod, cz_in, res, arch))
    return out


def sweep(cases, strategies=tuple(STRATEGIES), budget=False, **grid):
    """Run every case (circuit, n[, seed]) x strategy x combination of the swept parameters."""
    names = list(grid)
    rows = []
    for case in cases:
        name, n, seed = (*case, None)[:3]  # seed=None -> MQT Bench default
        for values in itertools.product(*grid.values()):
            kw = dict(zip(names, values))
            for s in strategies:
                rows.append(run(name, n, s, seed=seed, budget=budget, **kw))
    return pd.DataFrame(rows)


QAOA_GRAPHS = range(5)  # QAOA is generated on random graphs: every experiment uses these 5 graph seeds
METRICS = ["SWAPs", "BRIDGEs", "Moves", "AOD pick-ups", "Added CZ", "Multi-qubit gates", "Entangling gates",
           "Time [µs]", "Gate fidelity", "Decoherence factor", "ESP", "Compile [ms]", "Mixed routing", *BUDGET]


def cases(names, sizes):
    """(circuit, n[, seed]) tuples; QAOA is expanded over the graphs in QAOA_GRAPHS."""
    return [(c, n, s) for c in names for n in sizes for s in (QAOA_GRAPHS if c == "QAOA" else [None])]


def mean_over_graphs(df):
    """Average every metric over the QAOA graphs (other circuits have a single instance)."""
    metrics = [m for m in METRICS if m in df.columns]
    keys = [k for k in df.columns if k not in metrics and k != "seed"]
    return df.groupby(keys, dropna=False, as_index=False, sort=False)[metrics].mean()


def crossover(x, y):
    """First x where y changes sign (log-interpolated in x); NaN if it never does."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    for i in range(len(x) - 1):
        if np.sign(y[i]) != np.sign(y[i + 1]):
            lx = np.log10(x[i]) + (np.log10(x[i + 1]) - np.log10(x[i])) * y[i] / (y[i] - y[i + 1])
            return 10 ** lx
    return np.nan


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
def _site(ax, x, y, kind="empty", label=None):
    if kind == "empty":
        ax.add_patch(Circle((x, y), 0.13, fc="white", ec=GREY, lw=1, zorder=3))
    elif kind == "qubit":
        ax.add_patch(Circle((x, y), 0.2, fc="#E3F1EE", ec=TEAL, lw=1.4, zorder=3))
        if label:
            ax.text(x, y, label, ha="center", va="center", color=TEAL, fontsize=10, zorder=4)
    elif kind == "target":
        ax.add_patch(Circle((x, y), 0.22, fc="none", ec=TEAL, lw=1.3, ls=(0, (2.5, 2)), zorder=4))


def _radius(ax, x, y, r=1.28):
    """Rydberg interaction radius around an atom (schematic: nearest neighbours only)."""
    ax.add_patch(Circle((x, y), r, fc=GREY, alpha=0.10, ec="none", zorder=0))
    ax.add_patch(Circle((x, y), r, fc="none", ec=INK2, lw=0.9, ls=(0, (1.5, 2)), zorder=0))


def draw_routing_primitives():
    """SWAP vs BRIDGE vs MOVE on the same 3 x 2 trap grid (style of the TFM routing figure).
    q_A and q_B lie outside each other's interaction radius; each primitive solves it differently."""
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5))
    titles = ["(a) SWAP", "(b) BRIDGE", "(c) Atom transport (MOVE)"]
    costs = ["3 CZ per SWAP · layout changes", "4 CZ · nothing moves", "no gates · time only"]
    notes = ["$q_A$ is swapped into the\nradius of $q_B$", "$q_M$ lies in both radii:\nit relays the interaction",
             "$q_A$ is dropped inside\nthe radius of $q_B$"]
    for ax, t, c, note in zip(axes, titles, costs, notes):
        for x in range(3):  # trap grid, nearest-neighbour edges
            ax.plot([x, x], [0, 1], color=LIGHT, lw=1.2, zorder=1)
        for y in (0, 1):
            ax.plot([0, 2], [y, y], color=LIGHT, lw=1.2, zorder=1)
        for x in range(3):
            _site(ax, x, 1)
        for x, lab in [(0, "$q_A$"), (1, "$q_M$"), (2, "$q_B$")]:
            _site(ax, x, 0, "qubit", lab)
        _radius(ax, 2, 0)
        ax.text(1, -1.42, t, ha="center", va="top", color=INK, fontsize=10.5)
        ax.text(1, -1.72, c, ha="center", va="top", color=ACCENT, fontsize=9.5)
        ax.text(1, 1.62, note, ha="center", va="bottom", color=INK2, fontsize=8.5)
        ax.set(xlim=(-1.35, 3.35), ylim=(-2.0, 2.15), aspect="equal")
        ax.axis("off")
    _radius(axes[1], 0, 0)  # BRIDGE: both radii overlap only around q_M
    # (a) SWAP q_A <-> q_M, then q_A is next to q_B
    axes[0].plot(0.5, 0, marker="x", ms=10, mew=2.2, color=ACCENT, zorder=5)
    axes[0].add_patch(FancyArrowPatch((0.15, 0.28), (0.85, 0.28), arrowstyle="<|-|>", mutation_scale=9,
                                      color=ACCENT, lw=1.3, connectionstyle="arc3,rad=-0.45", zorder=5))
    # (b) BRIDGE: the interaction travels q_A -> q_M -> q_B, q_M is restored
    for x0 in (0, 1):
        axes[1].add_patch(FancyArrowPatch((x0 + 0.17, 0.2), (x0 + 0.83, 0.2), arrowstyle="-",
                                          color=ACCENT, lw=1.8, connectionstyle="arc3,rad=-0.55", zorder=5))
    # (c) MOVE: q_A is lifted, travels in straight legs between the rows and is dropped next to q_B
    path = np.array([[0, 0.22], [0, 0.5], [2, 0.5], [2, 0.76]])
    axes[2].plot(path[:-1, 0], path[:-1, 1], color=ACCENT, lw=1.5, ls=(0, (3, 2)), zorder=5)
    axes[2].add_patch(FancyArrowPatch(tuple(path[-2]), tuple(path[-1]), arrowstyle="-|>", mutation_scale=10,
                                      color=ACCENT, lw=1.5, zorder=5))
    _site(axes[2], 2, 1, "target")
    handles = [
        Line2D([], [], ls="", marker="o", ms=9, mfc="#E3F1EE", mec=TEAL, label="qubit (atom)"),
        Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=GREY, label="empty trap"),
        Line2D([], [], ls="", marker="o", ms=10, mfc="none", mec=TEAL, label="target site"),
        Line2D([], [], ls=(0, (1.5, 2)), color=INK2, lw=0.9, label="interaction radius"),
        Line2D([], [], ls="", marker="x", ms=8, mew=2, color=ACCENT, label="SWAP"),
        Line2D([], [], color=ACCENT, lw=1.8, label="gates through middle atom"),
        Line2D([], [], color=ACCENT, lw=1.5, ls=(0, (3, 2)), label="atom path"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.02), fontsize=8.5,
               handletextpad=0.4, columnspacing=1.0)
    fig.subplots_adjust(bottom=0.1, top=1.0, left=0.0, right=1.0, wspace=0.02)
    return fig


def draw_pipeline():
    """Compilation pipeline used in all experiments."""
    fig, ax = plt.subplots(figsize=(10.2, 1.7))
    boxes = [("MQT Bench", "logical circuit", INK2), ("Qiskit transpile", r"$\{R_x,R_z,H,X,CZ\}$", INK2),
             ("MQT QMAP", "hybrid mapper", TEAL), ("Metrics", "ESP, time, operations", INK2)]
    xs = [0, 2.75, 5.5, 8.25]
    for x, (title, sub, col) in zip(xs, boxes):
        ax.add_patch(FancyBboxPatch((x, 0), 2.2, 0.9, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="white", ec=col, lw=1.4 if col == TEAL else 1))
        ax.text(x + 1.1, 0.58, title, ha="center", va="center", color=col if col == TEAL else INK, fontsize=10)
        ax.text(x + 1.1, 0.27, sub, ha="center", va="center", color=INK2, fontsize=8.5)
    for x in xs[:-1]:
        ax.add_patch(FancyArrowPatch((x + 2.25, 0.45), (x + 2.7, 0.45), arrowstyle="-|>", mutation_scale=10,
                                     color=GREY, lw=1.2))
    ax.add_patch(FancyArrowPatch((1.1, 0.95), (6.6, 0.95), arrowstyle="-|>", mutation_scale=10, color=TEAL,
                                 lw=1.1, ls=(0, (3, 2)), connectionstyle="arc3,rad=-0.13"))
    ax.text(3.85, 1.47, r"Grover (native): multi-controlled gates kept as $C^kZ$", ha="center",
            color=TEAL, fontsize=8.5)
    ax.set(xlim=(-0.1, 10.55), ylim=(-0.1, 1.65))
    ax.axis("off")
    return fig


def show_baseline_parameters():
    p, g = BASE_ARCH["parameters"], BASE_ARCH["properties"]
    F, S, T = p["gateAverageFidelities"], p["shuttlingAverageFidelities"], p["shuttlingTimes"]
    rows = [
        ("Geometry", "Trap spacing $d$ / interaction radius", f'{g["interQubitDistance"]} µm / {g["interactionRadius"]} d'),
        ("Gates", "Single-qubit: fidelity / time", f'{F["h"]} / {p["gateTimes"]["h"]} µs'),
        ("Gates", "CZ: fidelity / time", f'{F["cz"]} / {p["gateTimes"]["cz"]} µs'),
        ("Gates", "CCZ, C³Z, C⁴Z fidelity", f'{F["ccz"]}, {F["cccz"]}, {F["ccccz"]}'),
        ("Transport", "Pick-up = drop: fidelity / time", f'{S["aod_activate"]} / {T["aod_activate"]:g} µs'),
        ("Transport", "Speed", f'{T["aod_move"]} µm/µs ({g["interQubitDistance"] / T["aod_move"]:.1f} µs per site)'),
        ("Coherence", "$T_1$ / $T_2$", f'{p["decoherenceTimes"]["t1"] / 1e6:g} s / {p["decoherenceTimes"]["t2"] / 1e6:g} s'),
    ]
    return pd.DataFrame(rows, columns=["", "Baseline parameter", "Value"]).style.hide(axis="index")


def _hbar_group_labels(ax, groups, ypos, x):
    for name, y in zip(groups, ypos):
        ax.text(x, y, name, ha="right", va="center", color=INK, fontsize=9.5, transform=ax.get_yaxis_transform())


def plot_error_budget(df):
    """ESP per circuit and strategy, with the lost probability (1 - ESP) split by source, and execution time.
    The loss is split in proportion to each source's share of -ln(ESP), which is exactly additive."""
    budget_colors = dict(zip(BUDGET, ["#7F7F7F", "#CFCFCF", BLUE, ACCENT, PURPLE]))
    circuits = list(dict.fromkeys(df.circuit))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"width_ratios": [2.2, 1]}, sharey=True)
    y, ticks, labels, centers = 0, [], [], []
    for c in circuits:
        d = df[df.circuit == c].set_index("strategy")
        ys = []
        for s in STRATEGIES:
            if s not in d.index or np.isnan(d.loc[s, "ESP"]):
                continue
            esp = d.loc[s, "ESP"]
            a1.barh(y, esp, height=0.72, color=TEAL, ec="white", lw=1)
            a1.text(0.015, y, f"ESP {esp:.2f}", va="center", color="white", fontsize=8.5)
            total, left = sum(d.loc[s, k] for k in BUDGET), esp
            for k in BUDGET:
                w = (1 - esp) * d.loc[s, k] / total
                a1.barh(y, w, left=left, height=0.72, color=budget_colors[k], ec="white", lw=1)
                left += w
            a2.barh(y, d.loc[s, "Time [µs]"], height=0.72, color=INK2)
            ticks.append(y); labels.append(s); ys.append(y); y += 1
        centers.append(np.mean(ys)); y += 0.8
    a1.set(yticks=ticks, yticklabels=labels, xlim=(0, 1), xlabel="Probability")
    a1.invert_yaxis()
    _hbar_group_labels(a1, [f"{c}\n({int(df[df.circuit == c].n.iloc[0])} qubits)" for c in circuits], centers, -0.13)
    a2.set(xscale="log", xlabel="Execution time [µs]")
    for ax in (a1, a2):
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    handles = [Patch(color=TEAL, label="ESP (error-free run)")]
    handles += [Patch(color=budget_colors[k], label=f"lost to {k[0].lower() + k[1:]}") for k in BUDGET]
    a1.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.72, 1.16), ncol=3, fontsize=8.5)
    fig.subplots_adjust(left=0.2, wspace=0.06, top=0.85)
    return fig


def baseline_table(df):
    t = df[["circuit", "strategy", "SWAPs", "BRIDGEs", "Moves", "Added CZ", "Time [µs]", "ESP", "Compile [ms]"]]
    t = t.rename(columns={"circuit": "Circuit", "strategy": "Strategy"})
    best = t.groupby("Circuit")["ESP"].transform("max")
    fmt = {c: "{:.0f}" for c in ["SWAPs", "BRIDGEs", "Moves", "Added CZ", "Time [µs]"]}
    fmt["ESP"] = "{:.2f}"
    fmt["Compile [ms]"] = "{:.1f}"
    return (t.style.format(fmt).hide(axis="index")
            .apply(lambda r: ["font-weight: bold" if t.loc[r.name, "ESP"] == best[r.name] else "" for _ in r], axis=1))


def _lines(ax, d, x, y, ls="-", label=True, band=False):
    for s, col in COLORS.items():
        g = d[d.strategy == s].groupby(x)[y]
        if not len(g):
            continue
        m = g.mean()
        style = dict(lw=1.1, marker="o", mfc="white", ms=4.5, zorder=4) if s == "Hybrid" else dict(marker="o", ms=4, zorder=3)
        ax.plot(m.index, m.values, ls=ls, color=col, label=s if label else None, **style)
        if band and g.size().max() > 1 and s != "Hybrid":
            ax.fill_between(m.index, g.min(), g.max(), color=col, alpha=0.15, lw=0, zorder=2)


def _grover_legend(ax, loc):
    ax.legend(handles=[Line2D([], [], color=INK2, lw=1.5, label=r"native $C^kZ$"),
                       Line2D([], [], color=INK2, lw=1.5, ls="--", label="CZ only")], loc=loc, fontsize=8.5)


def plot_scaling(e1):
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.4), sharex="col")
    for j, c in enumerate(["QFT", "QAOA"]):
        d = e1[e1.circuit == c]
        _lines(axes[0, j], d, "n", "ESP", label=(j == 0), band=True)
        _lines(axes[1, j], d, "n", "Time [µs]", label=False, band=True)
        axes[0, j].set_title(c + (" (mean and range over 5 graphs)" if c == "QAOA" else ""))
        axes[1, j].set_xticks([4, 8, 12, 16])
    for g, ls in [("Grover (native)", "-"), ("Grover (CZ only)", "--")]:
        d = e1[e1.circuit == g]
        _lines(axes[0, 2], d, "n", "ESP", ls=ls, label=False)
        _lines(axes[1, 2], d, "n", "Time [µs]", ls=ls, label=False)
    axes[0, 2].set_title("Grover")
    axes[0, 2].text(4.95, 0.62, "$C^4Z$ does not fit\nthe interaction radius", ha="right", fontsize=8, color=INK2)
    _grover_legend(axes[0, 2], "lower left")
    axes[1, 2].set_xticks([3, 4, 5])
    for ax in axes.flat:
        ax.set_yscale("log")
    axes[0, 0].set_ylabel("ESP"); axes[1, 0].set_ylabel("Execution time [µs]")
    for ax in axes[1]:
        ax.set_xlabel("Qubits")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_tradeoff(e1):
    """Fidelity-time plane: one trajectory per strategy as the circuit grows (QAOA: mean over graphs)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), sharex=True, sharey=True)
    agg = e1.groupby(["circuit", "strategy", "n"], as_index=False)[["ESP", "Time [µs]"]].mean()
    for ax, c in zip(axes, ["QFT", "QAOA"]):
        for s in ("SWAP", "MOVE"):
            d = agg[(agg.circuit == c) & (agg.strategy == s)].sort_values("n")
            ax.plot(d["Time [µs]"], d["ESP"], color=COLORS[s], marker="o", ms=4.5)
            for _, r in d[d.n.isin([4, 8, 12, 16])].iterrows():
                ax.annotate(f"{int(r.n)}", (r["Time [µs]"], r.ESP), xytext=(5, 3), textcoords="offset points",
                            fontsize=8, color=INK2)
            last = d.iloc[0]
            ax.annotate(s, (last["Time [µs]"], last.ESP), xytext=(-8, -2), textcoords="offset points",
                        ha="right", va="top", fontsize=9.5, color=COLORS[s])
        ax.set(xscale="log", yscale="log", xlabel="Execution time [µs]", title=c)
    axes[0].set_ylabel("ESP")
    axes[1].text(0.98, 0.97, "labels: number of qubits", transform=axes[1].transAxes, ha="right", va="top",
                 fontsize=8.5, color=INK2)
    fig.tight_layout()
    return fig


SWAP_MOVE_CMAP = LinearSegmentedColormap.from_list("swap_move", [BLUE, "#EFEFEF", ACCENT])


def _ratio_grid(df, circuit, n):
    d = df[(df.circuit == circuit) & (df.n == n)]
    esp = d.pivot_table(index="f_cz", columns=["f_pick", "strategy"], values="ESP")
    r = np.log10(esp.xs("MOVE", axis=1, level=1) / esp.xs("SWAP", axis=1, level=1))
    X, Y = np.meshgrid(1 - r.columns.values, 1 - r.index.values)
    return X, Y, r.values


def _baseline_star(ax):
    p = BASE_ARCH["parameters"]
    ax.plot(1 - p["shuttlingAverageFidelities"]["aod_activate"], 1 - p["gateAverageFidelities"]["cz"],
            "*", color=INK, ms=11, mec="white", mew=0.6, zorder=5)


def plot_fidelity_map(e2):
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.7), sharex=True, sharey=True, layout="constrained")
    for ax, c in zip(axes, ["QFT", "QAOA"]):
        X, Y, R = _ratio_grid(e2, c, 8)
        m = ax.pcolormesh(X, Y, R, cmap=SWAP_MOVE_CMAP, vmin=-0.5, vmax=0.5, shading="nearest")
        ax.contour(X, Y, R, levels=[0], colors=INK, linewidths=1.4)
        ax.set_title(f"{c} (8 qubits)")
    shades = {6: GREY, 8: INK2, 12: INK}
    for c, ls in [("QFT", "-"), ("QAOA", "--")]:
        for n, col in shades.items():
            X, Y, R = _ratio_grid(e2, c, n)
            axes[2].contour(X, Y, R, levels=[0], colors=col, linewidths=1.4, linestyles=ls)
    axes[2].set_title("Break-even lines")
    h = [Line2D([], [], color=INK2, ls=ls, label=c) for c, ls in [("QFT", "-"), ("QAOA", "--")]]
    h += [Line2D([], [], color=col, label=f"{n} qubits") for n, col in shades.items()]
    axes[2].legend(handles=h, loc="lower left", fontsize=8, bbox_to_anchor=(0, 0.08))
    for ax in axes:
        ax.text(0.04, 0.93, "MOVE wins", transform=ax.transAxes, color=INK, fontsize=9, va="top")
        ax.text(0.97, 0.04, "SWAP wins", transform=ax.transAxes, color=INK, fontsize=9, ha="right")
        _baseline_star(ax)
        ax.set(xscale="log", yscale="log", xlabel="Pick-up / drop infidelity  $1-F$")
        ax.grid(False)
    axes[0].set_ylabel("CZ infidelity  $1-F$")
    cb = fig.colorbar(m, ax=axes[:2], location="bottom", shrink=0.6, aspect=35, pad=0.03)
    cb.set_label(r"$\log_{10}$(ESP$_\mathrm{MOVE}$ / ESP$_\mathrm{SWAP}$)")
    cb.outline.set_visible(False)
    return fig


def breakeven_t2(e3):
    rows = []
    for (c, n), d in e3[e3.strategy.isin(["SWAP", "MOVE"])].groupby(["circuit", "n"]):
        p = d.pivot_table(index="t2", columns="strategy", values="ESP")
        with np.errstate(divide="ignore"):  # MOVE ESP underflows to 0 at very short T2
            rows.append(dict(circuit=c, n=n, t2=crossover(p.index, np.log(p.MOVE / p.SWAP))))
    return pd.DataFrame(rows)


def plot_coherence(e3):
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.4))
    for ax, c in zip(axes, ["QFT", "QAOA"]):
        d = e3[(e3.circuit == c) & (e3.n == 8)].assign(T2_s=lambda x: x.t2 / 1e6)
        _lines(ax, d, "T2_s", "ESP", label=(c == "QFT"))
        ax.axvline(BASE_ARCH["parameters"]["decoherenceTimes"]["t2"] / 1e6, color=GREY, ls=":", lw=1)
        t2_base = BASE_ARCH["parameters"]["decoherenceTimes"]["t2"]
        t = d[d.t2 == d.t2.iloc[np.argmin(abs(np.log(d.t2 / t2_base)))]].set_index("strategy")["Time [µs]"]
        ax.text(0.97, 0.05, f"run time  SWAP {t['SWAP']:.0f} µs · MOVE {t['MOVE']:.0f} µs",
                transform=ax.transAxes, ha="right", fontsize=8.5, color=INK2)
        ax.set(xscale="log", title=f"{c} (8 qubits)", xlabel="$T_2$ [s]", ylim=(0, 0.75))
    axes[0].set_ylabel("ESP"); axes[0].legend(loc="upper left")
    be = breakeven_t2(e3)
    for c, (ls, mk) in {"QFT": ("-", "o"), "QAOA": ("--", "s")}.items():
        d = be[be.circuit == c]
        axes[2].plot(d.n, d.t2 / 1e3, ls=ls, marker=mk, color=INK, label=c)
    axes[2].set(yscale="log", xlabel="Qubits", ylabel="Break-even $T_2$ [ms]", title="Minimum $T_2$ for MOVE to win",
                xticks=[4, 8, 12, 16])
    axes[2].legend(loc="upper left")
    fig.tight_layout()
    return fig


NEIGHBOUR_DISTANCES = {"√2": 2 ** 0.5, "2": 2.0, "√5": 5 ** 0.5, "√8": 8 ** 0.5, "3": 3.0}


def plot_radius(e4):
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.2), sharex=True)
    for j, c in enumerate(["QFT", "QAOA"]):
        d = e4[e4.circuit == c]
        _lines(axes[0, j], d, "r_int", "ESP", label=(j == 0))
        sw = d[d.strategy == "SWAP"].set_index("r_int")
        mv = d[d.strategy == "MOVE"].set_index("r_int")
        axes[1, j].plot(sw.index, sw.SWAPs + sw.BRIDGEs, marker="o", ms=3, color=BLUE)
        axes[1, j].plot(mv.index, mv.Moves, marker="o", ms=3, color=ACCENT)
        axes[0, j].set_title(f"{c} (8 qubits)", pad=14)
    for g, ls in [("Grover (native)", "-"), ("Grover (CZ only)", "--")]:
        d = e4[e4.circuit == g]
        _lines(axes[0, 2], d, "r_int", "ESP", ls=ls, label=False)
        sw = d[d.strategy == "SWAP"].set_index("r_int")
        mv = d[d.strategy == "MOVE"].set_index("r_int")
        axes[1, 2].plot(sw.index, sw.SWAPs + sw.BRIDGEs, ls=ls, marker="o", ms=3, color=BLUE)
        axes[1, 2].plot(mv.index, mv.Moves, ls=ls, marker="o", ms=3, color=ACCENT)
    axes[0, 2].set_title("Grover (5 qubits)", pad=14)
    for ax in axes[:, 2]:
        ax.axvspan(0.9, 1.95, color=LIGHT, alpha=0.6, lw=0, zorder=0)
    axes[0, 2].text(1.42, 0.5, "$C^4Z$ does\nnot fit", ha="center", fontsize=8.5, color=INK2)
    # the connectivity only changes when the radius reaches a new neighbour distance of the square grid
    for ax in axes.flat:
        for r in NEIGHBOUR_DISTANCES.values():
            ax.axvline(r, color=GREY, ls=":", lw=0.8, zorder=1)
    for ax in axes[0]:
        for lab, r in NEIGHBOUR_DISTANCES.items():
            ax.text(r, 1.0, lab, ha="center", va="bottom", fontsize=8, color=INK2, transform=ax.get_xaxis_transform())
    _grover_legend(axes[0, 2], "center right")
    for ax in axes[0]:
        ax.set_ylim(0, 1)
    axes[0, 0].set_ylabel("ESP"); axes[1, 0].set_ylabel("Routing operations")
    axes[1, 0].legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=4, label="SWAP + BRIDGE (SWAP strategy)"),
                               Line2D([], [], color=ACCENT, marker="o", ms=4, label="moves (MOVE strategy)")],
                      loc="upper right", bbox_to_anchor=(1.0, 1.02), fontsize=8, borderaxespad=0.2)
    for ax in axes[1]:
        ax.set(xlabel="Interaction radius [$d$]", xticks=[1, 1.5, 2, 2.5, 3])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_bridge(e5):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.2))
    for c, (ls, mk, col) in {"QFT": ("-", "o", TEAL), "QAOA": ("--", "s", PURPLE)}.items():
        d = e5[e5.circuit == c].pivot_table(index="n", columns="max_bridge", values=["ESP", "BRIDGEs", "SWAPs"])
        a1.plot(d.index, d[("ESP", 1)] / d[("ESP", 0)], ls=ls, marker=mk, color=col, label=c)
        a2.plot(d.index, d[("BRIDGEs", 1)], ls=ls, marker=mk, color=col, label=c)
    a1.axhline(1, color=INK2, lw=0.9)
    a1.set(xlabel="Qubits", ylabel="ESP with / without BRIDGE  (> 1: helps)", title="Effect on ESP (SWAP strategy)", xticks=[4, 8, 12, 16])
    a2.set(xlabel="Qubits", ylabel="BRIDGEs inserted", title="BRIDGE usage", xticks=[4, 8, 12, 16])
    a1.legend(loc="lower left")
    fig.tight_layout()
    return fig


def _hybrid_rel(e2, e2_hyb):
    pure = e2[e2.n == 8].pivot_table(index=["circuit", "f_cz", "f_pick"], columns="strategy", values="ESP")
    hyb = e2_hyb.set_index(["circuit", "f_cz", "f_pick"])
    rel = hyb["ESP"] / pure[["SWAP", "MOVE"]].max(axis=1)
    mixes = hyb["Mixed routing"]  # fraction of graphs whose Hybrid solution uses both SWAP/BRIDGE and moves
    return rel.rename("rel"), mixes.rename("mixes")


def plot_hybrid_quality(e2, e2_hyb):
    rel, _ = _hybrid_rel(e2, e2_hyb)
    cmap = LinearSegmentedColormap.from_list("hyb", [PURPLE, "#D9CDE6", "#FFFFFF"])
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
    for ax, c in zip(axes, ["QFT", "QAOA"]):
        r = rel.xs(c).unstack("f_pick")
        X, Y = np.meshgrid(1 - r.columns.values, 1 - r.index.values)
        m = ax.pcolormesh(X, Y, r.values, cmap=cmap, vmin=0.6, vmax=1.0, shading="nearest")
        Xb, Yb, R = _ratio_grid(e2, c, 8)
        ax.contour(Xb, Yb, R, levels=[0], colors=INK, linewidths=1.2, linestyles=":")
        _baseline_star(ax)
        ax.set(xscale="log", yscale="log", title=f"{c} (8 qubits)", xlabel="Pick-up / drop infidelity  $1-F$")
        ax.grid(False)
    axes[0].set_ylabel("CZ infidelity  $1-F$")
    cb = fig.colorbar(m, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label("ESP Hybrid / best pure strategy"); cb.outline.set_visible(False)
    axes[1].legend(handles=[Line2D([], [], color=INK, ls=":", label="SWAP/MOVE break-even")],
                   loc="lower left", fontsize=8)
    return fig


def hybrid_table(e2, e2_hyb):
    rel, mixes = _hybrid_rel(e2, e2_hyb)
    t = pd.concat([rel, mixes], axis=1).groupby(level="circuit").agg(
        **{"Within 1 % of best": ("rel", lambda r: (r >= 0.99).mean()),
           "Better than both": ("rel", lambda r: (r > 1.001).mean()),
           "Median Hybrid / best": ("rel", "median"),
           "Worst Hybrid / best": ("rel", "min"),
           "Mixes SWAP and MOVE": ("mixes", "mean")})
    return t.style.format({"Within 1 % of best": "{:.0%}", "Better than both": "{:.0%}",
                           "Median Hybrid / best": "{:.3f}", "Worst Hybrid / best": "{:.2f}",
                           "Mixes SWAP and MOVE": "{:.0%}"})


MQ_SHADES = {3: TEAL, 4: PURPLE, 5: ACCENT}  # one palette hue per Grover size (CVD-safe trio)


def multiqubit_breakeven(fid):
    """Multi-qubit gate fidelity below which the CZ-only decomposition becomes better."""
    rows = []
    for n, d in fid.groupby("n"):
        nat = d[d.circuit == "Grover (native)"].sort_values("f_mcz", ascending=False)
        dec = d[d.circuit == "Grover (CZ only)"].ESP.iloc[0]
        f = crossover(1 - nat.f_mcz.values, np.log(nat.ESP.values / dec))
        rows.append(dict(n=n, breakeven_infidelity=f, breakeven_fidelity=1 - f, esp_cz_only=dec))
    return pd.DataFrame(rows)


def plot_multiqubit(sizes, fid):
    """Native C^kZ vs CZ-only Grover: resources at the baseline, and error vs multi-qubit gate fidelity."""
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.5), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    ns = sorted(sizes.n.unique())
    x = np.arange(len(ns))
    for ax, col, label in [(axes[0], "Entangling gates", "Entangling gates executed"),
                           (axes[1], "Time [µs]", "Execution time [µs]")]:
        for k, (name, c) in enumerate([("Grover (native)", TEAL), ("Grover (CZ only)", "#7F7F7F")]):
            v = sizes[sizes.circuit == name].set_index("n").loc[ns, col]
            ax.bar(x + (k - 0.5) * 0.36, v, width=0.34, color=c, label="native $C^kZ$" if k == 0 else "CZ only")
        ax.set(xticks=x, xticklabels=[f"{n}" for n in ns], xlabel="Qubits", yscale="log", title=label)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", fontsize=8.5)
    ax = axes[2]
    be = multiqubit_breakeven(fid).set_index("n")
    for n, col in MQ_SHADES.items():
        d = fid[(fid.n == n) & (fid.circuit == "Grover (native)")].sort_values("f_mcz")
        ax.plot(1 - d.f_mcz, d.ESP, color=col, marker="o", ms=3.5, label=f"{n} qubits")
        ax.axhline(be.loc[n, "esp_cz_only"], color=col, ls="--", lw=1.2)
        if np.isfinite(be.loc[n, "breakeven_infidelity"]):
            ax.plot(be.loc[n, "breakeven_infidelity"], be.loc[n, "esp_cz_only"], "o", ms=7, mfc="white",
                    mec=col, mew=1.6, zorder=5)
    ax.set(xscale="log", xlabel=r"Multi-qubit gate infidelity  $1-F_{C^kZ}$", ylabel="ESP",
           title="Native gates pay off left of each circle", ylim=(0, 1))
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], color=INK2, lw=1.5, label=r"native $C^kZ$"), Line2D([], [], color=INK2, lw=1.2, ls="--", label="CZ only")]
    ax.legend(handles=h, loc="lower left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    return fig


def multiqubit_table(sizes, fid):
    be = multiqubit_breakeven(fid).set_index("n")
    rows = []
    for n in sorted(sizes.n.unique()):
        nat = sizes[(sizes.circuit == "Grover (native)") & (sizes.n == n)].iloc[0]
        dec = sizes[(sizes.circuit == "Grover (CZ only)") & (sizes.n == n)].iloc[0]
        rows.append({"Qubits": n, "Native CᵏZ gates": nat["Multi-qubit gates"], "CZ (native)": nat["Entangling gates"] - nat["Multi-qubit gates"],
                     "CZ (decomposed)": dec["Entangling gates"], "ESP native": nat.ESP, "ESP decomposed": dec.ESP,
                     "Break-even F(CᵏZ)": be.loc[n, "breakeven_fidelity"]})
    t = pd.DataFrame(rows)
    return t.style.format({"Native CᵏZ gates": "{:.0f}", "CZ (native)": "{:.0f}", "CZ (decomposed)": "{:.0f}",
                           "ESP native": "{:.2f}", "ESP decomposed": "{:.2f}", "Break-even F(CᵏZ)": "{:.3f}"}
                          ).hide(axis="index")


# ----------------------------------------------------------------------------------------------
# Mapped layout: where the atoms start and which routing operations the compiler inserts
# ----------------------------------------------------------------------------------------------
_LOC = re.compile(r"(q|anc)\[(\d+)\]")


def mapped_routing(name, n, strategy, seed=None):
    """Compile one case and return the initial atom sites and the routing operations (on trap indices)."""
    qc = circuit(name, n, seed)
    params = MapperParameters()
    params.gate_weight, params.shuttling_weight = STRATEGIES[strategy]
    with quiet():
        mapper = HybridNAMapper(make_arch(qc.num_qubits), params)
        mapper.map(load(qc), initial_mapping=InitialCircuitMapping.identity)
        qasm = mapper.get_mapped_qc_qasm()  # before scheduling: still contains swap / bridge / move
        init = mapper.get_init_hw_pos()     # atom -> trap index (identity: logical qubit i = atom i)
        stats, res = mapper.get_stats(), mapper.schedule()
    ops = []
    for line in qasm.splitlines():
        kind = line.split(" ")[0]
        if kind in ("swap", "bridge", "move"):
            ops.append((kind, [(reg, int(i)) for reg, i in _LOC.findall(line)]))
    return dict(init=init, ops=ops, stats=stats, esp=res["totalFidelities"])


def _xy(loc, ncols):
    """Trap index -> drawing coordinates (row 0 on top); AOD offset positions drawn next to their trap."""
    reg, i = loc
    x, y = i % ncols, -(i // ncols)
    return (x + 0.32, y - 0.32) if reg == "anc" else (x, y)


def plot_mapped_routing(cases=(("QFT", 8), ("QAOA", 8, 0))):
    """Initial placement and routing operations on the trap grid, SWAP vs MOVE strategy."""
    ncols = BASE_ARCH["properties"]["nColumns"]
    fig, axes = plt.subplots(len(cases), 2, figsize=(10.2, 2.3 * len(cases)))
    axes = np.atleast_2d(axes)
    for r, case in enumerate(cases):
        name, n, seed = (*case, None)[:3]
        for k, strategy in enumerate(("SWAP", "MOVE")):
            ax, m = axes[r, k], mapped_routing(name, n, strategy, seed)
            used = set(m["init"].values()) | {i for _, locs in m["ops"] for _, i in locs}
            nrows = max(used) // ncols + 1
            for i in range(nrows * ncols):
                _site(ax, *_xy(("q", i), ncols))
            if strategy == "SWAP":
                pairs = Counter(tuple(sorted(i for _, i in locs)) for kind, locs in m["ops"] if kind == "swap")
                for (a, b), cnt in pairs.items():
                    (xa, ya), (xb, yb) = _xy(("q", a), ncols), _xy(("q", b), ncols)
                    ax.plot([xa, xb], [ya, yb], color=BLUE, lw=1.2 + 1.1 * cnt, alpha=0.85, solid_capstyle="round", zorder=2)
                    ax.text((xa + xb) / 2, (ya + yb) / 2, str(cnt), ha="center", va="center", fontsize=7.5, color=BLUE,
                            bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=BLUE, lw=0.8), zorder=6)
                for kind, locs in m["ops"]:
                    if kind == "bridge":
                        pts = np.array([_xy(l, ncols) for l in locs])
                        ax.plot(pts[:, 0], pts[:, 1] + 0.12, color=BLUE, lw=1.2, ls=(0, (2, 1.5)), zorder=2)
                st = m["stats"]
                label = f"{int(st['nSwaps'])} SWAPs + {int(st['nBridges'])} BRIDGEs"
            else:
                moves = Counter(tuple(locs) for kind, locs in m["ops"] if kind == "move")
                drawn = set()
                for (a, b), cnt in moves.items():
                    if (a, b) in drawn:
                        continue
                    back = moves.get((b, a), 0)
                    pass_by = back > 0 and "anc" in (a[0], b[0])  # out to an AOD position and back
                    drawn |= {(a, b), (b, a)} if pass_by else {(a, b)}
                    (xa, ya), (xb, yb) = _xy(a, ncols), _xy(b, ncols)
                    ax.add_patch(FancyArrowPatch((xa, ya), (xb, yb), arrowstyle="<|-|>" if pass_by else "-|>",
                                                 mutation_scale=9, color=ACCENT, lw=1.3, shrinkA=7, shrinkB=3 if pass_by else 7,
                                                 connectionstyle="arc3,rad=0.12", zorder=4))
                    if "anc" in (a[0], b[0]):
                        ax.plot(*_xy(a if a[0] == "anc" else b, ncols), "o", ms=3.5, color=ACCENT, zorder=5)
                    n_label = min(cnt, back) if pass_by else cnt
                    if n_label > 1:
                        ax.text((xa + xb) / 2, (ya + yb) / 2, str(n_label), ha="center", va="center", fontsize=7.5,
                                color=ACCENT, bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=ACCENT, lw=0.8), zorder=6)
                st = m["stats"]
                label = f"{int(st['nMoves'] + st['nPassBy'])} moves ({int(st['nPassBy'])} pass-by)"
            for atom, site in m["init"].items():
                _site(ax, *_xy(("q", site), ncols), "qubit", f"$q_{{{atom}}}$")
            graph = f", graph {seed}" if seed is not None else ""
            ax.set_title(f"{name} ({n} qubits{graph}) · {strategy}", fontsize=10)
            ax.text(0.5, -0.02, f"{label} · ESP {m['esp']:.2f}", transform=ax.transAxes, ha="center", va="top",
                    fontsize=9, color=COLORS[strategy])
            ax.set(xlim=(-0.6, ncols - 0.4), ylim=(-(nrows - 1) - 0.65, 0.5), aspect="equal")
            ax.axis("off")
    handles = [Line2D([], [], ls="", marker="o", ms=9, mfc="#E3F1EE", mec=TEAL, label="atom (initial site)"),
               Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=GREY, label="empty trap"),
               Line2D([], [], color=BLUE, lw=3, label="SWAP (number on the edge)"),
               Line2D([], [], color=BLUE, lw=1.2, ls=(0, (2, 1.5)), label="BRIDGE"),
               Line2D([], [], color=ACCENT, lw=1.3, marker=">", ms=5, label="move (double arrow: pass-by)"),
               Line2D([], [], ls="", marker="o", ms=4, color=ACCENT, label="AOD position between traps")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, -0.01),
               handletextpad=0.4, columnspacing=1.0)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.08, hspace=0.35, wspace=0.05)
    return fig


NATIVE_CZ_CMAP = LinearSegmentedColormap.from_list("native_cz", [PURPLE, "#EFEFEF", TEAL])


def _native_ratio_grid(df, n):
    """log10(ESP_native / ESP_CZ-only) on the (F_CZ, F_CkZ) grid for Grover with n qubits."""
    nat = df[(df.circuit == "Grover (native)") & (df.n == n)].pivot_table(index="f_cz", columns="f_mcz", values="ESP")
    dec = df[(df.circuit == "Grover (CZ only)") & (df.n == n)].set_index("f_cz")["ESP"]
    r = np.log10(nat.div(dec.reindex(nat.index), axis=0))
    X, Y = np.meshgrid(1 - r.columns.values, 1 - r.index.values)
    return X, Y, r.values


def plot_multiqubit_calibration(df):
    """Native C^kZ vs CZ-only Grover on a grid of CZ fidelity against multi-qubit gate fidelity."""
    sizes = sorted(df.n.unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.0 * len(sizes) + 1.2, 3.6), sharey=True, layout="constrained")
    for ax, n in zip(np.atleast_1d(axes), sizes):
        X, Y, R = _native_ratio_grid(df, n)
        m = ax.pcolormesh(X, Y, R, cmap=NATIVE_CZ_CMAP, vmin=-1, vmax=1, shading="nearest")
        ax.contour(X, Y, R, levels=[0], colors=INK, linewidths=1.4)
        ax.axhline(1 - BASE_ARCH["parameters"]["gateAverageFidelities"]["cz"], color=INK, ls=":", lw=1)
        ax.text(0.04, 0.93, "native wins", transform=ax.transAxes, color=INK, fontsize=9, va="top")
        ax.text(0.96, 0.04, "CZ only wins", transform=ax.transAxes, color=INK, fontsize=9, ha="right")
        ax.set(xscale="log", yscale="log", title=f"Grover ({n} qubits)", xlabel=r"Multi-qubit gate infidelity  $1-F_{C^kZ}$")
        ax.grid(False)
    np.atleast_1d(axes)[0].set_ylabel("CZ infidelity  $1-F$")
    cb = fig.colorbar(m, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label(r"$\log_{10}$(ESP$_\mathrm{native}$ / ESP$_\mathrm{CZ\ only}$)")
    cb.outline.set_visible(False)
    return fig


def multiqubit_breakeven_vs_cz(df):
    """Break-even multi-qubit gate fidelity for each CZ fidelity and Grover size."""
    rows = []
    for n in sorted(df.n.unique()):
        nat = df[(df.circuit == "Grover (native)") & (df.n == n)]
        dec = df[(df.circuit == "Grover (CZ only)") & (df.n == n)].set_index("f_cz")["ESP"]
        for f_cz, d in nat.groupby("f_cz"):
            d = d.sort_values("f_mcz", ascending=False)
            inf = crossover(1 - d.f_mcz.values, np.log(d.ESP.values / dec[f_cz]))
            rows.append(dict(n=n, f_cz=f_cz, breakeven_f_mcz=1 - inf))
    return pd.DataFrame(rows)
