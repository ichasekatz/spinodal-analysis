"""Generate multicomponent validation and benchmark figures.

Outputs:
  N4_parity_HfNbBCC.png    — Ana vs FD parity for Hf-Nb BCC_A2
  N5_parity_HfNbTiVBCC.png — Ana vs FD parity for HfNbTiV quaternary (all unique tensor components)
  N6_benchmark_speedup.png — FD vs analytical timing, speedup annotation
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_DATA = _ROOT / "validation_results" / "multicomponent"
_BDATA = _ROOT / "validation_results" / "benchmarks"
_FIGS = _ROOT / "validation_results" / "figures"
_FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})
_ACCENT = "#1f77b4"


def _load_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# N4: Hf-Nb BCC_A2 parity
# ---------------------------------------------------------------------------
_hfnb_rows = _load_csv(_DATA / "g3_HfNb_BCC_A2.csv")
_hfnb_fd = np.array([float(r["FD"]) for r in _hfnb_rows if r["FD"]])
_hfnb_an = np.array([float(r["Ana"]) for r in _hfnb_rows if r["Ana"]])
_hfnb_t = np.array([float(r["T"]) for r in _hfnb_rows if r["FD"]])

rmse_hfnb = float(np.sqrt(np.mean((_hfnb_an - _hfnb_fd)**2)))
rel_hfnb = 100.0 * rmse_hfnb / max(np.max(np.abs(_hfnb_fd)), 1.0)

fig, ax = plt.subplots(figsize=(4.5, 4.5))
sc = ax.scatter(_hfnb_fd / 1e3, _hfnb_an / 1e3, c=_hfnb_t, cmap="viridis",
                s=40, edgecolors="k", linewidths=0.4, zorder=3)
lim = max(np.abs([_hfnb_fd.min(), _hfnb_fd.max(), _hfnb_an.min(), _hfnb_an.max()])) / 1e3 * 1.05
ax.plot([-lim, lim], [-lim, lim], "k--", lw=1, label="Identity")
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel("FD G''' (kJ/mol)")
ax.set_ylabel("Analytical G''' (kJ/mol)")
ax.set_title(f"N4 — Hf-Nb BCC_A2: Analytical vs FD\nRMSE={rmse_hfnb:.1f} J/mol ({rel_hfnb:.4f}% rel), n=24")
plt.colorbar(sc, ax=ax, label="T (K)")
ax.legend(loc="upper left", framealpha=0.7)
fig.tight_layout()
fig.savefig(_FIGS / "N4_parity_HfNbBCC.png", dpi=150)
plt.close(fig)
print(f"Saved: {_FIGS / 'N4_parity_HfNbBCC.png'}")

# ---------------------------------------------------------------------------
# N5: HfNbTiV quaternary parity (all unique tensor entries)
# ---------------------------------------------------------------------------
_q_rows = _load_csv(_DATA / "g3_HfNbTiV_BCC_A2.csv")
_q_rows = [r for r in _q_rows if r.get("FD") and r["FD"] != "nan"]
_q_fd = np.array([float(r["FD"]) for r in _q_rows])
_q_an = np.array([float(r["Ana"]) for r in _q_rows])
_q_comps = [r.get("comp_ijk", "") for r in _q_rows]
_comp_labels = sorted(set(_q_comps))
_colors = plt.cm.tab10(np.linspace(0, 1, len(_comp_labels)))
_comp_color = dict(zip(_comp_labels, _colors))

rmse_q = float(np.sqrt(np.mean((_q_an - _q_fd)**2)))
rel_q = 100.0 * rmse_q / max(np.max(np.abs(_q_fd)), 1.0)

fig, ax = plt.subplots(figsize=(5.5, 4.5))
for cl in _comp_labels:
    mask = np.array([c == cl for c in _q_comps])
    ax.scatter(_q_fd[mask] / 1e6, _q_an[mask] / 1e6, label=cl,
               color=_comp_color[cl], s=35, edgecolors="k", linewidths=0.3, zorder=3)
lim_q = max(np.abs([_q_fd.min(), _q_fd.max(), _q_an.min(), _q_an.max()])) / 1e6 * 1.05
ax.plot([-lim_q, lim_q], [-lim_q, lim_q], "k--", lw=1, label="Identity")
ax.set_xlim(-lim_q, lim_q)
ax.set_ylim(-lim_q, lim_q)
ax.set_xlabel("FD G''' (MJ/mol)")
ax.set_ylabel("Analytical G''' (MJ/mol)")
ax.set_title(f"N5 — Hf-Nb-Ti-V BCC_A2: All 10 unique C[i,j,k]\nRMSE={rmse_q:.1f} J/mol ({rel_q:.4f}% rel), n={len(_q_fd)}")
ax.legend(loc="upper left", framealpha=0.7, ncol=2, fontsize=8)
fig.tight_layout()
fig.savefig(_FIGS / "N5_parity_HfNbTiVBCC.png", dpi=150)
plt.close(fig)
print(f"Saved: {_FIGS / 'N5_parity_HfNbTiVBCC.png'}")

# ---------------------------------------------------------------------------
# N6: Benchmark timing and speedup
# ---------------------------------------------------------------------------
_brows = _load_csv(_BDATA / "benchmark_g3.csv")
_systems = ["AlZn-FCC_A1", "HfNb-BCC_A2", "HfNbTiV-BCC_A2"]
_sys_labels = ["Al-Zn\nFCC_A1\n(binary)", "Hf-Nb\nBCC_A2\n(binary)", "Hf-Nb-Ti-V\nBCC_A2\n(quat.)"]

_fd_times, _an_times, _fd_std, _an_std, _speedups = [], [], [], [], []
for sysname in _systems:
    fd = next((r for r in _brows if r["system"] == sysname and r["method"] == "FD-full"), None)
    an = next((r for r in _brows if r["system"] == sysname and r["method"] == "Ana-full"), None)
    if fd and an:
        tfd = float(fd["t_warm_ms"])
        tan = float(an["t_warm_ms"])
        _fd_times.append(tfd)
        _an_times.append(tan)
        _fd_std.append(float(fd["t_warm_std_ms"]))
        _an_std.append(float(an["t_warm_std_ms"]))
        _speedups.append(tfd / tan if tan > 0 else float("nan"))
    else:
        _fd_times.append(0)
        _an_times.append(0)
        _fd_std.append(0)
        _an_std.append(0)
        _speedups.append(1.0)

x = np.arange(len(_systems))
w = 0.3

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))

bars_fd = ax1.bar(x - w/2, _fd_times, w, yerr=_fd_std, capsize=4,
                  color="0.5", label="FD (central diff)", error_kw={"linewidth": 1})
bars_an = ax1.bar(x + w/2, _an_times, w, yerr=_an_std, capsize=4,
                  color=_ACCENT, label="Analytical (Jansson)", error_kw={"linewidth": 1})
ax1.set_xticks(x)
ax1.set_xticklabels(_sys_labels, fontsize=9)
ax1.set_ylabel("Warm evaluation time (ms)")
ax1.set_title("G''' Timing (5 warm calls)")
ax1.legend()
ax1.set_ylim(0, max(_fd_times) * 1.3)

bars_sp = ax2.bar(x, _speedups, 0.5, color=_ACCENT, edgecolor="k", linewidth=0.6)
ax2.axhline(1.0, color="k", lw=1, ls="--", label="No speedup")
for bar, sp in zip(bars_sp, _speedups):
    if np.isfinite(sp):
        ax2.text(bar.get_x() + bar.get_width()/2, sp + 0.05,
                 f"{sp:.1f}×", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(_sys_labels, fontsize=9)
ax2.set_ylabel("Speedup (FD / Analytical)")
ax2.set_title("Analytical G''' Speedup vs FD")
ax2.set_ylim(0, max(_speedups) * 1.3)

fig.suptitle("N6 — G''' Performance: Analytical Jansson vs Finite Differences", fontsize=11)
fig.tight_layout()
fig.savefig(_FIGS / "N6_benchmark_speedup.png", dpi=150)
plt.close(fig)
print(f"Saved: {_FIGS / 'N6_benchmark_speedup.png'}")
