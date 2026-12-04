"""
d=5 code capacity noise: PLUT, MWPM and NN logical error rates.
Run from the project root. Uses existing evaluation results only (nothing is retrained or re-evaluated).

Logical-error convention (identical for all curves): a decoding attempt fails iff the residual error
(physical error * full correction) has a logical component. For the NN this equals
"predicted logical class != true logical class".
All curves use the same 10^6 test samples per p (identical physical errors and syndromes), so the
99.9% binomial confidence intervals use the same N.
"""
import numpy as np
import matplotlib.pyplot as plt

N = 1000000
P_MAX = 0.11
data_dir = "data/dist_5/generated_code_capacity_data"
RESULTS = {
    "PLUT": f"{data_dir}/PLUT_LERs.txt",                        # PLUT_decoder.py: 72.46% table, boundary pure errors
    "MWPM": f"{data_dir}/MWPM_LERs.txt",
    "NN": "results/dist_5/code_capacity_NN_LERs.txt",           # evaluate_code_capacity.py
}
OUT = f"{data_dir}/code_capacity_d5_LERs.png"


def load(name):
    p, ler = np.loadtxt(RESULTS[name], unpack=True)
    mask = p <= P_MAX + 1e-9  # MWPM file also contains the training point p=0.148
    return p[mask], ler[mask]


def ci999(ler):
    err = 3.291 * np.sqrt(ler * (1 - ler) / N)
    return np.maximum(0, ler - err), np.minimum(1, ler + err)


# Figure-style: serif font, light blue-grey panel, white grid, no frame
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.facecolor": "#EAEAF2",
    "axes.edgecolor": "none",
    "axes.grid": True,
    "grid.color": "white",
    "grid.linewidth": 1.2,
    "axes.axisbelow": True,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
})

# (key, legend label, color, marker, marker size)
SERIES = [
    ("PLUT", "PLUT", "#3cb371", "o", 3),
    ("MWPM", "MWPM", "#d98200", "s", 3),
    ("NN", "NN", "#0b1f8f", "^", 3.5),
]

fig, ax = plt.subplots(figsize=(6.4, 4.6))
ymax = 0
for key, label, color, marker, ms in SERIES:
    p, ler = load(key)
    lo, hi = ci999(ler)
    ymax = max(ymax, hi.max())
    ax.errorbar(p, ler, yerr=[ler - lo, hi - ler], fmt=marker, color=color, ms=ms,
                capsize=3, elinewidth=1.0, capthick=1.0, label=label, zorder=3)

ax.plot([0.05, P_MAX], [0.05, P_MAX], "k--", lw=1.4, label="$p_L = p$", zorder=2)
ax.set_xlim(0.0485, 0.1115)
ax.set_ylim(0, 1.12 * ymax)
ax.set_xlabel("physical error rate", fontsize=12)
ax.set_ylabel("logical $X$ error rate", fontsize=12)
ax.set_title("$d = 5$, code capacity noise", fontsize=13)
ax.tick_params(length=0, labelsize=10)
ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=9)
fig.tight_layout()
plt.savefig(OUT, dpi=300)
print("saved", OUT)
