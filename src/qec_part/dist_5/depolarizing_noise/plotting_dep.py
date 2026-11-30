"""
d=5 depolarizing noise: PLUT, MWPM and NN logical error rates.
Run from the project root. Uses existing evaluation results only (nothing is retrained or re-evaluated).

Logical-error convention (identical for all curves): a decoding attempt fails iff the residual error
(physical error * full correction) has a logical X or logical Z component. For the NN this equals
"predicted logical class != true logical class".
All curves use the same 10^6 test samples per p (identical physical errors and syndromes), so the
99.9% binomial confidence intervals use the same N.
"""
import numpy as np
import matplotlib.pyplot as plt

N = 1000000
P_MAX = 0.15
data_dir = "data/dist_5/generated_depolarizing_data"
RESULTS = {
    "PLUT": f"{data_dir}/PLUT_LERs.txt",                        # PLUT_decoder_dep.py: 0.98% table, boundary pure errors
    "MWPM": f"{data_dir}/MWPM_LERs.txt",
    "NN": "results/dist_5/depolarizing_NN_LERs.txt",                 # evaluate_depolarizing.py
}
OUT = f"{data_dir}/depolarizing_d5_LERs.png"


def load(name):
    p, ler = np.loadtxt(RESULTS[name], unpack=True)
    mask = p <= P_MAX + 1e-9  # MWPM file also contains the training point p=0.158
    return p[mask], ler[mask]


def ci999(ler):
    err = 3.291 * np.sqrt(ler * (1 - ler) / N)
    return np.maximum(0, ler - err), np.minimum(1, ler + err)


# Figure-6-like style: serif font, light blue-grey panel, white grid, no frame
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
for key, label, color, marker, ms in SERIES:
    p, ler = load(key)
    lo, hi = ci999(ler)
    ax.errorbar(p, ler, yerr=[ler - lo, hi - ler], fmt=marker, color=color, ms=ms,
                capsize=3, elinewidth=1.0, capthick=1.0, label=label, zorder=3)

ax.plot([0.07, P_MAX], [0.07, P_MAX], "k--", lw=1.4, label="$p_L = p$", zorder=2)
ax.set_xlim(0.0685, 0.1515)
ax.set_ylim(0, 0.35)
ax.set_xlabel("physical error rate", fontsize=12)
ax.set_ylabel("logical error rate", fontsize=12)
ax.set_title("$d = 5$, depolarizing noise", fontsize=13)
ax.tick_params(length=0, labelsize=10)
ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=9)
fig.tight_layout()
plt.savefig(OUT, dpi=300)
print("saved", OUT)
