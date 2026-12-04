"""
d=7 NN training loss (normalized cross-entropy, averaged over each epoch) for both noise models.
Run from the project root. Reads results/dist_7/{depolarizing,code_capacity}_train_losses.txt, which train_*.py write.
"""
import numpy as np
import matplotlib.pyplot as plt

results_dir = "results/dist_7"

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

# (file prefix, legend label, color)
SERIES = [
    ("depolarizing", "depolarizing noise", "#0b1f8f"),
    ("code_capacity", "code capacity noise", "#7b3fa0"),
]

fig, ax = plt.subplots(figsize=(6.4, 4.6))
for key, label, color in SERIES:
    epoch, loss = np.loadtxt(f"{results_dir}/{key}_train_losses.txt", unpack=True)
    ax.plot(epoch, loss, color=color, lw=1.8, label=label)

ax.set_xlabel("epoch", fontsize=12)
ax.set_ylabel("training loss", fontsize=12)
ax.set_title("$d = 7$, NN training loss", fontsize=13)
ax.tick_params(length=0, labelsize=10)
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=9)
fig.tight_layout()
plt.savefig(f"{results_dir}/training_loss.png", dpi=300)
print("saved", f"{results_dir}/training_loss.png")
