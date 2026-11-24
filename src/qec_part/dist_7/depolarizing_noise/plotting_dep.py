import numpy as np
import matplotlib.pyplot as plt

N = 1000000
data_dir = "data/dist_7/generated_depolarizing_data"

def load(name):
    p, ler = np.loadtxt(f"{data_dir}/{name}_LERs.txt", unpack=True)
    mask = p <= 0.15
    return p[mask], ler[mask]

def ci999(ler):
    err = 3.291 * np.sqrt(ler * (1 - ler) / N)
    return np.maximum(0, ler - err), np.minimum(1, ler + err)

fig, ax = plt.subplots(figsize=(6, 4.5))
for name, color, marker, ms in [("PLUT", "green", "o", 3), ("MWPM", "orange", "s", 2)]:
    p, ler = load(name)
    lo, hi = ci999(ler)
    ax.errorbar(p, ler, yerr=[ler - lo, hi - ler], fmt=marker, color=color, ms=ms, capsize=4, elinewidth=1.2, label=name)

ax.plot([0.07, 0.15], [0.07, 0.15], "k--", label="$p_L = p$")
ax.set_xlabel("Physical error rate $p$")
ax.set_ylabel("Logical error rate")
ax.set_title("Depolarizing noise, d=7")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
plt.savefig(f"{data_dir}/depolarizing_d7_LERs.png", dpi=300)
plt.show()
