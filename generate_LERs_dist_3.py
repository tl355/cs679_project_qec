from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.models.model import QECNeuralNetwork

base = Path("data/dist_3/generated_code_capacity_data")
with open("configs/models/ccn_dist3.yml") as f:
    model = QECNeuralNetwork(**yaml.safe_load(f)["model"])

state = torch.load("model_outputs/model_weights_4.pth", map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()

# Predict once for each of the 16 possible four-bit syndromes.
syndromes = torch.tensor(list(product((0.0, 1.0), repeat=4)))
with torch.inference_mode():
    prediction_by_syndrome = model(syndromes).argmax(dim=1).numpy()

p_values = np.round(np.arange(0.05, 0.1101, 0.0025), 4).tolist()
rows = []
for p in p_values:
    test_file = base / "test_data" / f"cnn_d3_X_p_{p}_test.txt"
    s0, s1, s2, s3, labels = np.loadtxt(
        test_file, dtype=np.uint8, usecols=(9, 10, 11, 12, 13), unpack=True
    )
    syndrome_index = 8 * s0 + 4 * s1 + 2 * s2 + s3
    ler = np.mean(prediction_by_syndrome[syndrome_index] != labels)
    rows.append((p, ler))

results = np.array(rows)
Path("results/dist_3").mkdir(parents=True, exist_ok=True)
np.savetxt("results/dist_3/X_LERs.txt", results, header="p LER", fmt="%.5f")

fig, ax = plt.subplots()
ax.plot(*results.T, "o-", markersize=3, label="Neural network")
for name, style in [("MWPM", "--"), ("PLUT", ":")]:
    baseline = np.loadtxt(base / f"{name}_LERs.txt")
    p, ler = baseline[np.isin(baseline[:, 0], p_values)].T
    ax.plot(p, ler, style, label=name)

ax.set(xlabel="Physical X error rate", ylabel="Logical X error rate", title="d = 3")
ax.legend()
fig.savefig("results//dist_3/X_LERs.png", dpi=180, bbox_inches="tight")