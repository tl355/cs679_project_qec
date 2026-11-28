from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.models.model import QECNeuralNetwork

base = Path("data/dist_5/generated_code_capacity_data")
with open("configs/models/ccn_dist5.yml") as f:
    model = QECNeuralNetwork(**yaml.safe_load(f)["model"])

state = torch.load("model_outputs/model_weights_dist_5.pth", map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()

# Predict once for each of the 4096 possible 12-bit syndromes.
syndromes = torch.tensor(list(product((0.0, 1.0), repeat=12)), dtype=torch.float32)
with torch.inference_mode():
    prediction_by_syndrome = model(syndromes).argmax(dim=1).numpy()

p_values = np.round(np.arange(0.05, 0.1101, 0.0025), 4).tolist()
# p_values.append(0.148)
rows = []
for p in p_values:
    test_file = base / "test_data" / f"cnn_d5_X_p_{p}_test.txt"
    data = np.loadtxt(
        test_file,
        dtype=np.uint8,
        usecols=tuple(range(25, 38)),
        ndmin=2,
    )
    syndrome_columns = data[:, :12]
    labels = data[:, 12]
    weights = 1 << np.arange(11, -1, -1)
    syndrome_index = syndrome_columns @ weights
    ler = np.mean(prediction_by_syndrome[syndrome_index] != labels)
    rows.append((p, ler))

results = np.array(rows)
Path("results/dist_5").mkdir(parents=True, exist_ok=True)
np.savetxt("results/dist_5/X_LERs.txt", results, header="p LER", fmt="%.5f")

fig, ax = plt.subplots()
ax.plot(*results.T, "o-", markersize=3, label="Neural network")
for name, style in [("MWPM", "--"), ("PLUT", ":")]:
    baseline = np.loadtxt(base / f"{name}_LERs.txt")
    p, ler = baseline[np.isin(baseline[:, 0], p_values)].T
    ax.plot(p, ler, style, label=name)

ax.set(xlabel="Physical X error rate", ylabel="Logical X error rate", title="d = 5")
ax.legend()
fig.savefig("results/dist_5/X_LERs.png", dpi=180, bbox_inches="tight")