from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.models.model import QECNeuralNetwork

base = Path("data/dist_7/generated_code_capacity_data")
with open("configs/models/ccn_dist7.yml") as f:
    model_config = yaml.safe_load(f)["model"]
model = QECNeuralNetwork(**model_config)
num_syndromes = model_config["input_dim"]

state = torch.load("model_outputs/model_weights_dist_7_cp.pth", map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()

p_values = sorted(
    np.round(np.arange(0.05, 0.1101, 0.0025), 4).tolist()
    + [0.135, 0.1375, 0.14]
)
bit_positions = np.arange(num_syndromes - 1, -1, -1, dtype=np.uint32)
weights = np.left_shift(np.uint32(1), bit_positions)
prediction_cache = np.full(1 << num_syndromes, 255, dtype=np.uint8)
prediction_batch_size = 8192
rows = []
for p in p_values:
    test_file = base / "test_data" / f"cnn_d7_X_p_{p}_test.txt"
    data = np.loadtxt(
        test_file,
        dtype=np.uint8,
        usecols=tuple(range(49, 49 + num_syndromes + 1)),
        ndmin=2,
    )
    syndrome_columns = data[:, :num_syndromes]
    labels = data[:, num_syndromes]
    syndrome_codes = syndrome_columns @ weights
    unique_codes = np.unique(syndrome_codes)
    missing_codes = unique_codes[prediction_cache[unique_codes] == 255]

    for start in range(0, len(missing_codes), prediction_batch_size):
        codes = missing_codes[start:start + prediction_batch_size]
        syndromes = ((codes[:, None] >> bit_positions) & 1).astype(np.float32)
        with torch.inference_mode():
            predictions = model(torch.from_numpy(syndromes)).argmax(dim=1).numpy()
        prediction_cache[codes] = predictions

    ler = np.mean(prediction_cache[syndrome_codes] != labels)
    rows.append((p, ler))

results = np.array(rows)
Path("results/dist_7").mkdir(parents=True, exist_ok=True)
np.savetxt("results/dist_7/X_LERs.txt", results, header="p LER", fmt="%.5f")

fig, ax = plt.subplots()
ax.plot(*results.T, "o-", markersize=3, label="Neural network")
for name, style in [("MWPM", "--"), ("PLUT", ":")]:
    baseline = np.loadtxt(base / f"{name}_LERs.txt")
    p, ler = baseline[np.isin(baseline[:, 0], p_values)].T
    ax.plot(p, ler, style, label=name)

ax.set(xlabel="Physical X error rate", ylabel="Logical X error rate", title="d = 7")
ax.legend()
fig.savefig("results/dist_7/X_LERs.png", dpi=180, bbox_inches="tight")