import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from src.datasets.datasets import SyndromeDataset
from pathlib import Path
from src.models.model import QECNeuralNetwork

with open("configs/models/depolarizing_dist7.yml", "r") as fp:
    model_config = yaml.safe_load(fp)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=QECNeuralNetwork(**model_config["model"])
model.load_state_dict(torch.load("model_outputs/model_weights_d7_depolarizing_normalized_ce.pth",map_location="cpu",weights_only=True))
model.to(device)
model.eval()

p_test = np.round(np.arange(0.07, 0.1501, 0.0025), 4).tolist()
results = []

for p in p_test:
    test_filepath = f"data/dist_7/generated_depolarizing_data/test_data/cnn_d7_depolarizing_p_{p}_test.txt.gz"
    test_dataset = SyndromeDataset(test_filepath, num_syndromes=model_config["model"]["input_dim"])
    test_dl = DataLoader(test_dataset, batch_size=4000, shuffle=False)

    total_errors = 0
    total_samples = 0

    with torch.no_grad():
        for X, y in test_dl:
            X = X.to(device)
            y = y.to(device)
            outputs = model(X)
            logical_pred = torch.argmax(outputs, dim=1)
            total_errors += (logical_pred != y).sum().item()
            total_samples += y.size(0)

    LER = total_errors / total_samples

    print(f"NN Logical Error Rate for p={p}: {LER:.6f}")
    results.append((p, LER))

output_dir = Path("results/dist_7")
output_dir.mkdir(parents=True, exist_ok=True)
np.savetxt(output_dir / "depolarizing_NN_LERs.txt", np.array(results), header="p LER", fmt="%.6f")
