import numpy as np
import torch
import yaml
from itertools import product
from pathlib import Path
from src.models.model import QECNeuralNetwork

with open("configs/models/depolarizing_dist3.yml", "r") as fp:
    model_config = yaml.safe_load(fp)

model=QECNeuralNetwork(**model_config["model"])
model.load_state_dict(torch.load("model_outputs/model_weights_d3_depolarizing_normalized_ce.pth",map_location="cpu",weights_only=True))
model.eval()

#With only 8 syndrome bits the NN prediction is computed once for each of the 2^8=256 possible syndromes
syndromes=torch.tensor(list(product((0.0,1.0),repeat=model_config["model"]["input_dim"])),dtype=torch.float32)
with torch.no_grad():
    prediction_by_syndrome = torch.argmax(model(syndromes), dim=1).numpy()

p_test = np.round(np.arange(0.07, 0.1501, 0.0025), 4).tolist()
results=[]
weights = 2 ** np.arange(7, -1, -1) #converts each syndrome into its integer index
for p in p_test:
    test_filepath = f"data/dist_3/generated_depolarizing_data/test_data/cnn_d3_depolarizing_p_{p}_test.txt.gz"
    data=np.loadtxt(test_filepath,dtype=np.uint8,usecols=range(18,27)) #syndromes and logical label
    syndromes_test=data[:,:8]
    logical_labels_test=data[:,8]

    logical_pred = prediction_by_syndrome[syndromes_test @ weights]
    LER = np.mean(logical_pred != logical_labels_test)
    print(f"NN Logical Error Rate for p={p}: {LER}")
    results.append((p, LER))

output_dir = Path("results/dist_3")
output_dir.mkdir(parents=True, exist_ok=True)
np.savetxt(output_dir / "depolarizing_NN_LERs.txt",np.array(results),header="p LER",fmt="%.6f")
