import yaml
import numpy as np
import torch

from src.datasets.datasets import create_dataloaders
from src.models.model import QECNeuralNetwork
from src.train import train_epoch
from pathlib import Path

with open("configs/models/ccn_dist7.yml", "r") as fp:
    model_config = yaml.safe_load(fp)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(564)
print(f"Using device: {device}")


p_train = 0.1375

#datasets made by data_gen_code_cap.py (gzip-compressed text, read directly by np.loadtxt)
train_filepath = f"data/dist_7/generated_code_capacity_data/train_data/cnn_d7_X_p_{p_train}_train.txt.gz"
test_filepath = f"data/dist_7/generated_code_capacity_data/test_data/cnn_d7_X_p_{p_train}_test.txt.gz"

train_dl,test_dl= create_dataloaders(train_filepath, test_filepath, model_config["model"]["input_dim"])
X_batch, y_batch = next(iter(train_dl))

print("Input batch shape:", X_batch.shape)
print("Label batch shape:", y_batch.shape)
print("Unique labels:", torch.unique(y_batch))

model=QECNeuralNetwork(model_config["model"]["input_dim"], model_config["model"]["hidden_dim"], model_config["model"]["output_dim"])
model=model.to(device)
print(model)

optimizer=torch.optim.SGD(model.parameters(),lr=0.03) #40-epoch sweep over 0.03-1.0: lr>=0.3 collapses (constant output), 0.1 stalls at a worse LER, 0.03 keeps improving

def loss_fn(outputs, targets):
    probs = outputs / outputs.sum(dim=1, keepdim=True)
    correct_probs = probs.gather(1, targets.unsqueeze(1))
    return -torch.log(correct_probs.clamp_min(1e-8)).mean()


num_epochs = 600 #the saved d=7 model was trained as 300 + 300 epochs in two chunks (same recipe, different shuffling), so a single 600-epoch run gives a very similar, not identical, model
train_losses = []

for epoch in range(num_epochs):
    train_loss = train_epoch(model, train_dl, optimizer, loss_fn, device)
    train_losses.append(train_loss)
    print(f"Epoch {epoch+1}: Loss = {train_loss:.6f}")


results_dir = Path("results/dist_7")
results_dir.mkdir(parents=True, exist_ok=True)
np.savetxt(results_dir / "code_capacity_train_losses.txt", np.column_stack((np.arange(1, num_epochs + 1), train_losses)), header="epoch loss", fmt=["%d", "%.6f"])

output_dir= Path("model_outputs")
output_dir.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), output_dir / "model_weights_d7_code_capacity_normalized_ce.pth")
print("Model saved successfully.")
