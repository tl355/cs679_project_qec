import yaml
import numpy as np
import torch
from src.datasets.datasets import create_dataloaders
from src.models.model import QECNeuralNetwork
from src.train import train_epoch
from src.evaluate import evaluate


with open("configs/models/ccn_dist7.yml", "r") as fp:
    model_config = yaml.safe_load(fp)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
torch.manual_seed(564)

train_filepath = "data/dist_7/generated_code_capacity_data/train_data/cnn_d7_X_p_0.1375_train.txt"
test_filepath = "data/dist_7/generated_code_capacity_data/test_data/cnn_d7_X_p_0.1375_test.txt"
train_dl, test_dl = create_dataloaders(train_filepath, test_filepath, model_config["model"]["input_dim"], batch_size=100)

model = QECNeuralNetwork(model_config["model"]["input_dim"], model_config["model"]["hidden_dim"], model_config["model"]["output_dim"])
optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
loss_fn = torch.nn.CrossEntropyLoss()

train_losses = []
for epoch in range(500):
    train_loss = train_epoch(model, train_dl, optimizer, loss_fn, device)
    print(f"Epoch {epoch+1}: Loss = {train_loss}")
    train_losses.append(train_loss)
    if (epoch+1) % 50 == 0:
        torch.save(model.state_dict(), f"model_outputs/model_weights_dist_7_epoch{epoch+1}.pth")

test_loss = evaluate(model, test_dl, loss_fn, device)
print(f"Test loss: {test_loss}")

torch.save(model.state_dict(), "model_outputs/model_weights_dist_7.pth")