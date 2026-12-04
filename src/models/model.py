import torch
from torch import nn

class QECNeuralNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()

        self.lyr1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.Sigmoid()
        self.lyr2 = nn.Linear(hidden_dim, output_dim)


    def forward(self, x):
        y = self.lyr1(x)
        y = self.activation(-y)
        y = self.lyr2(y)
        y = self.activation(-y)
        return y
