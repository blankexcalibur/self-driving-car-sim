import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class Trainer:
    def __init__(self, model, lr=1e-3):
        self.model = model
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.loss_history = []

    def train_batch(self, x, y):
        self.model.train()
        self.optimizer.zero_grad()
        outputs = self.model(x)
        loss = self.criterion(outputs, y)
        loss.backward()
        self.optimizer.step()
        self.loss_history.append(loss.item())
        return loss.item()

    def evaluate(self, x, y):
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(x)
            loss = self.criterion(outputs, y)
        return loss.item(), outputs

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        self.model.load_state_dict(torch.load(path))
        self.model.eval()

    def get_loss_history(self):
        return self.loss_history

# Example usage:
# from torch_brain import TorchBrain
# model = TorchBrain(input_size=1600, output_size=4, use_cnn=True)
# trainer = Trainer(model)
# for epoch in range(epochs):
#     loss = trainer.train_batch(x_batch, y_batch)
#     ...
