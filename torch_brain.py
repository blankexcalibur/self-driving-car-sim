import torch
import torch.nn as nn
import torch.nn.functional as F

class TorchBrain(nn.Module):
    def __init__(self, sensor_count=7, hidden1=8, hidden2=6, output_size=4, network_arch=None, use_cnn=False):
        super().__init__()
        self.use_cnn = use_cnn
        self.sensor_count = sensor_count
        self.output_size = output_size
        if use_cnn:
            # Advanced CNN for 40x40 grayscale image input
            self.expected_cnn_input = 40 * 40
            self.conv1 = nn.Conv2d(1, 16, kernel_size=5, stride=2)  # 16x18x18
            self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2) # 32x8x8
            self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1) # 64x6x6
            self.fc1 = nn.Linear(64*6*6, 64)
            self.fc2 = nn.Linear(64, 32)
            self.fc3 = nn.Linear(32, output_size)
        elif network_arch is not None:
            layers = [int(x) for x in network_arch.split(",")]
            # Ensure first layer matches sensor_count
            if layers[0] != sensor_count:
                print(f"[TorchBrain WARNING] network_arch input size {layers[0]} does not match sensor_count {sensor_count}. Overriding to {sensor_count}.")
                layers[0] = sensor_count
            self.layers = nn.ModuleList()
            for i in range(len(layers)-1):
                self.layers.append(nn.Linear(layers[i], layers[i+1]))
        else:
            # Default architecture
            self.layers = nn.ModuleList([
                nn.Linear(sensor_count, hidden1),
                nn.Linear(hidden1, hidden2),
                nn.Linear(hidden2, output_size)
            ])

    def forward(self, x):
        if self.use_cnn:
            # Validate input shape
            if x.numel() != x.size(0) * self.expected_cnn_input:
                raise RuntimeError(f"[TorchBrain ERROR] CNN mode expects input of shape (batch, {self.expected_cnn_input}), got {x.shape}")
            x = x.view(-1, 1, 40, 40)
            x = F.relu(self.conv1(x))
            x = F.relu(self.conv2(x))
            x = F.relu(self.conv3(x))
            x = x.view(x.size(0), -1)
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = torch.sigmoid(self.fc3(x))
            return x
        else:
            # Validate input shape for MLP
            if x.size(1) != self.sensor_count:
                raise RuntimeError(f"[TorchBrain ERROR] MLP mode expects input with {self.sensor_count} features (sensor values), got {x.size(1)}")
            for i, layer in enumerate(self.layers):
                x = layer(x)
                if i < len(self.layers)-1:
                    x = F.relu(x)
                else:
                    x = torch.sigmoid(x)
            return x