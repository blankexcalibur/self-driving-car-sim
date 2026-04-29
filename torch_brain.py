"""
TorchBrain — PyTorch neural network used as the AI car's brain.

Fully connected MLP that maps sensor ray offsets to 4 control outputs
(forward, left, right, reverse). Architecture is configurable via a
network_arch string (e.g. "5,10,8,4").

Outputs are sigmoid-activated (0–1); the car treats values > 0.5 as "pressed".
"""

import torch
import torch.nn as nn

FORWARD_OUTPUT_INDEX = 0
REVERSE_OUTPUT_INDEX = 3


class TorchBrain(nn.Module):
    def __init__(self, sensor_count: int = 7, hidden1: int = 8,
                 hidden2: int = 6, output_size: int = 4,
                 network_arch: str | None = None, **_kwargs) -> None:
        super().__init__()
        self.sensor_count = sensor_count
        self.output_size = output_size
        if network_arch is not None:
            layers = [int(x) for x in network_arch.split(",")]
            # Ensure first layer matches sensor_count
            if layers[0] != sensor_count:
                print(f"[TorchBrain WARNING] network_arch input size {layers[0]} does not match sensor_count {sensor_count}. Overriding to {sensor_count}.")
                layers[0] = sensor_count
            # Ensure last layer matches output_size
            if layers[-1] != output_size:
                print(f"[TorchBrain WARNING] network_arch output size {layers[-1]} does not match output_size {output_size}. Overriding to {output_size}.")
                layers[-1] = output_size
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

        # Bias the output layer so the "forward" neuron (index 0) fires by
        # default.  This ensures most randomly-initialised cars at least drive
        # straight, giving the GA useful fitness signal from generation 1.
        self._bias_forward()

    def _bias_forward(self) -> None:
        """Bias known control outputs when those outputs actually exist."""
        with torch.no_grad():
            output_layer: nn.Linear = self.layers[-1]
            bias_size: int = int(output_layer.bias.shape[0])
            if bias_size > FORWARD_OUTPUT_INDEX:
                output_layer.bias[FORWARD_OUTPUT_INDEX] = 1.0
            if bias_size > REVERSE_OUTPUT_INDEX:
                output_layer.bias[REVERSE_OUTPUT_INDEX] = -1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Validate input shape for MLP
        if x.size(1) != self.sensor_count:
            raise RuntimeError(f"[TorchBrain ERROR] MLP expects input with {self.sensor_count} features, got {x.size(1)}")
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers)-1:
                x = torch.relu(x)
            else:
                x = torch.sigmoid(x)
        return x
