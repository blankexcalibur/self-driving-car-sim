import torch
import torch.nn as nn
from torch.func import stack_module_state, functional_call
from torch import vmap

class DummyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(5, 2)
    def forward(self, x):
        assert x.dim() == 2
        return self.fc(x)

models = [DummyNet() for _ in range(3)]
inputs = torch.randn(3, 5)

params, buffers = stack_module_state(models)

def fmodel(p, b, x):
    return functional_call(models[0], (p, b), (x.unsqueeze(0),)).squeeze(0)

out = vmap(fmodel)(params, buffers, inputs)
print(out.shape)
