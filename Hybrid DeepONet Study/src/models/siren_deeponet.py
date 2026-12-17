"""SIREN branch and trunk with linear latent outputs and the original inner product.

Initialisation follows Sitzmann et al., NeurIPS 2020:
https://github.com/vsitzmann/siren (first layer +/-1/fan_in; subsequent
weights +/-sqrt(6/fan_in)/omega). Biases retain nn.Linear initialisation.
Frequency factors are fixed configuration values, not trainable parameters.
"""
import math
import torch
from torch import nn


class SineLayer(nn.Module):
    def __init__(self, inputs, outputs, omega, first=False):
        super().__init__()
        if not math.isfinite(omega) or omega <= 0:
            raise ValueError('SIREN frequency must be finite and positive.')
        self.omega = float(omega)
        self.linear = nn.Linear(inputs, outputs)
        bound = 1 / inputs if first else math.sqrt(6 / inputs) / self.omega
        with torch.no_grad():
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, values):
        return torch.sin(self.omega * self.linear(values))


def siren_network(inputs, hidden, latent, first_omega, hidden_omega):
    layers = []
    for index, width in enumerate(hidden):
        layers.append(SineLayer(inputs, width,
                                first_omega if index == 0 else hidden_omega,
                                first=index == 0))
        inputs = width
    output = nn.Linear(inputs, latent)
    with torch.no_grad():
        bound = math.sqrt(6 / inputs) / hidden_omega
        output.weight.uniform_(-bound, bound)
    layers.append(output)
    return nn.Sequential(*layers)


class SirenDeepONet(nn.Module):
    def __init__(self, branch_in, branch_hidden, trunk_hidden, latent,
                 branch_first_omega=30., branch_hidden_omega=30.,
                 trunk_first_omega=30., trunk_hidden_omega=30.,
                 trunk_in=3, output_mode='temperature'):
        super().__init__()
        if not branch_hidden or not trunk_hidden or output_mode != 'temperature':
            raise ValueError('SIREN needs nonempty branch/trunk and temperature mode.')
        self.model_kind = 'deeponet'
        self.output_mode = output_mode
        self.architecture = dict(
            branch_type='siren', branch_in=branch_in,
            branch_hidden=list(branch_hidden), trunk_hidden=list(trunk_hidden),
            latent=latent, trunk_in=trunk_in, output_mode=output_mode,
            branch_first_omega=branch_first_omega, branch_hidden_omega=branch_hidden_omega,
            trunk_first_omega=trunk_first_omega, trunk_hidden_omega=trunk_hidden_omega)
        self.branch = siren_network(branch_in, branch_hidden, latent,
                                    branch_first_omega, branch_hidden_omega)
        self.trunk = siren_network(trunk_in, trunk_hidden, latent,
                                   trunk_first_omega, trunk_hidden_omega)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward_from_branch(self, features, trunk_input):
        return torch.einsum('bk,bnk->bn', features, self.trunk(trunk_input)) + self.bias

    def forward(self, branch_input, trunk_input):
        if trunk_input.ndim == 2:
            trunk_input = trunk_input.unsqueeze(0).expand(len(branch_input), -1, -1)
        return self.forward_from_branch(self.branch(branch_input), trunk_input)
