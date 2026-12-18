"""GELU branch and SIREN trunk with the original DeepONet latent product."""
import torch
from torch import nn
from .deeponet import dense_network
from .siren_deeponet import siren_network


class HybridDeepONet(nn.Module):
    def __init__(self, branch_in, branch_hidden, trunk_hidden, latent,
                 trunk_first_omega=30., trunk_hidden_omega=30., trunk_in=3,
                 output_mode='temperature', branch_activation='gelu'):
        super().__init__()
        if branch_activation != 'gelu' or output_mode != 'temperature':
            raise ValueError('Hybrid requires a GELU branch and temperature output.')
        self.model_kind = 'deeponet'
        self.output_mode = output_mode
        self.architecture = dict(branch_type='hybrid', branch_in=branch_in,
            branch_hidden=list(branch_hidden), trunk_hidden=list(trunk_hidden),
            latent=latent, trunk_in=trunk_in, output_mode=output_mode,
            branch_activation=branch_activation, trunk_first_omega=trunk_first_omega,
            trunk_hidden_omega=trunk_hidden_omega)
        # Preserve the original dense-network construction/initialisation for GELU.
        self.branch = dense_network([branch_in, *branch_hidden, latent], 'gelu')
        self.trunk = siren_network(trunk_in, trunk_hidden, latent,
                                   trunk_first_omega, trunk_hidden_omega)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward_from_branch(self, features, trunk_input):
        return torch.einsum('bk,bnk->bn', features, self.trunk(trunk_input)) + self.bias

    def forward(self, branch_input, trunk_input):
        if trunk_input.ndim == 2:
            trunk_input = trunk_input.unsqueeze(0).expand(len(branch_input), -1, -1)
        return self.forward_from_branch(self.branch(branch_input), trunk_input)
