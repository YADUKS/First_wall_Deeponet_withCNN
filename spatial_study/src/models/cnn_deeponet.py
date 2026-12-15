"""Residual CNN branch with a coordinate-query DeepONet trunk."""
import torch
from torch import nn
from .deeponet import dense_network


class ResidualBlock(nn.Module):
    """Depthwise spatial mixing and two pointwise channel projections."""
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.GroupNorm(8, channels),
            nn.Conv2d(channels, 2*channels, 1), nn.SiLU(),
            nn.Conv2d(2*channels, channels, 1))

    def forward(self, x):
        return x + self.net(x)


class CNNBranch(nn.Module):
    def __init__(self, input_channels, grid_ny, grid_nx, channels, projection, latent):
        super().__init__()
        stages = [nn.Conv2d(input_channels, channels[0], 3, padding=1),
                  ResidualBlock(channels[0])]
        for a, b in zip(channels, channels[1:]):
            stages.extend([nn.Conv2d(a, b, 3, stride=2, padding=1),
                           ResidualBlock(b)])
        self.encoder = nn.Sequential(*stages)
        h, w = grid_ny, grid_nx
        for _ in channels[1:]:
            h, w = (h+1)//2, (w+1)//2
        # Flatten retains absolute spatial positions, unlike global averaging.
        self.project = nn.Sequential(nn.Flatten(), nn.Linear(channels[-1]*h*w, projection),
                                     nn.SiLU(), nn.Linear(projection, latent))

    def forward(self, x):
        return self.project(self.encoder(x))


class CNNDeepONet(nn.Module):
    def __init__(self, grid_ny, grid_nx, input_channels, trunk_hidden, latent,
                 trunk_activation, channels=(24,32,48,64,96), projection=192,
                 output_mode="temperature", trunk_in=3):
        super().__init__()
        if input_channels not in (5,9) or output_mode != "temperature":
            raise ValueError("CNN DeepONet requires 5 or 9 inputs and temperature mode")
        self.model_kind = "deeponet"
        self.output_mode = output_mode
        self.grid_shape = (grid_ny, grid_nx)
        self.architecture = dict(branch_type="cnn", grid_ny=grid_ny, grid_nx=grid_nx,
            input_channels=input_channels, trunk_hidden=list(trunk_hidden), latent=latent,
            trunk_activation=trunk_activation, channels=list(channels), projection=projection,
            output_mode=output_mode, trunk_in=trunk_in)
        self.branch = CNNBranch(input_channels, grid_ny, grid_nx, channels, projection, latent)
        self.trunk = dense_network([trunk_in,*trunk_hidden,latent], trunk_activation)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward_from_branch(self, branch_features, trunk_input):
        return torch.einsum("bk,bnk->bn", branch_features,self.trunk(trunk_input)) + self.bias

    def forward(self, branch_input, trunk_input):
        if trunk_input.ndim == 2:
            trunk_input = trunk_input.unsqueeze(0).expand(len(branch_input),-1,-1)
        return self.forward_from_branch(self.branch(branch_input),trunk_input)
