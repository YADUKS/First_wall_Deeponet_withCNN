# Adapted from prajwal1798/Feature_Extraction, src/models/fno.py (GPL-3.0).
# =============================================================================
# FNO: TWO-DIMENSIONAL FOURIER NEURAL OPERATOR (Li et al. 2021)
#
# Input : channels on the 128 x 96 learning grid, shape (B, C, Ny, Nx)
#           temperature mode   : [phi_hat, x/Lx, y/Ly, m_hat, q_hat]   C = 5
#           flux_factored mode : [phi_hat, x/Lx, y/Ly, m_hat]          C = 4
#         m_hat, q_hat are the normalized mass flow and heat flux, broadcast
#         as constant fields (same normalization as the DeepONet branch).
# Output: 1 channel, shape (B, 1, Ny, Nx)
#
#   v_0     = P a                              lift: 1x1 convolution C -> width
#   (zero-pad the grid by "padding" points on the top and right)
#   v_{l+1} = sigma( K_l v_l + W_l v_l ),      l = 0 .. blocks-1
#             (no sigma after the last block)
#   out     = Q2 sigma( Q1 v_L )               project: width -> 64 -> 1
#
#   K_l v = IFFT( R_l . FFT(v) )   keep the lowest modes_y x modes_x
#                                  frequencies, multiply by learned complex R_l
#   W_l v                          pointwise 1x1 convolution
#
# The mask is NOT an input: it only enters the loss (as for DeepONet).
# =============================================================================
import torch
import torch.nn as nn

from .deeponet import activation_layer


class SpectralConv2d(nn.Module):
    """K v = IFFT(R . FFT(v)); separate weights for the +k_y and -k_y corners."""
    def __init__(self, in_channels, out_channels, modes_y, modes_x):
        super().__init__()
        self.out_channels = out_channels
        self.modes_y = modes_y
        self.modes_x = modes_x
        scale = 1.0 / (in_channels * out_channels)
        shape = (in_channels, out_channels, modes_y, modes_x)
        self.weight_positive = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))
        self.weight_negative = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))

    @staticmethod
    def multiply_modes(modes, weights):
        return torch.einsum("bixy,ioxy->boxy", modes, weights)

    def forward(self, field):
        batch, _, ny, nx = field.shape
        my, mx = self.modes_y, self.modes_x
        if 2 * my > ny or mx > nx // 2 + 1:
            raise ValueError("Retained Fourier modes exceed the (padded) grid.")
        fourier = torch.fft.rfft2(field)
        out = torch.zeros(batch, self.out_channels, ny, nx // 2 + 1, dtype=torch.cfloat, device=field.device)
        out[:, :, :my, :mx] = self.multiply_modes(fourier[:, :, :my, :mx], self.weight_positive)
        out[:, :, -my:, :mx] = self.multiply_modes(fourier[:, :, -my:, :mx], self.weight_negative)
        return torch.fft.irfft2(out, s=(ny, nx))


class FNO2d(nn.Module):
    def __init__(self, input_channels, modes_y, modes_x, width, padding, blocks=4,
                 activation="gelu", grid_ny=96, grid_nx=128, output_mode="temperature",
                 projection=64):
        super().__init__()
        self.model_kind = "fno"
        self.architecture = {
            "input_channels": input_channels, "modes_y": modes_y, "modes_x": modes_x,
            "width": width, "padding": padding, "blocks": blocks, "activation": activation,
            "grid_ny": grid_ny, "grid_nx": grid_nx, "output_mode": output_mode,
            "projection": projection,
        }
        self.padding = padding
        self.grid_shape = (grid_ny, grid_nx)
        self.output_mode = output_mode
        self.input_layer = nn.Conv2d(input_channels, width, kernel_size=1)
        self.spectral_layers = nn.ModuleList(
            SpectralConv2d(width, width, modes_y, modes_x) for _ in range(blocks))
        self.local_layers = nn.ModuleList(nn.Conv2d(width, width, kernel_size=1) for _ in range(blocks))
        self.act = activation_layer(activation)
        self.output_layer_1 = nn.Conv2d(width, projection, kernel_size=1)
        self.output_layer_2 = nn.Conv2d(projection, 1, kernel_size=1)

    @property
    def bias(self):
        """Scalar output bias, initialised like the DeepONet bias b_0."""
        return self.output_layer_2.bias

    def forward(self, field):
        field = self.input_layer(field)
        if self.padding > 0:
            field = nn.functional.pad(field, (0, self.padding, 0, self.padding))
        for index, (spectral, local) in enumerate(zip(self.spectral_layers, self.local_layers)):
            field = spectral(field) + local(field)
            if index < len(self.spectral_layers) - 1:
                field = self.act(field)
        if self.padding > 0:
            field = field[:, :, :-self.padding, :-self.padding]
        return self.output_layer_2(self.act(self.output_layer_1(field)))
