import torch
import torch.nn as nn
import torch.fft


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  # Fourier modes in x
        self.modes2 = modes2  # Fourier modes in y

        scale = 1 / (in_channels * out_channels)
        self.weights = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def compl_mul2d(self, a, b):
        # a: (B, in, kx, ky), b: (in, out, kx, ky) -> (B, out, kx, ky)
        return torch.einsum("bixy,ioxy->boxy", a, b)

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x, dim=(-2, -1))

        out_ft = torch.zeros(
            B, self.out_channels, x_ft.size(-2), x_ft.size(-1),
            device=x.device, dtype=torch.cfloat
        )

        out_ft[:, :, :self.modes1, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, :self.modes1, :self.modes2], self.weights
        )

        x = torch.fft.irfft2(out_ft, s=(H, W), dim=(-2, -1))
        return x


class FNO2d(nn.Module):
    def __init__(
        self,
        modes1=12,
        modes2=12,
        width=64,
        in_channels=3,   # e.g. (u, x, y)
        out_channels=1,
        n_layers=4,
    ):
        super().__init__()

        self.fc0 = nn.Linear(in_channels, width)

        self.convs = nn.ModuleList([
            SpectralConv2d(width, width, modes1, modes2)
            for _ in range(n_layers)
        ])
        self.ws = nn.ModuleList([
            nn.Conv2d(width, width, 1)
            for _ in range(n_layers)
        ])

        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        # x: (B, H, W, Cin)
        x = self.fc0(x)                   # (B, H, W, width)
        x = x.permute(0, 3, 1, 2)         # (B, width, H, W)

        for conv, w in zip(self.convs, self.ws):
            x = self.act(conv(x) + w(x))

        x = x.permute(0, 2, 3, 1)         # (B, H, W, width)
        x = self.act(self.fc1(x))         # (B, H, W, 128)
        x = self.fc2(x)                   # (B, H, W, out)
        return x
