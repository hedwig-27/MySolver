import torch
import torch.nn as nn
import torch.fft


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        scale = 1 / (in_channels * out_channels)
        self.weights = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat)
        )

    def compl_mul1d(self, a, b):
        return torch.einsum("bim,iom->bom", a, b)

    def forward(self, x):
        B, C, X = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)

        out_ft = torch.zeros(
            B, self.out_channels, x_ft.size(-1),
            device=x.device, dtype=torch.cfloat
        )
        out_ft[:, :, :self.modes] = self.compl_mul1d(
            x_ft[:, :, :self.modes], self.weights
        )

        x = torch.fft.irfft(out_ft, n=X, dim=-1)
        return x


class FNO1d(nn.Module):
    def __init__(
        self,
        modes=12,
        width=64,
        in_channels=2,     # (u, x)
        out_channels=1,
        n_layers=4,
    ):
        super().__init__()

        self.fc0 = nn.Linear(in_channels, width)

        self.convs = nn.ModuleList([
            SpectralConv1d(width, width, modes)
            for _ in range(n_layers)
        ])
        self.ws = nn.ModuleList([
            nn.Conv1d(width, width, 1)
            for _ in range(n_layers)
        ])

        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        # x: (B, X, 2)
        x = self.fc0(x)
        x = x.permute(0, 2, 1)

        for conv, w in zip(self.convs, self.ws):
            x = self.act(conv(x) + w(x))

        x = x.permute(0, 2, 1)
        x = self.act(self.fc1(x))
        x = self.fc2(x)
        return x
