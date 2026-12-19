"""Exposure-aware decomposition, layer-adaptive fusion and GICE objectives."""
import torch
from torch import nn
from torch.nn import functional as F


class ExposureDecomposition(nn.Module):
    """Appendix B, E = D(I), C = I - E. Both inputs and E use [0, 1]."""

    def __init__(self, width=64):
        super().__init__()
        layers = []
        channels = (3, width, width, width, 3)
        for i, (src, dst) in enumerate(zip(channels, channels[1:])):
            layers.extend([
                nn.ReflectionPad2d(1),
                nn.Conv2d(src, dst, 3, stride=1, padding=0),
                nn.ReLU() if i < 3 else nn.Sigmoid(),
            ])
        self.net = nn.Sequential(*layers)

    def forward(self, image):
        exposure = self.net(image)
        return exposure, image - exposure


class ConditionEncoder(nn.Module):
    """Independent learned pyramids for E and C, matching SD-Turbo down blocks."""

    def __init__(self, widths):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
        )
        self.stages = nn.ModuleList()
        previous = 32
        for index, width in enumerate(widths):
            stride = 2 if index < len(widths) - 1 else 1
            self.stages.append(nn.Sequential(
                nn.Conv2d(previous, width, 3, stride=stride, padding=1), nn.SiLU(),
                nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            ))
            previous = width

    def forward(self, component):
        x = self.stem(component)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class AdaptiveInjection(nn.Module):
    """Eqs. (6)-(9). Each layer has its own projections, gate, Z and eta."""

    def __init__(self, feature_channels, hidden_channels):
        super().__init__()
        self.project_e = nn.Conv2d(feature_channels, hidden_channels, 1)
        self.project_c = nn.Conv2d(feature_channels, hidden_channels, 1)
        self.gate = nn.Conv2d(3 * hidden_channels, 2, 1)
        self.zero_conv = nn.Conv2d(hidden_channels, hidden_channels, 1)
        nn.init.zeros_(self.zero_conv.weight)
        nn.init.zeros_(self.zero_conv.bias)
        # Zeroing both eta and Z would block all gradients through this adapter.
        self.eta = nn.Parameter(torch.ones(()))

    @staticmethod
    def _match(x, hidden):
        if x.shape[-2:] != hidden.shape[-2:]:
            x = F.interpolate(x, size=hidden.shape[-2:], mode="bilinear", align_corners=False)
        return x.to(hidden.dtype)

    def fuse(self, hidden, feature_e, feature_c):
        e = self._match(self.project_e(feature_e), hidden)
        c = self._match(self.project_c(feature_c), hidden)
        logits = self.gate(torch.cat((hidden, e, c), dim=1))
        alpha = logits.float().softmax(dim=1).to(hidden.dtype)
        fused = alpha[:, :1] * e + alpha[:, 1:] * c
        return fused, alpha

    def forward(self, hidden, feature_e, feature_c):
        fused, _ = self.fuse(hidden, feature_e, feature_c)
        return hidden + self.eta * self.zero_conv(fused).to(hidden.dtype)


def edge_aware_smoothness(image, exposure, kappa=10.0):
    """Eqs. (2)-(3). Forward differences with zero gradient at the boundary."""
    def gradient_l1(x):
        dx = F.pad(x[..., 1:] - x[..., :-1], (0, 1, 0, 0))
        dy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
        return dx.abs() + dy.abs()

    weight = torch.exp(-kappa * gradient_l1(image.float()).sum(dim=1, keepdim=True))
    return (weight * gradient_l1(exposure.float())).mean()


def gice_losses(outputs, image_i, image_j, target, *, kappa=10.0,
                lambda_smooth=0.1, lambda_con=1.0, lambda_enh=1.0):
    """Eqs. (2)-(5), (10)-(11). Only the final output sees the pseudo-GT."""
    smooth = (edge_aware_smoothness(image_i, outputs["E_i"], kappa)
              + edge_aware_smoothness(image_j, outputs["E_j"], kappa))
    con = F.l1_loss(outputs["C_i"].float(), outputs["C_j"].float())
    decomp = lambda_smooth * smooth + lambda_con * con
    enh = F.mse_loss(outputs["enhanced"].float(), target.float())
    return {"smooth": smooth, "con": con, "decomp": decomp, "enh": enh,
            "total": decomp + lambda_enh * enh}
