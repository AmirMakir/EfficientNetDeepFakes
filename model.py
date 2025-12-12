import torch.nn as nn
import torch
from math import ceil

BASE_CONFIG = [
    (1, 16, 1, 1, 3),
    (6, 24, 2, 2, 3),
    (6, 40, 2, 2, 5),
    (6, 80, 3, 2, 3),
    (6, 112, 3, 1, 5),
    (6, 192, 4, 2, 5),
    (6, 320, 1, 1, 3),
]


class ConvBNAct(nn.Module):
    def __init__(self, in_c, out_c, k, s=1, p=0, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, s, p, groups=groups, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class SqueezeExcite(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = channels // reduction
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.se(x)


class MBConv(nn.Module):
    def __init__(self, in_c, out_c, k, s, expand_ratio, se_ratio=4, survival_prob=0.8):
        super().__init__()

        self.use_skip = (in_c == out_c and s == 1)
        self.survival_prob = survival_prob

        hidden_c = in_c * expand_ratio
        layers = []

        if expand_ratio != 1:
            layers.append(ConvBNAct(in_c, hidden_c, 1))

        layers.append(
            ConvBNAct(
                hidden_c,
                hidden_c,
                k,
                s,
                p=k // 2,
                groups=hidden_c
            )
        )

        layers.append(SqueezeExcite(hidden_c, se_ratio))

        layers.append(
            nn.Sequential(
                nn.Conv2d(hidden_c, out_c, 1, bias=False),
                nn.BatchNorm2d(out_c)
            )
        )

        self.block = nn.Sequential(*layers)

    def stochastic_depth(self, x):
        if not self.training:
            return x
        keep = (
                torch.rand(x.shape[0], 1, 1, 1, device=x.device)
                < self.survival_prob
        )
        return x / self.survival_prob * keep

    def forward(self, x):
        out = self.block(x)
        if self.use_skip:
            return x + self.stochastic_depth(out)
        return out


class EfficientNet(nn.Module):
    def __init__(self, num_classes=1, dropout=0.4, width_factor=1.0, depth_factor=1.0):
        super().__init__()

        out_c = int(32 * width_factor)
        self.stem = ConvBNAct(3, out_c, 3, s=2, p=1)

        layers = []
        in_c = out_c

        total_blocks = sum(ceil(n * depth_factor) for _, _, n, _, _ in BASE_CONFIG)
        block_id = 0

        for t, c, n, s, k in BASE_CONFIG:
            out_c = self._round_channels(c * width_factor)
            repeats = ceil(n * depth_factor)

            for i in range(repeats):
                survival_prob = 1.0 - (block_id / total_blocks) * 0.2
                layers.append(
                    MBConv(
                        in_c,
                        out_c,
                        k,
                        s if i == 0 else 1,
                        expand_ratio=t,
                        survival_prob=survival_prob
                    )
                )
                in_c = out_c
                block_id += 1

        self.blocks = nn.Sequential(*layers)

        last_c = self._round_channels(1280 * width_factor)
        self.head = ConvBNAct(in_c, last_c, 1)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(last_c, num_classes)
        )

    def _round_channels(self, c, divisor=8):
        return int(ceil(c / divisor) * divisor)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        x = self.pool(x)
        x = x.flatten(1)
        return self.classifier(x)


device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = EfficientNet(2, width_factor=1, depth_factor=1.1).to(device)
print(sum(p.numel() for p in model.parameters() if p.requires_grad))