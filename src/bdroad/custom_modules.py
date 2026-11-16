"""Coordinate Attention module used by the YOLO11s-P2-CA model.

Why this file exists: a weights file stores the *names* of the building blocks
of the network, not their code. Ultralytics does not ship CoordAtt, so weights
that contain it cannot be opened unless Python already knows the classes below.
`register_custom_modules()` must therefore run BEFORE any weights are loaded.
Registering is harmless for models that do not use the module (YOLO11s, YOLO26s...).

The code is the definition from PROJECT_CONTEXT.md section 3.2 and must stay
identical to the one used for training on Kaggle.
"""

from __future__ import annotations

import sys

import torch
import torch.nn as nn


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAtt(nn.Module):
    def __init__(self, c1=64, c2=None, reduction=32):
        super().__init__()
        channels = c1
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()
        self.conv_h = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        return identity * self.conv_w(x_w.permute(0, 1, 3, 2)).sigmoid() * self.conv_h(x_h).sigmoid()


CUSTOM_CLASSES = (h_sigmoid, h_swish, CoordAtt)
_registered = False


def register_custom_modules() -> None:
    """Make the custom classes visible wherever a weights file may look for them.

    A weights file remembers the module path the class had at training time.
    In a Kaggle notebook that is usually `__main__` (classes typed into a cell),
    or `ultralytics.nn.modules` / `ultralytics.nn.tasks` after the setattr trick
    from PROJECT_CONTEXT.md. All of these places are covered.
    """
    global _registered
    if _registered:
        return
    from ultralytics.nn import modules, tasks

    targets = [modules, tasks]
    main = sys.modules.get("__main__")
    if main is not None:
        targets.append(main)
    for target in targets:
        for cls in CUSTOM_CLASSES:
            if not hasattr(target, cls.__name__):
                setattr(target, cls.__name__, cls)
    _registered = True
