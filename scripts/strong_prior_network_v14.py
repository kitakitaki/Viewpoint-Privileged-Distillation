"""Deployment network definition; no dataset, geometry or training-file reads."""

from torch import nn

from train_shape_refiner_v2 import GlobalShapeNet
from train_two_dataset_v3 import centre


class DeployedResidualShapeNet(GlobalShapeNet):
    def __init__(self):
        super().__init__()
        self.e0[0] = nn.Conv2d(5, 24, 3, padding=1)

    def forward(self, x):
        mask = x[:, 4]
        return super().forward(x, mask) + 2 * centre(x[:, 3] * 80, mask)

    def shape_forward(self, x):
        return self.forward(x)
