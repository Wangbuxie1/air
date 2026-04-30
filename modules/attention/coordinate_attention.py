"""
坐标注意力 (Coordinate Attention, CA)
论文: Coordinate Attention for Efficient Mobile Networks
https://arxiv.org/abs/2103.02579

适合线性/细长目标（如跑道），通过分离的 H/W 方向注意力保留坐标信息
"""
import torch
import torch.nn as nn


class CoordinateAttention(nn.Module):
    """坐标注意力机制 - 适合线性目标如跑道"""

    def __init__(self, c1, reduction=32):
        """
        Args:
            c1 (int): 输入通道数
            reduction (int): 通道压缩比
        """
        super().__init__()
        self.avg_pool_x = nn.AdaptiveAvgPool2d((1, None))  # 沿 H 方向池化
        self.avg_pool_y = nn.AdaptiveAvgPool2d((None, 1))  # 沿 W 方向池化

        c_mid = max(c1 // reduction, 8)

        # H 方向注意力分支
        self.conv_h = nn.Sequential(
            nn.Conv2d(c1, c_mid, kernel_size=1),
            nn.BatchNorm2d(c_mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_mid, c1, kernel_size=1),
        )

        # W 方向注意力分支
        self.conv_w = nn.Sequential(
            nn.Conv2d(c1, c_mid, kernel_size=1),
            nn.BatchNorm2d(c_mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_mid, c1, kernel_size=1),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): (B, C, H, W)
        Returns:
            (torch.Tensor): (B, C, H, W) 加权后的特征
        """
        b, c, h, w = x.size()

        # H 方向: 沿 W 池化得到 (B, C, H, 1)
        x_h = self.avg_pool_x(x)  # (B, C, H, 1)
        x_h = self.conv_h(x_h)     # (B, C, H, 1)
        x_h = self.sigmoid(x_h)    # (B, C, H, 1)

        # W 方向: 沿 H 池化得到 (B, C, 1, W)
        x_w = self.avg_pool_y(x)  # (B, C, 1, W)
        x_w = self.conv_w(x_w)     # (B, C, 1, W)
        x_w = self.sigmoid(x_w)    # (B, C, 1, W)

        # 相乘得到 2D 权重 (B, C, H, W)
        out = x * x_h * x_w

        return out


# 别名，方便在 yaml 中使用
CA = CoordinateAttention
