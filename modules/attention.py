"""
注意力模块实现
用于支持 trainexp5 模型的自定义注意力机制
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CA(nn.Module):
    """
    Coordinate Attention (CA)
    参考: Coordinate Attention for Efficient Mobile Network Design
    """
    def __init__(self, in_channels, reduction=16):
        super(CA, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        
        hidden_dim = max(8, in_channels // reduction)
        
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.act = nn.SiLU()
        
        self.conv_h = nn.Conv2d(hidden_dim, in_channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(hidden_dim, in_channels, kernel_size=1, stride=1, padding=0)
    
    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        
        # 水平方向和垂直方向的池化
        x_h = self.pool_h(x)  # [N, C, H, 1]
        x_w = self.pool_w(x)  # [N, C, 1, W]
        
        # 将x_w旋转并拼接
        x_w = x_w.permute(0, 1, 3, 2)  # [N, C, W, 1]
        
        # 拼接两个方向的信息
        y = torch.cat([x_h, x_w], dim=2)  # [N, C, H+W, 1]
        
        # 卷积变换
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        
        # 分离两个方向
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)  # [N, C, 1, W]
        
        # 生成注意力权重
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        
        # 应用注意力
        out = identity * a_h * a_w
        
        return out


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (CBAM)
    """
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        
        # Spatial Attention
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # Channel Attention
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        channel_att = self.sigmoid(avg_out + max_out)
        x = x * channel_att
        
        # Spatial Attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_in = torch.cat([avg_out, max_out], dim=1)
        spatial_att = self.sigmoid(self.conv_spatial(spatial_in))
        x = x * spatial_att
        
        return x


class ECA(nn.Module):
    """
    Efficient Channel Attention (ECA)
    """
    def __init__(self, in_channels, gamma=2, b=1):
        super(ECA, self).__init__()
        kernel_size = int(abs((torch.log2(torch.tensor(in_channels, dtype=torch.float32)) + b) / gamma))
        kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = y.transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


# 创建兼容别名 - trainexp5模型保存时使用的类名
coordinate_attention = CA

# 导出所有注意力模块
__all__ = ['CA', 'CBAM', 'ECA', 'coordinate_attention']
