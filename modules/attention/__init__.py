"""
attention package
包含各种注意力模块
"""
from .coordinate_attention import CoordinateAttention

# 创建别名以兼容不同命名方式
coordinate_attention = CoordinateAttention
CA = CoordinateAttention

__all__ = ['CoordinateAttention', 'coordinate_attention', 'CA']
