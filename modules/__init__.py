"""
modules package
包含自定义注意力模块
"""
# 从attention子包导入
from .attention import CoordinateAttention, coordinate_attention, CA

# 保留attention.py中的其他模块导入
try:
    from .attention import CBAM, ECA
except ImportError:
    CBAM = None
    ECA = None

__all__ = ['CoordinateAttention', 'coordinate_attention', 'CA', 'CBAM', 'ECA']
