"""
真实 SIoU 损失模块。
以最小侵入方式替换 Ultralytics 检测任务中的 bbox IoU loss。
"""

from __future__ import annotations

import math

import torch

from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.tal import bbox2dist


class SIoUBboxLoss(BboxLoss):
    """使用真实 SIoU 计算 bbox 回归损失。"""

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        siou = bbox_siou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False)
        loss_iou = ((1.0 - siou) * weight).sum() / target_scores_sum

        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0, device=pred_dist.device)

        return loss_iou, loss_dfl


class SIoUDetectionLoss(v8DetectionLoss):
    """将 Ultralytics 默认 bbox loss 替换为 SIoU。"""

    def __init__(self, model, tal_topk=10):
        super().__init__(model, tal_topk=tal_topk)
        self.bbox_loss = SIoUBboxLoss(self.reg_max).to(self.device)
        self._siou_logged = False

    def __call__(self, preds, batch):
        if not self._siou_logged:
            print("✓ 已启用真实 SIoU bbox loss")
            self._siou_logged = True
        return super().__call__(preds, batch)


def bbox_siou(box1, box2, xywh=True, eps=1e-7):
    """根据 SIoU 论文公式计算 bbox 相似度。"""
    if xywh:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        w1, h1 = w1.clamp_min(eps), h1.clamp_min(eps)
        w2, h2 = w2.clamp_min(eps), h2.clamp_min(eps)
        b1_x1, b1_x2 = x1 - w1 / 2, x1 + w1 / 2
        b1_y1, b1_y2 = y1 - h1 / 2, y1 + h1 / 2
        b2_x1, b2_x2 = x2 - w2 / 2, x2 + w2 / 2
        b2_y1, b2_y2 = y2 - h2 / 2, y2 + h2 / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1 = (b1_x2 - b1_x1).clamp_min(eps)
        h1 = (b1_y2 - b1_y1).clamp_min(eps)
        w2 = (b2_x2 - b2_x1).clamp_min(eps)
        h2 = (b2_y2 - b2_y1).clamp_min(eps)
        x1 = (b1_x1 + b1_x2) / 2
        y1 = (b1_y1 + b1_y2) / 2
        x2 = (b2_x1 + b2_x2) / 2
        y2 = (b2_y1 + b2_y2) / 2

    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * (
        b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
    ).clamp_(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
    ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)

    s_cw = x2 - x1
    s_ch = y2 - y1
    sigma = torch.sqrt(s_cw.pow(2) + s_ch.pow(2) + eps)

    sin_alpha_1 = torch.abs(s_cw) / sigma
    sin_alpha_2 = torch.abs(s_ch) / sigma
    threshold = math.sqrt(2) / 2
    sin_alpha = torch.where(sin_alpha_1 > threshold, sin_alpha_2, sin_alpha_1)
    angle_cost = torch.cos(torch.asin(sin_alpha) * 2 - math.pi / 2)

    rho_x = (s_cw / (cw + eps)).pow(2)
    rho_y = (s_ch / (ch + eps)).pow(2)
    gamma = 2 - angle_cost
    distance_cost = 2 - torch.exp(gamma * -rho_x) - torch.exp(gamma * -rho_y)

    omiga_w = torch.abs(w1 - w2) / torch.maximum(w1, w2)
    omiga_h = torch.abs(h1 - h2) / torch.maximum(h1, h2)
    shape_cost = (1 - torch.exp(-omiga_w)).pow(4) + (1 - torch.exp(-omiga_h)).pow(4)

    return iou - 0.5 * (distance_cost + shape_cost)


def patch_detection_model_with_siou():
    """将 DetectionModel.init_criterion monkey patch 为 SIoU 版本。"""

    def init_criterion(self):
        return SIoUDetectionLoss(self)

    DetectionModel.init_criterion = init_criterion

