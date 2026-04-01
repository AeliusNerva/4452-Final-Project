import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def box_cxcywh_to_xyxy(x):
    cx, cy, w, h = x.unbind(-1)
    return torch.stack([cx - 0.5*w, cy - 0.5*h,
                        cx + 0.5*w, cy + 0.5*h], dim=-1)


def generalized_box_iou(boxes1, boxes2):
    """
    Generalized IoU between all pairs of boxes.
    boxes in [x1, y1, x2, y2] format, values normalized [0, 1].
    """
    # Intersection
    inter_x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    inter_y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h

    # Areas
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union_area = area1[:, None] + area2[None, :] - inter_area

    iou = inter_area / union_area.clamp(min=1e-6)

    # Enclosing box
    enc_x1 = torch.min(boxes1[:, None, 0], boxes2[None, :, 0])
    enc_y1 = torch.min(boxes1[:, None, 1], boxes2[None, :, 1])
    enc_x2 = torch.max(boxes1[:, None, 2], boxes2[None, :, 2])
    enc_y2 = torch.max(boxes1[:, None, 3], boxes2[None, :, 3])
    enc_area = (enc_x2 - enc_x1).clamp(min=0) * (enc_y2 - enc_y1).clamp(min=0)

    giou = iou - (enc_area - union_area) / enc_area.clamp(min=1e-6)
    return giou


class HungarianMatcher(nn.Module):
    """
    Matches predicted boxes to ground truth using the Hungarian algorithm.
    """
    def __init__(self, cost_class=1.0, cost_bbox=5.0, cost_giou=2.0):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou

    @torch.no_grad()
    def forward(self, outputs, targets):
        """
        Returns list of (pred_idx, gt_idx) tuples for each image in the batch.
        """
        B, num_queries = outputs['pred_logits'].shape[:2]
        pred_logits = outputs['pred_logits'].flatten(0, 1).softmax(-1)  # [B*Q, C]
        pred_boxes = outputs['pred_boxes'].flatten(0, 1)                 # [B*Q, 4]

        tgt_ids = torch.cat([t['labels'] for t in targets])
        tgt_boxes = torch.cat([t['boxes'] for t in targets])

        # Classification cost
        cost_class = -pred_logits[:, tgt_ids]

        # L1 box cost
        cost_bbox = torch.cdist(pred_boxes, tgt_boxes, p=1)

        # GIoU cost
        pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
        tgt_xyxy = box_cxcywh_to_xyxy(tgt_boxes)
        cost_giou = -generalized_box_iou(pred_xyxy, tgt_xyxy)

        # Total cost matrix
        C = (self.cost_class * cost_class +
             self.cost_bbox * cost_bbox +
             self.cost_giou * cost_giou)
        C = C.view(B, num_queries, -1).cpu()

        # Split by number of targets per image and run Hungarian matching
        sizes = [len(t['boxes']) for t in targets]
        indices = [linear_sum_assignment(c[i])
                   for i, c in enumerate(C.split(sizes, -1))]

        return [(torch.as_tensor(i, dtype=torch.int64),
                 torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]


class RTDETRCriterion(nn.Module):
    """
    Computes RT-DETR training loss.
    """
    def __init__(self, num_classes, matcher,
                 weight_dict=None,
                 losses=('labels', 'boxes')):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.losses = losses

        if weight_dict is None:
            self.weight_dict = {
                'loss_ce': 1.0,
                'loss_bbox': 5.0,
                'loss_giou': 2.0
            }
        else:
            self.weight_dict = weight_dict

    def loss_labels(self, outputs, targets, indices):
        pred_logits = outputs['pred_logits']  # [B, Q, C]
        B, Q, C = pred_logits.shape
        device = pred_logits.device

        target_classes = torch.full((B, Q), self.num_classes,
                                    dtype=torch.int64, device=device)

        for i, (pred_idx, tgt_idx) in enumerate(indices):
            target_classes[i, pred_idx] = targets[i]['labels'][tgt_idx]

        loss_ce = F.cross_entropy(
            pred_logits.flatten(0, 1),
            target_classes.flatten(0, 1),
            ignore_index=self.num_classes
        )
        return {'loss_ce': loss_ce}

    def loss_boxes(self, outputs, targets, indices):
        pred_boxes = outputs['pred_boxes']
        device = pred_boxes.device

        src_boxes = []
        tgt_boxes = []

        for i, (pred_idx, tgt_idx) in enumerate(indices):
            if len(pred_idx) == 0:
                continue
            src_boxes.append(pred_boxes[i][pred_idx])
            tgt_boxes.append(targets[i]['boxes'][tgt_idx].to(device))

        if not src_boxes:
            return {
                'loss_bbox': pred_boxes.sum() * 0,
                'loss_giou': pred_boxes.sum() * 0
            }

        src_boxes = torch.cat(src_boxes)
        tgt_boxes = torch.cat(tgt_boxes)

        loss_bbox = F.l1_loss(src_boxes, tgt_boxes)

        src_xyxy = box_cxcywh_to_xyxy(src_boxes)
        tgt_xyxy = box_cxcywh_to_xyxy(tgt_boxes)
        giou = generalized_box_iou(src_xyxy, tgt_xyxy)
        loss_giou = 1 - giou.diagonal().mean()

        return {'loss_bbox': loss_bbox, 'loss_giou': loss_giou}

    def forward(self, outputs, targets):
        # Use last layer predictions for matching
        last_outputs = {
            'pred_logits': outputs['pred_logits'][-1],
            'pred_boxes': outputs['pred_boxes'][-1]
        }
        indices = self.matcher(last_outputs, targets)

        total_losses = {}
        for loss_name in self.losses:
            if loss_name == 'labels':
                total_losses.update(self.loss_labels(last_outputs, targets, indices))
            elif loss_name == 'boxes':
                total_losses.update(self.loss_boxes(last_outputs, targets, indices))

        # Auxiliary losses from intermediate decoder layers
        for layer_idx in range(len(outputs['pred_logits']) - 1):
            aux_outputs = {
                'pred_logits': outputs['pred_logits'][layer_idx],
                'pred_boxes': outputs['pred_boxes'][layer_idx]
            }
            aux_indices = self.matcher(aux_outputs, targets)
            for loss_name in self.losses:
                if loss_name == 'labels':
                    aux_loss = self.loss_labels(aux_outputs, targets, aux_indices)
                elif loss_name == 'boxes':
                    aux_loss = self.loss_boxes(aux_outputs, targets, aux_indices)
                for k, v in aux_loss.items():
                    total_losses[f'{k}_aux_{layer_idx}'] = v

        return total_losses