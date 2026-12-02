"""Legacy FDK loss and case metrics retained as parity references from c8b00be."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import torch
from torch.nn import functional as F


def foreground_dice_bce(logits,target,valid_mask):
    if logits.ndim!=5 or logits.shape[1]!=1 or logits.shape!=target.shape or logits.shape!=valid_mask.shape:
        raise ValueError('Loss expects matching [B,1,D,H,W] tensors')
    if not all(torch.isfinite(x).all() for x in (logits,target,valid_mask)):
        raise ValueError('Nonfinite loss input')
    if not torch.all((target==0)|(target==1)) or not torch.all((valid_mask==0)|(valid_mask==1)):
        raise ValueError('Target and valid_mask must be binary')
    z,y,m=logits.float(),target.float(),valid_mask.float();axes=(1,2,3,4)
    count=m.sum(axes)
    if torch.any(count==0):raise ValueError('No valid voxels in sample')
    p=torch.sigmoid(z)
    bce=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*m).sum(axes)/count
    dice=1-(2*(m*p*y).sum(axes)+1)/((m*p).sum(axes)+(m*y).sum(axes)+1)
    return {'loss':(bce+dice).mean(),'bce':bce.mean(),'dice':dice.mean()}


@dataclass(frozen=True)
class CaseMetrics:
    case_id: str
    group_id: str
    dice: float
    precision: float
    recall: float
    false_positive_mm3: float
    pred_components: int
    target_components: int
    skeleton_distance_mm: float | None
    empty_status: str


def compute_case_metrics(prediction,target,*,case_id,group_id):
    p,y=prediction.mask,target
    if p.shape!=y.shape or not np.isin(p,[0,1]).all() or not np.isin(y,[0,1]).all():
        raise ValueError('Metrics require matching binary original-grid masks')
    p,y=p.astype(bool),y.astype(bool);npred,ny=int(p.sum()),int(y.sum());tp=int((p&y).sum())
    status='none';distance=None
    if not npred and not ny:dice=precision=recall=1.;distance=0.;status='both_empty'
    elif not npred:dice=precision=recall=0.;status='empty_prediction'
    elif not ny:dice=precision=0.;recall=1.;status='empty_target'
    else:
        dice=2*tp/(npred+ny);precision=tp/npred;recall=tp/ny
        points=[]
        for mask in (p,y):
            ijk=np.argwhere(skeletonize(mask,method='lee'))[:,::-1]
            points.append(ijk@prediction.meta.affine_mm[:3,:3].T+prediction.meta.affine_mm[:3,3])
        if not all(len(a) for a in points):status='empty_skeleton'
        else:
            distance=float((cKDTree(points[0]).query(points[1])[0].mean()+cKDTree(points[1]).query(points[0])[0].mean())/2)
    structure=np.ones((3,3,3),bool)
    return CaseMetrics(case_id,group_id,float(dice),float(precision),float(recall),
                       float((npred-tp)*abs(np.linalg.det(prediction.meta.affine_mm[:3,:3]))),
                       int(label(p,structure)[1]),int(label(y,structure)[1]),distance,status)
