import torch.nn.functional as F


def compute_losses(outputs, targets, config=None):
    cfg=config or {}
    c,d,m=outputs
    ctr=F.cross_entropy(c.flatten(0,1).flatten(1),targets["index"].flatten())
    dt=F.mse_loss(d,targets["distance"])
    bce=F.binary_cross_entropy_with_logits(m,targets["mask"],reduction="none")
    focal=((1-bce.neg().exp()).pow(cfg.get("focal_gamma",2))*bce).mean()
    seg=bce.mean()+cfg.get("focal_weight",1.)*focal
    return dict(centerline=ctr,distance=dt,segmentation=seg,bce=bce.mean(),focal=focal,total=ctr+dt+seg)
