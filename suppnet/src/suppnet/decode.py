import torch


def expectation(x,logits=True):
    p=x.softmax(-1) if logits else x
    return p@torch.arange(p.shape[-1],device=p.device,dtype=p.dtype)
