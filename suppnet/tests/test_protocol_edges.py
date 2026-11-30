import numpy as np
import torch
from skimage.morphology import thin

from suppnet.data import polygon_mask
from suppnet.evaluate import landmarks_metrics
from suppnet.labels import make_labels
from suppnet.losses import compute_ss_losses
from suppnet.model import SuPPNet


def test_arcade_polygon_buffer_is_compatible_with_thinning():
    mask=polygon_mask((32,48),[[3,3,20,3,20,8,3,8]])
    assert mask.flags.writeable and thin(mask).any()


def test_pixel_branch_can_be_removed_completely():
    net=SuPPNet(8,"no_pixel")
    p,b=net(torch.rand(1,1,96,63))
    assert not p and not any("pixel" in name or "pix_" in name for name,_ in net.named_parameters())
    t={k:torch.from_numpy(v)[None] for k,v in make_labels(np.tile([25,39],(96,1))).items()}
    loss=compute_ss_losses(p,b,t,{})
    assert loss["ce"]==loss["dice"]==0
    loss["total"].backward()


def test_pck_is_strict_and_never_guesses_spacing():
    ref={"main":[[0,0],[10,0]]}; pred={"main":[[0,2],[10,3]]}
    x=landmarks_metrics(ref,pred,[.5,1.])
    assert x["M-P"][0]["pck_3mm"] and not x["M-D"][0]["pck_3mm"]
    assert landmarks_metrics(ref,pred,None)["M-D"][0]["pck_3mm"] is None
