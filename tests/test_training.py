import numpy as np
import pytest

def test_join_never_uses_old_markers(tmp_path):
    from marker_depth.data import join
    row=dict(case='a',split='train',view=0,angle=10,series='b',points=[[3,4],[5,6]],image='cur',mask='mask')
    previous=dict(case_id='a',split='train',view_id=0,angle_deg=10,stent_series='b',depth='a.tif',
                  marker_xy=[[33,32],[12,3]],image='old')
    result=join([row],[previous],tmp_path)
    assert result[0]['points']==row['points'] and result[0]['image']=='cur'
    for old in ([],[previous]*2,[dict(previous,angle_deg=20)],[dict(previous,split='test')]):
        with pytest.raises(ValueError):
            join([row],old,tmp_path)


def test_paired_draws():
    from marker_depth.train import draw
    hashes=set()
    for epoch in range(1,81):
        ix,flips=draw(4101,epoch)
        assert len(set(ix))==len(ix)==858 and min(ix)>=0 and max(ix)<8580
        assert len(flips)==66
        assert np.array_equal(ix,draw(4101,epoch)[0])
        hashes.add(ix.tobytes())
    assert len(hashes)==80 and not np.array_equal(draw(4101,1)[0],draw(4102,1)[0])


def test_flip_sync():
    from marker_depth.data import augment
    import torch
    x=torch.rand(2,1,16,32)
    p=torch.tensor([[[4.,7.],[8.,9.]]]*2)
    for f in range(4):
        a,b,c=augment(x,p,x.clone(),f)
        assert a[0,0,int(b[0,0,1]),int(b[0,0,0])]==x[0,0,7,4]
        for actual,original in zip(augment(a,b,c,f),(x,p,x)):
            torch.testing.assert_close(actual,original)


def test_resume_and_unequal_microbatches(tmp_path):
    import torch
    from marker_depth.train import Trainer, lr, draw_hash
    from marker_depth.losses import objective
    device = torch.device("cpu")
    torch.manual_seed(14)
    batch = (torch.rand(5,1,32,32), torch.tensor([[[1.,3.],[5.,8.]]]*5),
             torch.rand(5,1,32,32))
    a = Trainer("E", 4101, device, 2)
    direct = float(objective(
        a.net.training_outputs(*batch[:2]),batch[-1],"E")["loss"].detach())
    first = a.update(batch, 0)
    assert first["loss"] == pytest.approx(direct, rel=1e-5)
    path = tmp_path / "first.pt"
    a.save(path, {"config": 1})
    b = Trainer("E", 4101, device, 2)
    with pytest.raises(ValueError):
        b.restore(path, {"config": 2})
    b.restore(path, {"config": 1})
    assert a.update(batch, 1) == b.update(batch, 1)
    for m,n in ((a.net,b.net), (a.ema,b.ema)):
        torch.testing.assert_close(m(*batch[:2]),n(*batch[:2]),rtol=0,atol=0)
    assert a.step == b.step == 2 and lr(132)==.001 and lr(5280)==.00001
    assert draw_hash(4101, 1) == draw_hash(4101, 1)
