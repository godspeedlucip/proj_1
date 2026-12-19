import numpy as np
import torch

from marker_refine import cohort as c
from marker_refine.network import ResidualUNet,marker_features,losses
from marker_refine.train import augment,draw
from marker_refine.stage1 import origin,replace,crop
from marker_refine import plan

torch.set_num_threads(2)


def test_exact_paired_draws():
    draws = []
    for e in range(1,81):
        a,f = draw(4101,e)
        assert len(a) == len(set(a)) == 858 and a.min()>=0 and a.max()<8580 and len(f)==66
        assert np.array_equal(a,draw(4101,e)[0])
        draws.append(a.tobytes())
    assert len(set(draws))==80 and not np.array_equal(draw(4101,1)[0],draw(4102,1)[0])


def test_order_off_invalid_and_nested_prompts():
    p = torch.tensor([[[18.,3.],[20.,44.]]])
    f = marker_features(p,64,64,'pair')
    torch.testing.assert_close(f,marker_features(p.flip(1),64,64,'pair'))
    assert f[0,0,3,18]==1 and f[0,2,22,19] > f[0,2,22,62]
    assert f[:,6:].abs().sum()>0
    for k,n in [('off',0),('points',2),('geometry',6)]:
        q = marker_features(p,64,64,k)
        torch.testing.assert_close(f[:,:n],q[:,:n])
        assert not torch.count_nonzero(q[:,n:])
    for bad in [torch.zeros_like(p),p+200,p*float('nan')]:
        assert not torch.count_nonzero(marker_features(bad,64,64,'pair'))


def test_image_only_window_and_round_trip():
    x = torch.zeros(3,1,c.N,c.N)
    x[0,0,10,88] = x[1,0,497,670] = x[2,0,-6,-8] = 1
    xy = origin(x)
    assert xy.tolist()[0]==[0,0] and xy.tolist()[2]==[c.N-c.CROP[1],c.N-c.CROP[0]]
    patch = crop(x,xy)
    torch.testing.assert_close(replace(torch.zeros_like(x),patch,xy),x)
    assert (patch.sum((1,2,3))==1).all()


def test_synchronized_flips():
    b = torch.rand(2,5,*c.CROP)
    p = torch.tensor([[[37.,18.],[54.,211.]]]*2)
    top = torch.tensor([42,57])
    for f in range(4):
        v,q,u = augment(b,p,top,f)
        torch.testing.assert_close(v[:,0,q[0,0,1].long(),q[0,0,0].long()],b[:,0,18,37])
        for x,y in zip((b,p,top),augment(v,q,u,f)):
            torch.testing.assert_close(x,y)


def test_initial_agreement_and_gradients():
    m = ResidualUNet(plan())
    x = torch.rand(2,3,64,64)
    p = torch.tensor([[[15.,5.],[29.,51.]]]*2)
    a,b = m(x,p,torch.tensor([0,5]),'pair')
    z,d = m(x,p*float('nan'),torch.tensor([0,5]),'off')
    torch.testing.assert_close(a,z)
    torch.testing.assert_close(b,d)
    torch.testing.assert_close(a.sigmoid(),x[:,1:2],atol=1.1e-5,rtol=0)
    torch.testing.assert_close(b,x[:,2:3])
    y = torch.rand_like(x[:,:2])
    y[:,0] = y[:,0].round()
    with torch.no_grad():
        m.core.decoder.seg_layers[-1].weight.normal_(0,.05)
    l = losses(*m(x,p,torch.tensor([0,5]),'pair'),y)
    l[0].backward()
    assert torch.isfinite(l).all() and m.condition[0].weight.grad.abs().sum()>0


def test_conversion_and_body_metrics():
    from marker_refine.metrics import to_mm,view_stats
    x = torch.zeros(2,1,96,96)
    x[0,0,10,10] = .72
    x[0,0,80,40] = .8
    x[0,0,20:40,14:28] = .07
    expected = torch.zeros_like(x)
    expected[0,0,10,10] = .72/1.1103
    expected[0,0,80,40] = .8/1.1103
    expected[0,0,20:40,14:28] = .07/.1505
    torch.testing.assert_close(to_mm(x),expected)
    mask = x[:1] > 0
    markers = x[:1] > .5
    body = mask & ~markers
    results = view_stats(body.float(),x[:1],.5,mask,x[:1],to_mm(x[:1]),markers,~markers)
    assert results[0,0]==1. and results[0,1]<1. and results[0,9]==0.


def test_patient_aggregation_uses_per_view_dice_and_pooled_foreground():
    from marker_refine.metrics import by_case,NAMES
    from marker_refine.report import paired
    rows=[]
    for i in range(2):
        r = dict.fromkeys(NAMES,0.)
        r.update(case='case',series='test_series',arm='off',seed='4101',angle=10*(i+1),
                 body_dice=i,fg_sse=i,fg_n=1+2*i,body_n=1)
        rows.append(r)
    stats = by_case(rows,expected=2)[0]
    assert stats['body_dice']==.5 and stats['fg_mse']==.25
    data = np.array([.1,-.1,.3])
    samples = np.random.default_rng(77).integers(0,3,size=(10000,3))
    score = paired(data,samples)
    assert score['wins']==2 and score['losses']==1 and abs(score['delta']-.1)<1e-10


def test_detector_nms_agrees_with_native_decoding():
    from marker_refine.evaluate import phase1_points
    heat = torch.full((1,1,c.N,c.N),-9.)
    heat[0,0,75,24] = 8.
    heat[0,0,76,23] = 7.
    heat[0,0,324,110] = 5.
    pred = phase1_points(lambda _:heat,torch.rand_like(heat))
    assert pred.tolist()==[[[24.,75.],[110.,324.]]]
    heat[0,0,324,110] = -9.
    assert (phase1_points(lambda _:heat,torch.rand_like(heat)) == -1).all()
    heat[0,0,85,24] = 5.  # Distinct maxima, but not a plausible marker pair.
    assert (phase1_points(lambda _:heat,torch.rand_like(heat)) == -1).all()


def test_adaptive_marker_branches_and_skip_alignment():
    from marker_refine.adaptive import adaptive_forward
    from torch.nn import functional as F

    model = ResidualUNet(plan()).eval()
    # Avoid equality by construction from the zero-initialized residual head.
    with torch.no_grad():
        model.core.decoder.seg_layers[-1].weight.normal_(0, .05)
    points = torch.tensor([[[14., 5.], [22., 50.]], [[8., 6.], [31., 54.]]])
    top = torch.tensor([0, 14])
    for h, w in [(64, 48), (65, 49), (62, 48), (64, 47)]:
        inputs = torch.rand(2, 3, h, w)
        sizes, priors = [], []
        hooks = [m.register_forward_hook(lambda m, a, z: sizes.append(z.shape))
                 for m in model.core.encoder.stages[:3]]
        hooks += [m.register_forward_hook(lambda m, a, z: priors.append((a[0], z)))
                  for m in model.condition]
        try:
            logits, depth = adaptive_forward(model, inputs, points, top, 'geometry')
        finally:
            for handle in hooks:
                handle.remove()
        assert logits.shape == depth.shape == (2, 1, h, w)
        prior = marker_features(points, h, w, 'geometry')
        assert len(priors) == len(sizes) == 3
        for shape, (pooled, projected) in zip(sizes, priors):
            torch.testing.assert_close(pooled, F.adaptive_avg_pool2d(prior, shape[-2:]))
            gain, offset = projected.chunk(2, 1)
            assert gain.shape == offset.shape == shape
        if (h, w) == (64, 48):
            torch.testing.assert_close((logits, depth), model(inputs, points, top, 'geometry'))
        if (h, w) == (65, 49):
            (logits.mean() + depth.mean()).backward()
            for layer in model.condition:
                grad = layer.weight.grad
                assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_paths_follow_relocated_manifest():
    row = dict(image='/old/phase1_400_6/stacked/image.tif', mask='/old/phase1_400_6/stacked/mask.tif')
    local = c.local_row(row)
    assert local['image'] == str(c.DATA / 'stacked/image.tif')
    assert local['mask'] == str(c.DATA / 'stacked/mask.tif')
    assert row['image'].startswith('/old/')


def test_queue_stages_and_paths(tmp_path, monkeypatch):
    from marker_refine import queue
    from types import SimpleNamespace
    calls = []
    monkeypatch.setattr(c, 'ROOT', tmp_path / 'run')
    monkeypatch.setattr(c, 'OUT', tmp_path / 'report')
    monkeypatch.setattr(queue, 'wait_for_idle', lambda idx: None)

    def spawn(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(pid=123, wait=lambda: 0)

    monkeypatch.setattr(queue.subprocess, 'Popen', spawn)
    for stage in ('smoke', 'train'):
        for lane in (0, 1):
            queue.run(lane, 'cuda:5', stage)
    assert len(calls) == 16
    assert all(cmd[2] == str(c.REPO / 'regression_unet/launch.py') for cmd in calls)
    assert all(cmd[cmd.index('--run-dir')+1] == str(c.ROOT) for cmd in calls)
    assert all(cmd[cmd.index('--report-dir')+1] == str(c.OUT) for cmd in calls)
    assert {cmd[cmd.index('--arm')+1] for cmd in calls[:4]} == {'off','points','geometry','pair'}
    combinations = {(cmd[cmd.index('--arm')+1], cmd[cmd.index('--seed')+1]) for cmd in calls[4:]}
    assert len(combinations) == 12


if __name__ == '__main__':
    torch.manual_seed(4101)
    test_order_off_invalid_and_nested_prompts()
    test_initial_agreement_and_gradients()
    test_adaptive_marker_branches_and_skip_alignment()
    print("All three residual network tests passed. Run the CLI test command for the full suite.")
