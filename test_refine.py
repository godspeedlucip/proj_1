"""CPU regression tests for the residual model. No data or weights required."""
import torch

from marker_refine import ResidualUNet, adaptive_forward, losses, marker_features, plan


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


def test_adaptive_marker_branches_and_skip_alignment():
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


if __name__ == "__main__":
    torch.manual_seed(4101)
    torch.set_num_threads(2)
    test_order_off_invalid_and_nested_prompts()
    test_initial_agreement_and_gradients()
    test_adaptive_marker_branches_and_skip_alignment()
    print("All three residual network tests passed.")
