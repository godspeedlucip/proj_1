from pathlib import Path

import pytest
import torch

from marker_depth.network import ARMS, DepthNet, SCALE
from marker_depth.losses import objective
from marker_depth.prior import geometry

torch.set_num_threads(2)


def inputs():
    p = torch.tensor([[[9., 7.], [30., 56.]], [[29., 4.], [12., 53.]]])
    return torch.rand(2, 1, 64, 48), p


def test_vendored_sources():
    import nnunetv2
    import dynamic_network_architectures as dna
    for package in (nnunetv2, dna):
        assert Path(package.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])


def test_prior():
    _, p = inputs()
    m = geometry(p,64,48)
    assert m.shape == (2,6,64,48) and m[0,0,7,9] == 0
    torch.testing.assert_close(m,geometry(p.flip(1),64,48))
    q = p.clone()
    q[...,0] = 47 - q[...,0]
    torch.testing.assert_close(m.flip(-1),geometry(q,64,48))
    for invalid in (p*0, p+100, p*float('nan'), p[:,:1], p-25):
        assert geometry(invalid,64,48).count_nonzero() == 0
    p[0,0,0] = float('inf')
    m = geometry(p,64,48)
    assert m[0].count_nonzero() == 0 and m[1,5].min() == 1


@pytest.mark.parametrize('arm',list('TABCFEDGHJ'))
def test_all_arms(arm):
    torch.manual_seed(4101)
    x,p = inputs()
    model = DepthNet(arm)
    out = model.training_outputs(x,p)
    assert (out.aux is not None) == (arm in 'CEFGHJ')
    if arm in 'DEFGH':
        torch.testing.assert_close(out.raw, out.initial)
    y = torch.zeros_like(x)
    y[:, :, 15:40, 8:20] = 0.32
    terms = objective(out,y,arm)
    assert all(torch.isfinite(v) for v in terms.values())
    terms['loss'].backward()
    assert model.initial.head.weight.grad.abs().sum() > 0
    if arm in 'DEFGHJ':
        assert model.refiner.head.weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        mm = model(x,p)
        assert mm.shape == x.shape and mm.min() >= 0
        model.aux = None
        torch.testing.assert_close(mm,model(x,p.flip(1)))


def test_paired_init_and_prompt_path():
    x,p = inputs()
    e,f = (DepthNet(a,seed=4101).eval() for a in 'EF')
    for u,v in zip(e.parameters(),f.parameters(),strict=True):
        torch.testing.assert_close(u,v)
    sizes = []
    for gate in e.initial.gates:
        gate.register_forward_hook(lambda mod, args, result: sizes.append(list(result.shape)))
    with torch.no_grad():
        torch.testing.assert_close(e(x,p),f(x,None))
        assert sizes == [[2,24,64,48],[2,48,32,24],[2,96,16,12]]
        e.initial.gates[0].score.weight.normal_()
        assert not torch.equal(e(x,p),e(x,p+1))
        torch.testing.assert_close(e(x,p*float('nan')),f(x,p))
        e.initial.head.weight.zero_()
        e.initial.head.bias.zero_()
        e.refiner.head.bias.fill_(2)
        torch.testing.assert_close(e(x,p),torch.full_like(x,2*SCALE))
        e.refiner.head.bias.fill_(-1)
        assert e(x,p).count_nonzero()==0


@pytest.mark.parametrize("name", ["nnunetv2","dynamic_network_architectures"])
def test_reject_cached_external_packages(name, tmp_path):
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    code = f"""import sys, types
sys.path.insert(0, {str(root)!r})
module = types.ModuleType({name!r})
module.__file__ = '/other/installation/__init__.py'
sys.modules[module.__name__] = module
import marker_depth"""
    result = subprocess.run([sys.executable,"-B","-c",code], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and name in result.stderr and "already loaded" in result.stderr
