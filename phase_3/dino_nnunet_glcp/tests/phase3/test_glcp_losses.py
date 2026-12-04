import torch
from torch import nn

from nnunetv2.phase3.cli import load_preset
from nnunetv2.phase3.glcp import GLCPTrainingOutput
from nnunetv2.phase3.glcp_losses import GLCPCompositeLoss, balanced_local_ce, skeleton_consistency


def test_local_ce_gradient_sign_and_region_mask():
    logits = torch.zeros(1, 2, 1, 1, 8, requires_grad=True)
    label = torch.tensor([1, 0, 0, 0, 0, 1, 2, 0]).reshape(1, 1, 1, 1, 8)
    region = torch.tensor([True]*5 + [False, True, False]).reshape_as(label)
    balanced_local_ce(logits, label, region).backward()
    foreground = logits.grad[0, 1, 0, 0]
    assert foreground[0] < 0 and (foreground[1:5] > 0).all()
    torch.testing.assert_close(-foreground[0], foreground[1:5].sum())
    assert not foreground[5:].any()


def test_glcp_loss_handles_empty_single_class_and_aligned_kl():
    target = torch.zeros(2, 1, 1, 1, 4, dtype=torch.long)
    target[:, :, :, :, -1] = 2
    foreground = torch.tensor([10_000., -10_000., 400., -100.]).expand(2, 1, 1, 1, 4)
    logits = torch.cat((-foreground, foreground), dim=1).requires_grad_()
    empty = torch.zeros_like(target, dtype=torch.bool)
    local = balanced_local_ce(logits, target, empty)
    assert local.item() == 0
    local.backward()
    assert not logits.grad.any()

    region = empty.clone()
    region[0, 0, 0, 0, 0] = True
    region[1, 0, 0, 0, 1:3] = True
    expected = torch.tensor((20_000. + (0. + 800.) / 2) / 2)
    torch.testing.assert_close(balanced_local_ce(logits, target, region), expected)

    valid = target != 2
    aligned = logits.detach().clone().requires_grad_()
    assert skeleton_consistency(logits, aligned, valid, valid).abs() < 1e-7
    different = (-aligned).detach().requires_grad_()
    consistency = skeleton_consistency(logits, different, valid, valid)
    assert torch.isfinite(consistency) and consistency > 0
    assert skeleton_consistency(logits, different, empty, valid).item() == 0

    initial = torch.zeros(1, 2, 4, 4, 4, requires_grad=True)
    label = torch.zeros(1, 1, 4, 4, 4)
    config = load_preset("dino_glcp_full_gdl", overrides={"projection": {"enabled": False, "weight": 0.0}})
    parts = GLCPCompositeLoss(config).breakdown(GLCPTrainingOutput(initial, initial, initial, initial), label)
    assert parts.discontinuity_sample_count == 0 and parts.local_ce.item() == 0
    assert parts.consistency_loss.item() == 0 and parts.discontinuity_loss > 0


def test_consistency_backpropagates_in_both_directions_only_on_valid_voxels():
    initial = torch.zeros(2, 2, 1, 1, 3, requires_grad=True)
    skeleton = torch.tensor([1., 2., 3., -1., -2., -3.]).reshape(1, 2, 1, 1, 3)
    skeleton = skeleton.expand_as(initial).clone().requires_grad_()
    valid = torch.ones_like(initial[:, :1], dtype=torch.bool)
    valid[0, :, :, :, 2] = False
    initial_skeleton = torch.zeros_like(valid)
    initial_skeleton[0, :, :, :, 0] = True
    skeleton_consistency(initial, skeleton, initial_skeleton, valid).backward()
    assert initial.grad[0, :, :, :, 0].abs().sum() > 0
    assert not initial.grad[0, :, :, :, 1:].any()
    assert skeleton.grad[0, :, :, :, :2].abs().sum() > 0
    assert not skeleton.grad[0, :, :, :, 2:].any()
    assert not initial.grad[1].any() and not skeleton.grad[1].any()


def test_glcp_projection_receives_refined_logits_and_weight_is_preserved():
    class ProjectionProbe(nn.Module):
        def forward(self, logits, target):
            self.inputs = (logits, target)
            self.last_valid_ray_counts = None
            return logits.new_tensor(3.)

    loss = GLCPCompositeLoss(load_preset("dino_glcp_full_gdl"))
    loss.projection = ProjectionProbe()
    labels = [torch.zeros(1, 1, n, n, n) for n in (8, 4, 2, 1)]
    heads = [torch.ones(1, 2, n, n, n) for n in (8, 4, 2, 1)]
    initial = torch.zeros_like(heads[0])
    parts = loss.breakdown(GLCPTrainingOutput(heads, initial, initial, initial), labels)
    assert loss.projection.inputs[0] is heads[0] and loss.projection.inputs[1] is labels[0]
    torch.testing.assert_close(parts.projection_weighted, torch.tensor(0.3))
    expected = parts.segmentation + parts.projection_weighted + (
        0.5 * parts.initial_ce + 0.25 * parts.skeleton_loss + 0.25 * parts.discontinuity_loss
        + 0.5 * parts.consistency_loss + 0.25 * parts.local_ce
    )
    torch.testing.assert_close(parts.total, expected)
