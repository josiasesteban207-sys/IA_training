import pytest

torch = pytest.importorskip("torch")

from core.focal_loss import FocalLoss


def test_focal_loss_gamma_zero_matches_cross_entropy_without_alpha():
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 1.2, -0.3]])
    targets = torch.tensor([0, 1])

    actual = FocalLoss(gamma=0.0)(logits, targets)
    expected = torch.nn.functional.cross_entropy(logits, targets)

    assert torch.allclose(actual, expected, atol=1e-6)


def test_focal_loss_with_alpha_is_finite_and_differentiable():
    logits = torch.tensor([[2.0, 0.5], [0.1, 1.2]], requires_grad=True)
    targets = torch.tensor([0, 1])
    alpha = torch.tensor([0.7, 1.3])

    loss = FocalLoss(gamma=2.0, alpha=alpha)(logits, targets)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_focal_loss_rejects_negative_gamma():
    with pytest.raises(ValueError):
        FocalLoss(gamma=-0.1)
