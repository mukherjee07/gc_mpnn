"""The GC-MPNN model: output shape, late fusion of the gas, and gradient flow.

The backward-pass test computes gradients once and takes no optimizer step, so no model is trained.
"""
import pytest
import torch

from conftest import make_batch

SMALL = dict(node_features=7, edge_features=7, gas_features=2, hidden_dim=32,
             num_mp_layers=2, fusion_dim=16, dropout=0.1)


def _model(logo, **kw):
    torch.manual_seed(0)
    return logo['GasConditionedMPNN'](**{**SMALL, **kw})


@pytest.mark.parametrize('pooling', ['mean', 'sum', 'attention'])
def test_forward_pass(logo, pooling):
    model = _model(logo, pooling=pooling).eval()
    out = model(make_batch(logo))
    assert out.shape == (4,)
    assert torch.isfinite(out).all()


def test_wrong_gas_feature_length_is_rejected(logo):
    model = _model(logo, gas_features=5).eval()   # Thermodynamic size, given Kinetic features
    with pytest.raises(ValueError):
        model(make_batch(logo))


def test_gas_enters_only_after_message_passing(logo):
    """Late fusion: the polymer embedding does not depend on the gas, while the prediction does."""
    model = _model(logo).eval()
    seen = []
    hook = model.fusion.register_forward_hook(lambda m, inp, out: seen.append(inp[0].detach()))
    with torch.no_grad():
        out_co2 = model(make_batch(logo, gas='CO2'))
        out_he = model(make_batch(logo, gas='He'))
    hook.remove()
    hidden = SMALL['hidden_dim']
    assert torch.equal(seen[0][:, :hidden], seen[1][:, :hidden])       # polymer part
    assert not torch.allclose(seen[0][:, hidden:], seen[1][:, hidden:])  # gas part
    assert not torch.allclose(out_co2, out_he)


def test_one_backward_pass_reaches_every_parameter(logo):
    model = _model(logo).train()
    batch = make_batch(logo)
    loss = torch.nn.functional.mse_loss(model(batch), batch.y) + model.l2_regularization()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert model.gas_encoder[0].weight.grad.abs().sum() > 0
    assert model.mp_layers[0].msg_mlp[0].weight.grad.abs().sum() > 0


def test_seed_fixes_the_initial_weights(logo):
    """The five runs of each result differ only in the seed: the same seed gives the same model."""
    def weights(seed):
        logo['set_seeds'](seed)
        return logo['GasConditionedMPNN'](**SMALL).state_dict()

    a, b, c = weights(1), weights(1), weights(2)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)


def test_l2_penalty(logo):
    model = _model(logo, l2_lambda=0.01)
    norm = sum(torch.norm(p, 2) for p in model.parameters())
    assert model.l2_regularization().item() == pytest.approx(0.01 * norm.item(), rel=1e-5)
