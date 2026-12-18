import pytest
import torch
from models import get_models


@pytest.mark.parametrize("variant_id", [1, 2, 3, 4])
def test_generator_spatial_shapes(variant_id, sample_batch):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    netG, _ = get_models(variant_id, sample_batch['dynamic_input'].shape[1],
                          sample_batch['static_input'].shape[1], device)

    out = netG(sample_batch['dynamic_input'].to(device), sample_batch['static_input'].to(device))
    assert out.shape == (sample_batch['dynamic_input'].shape[0], 1, *sample_batch['static_input'].shape[-2:])
    # No non-negativity assertion -- see README.md "Model design notes".


@pytest.mark.parametrize("variant_id", [1, 2, 3, 4])
def test_discriminator_forward_pass(variant_id, sample_batch):
    from train import _discriminator_inputs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    netG, netD = get_models(variant_id, sample_batch['dynamic_input'].shape[1],
                             sample_batch['static_input'].shape[1], device)

    dynamics = sample_batch['dynamic_input'].to(device)
    statics = sample_batch['static_input'].to(device)
    real_rain = sample_batch['target_imerg'].to(device)
    fake_rain = netG(dynamics, statics)

    # Every variant's discriminator is conditional (inputs + statics + rain).
    d_real_input, d_fake_input = _discriminator_inputs(variant_id, dynamics, statics, real_rain, fake_rain)
    assert d_real_input.shape[1] == dynamics.shape[1] + statics.shape[1] + 1

    logits_real = netD(d_real_input)
    logits_fake = netD(d_fake_input)
    assert logits_real.shape == logits_fake.shape
    assert logits_real.shape[0] == dynamics.shape[0]


@pytest.mark.parametrize("variant_id", [1, 3])
def test_generator_uses_static_context(variant_id, sample_batch):
    """Variants 1/3 used to ignore static_in entirely -- terrain/coast must now change the output."""
    netG, _ = get_models(variant_id, sample_batch['dynamic_input'].shape[1],
                          sample_batch['static_input'].shape[1], torch.device("cpu"))
    netG.eval()
    with torch.no_grad():
        a = netG(sample_batch['dynamic_input'], sample_batch['static_input'])
        b = netG(sample_batch['dynamic_input'], torch.zeros_like(sample_batch['static_input']))
    assert not torch.allclose(a, b)
