import pytest
import torch
from training.pilot_capture import tensor_sha256, verified_prefix_latent


def fixture():
    noise = torch.tensor([[[.1,.2]]], dtype=torch.float16)
    latent = torch.tensor([[[.3,.4]]], dtype=torch.float16)
    cache = {'patches':[{'anchor_state_hash':'anchor','noise_hash':tensor_sha256(noise),
                        'llm_hidden_hash':'hidden','patch_output_hash':tensor_sha256(latent)}],
             'latents':[latent]}
    return noise,latent,cache


def test_verified_prefix_reuses_exact_values_without_rng_or_aliasing():
    noise,latent,cache=fixture();before=torch.random.get_rng_state().clone()
    result=verified_prefix_latent(cache,0,anchor_hash='anchor',noise=noise,hidden_hash='hidden')
    assert torch.equal(result,latent)
    assert result.data_ptr()!=latent.data_ptr()
    assert torch.equal(before,torch.random.get_rng_state())


@pytest.mark.parametrize('field',['anchor','noise','hidden','latent','dtype'])
def test_prefix_cache_rejects_context_or_output_corruption(field):
    noise,latent,cache=fixture();anchor='anchor';hidden='hidden'
    if field=='anchor':anchor='wrong'
    elif field=='noise':noise=noise+1
    elif field=='hidden':hidden='wrong'
    elif field=='latent':cache['latents'][0]=latent+1
    elif field=='dtype':cache['latents'][0]=latent.float()
    with pytest.raises(ValueError):
        verified_prefix_latent(cache,0,anchor_hash=anchor,noise=noise,hidden_hash=hidden)
