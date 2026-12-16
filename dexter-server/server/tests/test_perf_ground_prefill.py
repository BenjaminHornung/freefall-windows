"""Performance contract: ground prefill does not read the CUDA cache_position."""

from types import SimpleNamespace

import torch

from dexter_model.grounder import StaticHybridCache


class MockConfig:
    num_hidden_layers = 2
    layer_types = ["linear_attention", "full_attention"]


class _DevicePosition:
    """Stands in for the CUDA cache_position tensor; reading it forces a sync."""

    is_cuda = True

    def __getitem__(self, index):
        raise AssertionError("prefill update read cache_position from the device")


def test_prefill_update_uses_host_position_without_reading_cache_position():
    config = SimpleNamespace(text_config=MockConfig())
    cache = StaticHybridCache(config, max_len=8)
    cache.begin_prefill()
    keys = torch.ones(1, 1, 2, 4)
    values = torch.full((1, 1, 2, 4), 2.0)
    k_out, v_out = cache.update(
        keys, values, 1, {"cache_position": _DevicePosition()}
    )
    assert torch.equal(k_out, keys)
    assert torch.equal(v_out, values)
    assert torch.count_nonzero(cache.key_cache[1][:, :, 2:, :]) == 0
    assert torch.count_nonzero(cache.value_cache[1][:, :, 2:, :]) == 0
