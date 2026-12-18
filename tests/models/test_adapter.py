import pytest
import torch

from diffusers import MultiAdapter, T2IAdapter


class TestMultiAdapter:
    @pytest.mark.parametrize("num_adapters", [2, 3, 4])
    def test_save_pretrained_reloads_all_adapters(self, tmp_path, num_adapters):
        adapters = [
            T2IAdapter(in_channels=3, channels=[4], num_res_blocks=1, downscale_factor=2) for _ in range(num_adapters)
        ]
        save_path = str(tmp_path / "adapter")

        MultiAdapter(adapters).save_pretrained(save_path)
        restored = MultiAdapter.from_pretrained(save_path)

        assert len(restored.adapters) == num_adapters
        for original, reloaded in zip(adapters, restored.adapters):
            for name, tensor in original.state_dict().items():
                assert torch.equal(tensor, reloaded.state_dict()[name])
