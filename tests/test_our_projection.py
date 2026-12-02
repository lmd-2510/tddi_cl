import torch

from src.methods.our import merge_backbone


def test_bounded_retreat_and_midpoint_share_head_and_buffers():
    zero = torch.zeros(9, 9, dtype=torch.float64)
    old = torch.diag(torch.arange(10, 1, -1, dtype=torch.float64))
    step = torch.diag(torch.tensor([-4., 2., -.1, 0, 0, 0, 0, 0, -2.], dtype=torch.float64))
    step[0, 1] = 3
    reference = {"w": zero, "b": zero[0]}
    previous = {"w": old, "b": zero[0]}
    expert = {"w": old + 2 * step, "b": torch.ones(9)}
    common = {"head": torch.ones(2), "bn_count": torch.tensor(4)}
    avg, _ = merge_backbone(reference, previous, expert, common, reference.keys(), project=False)
    result, audit = merge_backbone(reference, previous, expert, common, reference.keys(), project=True)
    expected = old + step
    torch.testing.assert_close(avg["w"], expected)
    expected[0, 0] = 9
    torch.testing.assert_close(result["w"], expected)
    torch.testing.assert_close(result["b"], avg["b"])
    assert result["head"] is common["head"] and result["bn_count"] is common["bn_count"]
    assert audit["w"] == {"rank": 8, "blocked": 1, "blocked_fraction": .125}


def test_zero_historical_displacement_is_pure_interpolation():
    ref = {"w": torch.zeros(3, 5)}
    expert = {"w": torch.ones(3, 5)}
    merged, audit = merge_backbone(ref, ref, expert, {}, ["w"], project=True)
    assert audit["w"]["rank"] == 0
    torch.testing.assert_close(merged["w"], expert["w"] / 2)
