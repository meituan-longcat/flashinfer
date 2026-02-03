import pytest
import torch

from flashinfer.speculative import resolve_future_tensors


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_resolve_future_tensors_basic():
    spec_steps = 3
    bs = 2
    inner_size = 1
    future_map_size = 4

    input_tensor = torch.tensor(
        [
            [[10], [20]],
            [[-1], [30]],
            [[40], [-1]],
        ],
        dtype=torch.int64,
        device="cuda",
    )

    future_map = torch.tensor(
        [
            [[100], [101], [102], [103]],
            [[200], [201], [202], [203]],
            [[300], [301], [302], [303]],
        ],
        dtype=torch.int64,
        device="cuda",
    )

    indices = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    output = torch.zeros_like(input_tensor)

    resolve_future_tensors(
        input=input_tensor,
        future_map=future_map,
        output=output,
        indices=indices,
        spec_steps=spec_steps,
    )

    result = output.cpu().numpy()
    assert result[0, 0, 0] == 10
    assert result[0, 1, 0] == 20
    assert result[1, 0, 0] == 201
    assert result[1, 1, 0] == 30
    assert result[2, 0, 0] == 40
    assert result[2, 1, 0] == 302


def test_resolve_future_tensors_all_resolved():
    spec_steps = 2
    bs = 3
    inner_size = 1

    input_tensor = torch.tensor(
        [
            [[1], [2], [3]],
            [[4], [5], [6]],
        ],
        dtype=torch.int64,
        device="cuda",
    )

    future_map = torch.zeros((spec_steps, 2, inner_size), dtype=torch.int64, device="cuda")
    indices = torch.tensor([0, 1, 0], dtype=torch.int32, device="cuda")
    output = torch.zeros_like(input_tensor)

    resolve_future_tensors(input_tensor, future_map, output, indices, spec_steps)
    assert torch.equal(output, input_tensor)


def test_resolve_future_tensors_all_futures():
    spec_steps = 2
    bs = 2
    inner_size = 1
    future_map_size = 3

    input_tensor = torch.full((spec_steps, bs, inner_size), -1, dtype=torch.int64, device="cuda")

    future_map = torch.tensor(
        [
            [[10], [20], [30]],
            [[40], [50], [60]],
        ],
        dtype=torch.int64,
        device="cuda",
    )

    indices = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    output = torch.zeros_like(input_tensor)

    resolve_future_tensors(input_tensor, future_map, output, indices, spec_steps)
    result = output.cpu().numpy()
    assert result[0, 0, 0] == 10
    assert result[1, 0, 0] == 40
    assert result[0, 1, 0] == 30
    assert result[1, 1, 0] == 60


def test_resolve_future_tensors_float():
    spec_steps = 2
    bs = 2
    inner_size = 1

    input_tensor = torch.tensor(
        [
            [[1.5], [-1.0]],
            [[-1.0], [2.5]],
        ],
        dtype=torch.float32,
        device="cuda",
    )

    future_map = torch.tensor(
        [
            [[10.0], [20.0]],
            [[30.0], [40.0]],
        ],
        dtype=torch.float32,
        device="cuda",
    )

    indices = torch.tensor([1, 0], dtype=torch.int32, device="cuda")
    output = torch.zeros_like(input_tensor)

    resolve_future_tensors(input_tensor, future_map, output, indices, spec_steps)
    result = output.cpu().numpy()
    assert abs(result[0, 0, 0] - 1.5) < 1e-6
    assert abs(result[0, 1, 0] - 10.0) < 1e-6
    assert abs(result[1, 0, 0] - 40.0) < 1e-6
    assert abs(result[1, 1, 0] - 2.5) < 1e-6


def test_resolve_future_tensors_larger_inner_size():
    spec_steps = 2
    bs = 2
    inner_size = 3

    input_tensor = torch.tensor(
        [
            [[1, 2, 3], [-1, -1, -1]],
            [[-1, -1, -1], [7, 8, 9]],
        ],
        dtype=torch.int64,
        device="cuda",
    )

    future_map = torch.tensor(
        [
            [[10, 11, 12], [20, 21, 22]],
            [[30, 31, 32], [40, 41, 42]],
        ],
        dtype=torch.int64,
        device="cuda",
    )

    indices = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    output = torch.zeros_like(input_tensor)

    resolve_future_tensors(input_tensor, future_map, output, indices, spec_steps)
    result = output.cpu().numpy()
    assert (result[0, 0] == [1, 2, 3]).all()
    assert (result[0, 1] == [20, 21, 22]).all()
    assert (result[1, 0] == [30, 31, 32]).all()
    assert (result[1, 1] == [7, 8, 9]).all()

