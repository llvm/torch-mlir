# Part of the LLVM Project, under the Apache License v2.0 WITH LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.

# RUN: %PYTHON %s | FileCheck %s

import torch
import torch.nn as nn

from torch_mlir import fx, ir
from torch_mlir.dialects import torch as torch_dialect
from torch_mlir.extras.fx_importer import FxImporter, GraphNodeImporter


@torch.library.custom_op("torch_mlir_v2_num::add_one_", mutates_args=["x"])
def add_one_(x: torch.Tensor) -> None:
    x.add_(1)


@torch.library.custom_op("torch_mlir_v2_num::add_two_", mutates_args=["x", "y"])
def add_two_(x: torch.Tensor, y: torch.Tensor, s: int) -> None:
    x.add_(s)
    y.mul_(s)


class RecordingGraphNodeImporter(GraphNodeImporter):
    recorded_tensors = []

    def _import_literal(self, py_value, info=None):
        if isinstance(py_value, torch.Tensor) and py_value.dtype == torch.int64:
            type(self).recorded_tensors.append(py_value.detach().clone())
        return super()._import_literal(py_value, info)


def import_recording(module, *args):
    RecordingGraphNodeImporter.recorded_tensors = []
    context = ir.Context()
    torch_dialect.register_dialect(context)
    importer = FxImporter(
        context=context,
        graph_node_importer_cls=RecordingGraphNodeImporter,
    )
    imported = fx.export_and_import(module, *args, fx_importer=importer)
    assert imported.operation.verify()
    return imported, list(RecordingGraphNodeImporter.recorded_tensors)


def iter_ops(op):
    for region in op.regions:
        for block in region.blocks:
            for child in block.operations:
                yield child
                yield from iter_ops(child)


def const_int(value):
    owner = value.owner
    name = str(owner.name)
    if name != "torch.constant.int":
        raise AssertionError(f"expected constant int operand, got {name}")
    return int(ir.IntegerAttr(owner.attributes["value"]).value)


def slice_specs(imported):
    specs = []
    for op in iter_ops(imported.operation):
        if str(op.name) != "torch.aten.slice.Tensor":
            continue
        operands = list(op.operands)
        specs.append(tuple(const_int(operands[i]) for i in range(1, 5)))
    return specs


def check_as_strided(module, args, base_fn, view_fn):
    imported, indices = import_recording(module, *args)
    assert imported.operation.verify()
    base = base_fn(*args)
    expected = view_fn(base)
    assert len(indices) == base.dim()
    for index in indices:
        assert index.dtype == torch.int64
        assert index.shape == expected.shape
    reconstructed = base[tuple(indices)]
    torch.testing.assert_close(reconstructed, expected)


def check_slice(module, args, base_fn, expected_views_fn):
    imported, _ = import_recording(module, *args)
    base = base_fn(*args)
    expected_views = expected_views_fn(base)
    specs = slice_specs(imported)
    assert len(specs) == len(expected_views)
    for (dim, start, end, step), expected in zip(specs, expected_views):
        index = [slice(None)] * base.dim()
        index[dim] = slice(start, end, step)
        reconstructed = base[tuple(index)]
        torch.testing.assert_close(reconstructed, expected)


def run(f):
    print(f.__name__)
    f()
    print("ok")
    print()


# CHECK-LABEL: test_numeric_as_strided_transpose
# CHECK-NEXT: ok
@run
def test_numeric_as_strided_transpose():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(y.t())
            return y

    check_as_strided(Basic(), (torch.randn(3, 4),), lambda x: x * 2, lambda b: b.t())


# CHECK-LABEL: test_numeric_as_strided_reshape
# CHECK-NEXT: ok
@run
def test_numeric_as_strided_reshape():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(y.reshape(2, 6))
            return y

    check_as_strided(
        Basic(),
        (torch.randn(3, 4),),
        lambda x: x * 2,
        lambda b: b.reshape(2, 6),
    )


# CHECK-LABEL: test_numeric_as_strided_step_slice
# CHECK-NEXT: ok
@run
def test_numeric_as_strided_step_slice():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(y[::2])
            return y

    check_as_strided(Basic(), (torch.randn(4, 4),), lambda x: x * 2, lambda b: b[::2])


# CHECK-LABEL: test_numeric_as_strided_explicit_offset
# CHECK-NEXT: ok
@run
def test_numeric_as_strided_explicit_offset():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(torch.ops.aten.as_strided.default(y, [2, 2], [4, 1], 1))
            return y

    check_as_strided(
        Basic(),
        (torch.randn(3, 4),),
        lambda x: x * 2,
        lambda b: b.as_strided([2, 2], [4, 1], 1),
    )


# CHECK-LABEL: test_numeric_as_strided_channels_last_permute
# CHECK-NEXT: ok
@run
def test_numeric_as_strided_channels_last_permute():
    class Basic(nn.Module):
        def forward(self, x):
            add_one_(x.permute(0, 2, 3, 1))
            return x

    x = torch.randn(1, 3, 4, 5).contiguous(memory_format=torch.channels_last)
    check_as_strided(
        Basic(),
        (x,),
        lambda x: x,
        lambda b: b.permute(0, 2, 3, 1),
    )


# CHECK-LABEL: test_numeric_as_strided_slice_on_transposed_base
# CHECK-NEXT: ok
@run
def test_numeric_as_strided_slice_on_transposed_base():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            view = y.t()
            add_one_(view[1:])
            return y

    check_as_strided(
        Basic(),
        (torch.randn(3, 4),),
        lambda x: x * 2,
        lambda b: b.t()[1:],
    )


# CHECK-LABEL: test_numeric_as_strided_base_storage_offset
# CHECK-NEXT: ok
@run
def test_numeric_as_strided_base_storage_offset():
    class Basic(nn.Module):
        def forward(self, x):
            add_one_(x.t())
            return x

    x = torch.arange(16, dtype=torch.float32)[1:13].reshape(3, 4)
    assert x.storage_offset() == 1
    check_as_strided(Basic(), (x,), lambda x: x, lambda b: b.t())


# CHECK-LABEL: test_numeric_slice_basic
# CHECK-NEXT: ok
@run
def test_numeric_slice_basic():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(y[1:])
            return y

    check_slice(Basic(), (torch.randn(3, 4),), lambda x: x * 2, lambda b: [b[1:]])


# CHECK-LABEL: test_numeric_slice_negative_bound
# CHECK-NEXT: ok
@run
def test_numeric_slice_negative_bound():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(y[:-1])
            return y

    check_slice(Basic(), (torch.randn(3, 4),), lambda x: x * 2, lambda b: [b[:-1]])


# CHECK-LABEL: test_numeric_slice_dim
# CHECK-NEXT: ok
@run
def test_numeric_slice_dim():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(y[:, 1:3])
            return y

    check_slice(
        Basic(),
        (torch.randn(3, 4),),
        lambda x: x * 2,
        lambda b: [b[:, 1:3]],
    )


# CHECK-LABEL: test_numeric_slice_repeated_base
# CHECK-NEXT: ok
@run
def test_numeric_slice_repeated_base():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_two_(y[1:], y[2:], 3)
            return y

    check_slice(
        Basic(),
        (torch.randn(3, 4),),
        lambda x: x * 2,
        lambda b: [b[1:], b[2:]],
    )


# CHECK-LABEL: test_numeric_slice_channels_last_base
# CHECK-NEXT: ok
@run
def test_numeric_slice_channels_last_base():
    class Basic(nn.Module):
        def forward(self, x):
            add_one_(x[:, 1:3])
            return x

    x = torch.randn(1, 3, 4, 5).contiguous(memory_format=torch.channels_last)
    check_slice(Basic(), (x,), lambda x: x, lambda b: [b[:, 1:3]])
