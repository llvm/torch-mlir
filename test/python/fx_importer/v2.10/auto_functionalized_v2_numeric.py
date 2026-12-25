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


def ops_named(imported, name):
    return [op for op in iter_ops(imported.operation) if str(op.name) == name]


def slice_specs(imported, name):
    specs = []
    offset = 1 if name == "torch.aten.slice.Tensor" else 2
    for op in ops_named(imported, name):
        operands = list(op.operands)
        specs.append(tuple(const_int(operands[i]) for i in range(offset, offset + 4)))
    return specs


def check_as_strided(module, args, base_fn, view_fn):
    imported, indices = import_recording(module, *args)
    assert imported.operation.verify()
    index_ops = ops_named(imported, "torch.aten.index.Tensor")
    scatter_ops = ops_named(imported, "torch.aten.index_put")
    assert len(index_ops) == len(scatter_ops) == 1
    index_op, scatter_op = index_ops[0], scatter_ops[0]
    assert scatter_op.operands[0] == index_op.operands[0]
    assert scatter_op.operands[1] == index_op.operands[1]
    accumulate_owner = scatter_op.operands[3].owner
    assert str(accumulate_owner.name) == "torch.constant.bool"
    assert not ir.BoolAttr(accumulate_owner.attributes["value"]).value

    base = base_fn(*args)
    expected = view_fn(base)
    assert len(indices) == base.dim()
    for index in indices:
        assert index.dtype == torch.int64
        assert index.shape == expected.shape
    reconstructed = base[tuple(indices)]
    torch.testing.assert_close(reconstructed, expected)

    eager_base = base_fn(*args).clone(memory_format=torch.preserve_format)
    eager_view = view_fn(eager_base)
    assert (
        eager_view.untyped_storage().data_ptr()
        == eager_base.untyped_storage().data_ptr()
    )
    eager_view.add_(1)
    rebuilt_base = base.index_put(tuple(indices), reconstructed + 1, accumulate=False)
    torch.testing.assert_close(rebuilt_base, eager_base)


def check_slice(module, args, base_fn, expected_views_fn, updates=None):
    imported, _ = import_recording(module, *args)
    bases = base_fn(*args)
    if isinstance(bases, torch.Tensor):
        bases = (bases,)
    expected_views = expected_views_fn(*bases)
    read_specs = slice_specs(imported, "torch.aten.slice.Tensor")
    scatter_specs = slice_specs(imported, "torch.aten.slice_scatter")
    assert read_specs == scatter_specs
    assert len(read_specs) == len(bases) == len(expected_views)
    if updates is None:
        updates = [lambda view: view + 1] * len(expected_views)

    eager_bases = tuple(
        base.clone(memory_format=torch.preserve_format) for base in bases
    )
    eager_views = expected_views_fn(*eager_bases)
    for base, eager_base, eager_view, expected, spec, update in zip(
        bases, eager_bases, eager_views, expected_views, read_specs, updates
    ):
        dim, start, end, step = spec
        index = [slice(None)] * base.dim()
        index[dim] = slice(start, end, step)
        reconstructed = base[tuple(index)]
        torch.testing.assert_close(reconstructed, expected)
        eager_view.copy_(update(eager_view))
        rebuilt_base = torch.slice_scatter(
            base, update(reconstructed), dim, start, end, step
        )
        torch.testing.assert_close(rebuilt_base, eager_base)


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


# CHECK-LABEL: test_numeric_as_strided_scalar_view
# CHECK-NEXT: ok
@run
def test_numeric_as_strided_scalar_view():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(y[1, 2])
            return y

    check_as_strided(
        Basic(),
        (torch.randn(3, 4),),
        lambda x: x * 2,
        lambda b: b[1, 2],
    )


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


# CHECK-LABEL: test_numeric_slice_multi_base
# CHECK-NEXT: ok
@run
def test_numeric_slice_multi_base():
    class Basic(nn.Module):
        def forward(self, x, z):
            y = x * 2
            add_two_(y[1:], z[2:], 3)
            return y, z

    check_slice(
        Basic(),
        (torch.randn(3, 4), torch.randn(3, 4)),
        lambda x, z: (x * 2, z),
        lambda y, z: [y[1:], z[2:]],
        updates=[lambda view: view + 3, lambda view: view * 3],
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
