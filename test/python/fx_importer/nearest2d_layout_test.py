# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.

# RUN: %PYTHON %s | FileCheck %s

import torch
from torch.fx.passes.fake_tensor_prop import FakeTensorProp
from torch.fx.passes.shape_prop import ShapeProp

from torch_mlir import ir
from torch_mlir.dialects import torch as torch_dialect
from torch_mlir.extras.fx_importer import FxImporter

INPUT_SHAPE = (1, 8, 63, 2)
OUTPUT_SIZE = [2 * dim for dim in INPUT_SHAPE[-2:]]


def run(f):
    print(f.__name__)
    f()
    print()
    return f


class Resize(torch.nn.Module):
    def forward(self, x):
        return torch.ops.aten.upsample_nearest2d.default(x, OUTPUT_SIZE)


def import_resize(memory_format, *, with_fake_value=True):
    x = torch.empty(INPUT_SHAPE).contiguous(memory_format=memory_format)
    graph = torch.fx.symbolic_trace(Resize())

    if with_fake_value:
        FakeTensorProp(graph).propagate(x)  # Supplies the fake `val`.
    else:
        ShapeProp(graph).propagate(x)  # Supplies `tensor_meta` for typing.

    with ir.Context() as context:
        torch_dialect.register_dialect(context)
        importer = FxImporter(context=context)
        importer.import_graph_module(graph)
        assert importer.module.operation.verify()
        print(importer.module)


@run
# CHECK-LABEL: test_contiguous_input
# CHECK: torch.aten.upsample_nearest2d
# CHECK-SAME: torch.nearest2d_cpu_channels_last = false
def test_contiguous_input():
    import_resize(torch.contiguous_format)


@run
# CHECK-LABEL: test_channels_last_input
# CHECK: torch.aten.upsample_nearest2d
# CHECK-SAME: torch.nearest2d_cpu_channels_last = true
def test_channels_last_input():
    import_resize(torch.channels_last)


@run
# CHECK-LABEL: test_unknown_input_layout
# CHECK: torch.aten.upsample_nearest2d
# CHECK-NOT: torch.nearest2d_cpu_channels_last
# CHECK: return
def test_unknown_input_layout():
    import_resize(torch.contiguous_format, with_fake_value=False)
