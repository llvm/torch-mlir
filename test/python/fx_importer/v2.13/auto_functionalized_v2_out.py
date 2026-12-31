# Part of the LLVM Project, under the Apache License v2.0 WITH LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.

# RUN: %PYTHON %s | FileCheck %s

import torch
import torch.nn as nn
from torch.export import Dim

from torch_mlir import fx
from torch_mlir.fx import get_decomposition_table


@torch.library.custom_op(
    "torch_mlir_test_v2_out::add_one_out",
    mutates_args={"out"},
    tags=torch.Tag.out,
)
def add_one_out(x: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    out.copy_(x + 1)
    return out


@torch.library.custom_op(
    "torch_mlir_test_v2_out::add_two_out",
    mutates_args={"out1", "out2"},
    tags=torch.Tag.out,
)
def add_two_out(
    x: torch.Tensor, *, out1: torch.Tensor, out2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out1.copy_(x + 1)
    out2.copy_(x * 2)
    return out1, out2


def run(f):
    print(f"{f.__name__}")
    print("-" * len(f.__name__))
    f()
    print()


def import_mutated_out(module, args, mutate, dynamic_shapes=None):
    program = torch.export.export(
        module, args, strict=False, dynamic_shapes=dynamic_shapes
    )
    program = program.run_decompositions(get_decomposition_table(None))
    node = next(
        node
        for node in program.graph.nodes
        if node.target is torch.ops.higher_order.auto_functionalized_v2
    )
    mutate(node)
    return fx.export_and_import(program, decomposition_table=[])


def expect_not_implemented(fn):
    try:
        fn()
    except NotImplementedError as e:
        print(f"NotImplementedError: {e}")
        return
    raise AssertionError("expected import to raise NotImplementedError")


# CHECK-LABEL: test_auto_functionalized_v2_out
# CHECK: func.func @main(%[[ARG0:.*]]: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32>
# CHECK: %[[SIZE:.*]] = torch.prim.ListConstruct %{{.*}}, %{{.*}} : (!torch.int, !torch.int) -> !torch.list<int>
# CHECK: %[[STRIDE:.*]] = torch.prim.ListConstruct %{{.*}}, %{{.*}} : (!torch.int, !torch.int) -> !torch.list<int>
# CHECK: %[[OUT:.*]] = torch.aten.empty_strided %[[SIZE]], %[[STRIDE]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.list<int>, !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[2,3],f32>
# CHECK: %[[RES:.*]] = torch.operator "torch.torch_mlir_test_v2_out.add_one_out"(%[[ARG0]], %[[OUT]]) : (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32>
# CHECK: return %[[RES]] : !torch.vtensor<[2,3],f32>
@run
def test_auto_functionalized_v2_out():
    class Basic(nn.Module):
        def forward(self, x):
            out = torch.empty_like(x)
            add_one_out(x, out=out)
            return out

    m = fx.export_and_import(Basic(), torch.randn(2, 3))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_out_dynamic
# CHECK: func.func @main(%[[ARG0:.*]]: !torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,4],f32>
# CHECK: %[[DIM0:.*]] = torch.aten.size.int %[[ARG0]], %{{.*}} : !torch.vtensor<[?,4],f32>, !torch.int -> !torch.int
# CHECK: %[[SIZE:.*]] = torch.prim.ListConstruct %[[DIM0]], %{{.*}} : (!torch.int, !torch.int) -> !torch.list<int>
# CHECK: %[[STRIDE:.*]] = torch.prim.ListConstruct %{{.*}}, %{{.*}} : (!torch.int, !torch.int) -> !torch.list<int>
# CHECK: %[[OUT:.*]] = torch.aten.empty_strided %[[SIZE]], %[[STRIDE]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.list<int>, !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[?,4],f32>
# CHECK: %[[RES:.*]] = torch.operator "torch.torch_mlir_test_v2_out.add_one_out"(%[[ARG0]], %[[OUT]]) : (!torch.vtensor<[?,4],f32>, !torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,4],f32>
# CHECK: return %[[RES]] : !torch.vtensor<[?,4],f32>
@run
def test_auto_functionalized_v2_out_dynamic():
    class Basic(nn.Module):
        def forward(self, x):
            out = torch.empty_like(x)
            add_one_out(x, out=out)
            return out

    m = fx.export_and_import(
        Basic(),
        torch.randn(2, 4),
        dynamic_shapes={"x": {0: Dim("n", min=2, max=8)}},
    )
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_out_noncontiguous
# CHECK: func.func @main(%[[ARG0:.*]]: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32>
# CHECK: %[[SIZE:.*]] = torch.prim.ListConstruct %{{.*}}, %{{.*}} : (!torch.int, !torch.int) -> !torch.list<int>
# CHECK: %[[INT1:.*]] = torch.constant.int 1
# CHECK: %[[INT2:.*]] = torch.constant.int 2
# CHECK: %[[STRIDE:.*]] = torch.prim.ListConstruct %[[INT1]], %[[INT2]] : (!torch.int, !torch.int) -> !torch.list<int>
# CHECK: %[[OUT:.*]] = torch.aten.empty_strided %[[SIZE]], %[[STRIDE]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.list<int>, !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[2,3],f32>
# CHECK: %[[RES:.*]] = torch.operator "torch.torch_mlir_test_v2_out.add_one_out"(%[[ARG0]], %[[OUT]]) : (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32>
# CHECK: return %[[RES]] : !torch.vtensor<[2,3],f32>
@run
def test_auto_functionalized_v2_out_noncontiguous():
    class Basic(nn.Module):
        def forward(self, x):
            out = torch.empty_strided((2, 3), (1, 2), dtype=x.dtype, device=x.device)
            add_one_out(x, out=out)
            return out

    m = fx.export_and_import(Basic(), torch.randn(2, 3))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_out_multiple
# CHECK: func.func @main(%[[ARG0:.*]]: !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>)
# CHECK: %[[OUT1:.*]] = torch.aten.empty_strided %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.list<int>, !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[2,3],f32>
# CHECK: %[[OUT2:.*]] = torch.aten.empty_strided %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.list<int>, !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[2,3],f32>
# CHECK: %[[RES:.*]]:2 = torch.operator "torch.torch_mlir_test_v2_out.add_two_out"(%[[ARG0]], %[[OUT1]], %[[OUT2]]) : (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>)
# CHECK: return %[[RES]]#0, %[[RES]]#1 : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>
@run
def test_auto_functionalized_v2_out_multiple():
    class Basic(nn.Module):
        def forward(self, x):
            out1 = torch.empty_like(x)
            out2 = torch.empty_like(x)
            add_two_out(x, out1=out1, out2=out2)
            return out1, out2

    m = fx.export_and_import(Basic(), torch.randn(2, 3))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_out_reject_bare_symint
# CHECK: NotImplementedError: auto_functionalized_v2 requires _out_size to be a static int or an FX node
@run
def test_auto_functionalized_v2_out_reject_bare_symint():
    class Basic(nn.Module):
        def forward(self, x):
            out = torch.empty_like(x)
            add_one_out(x, out=out)
            return out

    def mutate(node):
        kwargs = dict(node.kwargs)
        kwargs["_out_size"] = [
            value.meta["val"] if isinstance(value, torch.fx.Node) else value
            for value in kwargs["_out_size"]
        ]
        node.kwargs = kwargs

    expect_not_implemented(
        lambda: import_mutated_out(
            Basic(),
            (torch.randn(2, 4),),
            mutate,
            dynamic_shapes={"x": {0: Dim("n", min=2, max=8)}},
        )
    )


# CHECK-LABEL: test_auto_functionalized_v2_out_reject_missing_metadata
# CHECK: NotImplementedError: auto_functionalized_v2 out= argument 'out' is missing metadata '_out_dtype'
@run
def test_auto_functionalized_v2_out_reject_missing_metadata():
    class Basic(nn.Module):
        def forward(self, x):
            out = torch.empty_like(x)
            add_one_out(x, out=out)
            return out

    def mutate(node):
        kwargs = dict(node.kwargs)
        del kwargs["_out_dtype"]
        node.kwargs = kwargs

    expect_not_implemented(
        lambda: import_mutated_out(Basic(), (torch.randn(2, 3),), mutate)
    )
