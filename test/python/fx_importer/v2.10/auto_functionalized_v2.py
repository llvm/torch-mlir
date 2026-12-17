# Part of the LLVM Project, under the Apache License v2.0 WITH LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.

# RUN: %PYTHON %s | FileCheck %s

from typing import List, Optional

import torch
import torch.nn as nn
from torch.export import Dim

from torch_mlir import fx
from torch_mlir.fx import get_decomposition_table


@torch.library.custom_op("torch_mlir_test_v2::add_one_", mutates_args=["x"])
def add_one_(x: torch.Tensor) -> None:
    x.add_(1)


@torch.library.custom_op("torch_mlir_test_v2::add_two_", mutates_args=["x", "y"])
def add_two_(x: torch.Tensor, y: torch.Tensor, s: int) -> None:
    x.add_(s)
    y.mul_(s)


@torch.library.custom_op("torch_mlir_test_v2::add_list_", mutates_args=["xs"])
def add_list_(xs: list[torch.Tensor]) -> None:
    for x in xs:
        x.add_(1)


@torch.library.custom_op("torch_mlir_test_v2::add_one_ret", mutates_args=["x"])
def add_one_ret(x: torch.Tensor) -> torch.Tensor:
    x.add_(1)
    return x * 2


@add_one_ret.register_fake
def add_one_ret_fake(x):
    return torch.empty_like(x)


@torch.library.custom_op("torch_mlir_test_v2::add_default_", mutates_args=["x"])
def add_default_(x: torch.Tensor, s: int = 2) -> None:
    x.add_(s)


@torch.library.custom_op("torch_mlir_test_v2::opt_ret", mutates_args=["x"])
def opt_ret(x: Optional[torch.Tensor]) -> torch.Tensor:
    if x is not None:
        x.add_(1)
    return torch.ones(2)


@opt_ret.register_fake
def opt_ret_fake(x):
    if x is None:
        return torch.ones(2)
    return x.new_ones(2)


@torch.library.custom_op(
    "torch_mlir_test_v2::opt_list_and_tensor", mutates_args=["xs", "y"]
)
def opt_list_and_tensor(
    xs: Optional[List[torch.Tensor]], y: torch.Tensor
) -> torch.Tensor:
    if xs is not None:
        for x in xs:
            x.add_(1)
    y.add_(2)
    return y.clone()


@opt_list_and_tensor.register_fake
def opt_list_and_tensor_fake(xs, y):
    return y.clone()


@torch.library.custom_op("torch_mlir_test_v2::opt_elem_list", mutates_args=["xs"])
def opt_elem_list(xs: List[Optional[torch.Tensor]]) -> None:
    for x in xs:
        if x is not None:
            x.add_(1)


def _afv2_node(program):
    return next(
        node
        for node in program.graph.nodes
        if node.target is torch.ops.higher_order.auto_functionalized_v2
    )


def import_mutated_afv2(module, args, mutate):
    program = torch.export.export(module, args, strict=False)
    program = program.run_decompositions(get_decomposition_table(None))
    mutate(_afv2_node(program))
    return fx.export_and_import(program, decomposition_table=[])


def expect_not_implemented(fn):
    try:
        fn()
    except NotImplementedError as e:
        print(f"NotImplementedError: {e}")
        return
    raise AssertionError("expected import to raise NotImplementedError")


class _BasicSliceModule(nn.Module):
    def forward(self, x):
        y = x * 2
        add_one_(y[1:])
        return y


def run(f):
    print(f"{f.__name__}")
    print("-" * len(f.__name__))
    f()
    print()


# CHECK-LABEL: test_auto_functionalized_v2_slice
# CHECK: func.func @main(%{{.*}}: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: %[[SLICE:.*]] = torch.aten.slice.Tensor %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,4],f32>
# CHECK: %[[UPDATED:.*]] = torch.operator "torch.torch_mlir_test_v2.add_one_"(%[[SLICE]]) : (!torch.vtensor<[2,4],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: return %[[UPDATED]] : !torch.vtensor<[3,4],f32>
@run
def test_auto_functionalized_v2_slice():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(y[1:])
            return y

    m = fx.export_and_import(Basic(), torch.randn(3, 4))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_base
# CHECK: func.func @main(%{{.*}}: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: %[[MUL:.*]] = torch.aten.mul.Scalar %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int -> !torch.vtensor<[3,4],f32>
# CHECK: %[[UPDATED:.*]] = torch.operator "torch.torch_mlir_test_v2.add_one_"(%[[MUL]]) : (!torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: return %[[UPDATED]] : !torch.vtensor<[3,4],f32>
@run
def test_auto_functionalized_v2_base():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(y)
            return y

    m = fx.export_and_import(Basic(), torch.randn(3, 4))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_multi_base
# CHECK: func.func @main(%[[ARG0:.*]]: !torch.vtensor<[3,4],f32>, %[[ARG1:.*]]: !torch.vtensor<[3,4],f32>)
# CHECK: %[[SLICE:.*]] = torch.aten.slice.Tensor %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,4],f32>
# CHECK: %[[INT3:.*]] = torch.constant.int 3
# CHECK: %[[RES:.*]]:2 = torch.operator "torch.torch_mlir_test_v2.add_two_"(%[[SLICE]], %[[ARG1]], %[[INT3]]) : (!torch.vtensor<[2,4],f32>, !torch.vtensor<[3,4],f32>, !torch.int) -> (!torch.vtensor<[3,4],f32>, !torch.vtensor<[3,4],f32>)
# CHECK: return %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.vtensor<[3,4],f32>, !torch.vtensor<[3,4],f32>
@run
def test_auto_functionalized_v2_multi_base():
    class Basic(nn.Module):
        def forward(self, x, z):
            y = x * 2
            add_two_(y[1:], z, 3)
            return y, z

    m = fx.export_and_import(Basic(), torch.randn(3, 4), torch.randn(3, 4))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_as_strided_view
# CHECK: func.func @main(%{{.*}}: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: %[[INDEX0:.*]] = torch.vtensor.literal{{.*}} : !torch.vtensor<[4,3],si64>
# CHECK: %[[INDEX1:.*]] = torch.vtensor.literal{{.*}} : !torch.vtensor<[4,3],si64>
# CHECK: %[[INDICES:.*]] = torch.prim.ListConstruct %[[INDEX0]], %[[INDEX1]] : (!torch.vtensor<[4,3],si64>, !torch.vtensor<[4,3],si64>) -> !torch.list<optional<vtensor>>
# CHECK: %[[VIEW:.*]] = torch.aten.index.Tensor %{{.*}}, %[[INDICES]] : !torch.vtensor<[3,4],f32>, !torch.list<optional<vtensor>> -> !torch.vtensor<[4,3],f32>
# CHECK: %[[UPDATED:.*]] = torch.operator "torch.torch_mlir_test_v2.add_one_"(%[[VIEW]]) : (!torch.vtensor<[4,3],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: return %[[UPDATED]] : !torch.vtensor<[3,4],f32>
@run
def test_auto_functionalized_v2_as_strided_view():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(y.t())
            return y

    m = fx.export_and_import(Basic(), torch.randn(3, 4))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_tensor_list
# CHECK: func.func @main(%{{.*}}: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: %[[SLICE0:.*]] = torch.aten.slice.Tensor %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,4],f32>
# CHECK: %[[SLICE1:.*]] = torch.aten.slice.Tensor %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[1,4],f32>
# CHECK: %[[LIST:.*]] = torch.prim.ListConstruct %[[SLICE0]], %[[SLICE1]] : (!torch.vtensor<[2,4],f32>, !torch.vtensor<[1,4],f32>) -> !torch.list<vtensor>
# CHECK: %[[UPDATED:.*]] = torch.operator "torch.torch_mlir_test_v2.add_list_"(%[[LIST]]) : (!torch.list<vtensor>) -> !torch.vtensor<[3,4],f32>
# CHECK: return %[[UPDATED]] : !torch.vtensor<[3,4],f32>
@run
def test_auto_functionalized_v2_tensor_list():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_list_([y[1:], y[2:]])
            return y

    m = fx.export_and_import(Basic(), torch.randn(3, 4))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_return
# CHECK: func.func @main(%{{.*}}: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: %[[SLICE:.*]] = torch.aten.slice.Tensor %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,4],f32>
# CHECK: %[[RES:.*]]:2 = torch.operator "torch.torch_mlir_test_v2.add_one_ret"(%[[SLICE]]) : (!torch.vtensor<[2,4],f32>) -> (!torch.vtensor<[2,4],f32>, !torch.vtensor<[3,4],f32>)
# CHECK: return %[[RES]]#1 : !torch.vtensor<[3,4],f32>
@run
def test_auto_functionalized_v2_return():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_ret(y[1:])
            return y

    m = fx.export_and_import(Basic(), torch.randn(3, 4))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_alias
# CHECK: func.func @main(%{{.*}}: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: %[[MUL:.*]] = torch.aten.mul.Scalar %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int -> !torch.vtensor<[3,4],f32>
# CHECK-NOT: torch.aten.alias
# CHECK-NOT: torch.aten.slice.Tensor
# CHECK-NOT: torch.aten.index.Tensor
# CHECK: %[[UPDATED:.*]] = torch.operator "torch.torch_mlir_test_v2.add_one_"(%[[MUL]]) : (!torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: return %[[UPDATED]] : !torch.vtensor<[3,4],f32>
@run
def test_auto_functionalized_v2_alias():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(torch.ops.aten.alias.default(y))
            return y

    m = fx.export_and_import(Basic(), torch.randn(3, 4))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_optional_mutable_tensor_some
# CHECK: func.func @main(%{{.*}}: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: %[[SLICE:.*]] = torch.aten.slice.Tensor %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,4],f32>
# CHECK: %[[RES:.*]]:2 = torch.operator "torch.torch_mlir_test_v2.opt_ret"(%[[SLICE]]) : (!torch.vtensor<[2,4],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[3,4],f32>)
# CHECK: return %[[RES]]#1 : !torch.vtensor<[3,4],f32>
@run
def test_auto_functionalized_v2_optional_mutable_tensor_some():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            opt_ret(y[1:])
            return y

    m = fx.export_and_import(Basic(), torch.randn(3, 4))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_optional_mutable_tensor_none
# CHECK: func.func @main(%{{.*}}: !torch.vtensor<[3,4],f32>) -> (!torch.vtensor<[3,4],f32>, !torch.vtensor<[2],f32>)
# CHECK: %[[MUL:.*]] = torch.aten.mul.Scalar %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int -> !torch.vtensor<[3,4],f32>
# CHECK: %[[NONE:.*]] = torch.constant.none
# CHECK: %[[RES:.*]] = torch.operator "torch.torch_mlir_test_v2.opt_ret"(%[[NONE]]) : (!torch.none) -> !torch.vtensor<[2],f32>
# CHECK: return %[[MUL]], %[[RES]] : !torch.vtensor<[3,4],f32>, !torch.vtensor<[2],f32>
@run
def test_auto_functionalized_v2_optional_mutable_tensor_none():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            r = opt_ret(None)
            return y, r

    m = fx.export_and_import(Basic(), torch.randn(3, 4))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_optional_mutable_tensor_list_none
# CHECK: func.func @main(%[[ARG0:.*]]: !torch.vtensor<[3,4],f32>, %[[ARG1:.*]]: !torch.vtensor<[3,4],f32>) -> (!torch.vtensor<[3,4],f32>, !torch.vtensor<[3,4],f32>)
# CHECK: %[[MUL:.*]] = torch.aten.mul.Scalar %[[ARG0]], %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int -> !torch.vtensor<[3,4],f32>
# CHECK: %[[NONE:.*]] = torch.constant.none
# CHECK: %[[SLICE:.*]] = torch.aten.slice.Tensor %[[MUL]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,4],f32>
# CHECK: %[[RES:.*]]:2 = torch.operator "torch.torch_mlir_test_v2.opt_list_and_tensor"(%[[NONE]], %[[SLICE]]) : (!torch.none, !torch.vtensor<[2,4],f32>) -> (!torch.vtensor<[2,4],f32>, !torch.vtensor<[3,4],f32>)
# CHECK: return %[[RES]]#1, %[[ARG1]] : !torch.vtensor<[3,4],f32>, !torch.vtensor<[3,4],f32>
@run
def test_auto_functionalized_v2_optional_mutable_tensor_list_none():
    class Basic(nn.Module):
        def forward(self, x, z):
            y = x * 2
            opt_list_and_tensor(None, y[1:])
            return y, z

    m = fx.export_and_import(Basic(), torch.randn(3, 4), torch.randn(3, 4))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_optional_elements_list
# CHECK: func.func @main(%{{.*}}: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: %[[SLICE:.*]] = torch.aten.slice.Tensor %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,4],f32>
# CHECK: %[[LIST:.*]] = torch.prim.ListConstruct %[[SLICE]] : (!torch.vtensor<[2,4],f32>) -> !torch.list<optional<vtensor>>
# CHECK: %[[UPDATED:.*]] = torch.operator "torch.torch_mlir_test_v2.opt_elem_list"(%[[LIST]]) : (!torch.list<optional<vtensor>>) -> !torch.vtensor<[3,4],f32>
# CHECK: return %[[UPDATED]] : !torch.vtensor<[3,4],f32>
@run
def test_auto_functionalized_v2_optional_elements_list():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            opt_elem_list([y[1:]])
            return y

    m = fx.export_and_import(Basic(), torch.randn(3, 4))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_repeated_base
# CHECK: func.func @main(%{{.*}}: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: %[[MUL:.*]] = torch.aten.mul.Scalar %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int -> !torch.vtensor<[3,4],f32>
# CHECK: %[[SLICE0:.*]] = torch.aten.slice.Tensor %[[MUL]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,4],f32>
# CHECK: %[[SLICE1:.*]] = torch.aten.slice.Tensor %[[MUL]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[1,4],f32>
# CHECK: %[[INT3:.*]] = torch.constant.int 3
# CHECK: %[[UPDATED:.*]] = torch.operator "torch.torch_mlir_test_v2.add_two_"(%[[SLICE0]], %[[SLICE1]], %[[INT3]]) : (!torch.vtensor<[2,4],f32>, !torch.vtensor<[1,4],f32>, !torch.int) -> !torch.vtensor<[3,4],f32>
# CHECK: return %[[UPDATED]] : !torch.vtensor<[3,4],f32>
@run
def test_auto_functionalized_v2_repeated_base():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_two_(y[1:], y[2:], 3)
            return y

    m = fx.export_and_import(Basic(), torch.randn(3, 4))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_reshape_as_strided
# CHECK: func.func @main(%{{.*}}: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: %[[MUL:.*]] = torch.aten.mul.Scalar %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int -> !torch.vtensor<[3,4],f32>
# CHECK: %[[INDEX0:.*]] = torch.vtensor.literal{{.*}} : !torch.vtensor<[2,6],si64>
# CHECK: %[[INDEX1:.*]] = torch.vtensor.literal{{.*}} : !torch.vtensor<[2,6],si64>
# CHECK: %[[INDICES:.*]] = torch.prim.ListConstruct %[[INDEX0]], %[[INDEX1]] : (!torch.vtensor<[2,6],si64>, !torch.vtensor<[2,6],si64>) -> !torch.list<optional<vtensor>>
# CHECK: %[[VIEW:.*]] = torch.aten.index.Tensor %[[MUL]], %[[INDICES]] : !torch.vtensor<[3,4],f32>, !torch.list<optional<vtensor>> -> !torch.vtensor<[2,6],f32>
# CHECK: %[[UPDATED:.*]] = torch.operator "torch.torch_mlir_test_v2.add_one_"(%[[VIEW]]) : (!torch.vtensor<[2,6],f32>) -> !torch.vtensor<[3,4],f32>
# CHECK: return %[[UPDATED]] : !torch.vtensor<[3,4],f32>
@run
def test_auto_functionalized_v2_reshape_as_strided():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(y.reshape(2, 6))
            return y

    m = fx.export_and_import(Basic(), torch.randn(3, 4))
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_dynamic_slice
# CHECK: func.func @main(%[[ARG0:.*]]: !torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,4],f32>
# CHECK: %[[SIZE:.*]] = torch.aten.size.int %[[ARG0]], %{{.*}} : !torch.vtensor<[?,4],f32>, !torch.int -> !torch.int
# CHECK: %[[ADD:.*]] = torch.aten.add.Scalar %[[ARG0]], %{{.*}}, %{{.*}} : !torch.vtensor<[?,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[?,4],f32>
# CHECK: torch.aten.slice.Tensor %[[ADD]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.vtensor<[?,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?,4],f32>
# CHECK: %[[SLICE:.*]] = torch.aten.slice.Tensor %[[ADD]], %{{.*}}, %{{.*}}, %[[SIZE]], %{{.*}} : !torch.vtensor<[?,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?,4],f32>
# CHECK: %[[UPDATED:.*]] = torch.operator "torch.torch_mlir_test_v2.add_one_"(%[[SLICE]]) : (!torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,4],f32>
# CHECK: return %[[UPDATED]] : !torch.vtensor<[?,4],f32>
@run
def test_auto_functionalized_v2_dynamic_slice():
    class Basic(nn.Module):
        def forward(self, x):
            y = x + 1
            add_one_(y[1:])
            return y

    m = fx.export_and_import(
        Basic(),
        torch.randn(3, 4),
        dynamic_shapes={"x": {0: Dim("n", min=3, max=8)}},
    )
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_default_arg
# CHECK: %[[MUL:.*]] = torch.aten.mul.Scalar %{{.*}}, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int -> !torch.vtensor<[3,4],f32>
# CHECK: %[[DEFAULT:.*]] = torch.constant.int 2
# CHECK: %[[UPDATED:.*]] = torch.operator "torch.torch_mlir_test_v2.add_default_"(%[[MUL]], %[[DEFAULT]]) : (!torch.vtensor<[3,4],f32>, !torch.int) -> !torch.vtensor<[3,4],f32>
# CHECK: return %[[UPDATED]] : !torch.vtensor<[3,4],f32>
@run
def test_auto_functionalized_v2_default_arg():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_default_(y)
            return y

    def mutate(node):
        kwargs = dict(node.kwargs)
        kwargs.pop("s")
        node.kwargs = kwargs

    m = import_mutated_afv2(Basic(), (torch.randn(3, 4),), mutate)
    print(m)
    m.operation.verify()


# CHECK-LABEL: test_auto_functionalized_v2_reject_hop_target
# CHECK: NotImplementedError: auto_functionalized_v2 over a HigherOrderOperator is not supported
@run
def test_auto_functionalized_v2_reject_hop_target():
    def mutate(node):
        node.args = (torch.ops.higher_order.cond,)

    expect_not_implemented(
        lambda: import_mutated_afv2(_BasicSliceModule(), (torch.randn(3, 4),), mutate)
    )


# CHECK-LABEL: test_auto_functionalized_v2_reject_missing_metadata
# CHECK: NotImplementedError: auto_functionalized_v2 missing metadata for argument 'x'
@run
def test_auto_functionalized_v2_reject_missing_metadata():
    def mutate(node):
        kwargs = dict(node.kwargs)
        for key in ("_x_base_index", "_x_slice_dim", "_x_slice_start", "_x_slice_end"):
            kwargs.pop(key, None)
        node.kwargs = kwargs

    expect_not_implemented(
        lambda: import_mutated_afv2(_BasicSliceModule(), (torch.randn(3, 4),), mutate)
    )


# CHECK-LABEL: test_auto_functionalized_v2_reject_dynamic_as_strided
# CHECK: NotImplementedError: auto_functionalized_v2 requires static _x_size to reconstruct views
@run
def test_auto_functionalized_v2_reject_dynamic_as_strided():
    class Basic(nn.Module):
        def forward(self, x):
            y = x * 2
            add_one_(y.t())
            return y

    expect_not_implemented(
        lambda: fx.export_and_import(
            Basic(),
            torch.randn(3, 4),
            dynamic_shapes={"x": {0: Dim("n", min=3, max=8)}},
        )
    )
