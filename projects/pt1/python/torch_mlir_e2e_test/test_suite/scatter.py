# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.

import torch

from torch_mlir_e2e_test.framework import TestUtils
from torch_mlir_e2e_test.registry import register_test_case
from torch_mlir_e2e_test.annotations import annotate_args, export

# ==============================================================================


class MaskedScatterStaticBasic(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([4, 4], torch.float32, True),
            ([4, 4], torch.bool, True),
            ([8, 8], torch.float32, True),
        ]
    )
    def forward(self, x, mask, y):
        return torch.masked_scatter(x, mask, y)


@register_test_case(module_factory=lambda: MaskedScatterStaticBasic())
def MaskedScatterStaticBasic_basic(module, tu: TestUtils):
    x = torch.rand(4, 4)
    mask = torch.rand(4, 4) > 0.5
    y = torch.rand(8, 8)
    module.forward(x, mask, y)


class MaskedScatterBroadcastSelf(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([1, 4], torch.float32, True),
            ([3, 4], torch.bool, True),
            ([12], torch.float32, True),
        ]
    )
    def forward(self, x, mask, y):
        return torch.ops.aten.masked_scatter(x, mask, y)


@register_test_case(module_factory=lambda: MaskedScatterBroadcastSelf())
def MaskedScatterBroadcastSelf_basic(module, tu: TestUtils):
    x = tu.rand(1, 4)
    mask = tu.rand(3, 4) > 0.5
    y = tu.rand(12)
    module.forward(x, mask, y)


class MaskedScatterBroadcastSelfEmptySource(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([1, 4], torch.float32, True),
            ([3, 4], torch.bool, True),
            ([0], torch.float32, True),
        ]
    )
    def forward(self, x, mask, y):
        return torch.ops.aten.masked_scatter(x, mask, y)


@register_test_case(module_factory=lambda: MaskedScatterBroadcastSelfEmptySource())
def MaskedScatterBroadcastSelfEmptySource_basic(module, tu: TestUtils):
    x = tu.rand(1, 4)
    mask = torch.zeros(3, 4, dtype=torch.bool)
    y = tu.rand(0)
    module.forward(x, mask, y)


class IndexPutImpl1DFloatNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten._index_put_impl_(
            input, (index,), value, accumulate=False, unsafe=False
        )


@register_test_case(module_factory=lambda: IndexPutImpl1DFloatNonAccumulateModule())
def IndexPutImpl1DFloatNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(100), tu.randint(250, high=100), tu.rand(250))


class IndexPutImpl2DFloatNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten._index_put_impl_(
            input, (index,), value, accumulate=False, unsafe=False
        )


@register_test_case(module_factory=lambda: IndexPutImpl2DFloatNonAccumulateModule())
def IndexPutImpl2DFloatNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8), tu.randint(5, high=4), tu.rand(5, 8))


class IndexPutImpl2DImplicitModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([10, 8], torch.float32, True),
            ([1], torch.int64, True),
            ([8], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten._index_put_impl_(
            input, (index,), value, accumulate=False, unsafe=False
        )


@register_test_case(module_factory=lambda: IndexPutImpl2DImplicitModule())
def IndexPutImpl2DImplicitModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8), tu.randint(1, high=4), tu.rand(8))


class IndexPutImpl2DNoneIndexStaticModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([1, 4], torch.int64, True),
            ([3], torch.int64, True),
            ([1, 3], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten._index_put_impl_(
            input, (None, index), value, accumulate=False, unsafe=False
        )


@register_test_case(module_factory=lambda: IndexPutImpl2DNoneIndexStaticModule())
def IndexPutImpl2DNoneIndexStaticModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(1, 4, high=3), tu.randint(3, high=3), tu.randint(1, 3, high=1)
    )


class IndexPutImpl3DFloatNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1, -1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten._index_put_impl_(
            input, (index,), value, accumulate=False, unsafe=False
        )


@register_test_case(module_factory=lambda: IndexPutImpl3DFloatNonAccumulateModule())
def IndexPutImpl3DFloatNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(5, high=4), tu.rand(5, 8, 6))


# ==============================================================================


class IndexPutImpl1DIntNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten._index_put_impl_(
            input, (index,), value, accumulate=False, unsafe=False
        )


@register_test_case(module_factory=lambda: IndexPutImpl1DIntNonAccumulateModule())
def IndexPutImpl1DIntNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(200, high=1000),
        tu.randint(300, high=100),
        tu.randint(300, high=10000),
    )


# ==============================================================================


class IndexPutImpl1DFloatAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten._index_put_impl_(
            input, (index,), value, accumulate=True, unsafe=False
        )


@register_test_case(module_factory=lambda: IndexPutImpl1DFloatAccumulateModule())
def IndexPutImpl1DFloatAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(1000), tu.randint(500, high=10), tu.rand(500))


class IndexPutImpl2DFloatAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten._index_put_impl_(
            input.clone(), (index,), value, accumulate=True, unsafe=False
        )


@register_test_case(module_factory=lambda: IndexPutImpl2DFloatAccumulateModule())
def IndexPutImpl2DFloatAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8), tu.randint(5, high=4), tu.rand(5, 8))


class IndexPutImpl3DFloatAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1, -1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten._index_put_impl_(
            input.clone(), (index,), value, accumulate=True, unsafe=False
        )


@register_test_case(module_factory=lambda: IndexPutImpl3DFloatAccumulateModule())
def IndexPutImpl3DFloatAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(5, high=4), tu.rand(5, 8, 6))


# ==============================================================================


class IndexPutImpl1DIntAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten._index_put_impl_(
            input, (index,), value, accumulate=True, unsafe=False
        )


@register_test_case(module_factory=lambda: IndexPutImpl1DIntAccumulateModule())
def IndexPutImpl1DIntAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(10, high=100), tu.randint(10, high=10), tu.randint(10, high=1000)
    )


# ==============================================================================


class IndexPut1DFloatNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, (index,), value, accumulate=False)


@register_test_case(module_factory=lambda: IndexPut1DFloatNonAccumulateModule())
def IndexPut1DFloatNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(100), tu.randint(250, high=100), tu.rand(250))


class IndexPut2DFloatNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, (index,), value, accumulate=False)


@register_test_case(module_factory=lambda: IndexPut2DFloatNonAccumulateModule())
def IndexPut2DFloatNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8), tu.randint(5, high=4), tu.rand(5, 8))


class IndexPut3DFloatNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1, -1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, (index,), value, accumulate=False)


@register_test_case(module_factory=lambda: IndexPut3DFloatNonAccumulateModule())
def IndexPut3DFloatNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(5, high=4), tu.rand(5, 8, 6))


# ==============================================================================


class IndexPut1DIntNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, (index,), value, accumulate=False)


@register_test_case(module_factory=lambda: IndexPut1DIntNonAccumulateModule())
def IndexPut1DIntNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(200, high=1000),
        tu.randint(300, high=100),
        tu.randint(300, high=10000),
    )


class IndexPut2DIntNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1, -1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, (index,), value, accumulate=False)


@register_test_case(module_factory=lambda: IndexPut2DIntNonAccumulateModule())
def IndexPut2DIntNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, high=1000), tu.randint(5, high=4), tu.randint(5, 8, high=1000)
    )


class IndexPut3DIntNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1, -1, -1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, (index,), value, accumulate=False)


@register_test_case(module_factory=lambda: IndexPut3DIntNonAccumulateModule())
def IndexPut3DIntNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, high=1000),
        tu.randint(5, high=4),
        tu.randint(5, 8, 6, high=1000),
    )


# ==============================================================================


class IndexPut1DFloatAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, (index,), value, accumulate=True)


@register_test_case(module_factory=lambda: IndexPut1DFloatAccumulateModule())
def IndexPut1DFloatAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(1000), tu.randint(500, high=10), tu.rand(500))


class IndexPut2DFloatAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, (index,), value, accumulate=True)


@register_test_case(module_factory=lambda: IndexPut2DFloatAccumulateModule())
def IndexPut2DFloatAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8), tu.randint(5, high=4), tu.rand(5, 8))


class IndexPut3DFloatAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1, -1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, (index,), value, accumulate=True)


@register_test_case(module_factory=lambda: IndexPut3DFloatAccumulateModule())
def IndexPut3DFloatAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(5, high=4), tu.rand(5, 8, 6))


# ==============================================================================


class IndexPut1DIntAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, (index,), value, accumulate=True)


@register_test_case(module_factory=lambda: IndexPut1DIntAccumulateModule())
def IndexPut1DIntAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(10, high=100), tu.randint(10, high=10), tu.randint(10, high=1000)
    )


class IndexPut2DIntAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1, -1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, (index,), value, accumulate=True)


@register_test_case(module_factory=lambda: IndexPut2DIntAccumulateModule())
def IndexPut2DIntAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, high=1000), tu.randint(5, high=4), tu.randint(5, 8, high=1000)
    )


class IndexPut3DIntAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1, -1, -1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, (index,), value, accumulate=True)


@register_test_case(module_factory=lambda: IndexPut3DIntAccumulateModule())
def IndexPut3DIntAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, high=1000),
        tu.randint(5, high=4),
        tu.randint(5, 8, 6, high=1000),
    )


# ==============================================================================
# IndexPutHackedTwin tests are using the aten.index_put.hacked_twin operator.


class IndexPutHackedTwin1DFloatNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, [index], value, accumulate=False)


@register_test_case(
    module_factory=lambda: IndexPutHackedTwin1DFloatNonAccumulateModule()
)
def IndexPutHackedTwin1DFloatNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(100), tu.randint(250, high=100), tu.rand(250))


class IndexPutHackedTwin2DFloatNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, [index], value, accumulate=False)


@register_test_case(
    module_factory=lambda: IndexPutHackedTwin2DFloatNonAccumulateModule()
)
def IndexPutHackedTwin2DFloatNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8), tu.randint(5, high=4), tu.rand(5, 8))


class IndexPutHackedTwin3DFloatNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1, -1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, [index], value, accumulate=False)


@register_test_case(
    module_factory=lambda: IndexPutHackedTwin3DFloatNonAccumulateModule()
)
def IndexPutHackedTwin3DFloatNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(5, high=4), tu.rand(5, 8, 6))


# ==============================================================================


class IndexPutHackedTwin1DIntNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, [index], value, accumulate=False)


@register_test_case(module_factory=lambda: IndexPutHackedTwin1DIntNonAccumulateModule())
def IndexPutHackedTwin1DIntNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(200, high=1000),
        tu.randint(300, high=100),
        tu.randint(300, high=10000),
    )


class IndexPutHackedTwin2DIntNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1, -1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, [index], value, accumulate=False)


@register_test_case(module_factory=lambda: IndexPutHackedTwin2DIntNonAccumulateModule())
def IndexPutHackedTwin2DIntNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, high=1000), tu.randint(5, high=4), tu.randint(5, 8, high=1000)
    )


class IndexPutHackedTwin3DIntNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1, -1, -1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, [index], value, accumulate=False)


@register_test_case(module_factory=lambda: IndexPutHackedTwin3DIntNonAccumulateModule())
def IndexPutHackedTwin3DIntNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, high=1000),
        tu.randint(5, high=4),
        tu.randint(5, 8, 6, high=1000),
    )


# ==============================================================================


class IndexPutHackedTwin1DFloatAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, [index], value, accumulate=True)


@register_test_case(module_factory=lambda: IndexPutHackedTwin1DFloatAccumulateModule())
def IndexPutHackedTwin1DFloatAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(1000), tu.randint(500, high=10), tu.rand(500))


class IndexPutHackedTwin2DFloatAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, [index], value, accumulate=True)


@register_test_case(module_factory=lambda: IndexPutHackedTwin2DFloatAccumulateModule())
def IndexPutHackedTwin2DFloatAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8), tu.randint(5, high=4), tu.rand(5, 8))


class IndexPutHackedTwin3DFloatAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1, -1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, [index], value, accumulate=True)


@register_test_case(module_factory=lambda: IndexPutHackedTwin3DFloatAccumulateModule())
def IndexPutHackedTwin3DFloatAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(5, high=4), tu.rand(5, 8, 6))


# ==============================================================================


class IndexPutHackedTwin1DIntAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, [index], value, accumulate=True)


@register_test_case(module_factory=lambda: IndexPutHackedTwin1DIntAccumulateModule())
def IndexPutHackedTwin1DIntAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(10, high=100), tu.randint(10, high=10), tu.randint(10, high=1000)
    )


class IndexPutHackedTwin2DIntAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1, -1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, [index], value, accumulate=True)


@register_test_case(module_factory=lambda: IndexPutHackedTwin2DIntAccumulateModule())
def IndexPutHackedTwin2DIntAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, high=1000), tu.randint(5, high=4), tu.randint(5, 8, high=1000)
    )


class IndexPutHackedTwin3DIntAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.int64, True),
            ([-1], torch.int64, True),
            ([-1, -1, -1], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.index_put(input, [index], value, accumulate=True)


@register_test_case(module_factory=lambda: IndexPutHackedTwin3DIntAccumulateModule())
def IndexPutHackedTwin3DIntAccumulateModule_basic(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, high=1000),
        tu.randint(5, high=4),
        tu.randint(5, 8, 6, high=1000),
    )


# ==============================================================================
# UnsafeIndexPutHackedTwin tests are using the aten._unsafe_index_put.hacked_twin operator.


class UnsafeIndexPutHackedTwin1DFloatNonAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1], torch.float32, True),
            ([-1], torch.int64, True),
            ([-1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten._unsafe_index_put(input, [index], value, accumulate=False)


@register_test_case(
    module_factory=lambda: UnsafeIndexPutHackedTwin1DFloatNonAccumulateModule()
)
def UnsafeIndexPutHackedTwin1DFloatNonAccumulateModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(100), tu.randint(250, high=100), tu.rand(250))


# ==============================================================================


class ScatterSrcStaticModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([10, 8, 6], torch.float32, True),
            ([2, 4, 3], torch.int64, True),
            ([5, 8, 6], torch.float32, True),
        ]
    )
    def forward(self, input, index, src):
        return torch.ops.aten.scatter(input, 0, index, src)


@register_test_case(module_factory=lambda: ScatterSrcStaticModule())
def ScatterSrcStaticModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(5, 8, 6))


# ==============================================================================


class ScatterSrcModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.float32, True),
            ([-1, -1, -1], torch.int64, True),
            ([-1, -1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, src):
        return torch.ops.aten.scatter(input, 1, index, src)


@register_test_case(module_factory=lambda: ScatterSrcModule())
def ScatterSrcModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(3, 4, 3))


# ==============================================================================


class ScatterValueFloatModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.float32, True),
            ([-1, -1, -1], torch.int64, True),
            ([], torch.float64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.scatter(input, 2, index, float(value))


@register_test_case(module_factory=lambda: ScatterValueFloatModule())
def ScatterValueFloatModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand().double())


# ==============================================================================


class ScatterValueIntModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.float32, True),
            ([-1, -1, -1], torch.int64, True),
            ([], torch.int64, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten.scatter(input, 0, index, int(value))


@register_test_case(module_factory=lambda: ScatterValueIntModule())
def ScatterValueIntModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.randint(high=10))


# ==============================================================================


class ScatterAddStaticModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([10, 8, 6], torch.float32, True),
            ([2, 4, 3], torch.int64, True),
            ([5, 8, 6], torch.float32, True),
        ]
    )
    def forward(self, input, index, src):
        return torch.ops.aten.scatter_add(input, 0, index, src)


@register_test_case(module_factory=lambda: ScatterAddStaticModule())
def ScatterAddStaticModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(5, 8, 6))


# ==============================================================================


class ScatterAddDenseFloat16Module(torch.nn.Module):
    @export
    @annotate_args(
        [
            None,
            ([2], torch.float16, True),
            ([2], torch.int64, True),
            ([2], torch.float16, True),
        ]
    )
    def forward(self, input, index, src):
        return torch.ops.aten.scatter_add(input, 0, index, src)


@register_test_case(module_factory=lambda: ScatterAddDenseFloat16Module())
def ScatterAddDenseFloat16Module_basic(module, tu: TestUtils):
    # The 2x2 intermediate selects the dense policy. Keep the reduction and
    # self addition in f32: 80000 overflows f16, but the final result is 40000.
    module.forward(
        torch.tensor([-40000, 0], dtype=torch.float16),
        torch.tensor([0, 0], dtype=torch.int64),
        torch.tensor([40000, 40000], dtype=torch.float16),
    )


class ScatterAddSortedModule(torch.nn.Module):
    @export
    @annotate_args(
        [
            None,
            ([65537], torch.float32, True),
            ([17], torch.int64, True),
            ([19], torch.float32, True),
        ]
    )
    def forward(self, input, index, src):
        return torch.ops.aten.scatter_add(input, 0, index, src)


@register_test_case(module_factory=lambda: ScatterAddSortedModule())
def ScatterAddSortedModule_basic(module, tu: TestUtils):
    # The dense intermediate exceeds 1M elements. Include the highest valid
    # key, non-power-of-two update counts, and unused source elements.
    input = torch.arange(65537, dtype=torch.float32)
    index = torch.tensor(
        [65536, 0, 1, 65536, 2, 1, 0, 3, 65536, 3, 2, 1, 65536, 0, 2, 3, 65536]
    )
    src = torch.arange(19, dtype=torch.float32) - 9
    module.forward(input, index, src)
    module.forward(input, torch.full((17,), 65536, dtype=torch.int64), src)
    module.forward(input, torch.arange(16, -1, -1), src)

    # Nonfinite values must remain confined to their destination segments.
    src[0] = float("nan")
    src[1] = float("inf")
    src[2] = -float("inf")
    module.forward(input, index, src)


class ScatterAddSortedFloat16Module(torch.nn.Module):
    @export
    @annotate_args(
        [
            None,
            ([2, 512], torch.float16, True),
            ([2, 513], torch.int64, True),
            ([2, 514], torch.float16, True),
        ]
    )
    def forward(self, input, index, src):
        return torch.ops.aten.scatter_add(input, -1, index, src)


@register_test_case(module_factory=lambda: ScatterAddSortedFloat16Module())
def ScatterAddSortedFloat16Module_basic(module, tu: TestUtils):
    # Keep the segmented sum and self addition in f32: each update sum is
    # 80000, but adding self gives the representable f16 result 40000.
    input = torch.zeros(2, 512, dtype=torch.float16)
    input[:, 0] = -40000
    index = torch.zeros(2, 513, dtype=torch.int64)
    src = torch.zeros(2, 514, dtype=torch.float16)
    src[:, :2] = 40000
    src[:, -1] = float("nan")
    module.forward(input, index, src)


# ==============================================================================


class ScatterAddDenseSignedZeroModule(torch.nn.Module):
    @export
    @annotate_args(
        [
            None,
            ([4], torch.float32, True),
            ([3], torch.int64, True),
            ([3], torch.float32, True),
        ]
    )
    def forward(self, input, index, src):
        result = torch.ops.aten.scatter_add(input, 0, index, src)
        # Division turns signed zeros into signed infinities, which the
        # numerical comparator distinguishes even though -0.0 == +0.0.
        return result, torch.ones_like(result) / result


@register_test_case(module_factory=lambda: ScatterAddDenseSignedZeroModule())
def ScatterAddDenseSignedZeroModule_basic(module, tu: TestUtils):
    # Preserve the untouched -0.0 at 0, but update the -0.0 at 2 even when
    # its updates sum to zero. Destination 3 preserves an untouched +0.0.
    module.forward(
        torch.tensor([-0.0, 1.0, -0.0, 0.0]),
        torch.tensor([1, 2, 2]),
        torch.tensor([1.0, 1.0, -1.0]),
    )


class ScatterAddSortedSignedZeroModule(torch.nn.Module):
    @export
    @annotate_args(
        [
            None,
            ([1024], torch.float32, True),
            ([1025], torch.int64, True),
            ([1025], torch.float32, True),
        ]
    )
    def forward(self, input, index, src):
        result = torch.ops.aten.scatter_add(input, 0, index, src)
        return result, torch.ones_like(result) / result


@register_test_case(module_factory=lambda: ScatterAddSortedSignedZeroModule())
def ScatterAddSortedSignedZeroModule_basic(module, tu: TestUtils):
    # The 1025x1024 product selects sorting. Include repeated destinations,
    # a touched -0.0 with a zero update sum, and untouched zeros of both signs.
    input = torch.ones(1024)
    input[0] = -0.0
    input[2] = -0.0
    input[3] = 0.0
    index = torch.ones(1025, dtype=torch.int64)
    index[-2:] = 2
    src = torch.zeros(1025)
    src[0] = 1.0
    src[-2:] = torch.tensor([1.0, -1.0])
    module.forward(input, index, src)


# ==============================================================================


class ScatterAddDynamicModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.float32, True),
            ([-1, -1, -1], torch.int64, True),
            ([-1, -1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, src):
        return torch.ops.aten.scatter_add(input, 0, index, src)


@register_test_case(module_factory=lambda: ScatterAddDynamicModule())
def ScatterAddDynamicModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(5, 8, 6))


# ==============================================================================


class ScatterReduceFloatModule(torch.nn.Module):
    include_self: bool
    reduce_type: str

    def __init__(self, reduce_type: str, include_self: bool):
        super().__init__()
        self.include_self = include_self
        self.reduce_type = reduce_type

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.float32, True),
            ([-1, -1, -1], torch.int64, True),
            ([-1, -1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, src):
        return torch.ops.aten.scatter_reduce(
            input, 0, index, src, self.reduce_type, include_self=self.include_self
        )


@register_test_case(module_factory=lambda: ScatterReduceFloatModule("sum", False))
def ScatterReduceFloatSumModule(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(5, 8, 6))


@register_test_case(module_factory=lambda: ScatterReduceFloatModule("sum", True))
def ScatterReduceFloatSumModuleIncludeSelf(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(5, 8, 6))


@register_test_case(module_factory=lambda: ScatterReduceFloatModule("prod", False))
def ScatterReduceFloatProdModule(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(5, 8, 6))


@register_test_case(module_factory=lambda: ScatterReduceFloatModule("prod", True))
def ScatterReduceFloatProdModuleIncludeSelf(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(5, 8, 6))


@register_test_case(module_factory=lambda: ScatterReduceFloatModule("amax", False))
def ScatterReduceFloatMaxModule(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(5, 8, 6))


@register_test_case(module_factory=lambda: ScatterReduceFloatModule("amax", True))
def ScatterReduceFloatMaxModuleIncludeSelf(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(5, 8, 6))


@register_test_case(module_factory=lambda: ScatterReduceFloatModule("amin", False))
def ScatterReduceFloatMinModule(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(5, 8, 6))


@register_test_case(module_factory=lambda: ScatterReduceFloatModule("amin", True))
def ScatterReduceFloatMinModuleIncludeSelf(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(5, 8, 6))


@register_test_case(module_factory=lambda: ScatterReduceFloatModule("mean", False))
def ScatterReduceFloatMeanModule(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(5, 8, 6))


@register_test_case(module_factory=lambda: ScatterReduceFloatModule("mean", True))
def ScatterReduceFloatMeanModuleIncludeSelf(module, tu: TestUtils):
    module.forward(tu.rand(10, 8, 6), tu.randint(2, 4, 3, high=4), tu.rand(5, 8, 6))


# ==============================================================================


class ScatterReduceIntModule(torch.nn.Module):
    include_self: bool
    reduce_type: str

    def __init__(self, reduce_type: str, include_self: bool):
        super().__init__()
        self.include_self = include_self
        self.reduce_type = reduce_type

    @export
    @annotate_args(
        [
            None,
            ([-1, -1, -1], torch.int32, True),
            ([-1, -1, -1], torch.int64, True),
            ([-1, -1, -1], torch.int32, True),
        ]
    )
    def forward(self, input, index, src):
        return torch.ops.aten.scatter_reduce(
            input, 0, index, src, self.reduce_type, include_self=self.include_self
        )


@register_test_case(module_factory=lambda: ScatterReduceIntModule("sum", False))
def ScatterReduceIntSumModule(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, dtype=torch.int32, high=10),
        tu.randint(2, 4, 3, high=4),
        tu.randint(5, 8, 6, dtype=torch.int32, high=10),
    )


@register_test_case(module_factory=lambda: ScatterReduceIntModule("sum", True))
def ScatterReduceIntSumModuleIncludeSelf(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, dtype=torch.int32, high=10),
        tu.randint(2, 4, 3, high=4),
        tu.randint(5, 8, 6, dtype=torch.int32, high=10),
    )


@register_test_case(module_factory=lambda: ScatterReduceIntModule("prod", False))
def ScatterReduceIntProdModule(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, dtype=torch.int32, high=10),
        tu.randint(2, 4, 3, high=4),
        tu.randint(5, 8, 6, dtype=torch.int32, high=10),
    )


@register_test_case(module_factory=lambda: ScatterReduceIntModule("prod", True))
def ScatterReduceIntProdModuleIncludeSelf(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, dtype=torch.int32, high=10),
        tu.randint(2, 4, 3, high=4),
        tu.randint(5, 8, 6, dtype=torch.int32, high=10),
    )


@register_test_case(module_factory=lambda: ScatterReduceIntModule("amax", False))
def ScatterReduceIntMaxModule(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, dtype=torch.int32, high=10),
        tu.randint(2, 4, 3, high=4),
        tu.randint(5, 8, 6, dtype=torch.int32, high=10),
    )


@register_test_case(module_factory=lambda: ScatterReduceIntModule("amax", True))
def ScatterReduceIntMaxModuleIncludeSelf(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, dtype=torch.int32, high=10),
        tu.randint(2, 4, 3, high=4),
        tu.randint(5, 8, 6, dtype=torch.int32, high=10),
    )


@register_test_case(module_factory=lambda: ScatterReduceIntModule("amin", False))
def ScatterReduceIntMinModule(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, dtype=torch.int32, high=10),
        tu.randint(2, 4, 3, high=4),
        tu.randint(5, 8, 6, dtype=torch.int32, high=10),
    )


@register_test_case(module_factory=lambda: ScatterReduceIntModule("amin", True))
def ScatterReduceIntMinModuleIncludeSelf(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, dtype=torch.int32, high=10),
        tu.randint(2, 4, 3, high=4),
        tu.randint(5, 8, 6, dtype=torch.int32, high=10),
    )


@register_test_case(module_factory=lambda: ScatterReduceIntModule("mean", False))
def ScatterReduceIntMeanModule(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, dtype=torch.int32, high=10),
        tu.randint(2, 4, 3, high=4),
        tu.randint(5, 8, 6, dtype=torch.int32, high=10),
    )


@register_test_case(module_factory=lambda: ScatterReduceIntModule("mean", True))
def ScatterReduceIntMeanModuleIncludeSelf(module, tu: TestUtils):
    module.forward(
        tu.randint(10, 8, 6, dtype=torch.int32, high=10),
        tu.randint(2, 4, 3, high=4),
        tu.randint(5, 8, 6, dtype=torch.int32, high=10),
    )


# The uint8 inputs include values of 128 and above, which the signed
# interpretation of the same bits gets wrong. Each slot's sum stays below 256,
# so mean does not depend on uint8 wraparound. The RefBackend returns integer
# results as signed, so the uint8 result is returned as int64.


class ScatterReduceUInt8Module(torch.nn.Module):
    include_self: bool
    reduce_type: str

    def __init__(self, reduce_type: str, include_self: bool):
        super().__init__()
        self.include_self = include_self
        self.reduce_type = reduce_type

    @export
    @annotate_args(
        [
            None,
            ([3], torch.uint8, True),
            ([6], torch.int64, True),
            ([6], torch.uint8, True),
        ]
    )
    def forward(self, input, index, src):
        return torch.ops.aten.scatter_reduce(
            input, 0, index, src, self.reduce_type, include_self=self.include_self
        ).to(torch.int64)


def _scatter_reduce_uint8_inputs():
    return (
        torch.tensor([100, 1, 50], dtype=torch.uint8),
        torch.tensor([0, 0, 1, 1, 2, 2]),
        torch.tensor([0, 5, 128, 10, 130, 60], dtype=torch.uint8),
    )


@register_test_case(module_factory=lambda: ScatterReduceUInt8Module("amax", False))
def ScatterReduceUInt8MaxModule(module, tu: TestUtils):
    module.forward(*_scatter_reduce_uint8_inputs())


@register_test_case(module_factory=lambda: ScatterReduceUInt8Module("amax", True))
def ScatterReduceUInt8MaxModuleIncludeSelf(module, tu: TestUtils):
    module.forward(*_scatter_reduce_uint8_inputs())


@register_test_case(module_factory=lambda: ScatterReduceUInt8Module("amin", False))
def ScatterReduceUInt8MinModule(module, tu: TestUtils):
    module.forward(*_scatter_reduce_uint8_inputs())


@register_test_case(module_factory=lambda: ScatterReduceUInt8Module("amin", True))
def ScatterReduceUInt8MinModuleIncludeSelf(module, tu: TestUtils):
    module.forward(*_scatter_reduce_uint8_inputs())


@register_test_case(module_factory=lambda: ScatterReduceUInt8Module("mean", False))
def ScatterReduceUInt8MeanModule(module, tu: TestUtils):
    module.forward(*_scatter_reduce_uint8_inputs())


@register_test_case(module_factory=lambda: ScatterReduceUInt8Module("mean", True))
def ScatterReduceUInt8MeanModuleIncludeSelf(module, tu: TestUtils):
    module.forward(*_scatter_reduce_uint8_inputs())


# ==============================================================================


class IndexPutImpl2DIndexModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1], torch.float32, True),
            ([-1, -1], torch.int64, True),
            ([-1, -1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, index, value):
        return torch.ops.aten._index_put_impl_(
            input, (index,), value, accumulate=True, unsafe=False
        )


@register_test_case(module_factory=lambda: IndexPutImpl2DIndexModule())
def IndexPutImpl2DIndexModule_basic(module, tu: TestUtils):
    module.forward(tu.rand(4, 7), tu.randint(2, 3, high=3), tu.rand(2, 3, 7))


# ==============================================================================


class IndexPutImplIndexWithNoneModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([2, 3, 4, 5], torch.float32, True),
            ([6, 1], torch.int64, True),
            ([7], torch.int64, True),
            ([2, 3, 6, 7], torch.float32, True),
        ]
    )
    def forward(self, input, index1, index2, value):
        return torch.ops.aten._index_put_impl_(
            input, (None, None, index1, index2), value, accumulate=True, unsafe=False
        )


@register_test_case(module_factory=lambda: IndexPutImplIndexWithNoneModule())
def IndexPutImplIndexWithNoneModule_basic(module, tu: TestUtils):
    module.forward(
        tu.rand(2, 3, 4, 5),
        tu.randint(6, 1, high=4),
        tu.randint(7, high=5),
        tu.rand(2, 3, 6, 7),
    )


# ==============================================================================


class IndexPutWithNoneAndBroadcastModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([2, 3, 4, 5], torch.float32, True),
            ([6, 1], torch.int64, True),
            ([7], torch.int64, True),
            ([1, 6, 7], torch.float32, True),
        ]
    )
    def forward(self, input, index1, index2, value):
        return torch.ops.aten.index_put(
            input, (None, None, index1, index2), value, accumulate=True
        )


@register_test_case(module_factory=lambda: IndexPutWithNoneAndBroadcastModule())
def IndexPutWithNoneAndBroadcastModule_basic(module, tu: TestUtils):
    module.forward(
        tu.rand(2, 3, 4, 5),
        tu.randint(6, 1, high=4),
        tu.randint(7, high=5),
        tu.rand(1, 6, 7),  # broadcasted to (2, 3, 6, 7)
    )


# Assigning through two index tensors that hold negative indices.
class IndexPutNegativeIndexModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([4, 5], torch.float32, True),
            ([2], torch.int64, True),
            ([2], torch.int64, True),
            ([2], torch.float32, True),
        ]
    )
    def forward(self, input, rows, cols, values):
        output = input.clone()
        output[rows, cols] = values
        return output


@register_test_case(module_factory=lambda: IndexPutNegativeIndexModule())
def IndexPutNegativeIndexModule_basic(module, tu: TestUtils):
    module.forward(
        tu.rand(4, 5), torch.tensor([-1, 0]), torch.tensor([-2, 1]), tu.rand(2)
    )


# index_put with a boolean mask index — rows where mask=True are overwritten.
class IndexPutBoolMask2DModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([5, 5], torch.float32, True),
            ([5], torch.bool, True),
            ([-1, 5], torch.float32, True),
        ]
    )
    def forward(self, input, mask, values):
        return torch.ops.aten.index_put(input, (mask,), values, accumulate=False)


@register_test_case(module_factory=lambda: IndexPutBoolMask2DModule())
def IndexPutBoolMask2DModule_multiple_true(module, tu: TestUtils):
    input_t = tu.rand(5, 5)
    mask = torch.tensor([True, False, True, True, False])
    values = tu.rand(3, 5)
    module.forward(input_t, mask, values)


# index_put with boolean mask and accumulate=True.
class IndexPutBoolMaskAccumulateModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([5, 5], torch.float32, True),
            ([5], torch.bool, True),
            ([-1, 5], torch.float32, True),
        ]
    )
    def forward(self, input, mask, values):
        return torch.ops.aten.index_put(input, (mask,), values, accumulate=True)


@register_test_case(module_factory=lambda: IndexPutBoolMaskAccumulateModule())
def IndexPutBoolMaskAccumulateModule_basic(module, tu: TestUtils):
    input_t = tu.rand(5, 5)
    mask = torch.tensor([True, False, True, False, True])
    values = tu.rand(3, 5)
    module.forward(input_t, mask, values)


# index_put with a rank-4 boolean mask — selects individual elements across all
# four dimensions simultaneously.
class IndexPutBoolMask4DModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([2, 3, 4, 5], torch.float32, True),
            ([2, 3, 4, 5], torch.bool, True),
            ([-1], torch.float32, True),
        ]
    )
    def forward(self, input, mask, values):
        return torch.ops.aten.index_put(input, (mask,), values, accumulate=False)


@register_test_case(module_factory=lambda: IndexPutBoolMask4DModule())
def IndexPutBoolMask4DModule_basic(module, tu: TestUtils):
    input_t = tu.rand(2, 3, 4, 5)
    mask = torch.zeros(2, 3, 4, 5, dtype=torch.bool)
    mask[0, 1, 2, 3] = True
    mask[1, 0, 1, 2] = True
    mask[1, 2, 3, 4] = True
    values = tu.rand(3)
    module.forward(input_t, mask, values)


# index_put with a rank-1 bool mask where both the input and mask dims are dynamic.
class IndexPutBoolMaskDynamicModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1], torch.float32, True),
            ([-1], torch.bool, True),
            ([-1, -1], torch.float32, True),
        ]
    )
    def forward(self, input, mask, values):
        return torch.ops.aten.index_put(input, (mask,), values, accumulate=False)


@register_test_case(module_factory=lambda: IndexPutBoolMaskDynamicModule())
def IndexPutBoolMaskDynamicModule_basic(module, tu: TestUtils):
    input_t = tu.rand(5, 5)
    mask = torch.tensor([True, False, True, True, False])
    values = tu.rand(3, 5)
    module.forward(input_t, mask, values)


# Assigning to the columns selected by a bool mask, which exports as index_put
# with a None index before the mask.
class IndexPutBoolMaskColumnsModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([4, 5], torch.float32, True),
            ([5], torch.bool, True),
            ([4, 1], torch.float32, True),
        ]
    )
    def forward(self, input, mask, values):
        output = input.clone()
        output[:, mask] = values
        return output


@register_test_case(module_factory=lambda: IndexPutBoolMaskColumnsModule())
def IndexPutBoolMaskColumnsModule_basic(module, tu: TestUtils):
    mask = torch.tensor([True, False, True, False, True])
    module.forward(tu.rand(4, 5), mask, tu.rand(4, 1))


# index_put with mixed int and bool indices: an integer index tensor selects
# rows (dim 0) and a bool mask selects columns (dim 1).  The two index tensors
# broadcast together, so values has shape [3] — one scalar per selected element.
class IndexPutMixedIntBoolModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([5, 5], torch.float32, True),
            ([3], torch.int64, True),
            ([5], torch.bool, True),
            ([3], torch.float32, True),
        ]
    )
    def forward(self, input, idx, mask, values):
        return torch.ops.aten.index_put(input, (idx, mask), values, accumulate=False)


@register_test_case(module_factory=lambda: IndexPutMixedIntBoolModule())
def IndexPutMixedIntBoolModule_basic(module, tu: TestUtils):
    input_t = tu.rand(5, 5)
    idx = torch.tensor([0, 2, 4])
    mask = torch.tensor([True, False, True, True, False])
    values = tu.rand(3)
    module.forward(input_t, idx, mask, values)


# index_put with an all-false mask: the mask selects no rows, to which the
# one-element column index broadcasts, so nothing is written.
class IndexPutEmptyMaskModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @export
    @annotate_args(
        [
            None,
            ([-1, -1], torch.float32, True),
            ([-1], torch.bool, True),
            ([1], torch.int64, True),
        ]
    )
    def forward(self, input, mask, cols):
        input = input.clone()
        input[mask, cols] = 0.0
        return input


@register_test_case(module_factory=lambda: IndexPutEmptyMaskModule())
def IndexPutEmptyMaskModule_basic(module, tu: TestUtils):
    module.forward(
        tu.rand(4, 5), torch.zeros(4, dtype=torch.bool), tu.randint(1, high=5)
    )
