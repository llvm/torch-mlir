# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.
"""ONNX-native tests for quantized ops in PT2E QDQ form."""

import numpy as np
import onnx.helper
import onnx.numpy_helper
import torch

from onnx_e2e_test.framework import OnnxTestCase, annotate_inputs
from onnx_e2e_test.registry import register_onnx_test
from onnx_e2e_test.utils import numpy_dtype_for_torch

# ==============================================================================
# Helpers
# ==============================================================================

_EXTRA_OPSETS = {"com.microsoft": 1}


def _zp_initializer(name: str, value: int, dtype: torch.dtype):
    np_dtype = numpy_dtype_for_torch(dtype)
    return onnx.numpy_helper.from_array(np.array(value, dtype=np_dtype), name=name)


def _scale_initializer(name: str, value: float):
    return onnx.numpy_helper.from_array(np.float32(value), name=name)


# ==============================================================================
# MatMulIntegerToFloat
# ==============================================================================


class _MatMulIntegerToFloat(OnnxTestCase):
    extra_opsets = _EXTRA_OPSETS
    optional_inputs = ()
    a_scale = np.array(0.25, dtype=np.float32)
    b_scale = np.array(0.125, dtype=np.float32)
    a_zero_point = np.array(17, dtype=np.int8)
    b_zero_point = np.array(-11, dtype=np.int8)
    bias = np.array([-2.0, -0.5, 0.0, 1.0, 3.0], dtype=np.float32)
    b = np.arange(-7, 8, dtype=np.int8).reshape(3, 5)

    def graph(self):
        inputs = ["a", "b", "a_scale", "b_scale", *self.optional_inputs]
        runtime_inputs = {annotation[0] for annotation in self._input_annotations()}
        # The same graph builder covers initializer and runtime qparams/weights.
        # Empty names keep omitted zero-point slots ahead of bias in place.
        initializers = [
            onnx.numpy_helper.from_array(getattr(self, name), name=name)
            for name in inputs
            if name and name not in runtime_inputs
        ]
        node = onnx.helper.make_node(
            "MatMulIntegerToFloat", inputs, ["y"], domain="com.microsoft"
        )
        return [node], ["y"], initializers


@register_onnx_test
class OnnxMatMulIntegerToFloat_missingOptional(_MatMulIntegerToFloat):
    @annotate_inputs(
        [
            ("a", torch.int8, [4, 3], (-128, 128)),
            ("b", torch.int8, [3, 5], (-128, 128)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulIntegerToFloat_aZeroPoint(_MatMulIntegerToFloat):
    optional_inputs = ("a_zero_point",)
    a_zero_point = np.array(200, dtype=np.uint8)

    @annotate_inputs(
        [
            ("a", torch.uint8, [4, 3], (128, 256)),
            ("b", torch.uint8, [3, 5], (128, 256)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulIntegerToFloat_bZeroPoint(_MatMulIntegerToFloat):
    optional_inputs = ("", "b_zero_point")

    @annotate_inputs(
        [
            ("a", torch.uint8, [4, 3], (128, 256)),
            # Setting RHS with reduced range to avoid saturation issues on x86-64 machines (with AVX2/AVX512).
            # ONNX Runtime uses the VPMADDUBSW instruction for U8S8 for performance but that may cause the input to be 16-bit clamped (saturated).
            # See https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#when-to-use-reduce-range-and-per-channel-quantization
            # for more details.
            ("b", torch.int8, [3, 5], (-64, 64)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulIntegerToFloat_runtimeQParams(_MatMulIntegerToFloat):
    optional_inputs = ("a_zero_point", "b_zero_point")

    @annotate_inputs(
        [
            ("a", torch.uint8, [4, 3], (128, 256)),
            # Setting RHS with reduced range to avoid saturation issues on x86-64 machines (with AVX2/AVX512).
            # ONNX Runtime uses the VPMADDUBSW instruction for U8S8 for performance but that may cause the input to be 16-bit clamped (saturated).
            # See https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#when-to-use-reduce-range-and-per-channel-quantization
            # for more details.
            ("b", torch.int8, [3, 5], (-64, 64)),
            ("a_scale", torch.float32, [], (0.125, 0.5)),
            ("b_scale", torch.float32, [1], (0.125, 0.5)),
            ("a_zero_point", torch.uint8, [], (128, 256)),
            ("b_zero_point", torch.int8, [1], (-16, 16)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulIntegerToFloat_bias(_MatMulIntegerToFloat):
    optional_inputs = ("", "", "bias")

    @annotate_inputs(
        [
            ("a", torch.int8, [4, 3], (-128, 128)),
            ("b", torch.int8, [3, 5], (-128, 128)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulIntegerToFloat_perColumn(_MatMulIntegerToFloat):
    optional_inputs = ("a_zero_point", "b_zero_point")
    b_scale = np.array([0.5, 0.125, 2.0, 0.25, 1.0], dtype=np.float32)
    # ONNX Runtime supports per-column qparams for B and scalar qparams for A.
    a_zero_point = np.array(200, dtype=np.uint8)
    b_zero_point = np.array([-128, -3, 0, 7, 127], dtype=np.int8)

    @annotate_inputs(
        [
            ("a", torch.uint8, [4, 3], (128, 256)),
            # Setting RHS with reduced range to avoid saturation issues on x86-64 machines (with AVX2/AVX512).
            # ONNX Runtime uses the VPMADDUBSW instruction for U8S8 for performance but that may cause the input to be 16-bit clamped (saturated).
            # See https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#when-to-use-reduce-range-and-per-channel-quantization
            # for more details.
            ("b", torch.int8, [3, 5], (-64, 64)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulIntegerToFloat_mixedQParams(_MatMulIntegerToFloat):
    # B broadcasts its scalar scale alongside per-column zero points.
    optional_inputs = ("a_zero_point", "b_zero_point")
    b_zero_point = np.array([-128, -3, 0, 7, 127], dtype=np.int8)

    @annotate_inputs(
        [
            ("a", torch.int8, [4, 3], (-128, 128)),
            ("b", torch.int8, [3, 5], (-128, 128)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulIntegerToFloat_batchedWeights(_MatMulIntegerToFloat):
    # A [2,4,3] @ B [3,5] -> Y [2,4,5], with B shared across batches.
    # B's vector scale and omitted zero point exercise per-channel DQ defaults.
    b_scale = np.array([0.5, 0.125, 2.0, 0.25, 1.0], dtype=np.float32)

    @annotate_inputs([("a", torch.int8, [2, 4, 3], (-128, 128))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulIntegerToFloat_dynamicColumns(_MatMulIntegerToFloat):
    # The harness materializes dynamic dimensions as 2. Qparam lengths and
    # matrix column counts are unknown to the compiler and agree at runtime.
    optional_inputs = ("a_zero_point", "b_zero_point")

    @annotate_inputs(
        [
            ("a", torch.int8, [-1, -1], (-128, 128)),
            ("b", torch.int8, [-1, -1], (-128, 128)),
            ("a_scale", torch.float32, [], (0.125, 1.0)),
            ("b_scale", torch.float32, [-1], (0.125, 1.0)),
            ("a_zero_point", torch.int8, [], (-16, 16)),
            ("b_zero_point", torch.int8, [-1], (-128, 128)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulIntegerToFloat_f16(_MatMulIntegerToFloat):
    # f16 scales, bias and result. ONNX Runtime computes in f32 and rounds once
    # at the end, so the bias is added before the rounding.
    optional_inputs = ("a_zero_point", "", "bias")
    a_scale = np.array(0.0137, dtype=np.float16)
    b_scale = np.array([0.31, 0.047, 1.9, 0.27, 0.83], dtype=np.float16)
    a_zero_point = np.array(3, dtype=np.int8)
    bias = np.array([-2.7, -0.4, 0.0, 1.3, 3.1], dtype=np.float16)

    @annotate_inputs([("a", torch.int8, [4, 3], (-128, 128))])
    def graph(self):
        return super().graph()


# ==============================================================================
# MatMulInteger
# ==============================================================================


@register_onnx_test
class OnnxMatMulInteger_ui8_basic(OnnxTestCase):
    # A [4,8] @ B [8,16] lowers through aten.mm.
    @annotate_inputs(
        [
            ("a", torch.uint8, [4, 8], (0, 256)),
            ("b", torch.uint8, [8, 16], (0, 256)),
        ]
    )
    def graph(self):
        node = onnx.helper.make_node("MatMulInteger", ["a", "b"], ["y"])
        return [node], ["y"]


@register_onnx_test
class OnnxMatMulInteger_ui8_batched(OnnxTestCase):
    # A [2,4,8] @ B [2,8,16] with equal batches lowers through aten.bmm.
    @annotate_inputs(
        [
            ("a", torch.uint8, [2, 4, 8], (0, 256)),
            ("b", torch.uint8, [2, 8, 16], (0, 256)),
        ]
    )
    def graph(self):
        node = onnx.helper.make_node("MatMulInteger", ["a", "b"], ["y"])
        return [node], ["y"]


@register_onnx_test
class OnnxMatMulInteger_ui8_broadcastBatch(OnnxTestCase):
    # A [2,4,8] @ B [8,16] broadcasts B over the batch in aten.matmul.
    @annotate_inputs(
        [
            ("a", torch.uint8, [2, 4, 8], (0, 256)),
            ("b", torch.uint8, [8, 16], (0, 256)),
        ]
    )
    def graph(self):
        node = onnx.helper.make_node("MatMulInteger", ["a", "b"], ["y"])
        return [node], ["y"]


@register_onnx_test
class OnnxMatMulInteger_ui8_vecmat(OnnxTestCase):
    # A [8] @ B [8,16] takes the vector-matrix case of aten.matmul.
    @annotate_inputs(
        [
            ("a", torch.uint8, [8], (0, 256)),
            ("b", torch.uint8, [8, 16], (0, 256)),
        ]
    )
    def graph(self):
        node = onnx.helper.make_node("MatMulInteger", ["a", "b"], ["y"])
        return [node], ["y"]


@register_onnx_test
class OnnxMatMulInteger_ui8i8_batched(OnnxTestCase):
    # A [2,4,8] @ B [2,8,16] with equal batches lowers through aten.bmm.
    @annotate_inputs(
        [
            ("a", torch.uint8, [2, 4, 8], (0, 256)),
            ("b", torch.int8, [2, 8, 16], (-128, 128)),
        ]
    )
    def graph(self):
        node = onnx.helper.make_node("MatMulInteger", ["a", "b"], ["y"])
        return [node], ["y"]


@register_onnx_test
class OnnxMatMulInteger_ui8i8_broadcastBatch(OnnxTestCase):
    # A [2,4,8] @ B [8,16] broadcasts B over the batch in aten.matmul.
    @annotate_inputs(
        [
            ("a", torch.uint8, [2, 4, 8], (0, 256)),
            ("b", torch.int8, [8, 16], (-128, 128)),
        ]
    )
    def graph(self):
        node = onnx.helper.make_node("MatMulInteger", ["a", "b"], ["y"])
        return [node], ["y"]


@register_onnx_test
class OnnxMatMulInteger_zeroPoints(OnnxTestCase):
    # Dynamic quantization layout: a uint8 activation with a per-tensor zero
    # point and int8 weights with a zero point per column. The number of rows
    # is dynamic. The harness materializes it as 2 and infers a static result
    # shape.
    @annotate_inputs(
        [
            ("a", torch.uint8, [-1, 8], (0, 256)),
            ("b", torch.int8, [8, 5], (-128, 128)),
        ]
    )
    def graph(self):
        node = onnx.helper.make_node(
            "MatMulInteger", ["a", "b", "a_zero_point", "b_zero_point"], ["y"]
        )
        b_zero_point = np.array([-3, 0, 2, 5, -1], dtype=np.int8)
        initializers = [
            _zp_initializer("a_zero_point", 131, torch.uint8),
            onnx.numpy_helper.from_array(b_zero_point, name="b_zero_point"),
        ]
        return [node], ["y"], initializers


@register_onnx_test
class OnnxMatMulInteger_perTensorZeroPoints(OnnxTestCase):
    # A uint8 activation over its full range with per-tensor zero points only.
    @annotate_inputs(
        [
            ("a", torch.uint8, [4, 8], (0, 256)),
            ("b", torch.int8, [8, 5], (-128, 128)),
        ]
    )
    def graph(self):
        node = onnx.helper.make_node(
            "MatMulInteger", ["a", "b", "a_zero_point", "b_zero_point"], ["y"]
        )
        initializers = [
            _zp_initializer("a_zero_point", 131, torch.uint8),
            _zp_initializer("b_zero_point", -3, torch.int8),
        ]
        return [node], ["y"], initializers


@register_onnx_test
class OnnxMatMulInteger_runtimeZeroPoints(OnnxTestCase):
    # Zero points that are graph inputs, as DynamicQuantizeLinear produces for
    # `a`. The uint8 zero point is above 127.
    @annotate_inputs(
        [
            ("a", torch.uint8, [4, 8], (0, 256)),
            ("b", torch.int8, [8, 5], (-128, 128)),
            ("a_zero_point", torch.uint8, [], (128, 256)),
            ("b_zero_point", torch.int8, [], (-16, 16)),
        ]
    )
    def graph(self):
        node = onnx.helper.make_node(
            "MatMulInteger", ["a", "b", "a_zero_point", "b_zero_point"], ["y"]
        )
        return [node], ["y"]


@register_onnx_test
class OnnxMatMulInteger_i8_runtimeZeroPoints(OnnxTestCase):
    # As OnnxMatMulInteger_runtimeZeroPoints with int8 operands and zero points.
    @annotate_inputs(
        [
            ("a", torch.int8, [4, 8], (-128, 128)),
            ("b", torch.int8, [8, 5], (-128, 128)),
            ("a_zero_point", torch.int8, [], (-16, 16)),
            ("b_zero_point", torch.int8, [], (-16, 16)),
        ]
    )
    def graph(self):
        node = onnx.helper.make_node(
            "MatMulInteger", ["a", "b", "a_zero_point", "b_zero_point"], ["y"]
        )
        return [node], ["y"]


@register_onnx_test
class OnnxMatMulInteger_largeK(OnnxTestCase):
    # Partial sums reach about 3.2e7, above 2^24, so f32 rounds them. The
    # weights flip sign halfway along K, so the results cancel to around 1e4
    # and an f32 matmul misses the 1e-3 relative tolerance. Zero points of 0
    # select the dequantize lowering.
    @annotate_inputs([("a", torch.int8, [2, 4096], (120, 128))])
    def graph(self):
        node = onnx.helper.make_node(
            "MatMulInteger", ["a", "b", "a_zero_point", "b_zero_point"], ["y"]
        )
        column = np.array([127, 113, 101], dtype=np.int8)
        b = np.where(np.arange(4096)[:, None] < 2048, column, -column)
        initializers = [
            onnx.numpy_helper.from_array(b.astype(np.int8), name="b"),
            _zp_initializer("a_zero_point", 0, torch.int8),
            _zp_initializer("b_zero_point", 0, torch.int8),
        ]
        return [node], ["y"], initializers


@register_onnx_test
class OnnxMatMulInteger_perRowZeroPoint(OnnxTestCase):
    # int8 operands with a zero point per row of `a` ([M, 1]) and per column of
    # `b`.
    @annotate_inputs(
        [
            ("a", torch.int8, [4, 8], (-128, 128)),
            ("b", torch.int8, [8, 5], (-128, 128)),
        ]
    )
    def graph(self):
        node = onnx.helper.make_node(
            "MatMulInteger", ["a", "b", "a_zero_point", "b_zero_point"], ["y"]
        )
        a_zero_point = np.array([[-7], [0], [12], [3]], dtype=np.int8)
        b_zero_point = np.array([-3, 0, 2, 5, -1], dtype=np.int8)
        initializers = [
            onnx.numpy_helper.from_array(a_zero_point, name="a_zero_point"),
            onnx.numpy_helper.from_array(b_zero_point, name="b_zero_point"),
        ]
        return [node], ["y"], initializers


# ==============================================================================
# QLinear binary elementwise ops (QLinearAdd, QLinearMul)
# ==============================================================================


class _QLinearBinary(OnnxTestCase):
    """Base for com.microsoft QLinear binary ops: C = op(A, B).

    Subclasses set ``op_type``, ``dtype`` and the a/b/c scale and zero-point
    attributes.
    """

    extra_opsets = _EXTRA_OPSETS
    op_type: str

    def graph(self):
        node = onnx.helper.make_node(
            self.op_type,
            ["A", "a_scale", "a_zp", "B", "b_scale", "b_zp", "c_scale", "c_zp"],
            ["C"],
            domain="com.microsoft",
        )
        initializers = [
            _scale_initializer("a_scale", self.a_scale),
            _zp_initializer("a_zp", self.a_zp, self.dtype),
            _scale_initializer("b_scale", self.b_scale),
            _zp_initializer("b_zp", self.b_zp, self.dtype),
            _scale_initializer("c_scale", self.c_scale),
            _zp_initializer("c_zp", self.c_zp, self.dtype),
        ]
        return [node], ["C"], initializers


class _QLinearAdd(_QLinearBinary):
    op_type = "QLinearAdd"
    a_scale, a_zp = 0.037, 5
    b_scale, b_zp = 0.029, 9
    c_scale, c_zp = 0.041, 3


@register_onnx_test
class QLinearAdd_ui8_basic(_QLinearAdd):
    dtype = torch.uint8

    @annotate_inputs(
        [
            ("A", torch.uint8, [2, 3], (0, 256)),
            ("B", torch.uint8, [2, 3], (0, 256)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearAdd_i8_basic(_QLinearAdd):
    dtype = torch.int8
    a_scale, a_zp = 0.037, -5
    b_scale, b_zp = 0.029, 9
    c_scale, c_zp = 0.041, -3

    @annotate_inputs(
        [
            ("A", torch.int8, [2, 3], (-128, 128)),
            ("B", torch.int8, [2, 3], (-128, 128)),
        ]
    )
    def graph(self):
        return super().graph()


class _QLinearMul(_QLinearBinary):
    op_type = "QLinearMul"
    a_scale, a_zp = 0.013, 11
    b_scale, b_zp = 0.021, 4
    c_scale, c_zp = 0.0067, 6


@register_onnx_test
class QLinearMul_ui8_basic(_QLinearMul):
    dtype = torch.uint8

    @annotate_inputs(
        [
            ("A", torch.uint8, [1, 16], (0, 256)),
            ("B", torch.uint8, [1, 16], (0, 256)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMul_i8_basic(_QLinearMul):
    dtype = torch.int8
    a_scale, a_zp = 0.013, -11
    b_scale, b_zp = 0.021, 4
    c_scale, c_zp = 0.0067, -6

    @annotate_inputs(
        [
            ("A", torch.int8, [1, 16], (-128, 128)),
            ("B", torch.int8, [1, 16], (-128, 128)),
        ]
    )
    def graph(self):
        return super().graph()


# ==============================================================================
# QLinearLeakyRelu
# ==============================================================================


class _QLinearLeakyRelu(OnnxTestCase):
    extra_opsets = _EXTRA_OPSETS
    x_scale, x_zp = 0.019, 7
    y_scale, y_zp = 0.027, 2
    alpha = 0.1

    def graph(self):
        node = onnx.helper.make_node(
            "QLinearLeakyRelu",
            ["X", "x_scale", "x_zp", "y_scale", "y_zp"],
            ["Y"],
            domain="com.microsoft",
            alpha=self.alpha,
        )
        initializers = [
            _scale_initializer("x_scale", self.x_scale),
            _zp_initializer("x_zp", self.x_zp, self.dtype),
            _scale_initializer("y_scale", self.y_scale),
            _zp_initializer("y_zp", self.y_zp, self.dtype),
        ]
        return [node], ["Y"], initializers


@register_onnx_test
class QLinearLeakyRelu_ui8_basic(_QLinearLeakyRelu):
    dtype = torch.uint8

    @annotate_inputs([("X", torch.uint8, [1, 8, 4, 4], (0, 256))])
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearLeakyRelu_i8_basic(_QLinearLeakyRelu):
    dtype = torch.int8
    x_scale, x_zp = 0.019, -7
    y_scale, y_zp = 0.027, -2

    @annotate_inputs([("X", torch.int8, [1, 8, 4, 4], (-128, 128))])
    def graph(self):
        return super().graph()


# ==============================================================================
# QLinearSigmoid
# ==============================================================================


class _QLinearSigmoid(OnnxTestCase):
    extra_opsets = _EXTRA_OPSETS
    x_scale, x_zp = 0.023, 13
    y_scale, y_zp = 0.0039, 1

    def graph(self):
        node = onnx.helper.make_node(
            "QLinearSigmoid",
            ["X", "x_scale", "x_zp", "y_scale", "y_zp"],
            ["Y"],
            domain="com.microsoft",
        )
        initializers = [
            _scale_initializer("x_scale", self.x_scale),
            _zp_initializer("x_zp", self.x_zp, self.dtype),
            _scale_initializer("y_scale", self.y_scale),
            _zp_initializer("y_zp", self.y_zp, self.dtype),
        ]
        return [node], ["Y"], initializers


@register_onnx_test
class QLinearSigmoid_ui8_basic(_QLinearSigmoid):
    dtype = torch.uint8

    @annotate_inputs([("X", torch.uint8, [3, 5], (0, 256))])
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearSigmoid_i8_basic(_QLinearSigmoid):
    dtype = torch.int8
    x_scale, x_zp = 0.023, -5
    y_scale, y_zp = 0.0039, -120

    @annotate_inputs([("X", torch.int8, [3, 5], (-128, 128))])
    def graph(self):
        return super().graph()


# ==============================================================================
# QLinearConcat
# ==============================================================================


class _QLinearConcat(OnnxTestCase):
    extra_opsets = _EXTRA_OPSETS
    axis = 1
    x0_scale, x0_zp = 0.017, 6
    x1_scale, x1_zp = 0.029, 10
    y_scale, y_zp = 0.021, 4

    def graph(self):
        node = onnx.helper.make_node(
            "QLinearConcat",
            [
                "y_scale",
                "y_zp",
                "X0",
                "x0_scale",
                "x0_zp",
                "X1",
                "x1_scale",
                "x1_zp",
            ],
            ["Y"],
            domain="com.microsoft",
            axis=self.axis,
        )
        initializers = [
            _scale_initializer("y_scale", self.y_scale),
            _zp_initializer("y_zp", self.y_zp, self.dtype),
            _scale_initializer("x0_scale", self.x0_scale),
            _zp_initializer("x0_zp", self.x0_zp, self.dtype),
            _scale_initializer("x1_scale", self.x1_scale),
            _zp_initializer("x1_zp", self.x1_zp, self.dtype),
        ]
        return [node], ["Y"], initializers


@register_onnx_test
class QLinearConcat_ui8_basic(_QLinearConcat):
    dtype = torch.uint8

    @annotate_inputs(
        [
            ("X0", torch.uint8, [1, 2, 4, 4], (0, 256)),
            ("X1", torch.uint8, [1, 2, 4, 4], (0, 256)),
        ]
    )
    def graph(self):
        return _QLinearConcat.graph(self)


@register_onnx_test
class QLinearConcat_i8_basic(_QLinearConcat):
    dtype = torch.int8
    x0_scale, x0_zp = 0.017, -6
    x1_scale, x1_zp = 0.029, 10
    y_scale, y_zp = 0.021, -4

    @annotate_inputs(
        [
            ("X0", torch.int8, [1, 2, 4, 4], (-128, 128)),
            ("X1", torch.int8, [1, 2, 4, 4], (-128, 128)),
        ]
    )
    def graph(self):
        return super().graph()


# ==============================================================================
# QLinearGlobalAveragePool
# ==============================================================================


class _QLinearGlobalAveragePool(OnnxTestCase):
    extra_opsets = _EXTRA_OPSETS
    x_scale, x_zp = 0.016, 8
    y_scale, y_zp = 0.011, 5

    def graph(self):
        node = onnx.helper.make_node(
            "QLinearGlobalAveragePool",
            ["X", "x_scale", "x_zp", "y_scale", "y_zp"],
            ["Y"],
            domain="com.microsoft",
            channels_last=0,
        )
        initializers = [
            _scale_initializer("x_scale", self.x_scale),
            _zp_initializer("x_zp", self.x_zp, self.dtype),
            _scale_initializer("y_scale", self.y_scale),
            _zp_initializer("y_zp", self.y_zp, self.dtype),
        ]
        return [node], ["Y"], initializers


@register_onnx_test
class QLinearGlobalAveragePool_ui8_basic(_QLinearGlobalAveragePool):
    dtype = torch.uint8

    @annotate_inputs([("X", torch.uint8, [1, 4, 5, 5], (0, 256))])
    def graph(self):
        return _QLinearGlobalAveragePool.graph(self)


@register_onnx_test
class QLinearGlobalAveragePool_i8_basic(_QLinearGlobalAveragePool):
    dtype = torch.int8
    x_scale, x_zp = 0.016, -8
    y_scale, y_zp = 0.011, -5

    @annotate_inputs([("X", torch.int8, [1, 4, 5, 5], (-128, 128))])
    def graph(self):
        return _QLinearGlobalAveragePool.graph(self)


# ==============================================================================
# QLinearAveragePool
# ==============================================================================


class _QLinearAveragePool(OnnxTestCase):
    extra_opsets = _EXTRA_OPSETS
    kernel = 2
    stride = 2
    x_scale, x_zp = 0.014, 9
    y_scale, y_zp = 0.018, 3

    def graph(self):
        node = onnx.helper.make_node(
            "QLinearAveragePool",
            ["X", "x_scale", "x_zp", "y_scale", "y_zp"],
            ["Y"],
            domain="com.microsoft",
            auto_pad="NOTSET",
            ceil_mode=0,
            count_include_pad=0,
            kernel_shape=[self.kernel, self.kernel],
            pads=[0, 0, 0, 0],
            strides=[self.stride, self.stride],
        )
        initializers = [
            _scale_initializer("x_scale", self.x_scale),
            _zp_initializer("x_zp", self.x_zp, self.dtype),
            _scale_initializer("y_scale", self.y_scale),
            _zp_initializer("y_zp", self.y_zp, self.dtype),
        ]
        return [node], ["Y"], initializers


@register_onnx_test
class QLinearAveragePool_ui8_basic(_QLinearAveragePool):
    dtype = torch.uint8

    @annotate_inputs([("X", torch.uint8, [1, 4, 8, 8], (0, 256))])
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearAveragePool_i8_basic(_QLinearAveragePool):
    dtype = torch.int8
    x_scale, x_zp = 0.014, -9
    y_scale, y_zp = 0.018, -3

    @annotate_inputs([("X", torch.int8, [1, 4, 8, 8], (-128, 128))])
    def graph(self):
        return super().graph()


# ==============================================================================
# QLinearAddQLinearSigmoidFused
# ==============================================================================


class _QLinearAddQLinearSigmoidFused(OnnxTestCase):
    extra_opsets = _EXTRA_OPSETS
    a_scale, a_zp = 0.031, 4
    b_scale, b_zp = 0.027, 8
    mid_scale, mid_zp = 0.044, 6
    y_scale, y_zp = 0.0039, 2

    def graph(self):
        add_node = onnx.helper.make_node(
            "QLinearAdd",
            [
                "A",
                "a_scale",
                "a_zp",
                "B",
                "b_scale",
                "b_zp",
                "mid_scale",
                "mid_zp",
            ],
            ["Mid"],
            domain="com.microsoft",
        )
        sigmoid_node = onnx.helper.make_node(
            "QLinearSigmoid",
            ["Mid", "mid_scale", "mid_zp", "y_scale", "y_zp"],
            ["Y"],
            domain="com.microsoft",
        )
        initializers = [
            _scale_initializer("a_scale", self.a_scale),
            _zp_initializer("a_zp", self.a_zp, self.dtype),
            _scale_initializer("b_scale", self.b_scale),
            _zp_initializer("b_zp", self.b_zp, self.dtype),
            _scale_initializer("mid_scale", self.mid_scale),
            _zp_initializer("mid_zp", self.mid_zp, self.dtype),
            _scale_initializer("y_scale", self.y_scale),
            _zp_initializer("y_zp", self.y_zp, self.dtype),
        ]
        return [add_node, sigmoid_node], ["Y"], initializers


@register_onnx_test
class QLinearAddQLinearSigmoidFused_ui8_basic(_QLinearAddQLinearSigmoidFused):
    dtype = torch.uint8

    @annotate_inputs(
        [
            ("A", torch.uint8, [2, 4], (0, 256)),
            ("B", torch.uint8, [2, 4], (0, 256)),
        ]
    )
    def graph(self):
        return _QLinearAddQLinearSigmoidFused.graph(self)


@register_onnx_test
class QLinearAddQLinearSigmoidFused_i8_basic(_QLinearAddQLinearSigmoidFused):
    dtype = torch.int8
    a_scale, a_zp = 0.031, -4
    b_scale, b_zp = 0.027, 8
    mid_scale, mid_zp = 0.044, -6
    y_scale, y_zp = 0.0039, -2

    @annotate_inputs(
        [
            ("A", torch.int8, [2, 4], (-128, 128)),
            ("B", torch.int8, [2, 4], (-128, 128)),
        ]
    )
    def graph(self):
        return super().graph()


# ==============================================================================
# MatMulNBits
# ==============================================================================


class _MatMulNBits(OnnxTestCase):
    extra_opsets = {"com.microsoft": 1}
    k = 64
    n = 5
    bits = 4
    block_size = 32
    accuracy_level = 0
    # "none", "packed" (bit-packed uint8) or "float".
    zero_points = "none"
    # Flattened scales and zero points: [N * k_blocks], or
    # [N * ceil(k_blocks * bits / 8)] for packed zero points.
    flat_qparams = False
    bias = False

    def graph(self):
        rng = np.random.default_rng(0)
        k_blocks = -(-self.k // self.block_size)
        values_per_byte = 8 // self.bits
        tensors = {
            "b": rng.integers(
                0,
                256,
                (self.n, k_blocks, self.block_size // values_per_byte),
                dtype=np.uint8,
            ),
            # Power-of-two scales and quarter-step zero points keep the
            # dequantized weights exact in f32.
            "scales": 2.0
            ** rng.integers(-6, -2, (self.n, k_blocks)).astype(np.float32),
        }
        if self.zero_points == "packed":
            tensors["zero_points"] = rng.integers(
                0, 256, (self.n, -(-k_blocks // values_per_byte)), dtype=np.uint8
            )
        elif self.zero_points == "float":
            tensors["zero_points"] = (
                rng.integers(0, 4 * (1 << self.bits), (self.n, k_blocks)) / 4
            ).astype(np.float32)
        if self.flat_qparams:
            for name in ("scales", "zero_points"):
                if name in tensors:
                    tensors[name] = tensors[name].reshape(-1)
        if self.bias:
            tensors["bias"] = np.array([-2.0, -0.5, 0.0, 1.0, 3.0], dtype=np.float32)

        inputs = ["a", "b", "scales"]
        inputs.append("zero_points" if "zero_points" in tensors else "")
        if self.bias:
            # An empty name keeps the deprecated g_idx slot ahead of bias.
            inputs += ["", "bias"]
        runtime_inputs = {annotation[0] for annotation in self._input_annotations()}
        initializers = [
            onnx.numpy_helper.from_array(tensors[name], name=name)
            for name in inputs
            if name and name not in runtime_inputs
        ]
        node = onnx.helper.make_node(
            "MatMulNBits",
            inputs,
            ["y"],
            domain="com.microsoft",
            K=self.k,
            N=self.n,
            bits=self.bits,
            block_size=self.block_size,
            accuracy_level=self.accuracy_level,
        )
        return [node], ["y"], initializers


@register_onnx_test
class OnnxMatMulNBits_4bit(_MatMulNBits):
    @annotate_inputs([("a", torch.float32, [3, 64], (-2.0, 2.0))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulNBits_8bit_zeroPointBias(_MatMulNBits):
    bits = 8
    zero_points = "packed"
    bias = True

    @annotate_inputs([("a", torch.float32, [2, 3, 64], (-2.0, 2.0))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulNBits_raggedK(_MatMulNBits):
    # K = 40 leaves the last of three blocks padded, and the three 4-bit
    # zero points of a row occupy two bytes with one padding slot.
    k = 40
    block_size = 16
    zero_points = "packed"
    flat_qparams = True

    @annotate_inputs([("a", torch.float32, [3, 40], (-2.0, 2.0))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulNBits_floatZeroPoint(_MatMulNBits):
    zero_points = "float"
    flat_qparams = True

    @annotate_inputs([("a", torch.float32, [3, 64], (-2.0, 2.0))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulNBits_accuracyLevel4(_MatMulNBits):
    # Dynamic int8 quantization of A per K-block, with a padded last block.
    k = 40
    block_size = 16
    accuracy_level = 4
    zero_points = "packed"

    @annotate_inputs([("a", torch.float32, [-1, 40], (-2.0, 2.0))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxMatMulNBits_runtimeWeights(_MatMulNBits):
    @annotate_inputs(
        [
            ("a", torch.float32, [3, 64], (-2.0, 2.0)),
            ("b", torch.uint8, [5, 2, 16], (0, 256)),
        ]
    )
    def graph(self):
        return super().graph()


# ==============================================================================
# ConvInteger
# ==============================================================================


class _ConvInteger(OnnxTestCase):
    """Base for ConvInteger tests: y = conv(x - x_zp, w - w_zp) in int32.

    Subclasses set ``dtype``, ``w`` and the zero points. ``x_zp`` and ``w_zp``
    are optional; ``None`` omits the corresponding ONNX input.
    """

    opset = 10
    x_zp = None
    w_zp = None
    pads = None

    def graph(self):
        inputs = ["x", "w"]
        initializers = [onnx.numpy_helper.from_array(self.w, name="w")]
        if self.x_zp is not None:
            inputs.append("x_zero_point")
            initializers.append(_zp_initializer("x_zero_point", self.x_zp, self.dtype))
        if self.w_zp is not None:
            if self.x_zp is None:
                inputs.append("")
            inputs.append("w_zero_point")
            initializers.append(_zp_initializer("w_zero_point", self.w_zp, self.dtype))
        attrs = {"pads": self.pads} if self.pads is not None else {}
        node = onnx.helper.make_node("ConvInteger", inputs, ["y"], **attrs)
        return [node], ["y"], initializers


def _conv_weight(seed: int, shape, dtype: torch.dtype, low: int, high: int):
    rng = np.random.default_rng(seed)
    return rng.integers(low, high, size=shape).astype(numpy_dtype_for_torch(dtype))


@register_onnx_test
class OnnxConvInteger_ui8_basic(_ConvInteger):
    dtype = torch.uint8
    w = _conv_weight(42, (1, 1, 2, 2), torch.uint8, 0, 256)
    x_zp, w_zp = 128, 3

    @annotate_inputs([("x", torch.uint8, [1, 1, 3, 3], (0, 256))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxConvInteger_i8_basic(_ConvInteger):
    dtype = torch.int8
    w = _conv_weight(42, (1, 1, 2, 2), torch.int8, -128, 128)
    x_zp, w_zp = -3, 5

    @annotate_inputs([("x", torch.int8, [1, 1, 3, 3], (-128, 128))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxConvInteger_ui8_noWeightZp(_ConvInteger):
    dtype = torch.uint8
    w = _conv_weight(43, (1, 1, 2, 2), torch.uint8, 0, 256)
    x_zp = 2

    @annotate_inputs([("x", torch.uint8, [1, 1, 3, 3], (0, 256))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxConvInteger_i8_noWeightZp(_ConvInteger):
    dtype = torch.int8
    w = _conv_weight(43, (1, 1, 2, 2), torch.int8, -128, 128)
    x_zp = 2

    @annotate_inputs([("x", torch.int8, [1, 1, 3, 3], (-128, 128))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxConvInteger_ui8_withPadding(_ConvInteger):
    dtype = torch.uint8
    w = _conv_weight(44, (1, 1, 2, 2), torch.uint8, 0, 256)
    x_zp, w_zp = 7, 1
    pads = [1, 1, 1, 1]

    @annotate_inputs([("x", torch.uint8, [1, 1, 3, 3], (0, 256))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxConvInteger_i8_withPadding(_ConvInteger):
    dtype = torch.int8
    w = _conv_weight(44, (1, 1, 2, 2), torch.int8, -128, 128)
    x_zp, w_zp = -7, 1
    pads = [1, 1, 1, 1]

    @annotate_inputs([("x", torch.int8, [1, 1, 3, 3], (-128, 128))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxConvInteger_ui8_perChannelWeightZp(_ConvInteger):
    dtype = torch.uint8
    w = _conv_weight(45, (3, 2, 2, 2), torch.uint8, 0, 256)
    x_zp = 1
    w_zp = np.array([3, 128, 250], dtype=np.uint8)

    @annotate_inputs([("x", torch.uint8, [1, 2, 3, 3], (0, 256))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxConvInteger_i8_perChannelWeightZp(_ConvInteger):
    dtype = torch.int8
    w = _conv_weight(45, (3, 2, 2, 2), torch.int8, -128, 128)
    x_zp = 1
    w_zp = np.array([-3, 0, 4], dtype=np.int8)

    @annotate_inputs([("x", torch.int8, [1, 2, 3, 3], (-128, 128))])
    def graph(self):
        return super().graph()


# ==============================================================================
# DynamicQuantizeLinear
# ==============================================================================


class _DynamicQuantizeLinear(OnnxTestCase):
    """Base for DynamicQuantizeLinear tests: (y, y_scale, y_zero_point) = DQL(x).

    All three outputs are graph outputs so scale and zero point are checked
    along with the quantized tensor.
    """

    opset = 11

    def graph(self):
        node = onnx.helper.make_node(
            "DynamicQuantizeLinear",
            ["x"],
            ["y", "y_scale", "y_zero_point"],
        )
        return [node], ["y", "y_scale", "y_zero_point"]


@register_onnx_test
class DynamicQuantizeLinear_basic(_DynamicQuantizeLinear):
    @annotate_inputs([("x", torch.float32, [3, 4, 5], (-2.0, 2.0))])
    def graph(self):
        return super().graph()


@register_onnx_test
class DynamicQuantizeLinear_positiveRange(_DynamicQuantizeLinear):
    # min > 0: the range is extended to include 0, so the zero point is 0.
    @annotate_inputs([("x", torch.float32, [2, 8], (1.0, 5.0))])
    def graph(self):
        return super().graph()


@register_onnx_test
class DynamicQuantizeLinear_negativeRange(_DynamicQuantizeLinear):
    # max < 0: the range is extended to include 0, so the zero point is 255.
    @annotate_inputs([("x", torch.float32, [2, 8], (-5.0, -1.0))])
    def graph(self):
        return super().graph()


@register_onnx_test
class DynamicQuantizeLinear_rank1(_DynamicQuantizeLinear):
    @annotate_inputs([("x", torch.float32, [16], (-3.0, 7.0))])
    def graph(self):
        return super().graph()


@register_onnx_test
class DynamicQuantizeLinear_dynamicShape(_DynamicQuantizeLinear):
    # The harness materializes dynamic dimensions as 2.
    @annotate_inputs([("x", torch.float32, [-1, -1], (-2.0, 2.0))])
    def graph(self):
        return super().graph()


# ==============================================================================
# QLinearConv
# ==============================================================================


class _QLinearConv(OnnxTestCase):
    # Given that the onnx reference computes round(R + y_zp),
    # while QuantizeLinear, ONNX Runtime and the lowering compute
    # round(R) + y_zp (and the QLinearConv spec does not specify which
    # is correct), tests here are using even valued y_zero_point.
    x_scale = np.array(0.0625, dtype=np.float32)
    x_zero_point = np.array(-3, dtype=np.int8)
    w = np.random.default_rng(46).integers(-8, 9, size=(4, 2, 3, 3), dtype=np.int8)
    w_scale = np.array(0.125, dtype=np.float32)
    w_zero_point = np.array(0, dtype=np.int8)
    y_scale = np.array(1.0, dtype=np.float32)
    y_zero_point = np.array(6, dtype=np.int8)
    # Optional int32 bias, quantized with scale x_scale * w_scale.
    B = None
    # Extra node attributes (pads, strides, group, ...).
    attributes = {}

    def graph(self):
        inputs = [
            "x",
            "x_scale",
            "x_zero_point",
            "w",
            "w_scale",
            "w_zero_point",
            "y_scale",
            "y_zero_point",
        ]
        if self.B is not None:
            inputs.append("B")
        initializers = [
            onnx.numpy_helper.from_array(getattr(self, name), name=name)
            for name in inputs
            if name != "x"
        ]
        node = onnx.helper.make_node("QLinearConv", inputs, ["y"], **self.attributes)
        return [node], ["y"], initializers


@register_onnx_test
class OnnxQLinearConv_ui8_basic(_QLinearConv):
    # This test uses uint8, so that it flags the TOSA uint8 Q/DQ issue.
    x_zero_point = np.array(128, dtype=np.uint8)
    y_zero_point = np.array(128, dtype=np.uint8)

    @annotate_inputs([("x", torch.uint8, [1, 2, 5, 5], (0, 256))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxQLinearConv_i8_basic(_QLinearConv):
    w_zero_point = np.array(2, dtype=np.int8)

    @annotate_inputs([("x", torch.int8, [1, 2, 5, 5], (-128, 128))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxQLinearConv_bias(_QLinearConv):
    B = np.array([-300, 0, 250, 1000], dtype=np.int32)

    @annotate_inputs([("x", torch.int8, [1, 2, 5, 5], (-128, 128))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxQLinearConv_padStride(_QLinearConv):
    attributes = {"pads": [1, 1, 1, 1], "strides": [2, 2]}

    @annotate_inputs([("x", torch.int8, [1, 2, 7, 7], (-128, 128))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxQLinearConv_group(_QLinearConv):
    # 4 input channels split into 2 groups of 2; weight is (M, C/group, kH, kW).
    attributes = {"group": 2}

    @annotate_inputs([("x", torch.int8, [1, 4, 5, 5], (-128, 128))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxQLinearConv_perChannel(_QLinearConv):
    w_scale = np.array([0.125, 0.25, 0.0625, 0.5], dtype=np.float32)
    w_zero_point = np.array([0, 1, -2, 3], dtype=np.int8)
    y_scale = np.array(2.0, dtype=np.float32)

    @annotate_inputs([("x", torch.int8, [1, 2, 5, 5], (-128, 128))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxQLinearConv_perChannelBias(_QLinearConv):
    w_scale = np.array([0.125, 0.25, 0.0625, 0.5], dtype=np.float32)
    w_zero_point = np.array([0, 1, -2, 3], dtype=np.int8)
    y_scale = np.array(2.0, dtype=np.float32)
    B = np.array([-300, 0, 250, 1000], dtype=np.int32)

    @annotate_inputs([("x", torch.int8, [1, 2, 5, 5], (-128, 128))])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxQLinearConv_nonPoT(_QLinearConv):
    # Non power-of-two (PoT) scales to avoid the f32 conv path matching
    # the reference by construction.
    x_scale = np.array(0.0213, dtype=np.float32)
    w = np.random.default_rng(47).integers(-24, 25, size=(16, 8, 3, 3), dtype=np.int8)
    w_scale = np.array(0.00731, dtype=np.float32)
    w_zero_point = np.array(0, dtype=np.int8)
    y_scale = np.array(0.0417, dtype=np.float32)
    y_zero_point = np.array(-4, dtype=np.int8)
    B = np.random.default_rng(48).integers(-2000, 2001, size=(16,), dtype=np.int32)

    @annotate_inputs([("x", torch.int8, [1, 8, 6, 6], (-128, 128))])
    def graph(self):
        return super().graph()


# ==============================================================================
# QLinearMatMul (default ONNX domain)
# ==============================================================================
#
# The reference evaluator (numpy) wraps around on overflow while the lowering
# saturates as the ONNX spec requires. The scales and input ranges below keep
# the rescaled accumulator well inside the output range so that both agree:
# inputs stay within +-30 of their zero point, K is 3, so |acc| <= 2700 and
# a_scale * b_scale / y_scale = 0.05 * 0.04 / 0.061 = 0.0328 gives
# |result - y_zp| <= 89. y_scale differs from a_scale on purpose so that
# swapping the a and y quantization parameters changes the result.


class _QLinearMatMul(OnnxTestCase):
    """Base for QLinearMatMul tests: y = quantize(matmul(deq(a), deq(b))).

    Subclasses set the quantization parameters (numpy scalars, or arrays for
    per-row (a) and per-column (b) parameters). The dtype of each parameter
    set follows the dtype of its zero point.
    """

    a_scale = np.float32(0.05)
    a_zp = np.uint8(120)
    b_scale = np.float32(0.04)
    b_zp = np.uint8(130)
    y_scale = np.float32(0.061)
    y_zp = np.uint8(125)

    def graph(self):
        node = onnx.helper.make_node(
            "QLinearMatMul",
            ["a", "a_scale", "a_zp", "b", "b_scale", "b_zp", "y_scale", "y_zp"],
            ["y"],
        )
        initializers = [
            onnx.numpy_helper.from_array(np.asarray(getattr(self, name)), name=name)
            for name in ("a_scale", "a_zp", "b_scale", "b_zp", "y_scale", "y_zp")
        ]
        return [node], ["y"], initializers


class _QLinearMatMulI8(_QLinearMatMul):
    a_zp = np.int8(-5)
    b_zp = np.int8(3)
    y_zp = np.int8(-2)


_A_UI8 = (90, 150)  # a_zp (120) +- 30
_B_UI8 = (100, 160)  # b_zp (130) +- 30
_A_I8 = (-35, 25)  # a_zp (-5) +- 30
_B_I8 = (-27, 33)  # b_zp (3) +- 30


@register_onnx_test
class QLinearMatMul_ui8_basic(_QLinearMatMul):
    @annotate_inputs(
        [
            ("a", torch.uint8, [4, 3], _A_UI8),
            ("b", torch.uint8, [3, 5], _B_UI8),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_i8_basic(_QLinearMatMulI8):
    @annotate_inputs(
        [
            ("a", torch.int8, [4, 3], _A_I8),
            ("b", torch.int8, [3, 5], _B_I8),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_i8_largeK(_QLinearMatMulI8):
    # K = 4096 with inputs near the top of the int8 range: the int32
    # accumulator is about 6e7, well past 2^24, where a sequential f32
    # accumulation can no longer represent every integer. The lowering
    # accumulates in f32 (the standard PT2E dq -> matmul -> q form), so this is
    # a smoke test that large accumulators still produce results within one
    # quantization step of the reference. The power-of-two scales keep the
    # rescaled result (about 60 steps) inside the int8 range.
    a_scale = np.float32(1.0 / 64)
    b_scale = np.float32(1.0 / 64)
    y_scale = np.float32(256.0)

    @annotate_inputs(
        [
            ("a", torch.int8, [2, 4096], (120, 127)),
            ("b", torch.int8, [4096, 3], (120, 127)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_i8_perColumnB(_QLinearMatMulI8):
    # One scale / zero point per column of b (shape [N]).
    b_scale = np.array([0.02, 0.03, 0.04, 0.03, 0.02], dtype=np.float32)
    b_zp = np.array([-3, 0, 2, 5, -7], dtype=np.int8)

    @annotate_inputs(
        [
            ("a", torch.int8, [4, 3], _A_I8),
            ("b", torch.int8, [3, 5], (-30, 30)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_i8_perRowA(_QLinearMatMulI8):
    # One scale / zero point per row of a, given as [M, 1] so that the
    # reference evaluator broadcasts them along the rows of a.
    a_scale = np.array([[0.02], [0.03], [0.04], [0.05]], dtype=np.float32)
    a_zp = np.array([[-3], [0], [2], [-5]], dtype=np.int8)

    @annotate_inputs(
        [
            ("a", torch.int8, [4, 3], (-30, 30)),
            ("b", torch.int8, [3, 5], _B_I8),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_i8_batched(_QLinearMatMulI8):
    # Rank-4 a with a rank-3 b whose batch dim broadcasts against a's.
    @annotate_inputs(
        [
            ("a", torch.int8, [2, 3, 4, 3], _A_I8),
            ("b", torch.int8, [3, 3, 5], _B_I8),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_i8_vectorA(_QLinearMatMulI8):
    # 1-D a behaves like numpy.matmul: [K] x [K, N] -> [N].
    @annotate_inputs(
        [
            ("a", torch.int8, [3], _A_I8),
            ("b", torch.int8, [3, 5], _B_I8),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_ui8_i8_mixed(_QLinearMatMul):
    # a is uint8, b and y are int8.
    b_zp = np.int8(3)
    y_zp = np.int8(-2)

    @annotate_inputs(
        [
            ("a", torch.uint8, [4, 3], _A_UI8),
            ("b", torch.int8, [3, 5], _B_I8),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_i8_vectorB(_QLinearMatMulI8):
    # 1-D b behaves like numpy.matmul: [M, K] x [K] -> [M].
    @annotate_inputs(
        [
            ("a", torch.int8, [4, 3], _A_I8),
            ("b", torch.int8, [3], _B_I8),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_i8_batchedA_vectorB(_QLinearMatMulI8):
    # Batched a with a 1-D b: [B, M, K] x [K] -> [B, M].
    @annotate_inputs(
        [
            ("a", torch.int8, [2, 4, 3], _A_I8),
            ("b", torch.int8, [3], _B_I8),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_i8_vectorA_vectorB(_QLinearMatMulI8):
    # Both operands 1-D: [K] x [K] -> scalar.
    @annotate_inputs(
        [
            ("a", torch.int8, [3], _A_I8),
            ("b", torch.int8, [3], _B_I8),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_i8_batchedParamsB(_QLinearMatMulI8):
    # Per-column parameters that also differ per batch of b: [B, 1, N].
    b_scale = np.array(
        [[[0.02, 0.03, 0.04, 0.03, 0.02]], [[0.04, 0.03, 0.02, 0.03, 0.04]]],
        dtype=np.float32,
    )
    b_zp = np.array([[[-3, 0, 2, 5, -7]], [[4, -1, 0, 3, 6]]], dtype=np.int8)

    @annotate_inputs(
        [
            ("a", torch.int8, [2, 4, 3], _A_I8),
            ("b", torch.int8, [2, 3, 5], (-30, 30)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_i8_batchedParamsA(_QLinearMatMulI8):
    # Per-row parameters that also differ per batch of a: [B, M, 1].
    a_scale = np.array(
        [[[0.02], [0.03], [0.04], [0.05]], [[0.05], [0.04], [0.03], [0.02]]],
        dtype=np.float32,
    )
    a_zp = np.array([[[-3], [0], [2], [-5]], [[1], [-2], [4], [0]]], dtype=np.int8)

    @annotate_inputs(
        [
            ("a", torch.int8, [2, 4, 3], (-30, 30)),
            ("b", torch.int8, [2, 3, 5], _B_I8),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_i8_batchedParamsAB(_QLinearMatMulI8):
    # Batched parameters on both operands.
    a_scale = np.array(
        [[[0.02], [0.03], [0.04], [0.05]], [[0.05], [0.04], [0.03], [0.02]]],
        dtype=np.float32,
    )
    a_zp = np.array([[[-3], [0], [2], [-5]], [[1], [-2], [4], [0]]], dtype=np.int8)
    b_scale = np.array(
        [[[0.02, 0.03, 0.04, 0.03, 0.02]], [[0.04, 0.03, 0.02, 0.03, 0.04]]],
        dtype=np.float32,
    )
    b_zp = np.array([[[-3, 0, 2, 5, -7]], [[4, -1, 0, 3, 6]]], dtype=np.int8)
    # y_scale is chosen so that no output element sits near a rounding tie.
    # With the default 0.05, one element is ~2e-7 from a tie: the ONNX
    # reference evaluator rounds its f32 requantization constant
    # (a_scale * b_scale / y_scale) the other way from the
    # dequantize -> matmul -> quantize lowering, giving an off-by-one result.
    y_scale = np.float32(0.052)

    @annotate_inputs(
        [
            ("a", torch.int8, [2, 4, 3], (-30, 30)),
            ("b", torch.int8, [2, 3, 5], (-30, 30)),
        ]
    )
    def graph(self):
        return super().graph()


@register_onnx_test
class QLinearMatMul_i8_f16Scales(_QLinearMatMulI8):
    # Scales given as float16 (allowed since opset 21).
    a_scale = np.float16(0.05)
    b_scale = np.float16(0.04)
    y_scale = np.float16(0.061)

    @annotate_inputs(
        [
            ("a", torch.int8, [4, 3], _A_I8),
            ("b", torch.int8, [3, 5], _B_I8),
        ]
    )
    def graph(self):
        return super().graph()
