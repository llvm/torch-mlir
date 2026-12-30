# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.
"""Resize ONNX op tests."""

import numpy as np
import torch
import onnx.helper
import onnx.numpy_helper

from onnx_e2e_test.framework import OnnxTestCase, annotate_inputs
from onnx_e2e_test.registry import register_onnx_test

# ==============================================================================
# Resize, mode=nearest, coordinate_transformation_mode=asymmetric,
# nearest_mode=floor
#
# This is what the PyTorch ONNX exporter emits for
# F.interpolate(mode="nearest"). The source index is floor(dst * in / out), so
# an output position whose source coordinate ends in .5 must read the lower
# input element. x is the only runtime input; scales or sizes is baked in as an
# initializer.
# ==============================================================================


class _ResizeNearestFloor(OnnxTestCase):
    # Name of the Resize input slot (scales or sizes) and its initializer value.
    resize_input = None
    resize_value = None

    def graph(self):
        node_inputs = ["x", ""]
        if self.resize_input == "sizes":
            node_inputs.append("")
        node_inputs.append(self.resize_input)
        node = onnx.helper.make_node(
            "Resize",
            node_inputs,
            ["y"],
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        )
        initializers = [
            onnx.numpy_helper.from_array(self.resize_value, name=self.resize_input)
        ]
        return [node], ["y"], initializers


@register_onnx_test
class OnnxResize_nearestAsymmetricFloor_scales(_ResizeNearestFloor):
    # 2x upsampling maps every odd output row and column to a .5 coordinate.
    resize_input = "scales"
    resize_value = np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)

    @annotate_inputs([("x", torch.float32, [1, 2, 4, 5])])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxResize_nearestAsymmetricFloor_sizes(_ResizeNearestFloor):
    # Upsampling 4x5 to 6x7 gives ratios that are not integers.
    resize_input = "sizes"
    resize_value = np.array([1, 2, 6, 7], dtype=np.int64)

    @annotate_inputs([("x", torch.float32, [1, 2, 4, 5])])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxResize_nearestAsymmetricFloor_downsample(_ResizeNearestFloor):
    # Downsampling 6x6 to 4x4 maps output index 1 to source coordinate 1.5.
    resize_input = "sizes"
    resize_value = np.array([1, 2, 4, 4], dtype=np.int64)

    @annotate_inputs([("x", torch.float32, [1, 2, 6, 6])])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxResize_nearestAsymmetricFloor_scalesTrailingEmpty(
    OnnxResize_nearestAsymmetricFloor_scales
):
    # An omitted trailing optional input may also be spelled as an empty name.
    # The importer preserves this fourth slot as None, not as a sizes tensor.
    @annotate_inputs([("x", torch.float32, [1, 2, 4, 5])])
    def graph(self):
        nodes, outputs, initializers = super().graph()
        nodes[0].input.append("")
        return nodes, outputs, initializers


@register_onnx_test
class OnnxResize_nearestAsymmetricFloor_sizesEmptyScales(
    OnnxResize_nearestAsymmetricFloor_sizes
):
    # Opset 11 requires roi and scales slots. An empty scales tensor selects
    # the sizes input, unlike the empty-name representation used by opset 13+.
    opset = 11

    @annotate_inputs([("x", torch.float32, [1, 2, 4, 5])])
    def graph(self):
        nodes, outputs, initializers = super().graph()
        nodes[0].input[1] = "roi"
        nodes[0].input[2] = "empty"
        initializers.append(
            onnx.numpy_helper.from_array(
                np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float32), name="roi"
            )
        )
        initializers.append(
            onnx.numpy_helper.from_array(np.array([], dtype=np.float32), name="empty")
        )
        return nodes, outputs, initializers


@register_onnx_test
class OnnxResize_nearestAsymmetricFloor_rank2Scales(_ResizeNearestFloor):
    # Both dimensions are spatial, with a different scale for each.
    resize_input = "scales"
    resize_value = np.array([2.0, 3.0], dtype=np.float32)

    @annotate_inputs([("x", torch.float32, [2, 3])])
    def graph(self):
        return super().graph()


@register_onnx_test
class OnnxResize_linear_rank2Sizes(OnnxTestCase):
    # The output height of one must survive removal of the batch and channel.
    @annotate_inputs([("x", torch.float32, [2, 3])])
    def graph(self):
        node = onnx.helper.make_node(
            "Resize", ["x", "", "", "sizes"], ["y"], mode="linear"
        )
        sizes = onnx.numpy_helper.from_array(np.array([1, 5], dtype=np.int64), "sizes")
        return [node], ["y"], [sizes]
