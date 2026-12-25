# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.
"""Object detection ONNX op tests (NonMaxSuppression)."""

import numpy as np
import torch
import onnx.helper
import onnx.numpy_helper

from onnx_e2e_test.framework import OnnxTestCase, annotate_inputs
from onnx_e2e_test.registry import register_onnx_test

# ==============================================================================
# NonMaxSuppression
#
# boxes and scores are runtime inputs; max_output_boxes_per_class,
# iou_threshold and score_threshold are initializers. The corners are sampled
# independently from [0, 10), so the boxes overlap often and some have flipped
# corners. Scores are sampled from [0, 1), so score_threshold = 0.5 removes
# some of the boxes that suppression alone would select.
# ==============================================================================


@register_onnx_test
class OnnxNonMaxSuppression_scoreThreshold_basic(OnnxTestCase):
    @annotate_inputs(
        [
            ("boxes", torch.float32, [1, 20, 4], (0.0, 10.0)),
            ("scores", torch.float32, [1, 1, 20]),
        ]
    )
    def graph(self):
        node = onnx.helper.make_node(
            "NonMaxSuppression",
            [
                "boxes",
                "scores",
                "max_output_boxes_per_class",
                "iou_threshold",
                "score_threshold",
            ],
            ["selected_indices"],
        )
        initializers = [
            onnx.numpy_helper.from_array(
                np.array([20], dtype=np.int64), name="max_output_boxes_per_class"
            ),
            onnx.numpy_helper.from_array(
                np.array([0.3], dtype=np.float32), name="iou_threshold"
            ),
            onnx.numpy_helper.from_array(
                np.array([0.5], dtype=np.float32), name="score_threshold"
            ),
        ]
        return [node], ["selected_indices"], initializers


# The input generator only samples finite values, so the scores come from a
# Constant node. score_offset is a runtime input that is always zero; adding it
# keeps the score comparison from being folded at compile time. Each box i is
# [0, 2i, 1, 2i + 1] plus a jitter in [0, 0.1), so boxes 0-5 are disjoint and
# only boxes 6 and 7 overlap. With
# score_threshold = 0.5, box 1 (NaN) and box 2 (equal to the threshold) are
# dropped, boxes 3 and 4 tie, box 5 is below the threshold and box 7 is
# suppressed by box 6.
_NMS_SCORES = [0.9, np.nan, 0.5, 0.7, 0.7, 0.2, 0.8, 0.6]
_NMS_BOXES = [[0.0, 2.0 * i, 1.0, 2.0 * i + 1.0] for i in range(6)] + [
    [0.0, 12.0, 1.0, 13.0],
    [0.0, 12.0, 1.0, 13.0],
]


class _NonMaxSuppressionFixedScores(OnnxTestCase):
    score_threshold = 0.5

    @annotate_inputs(
        [
            ("jitter", torch.float32, [1, 8, 4], (0.0, 0.1)),
            ("score_offset", torch.float32, [1, 1, 8], (0.0, 0.0)),
        ]
    )
    def graph(self):
        nodes = [
            onnx.helper.make_node(
                "Constant",
                [],
                ["base_boxes"],
                value=onnx.numpy_helper.from_array(
                    np.array([_NMS_BOXES], dtype=np.float32)
                ),
            ),
            onnx.helper.make_node("Add", ["base_boxes", "jitter"], ["boxes"]),
            onnx.helper.make_node(
                "Constant",
                [],
                ["base_scores"],
                value=onnx.numpy_helper.from_array(
                    np.array([[_NMS_SCORES]], dtype=np.float32)
                ),
            ),
            onnx.helper.make_node("Add", ["base_scores", "score_offset"], ["scores"]),
            onnx.helper.make_node(
                "NonMaxSuppression",
                [
                    "boxes",
                    "scores",
                    "max_output_boxes_per_class",
                    "iou_threshold",
                    "score_threshold",
                ],
                ["selected_indices"],
            ),
        ]
        initializers = [
            onnx.numpy_helper.from_array(
                np.array([8], dtype=np.int64), name="max_output_boxes_per_class"
            ),
            onnx.numpy_helper.from_array(
                np.array([0.5], dtype=np.float32), name="iou_threshold"
            ),
            onnx.numpy_helper.from_array(
                np.array([self.score_threshold], dtype=np.float32),
                name="score_threshold",
            ),
        ]
        return nodes, ["selected_indices"], initializers


@register_onnx_test
class OnnxNonMaxSuppression_dropsNanAndEqualToThresholdScores(
    _NonMaxSuppressionFixedScores
):
    pass


@register_onnx_test
class OnnxNonMaxSuppression_allScoresBelowThreshold(_NonMaxSuppressionFixedScores):
    score_threshold = 0.95
