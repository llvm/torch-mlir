//===------------------------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#ifndef TORCHMLIR_CONVERSION_TORCHTOTOSA_TOSALEGALIZECOMMON_H
#define TORCHMLIR_CONVERSION_TORCHTOTOSA_TOSALEGALIZECOMMON_H

#include "torch-mlir/Conversion/TorchToTosa/TosaLegalizeUtils.h"

#include "mlir/Dialect/Tosa/IR/TosaOps.h" // from @llvm-project
#include "mlir/IR/PatternMatch.h"         // from @llvm-project
#include "mlir/Support/LLVM.h"            // from @llvm-project

namespace mlir {
namespace tosa {

// Create i32 or i64 index constants, rejecting values that do not fit.
std::optional<Value> getIndexConstTensor(PatternRewriter &rewriter,
                                         Operation *op,
                                         ArrayRef<int64_t> values,
                                         ArrayRef<int64_t> shape,
                                         Type elementType);

std::optional<Value>
createOneDimTfIndices(PatternRewriter &rewriter, Operation *op,
                      SmallVector<int64_t> indiceOneDimShape, int32_t dim,
                      ArrayRef<int64_t> indexShape, Type indexElementType);

// Default function to create TOSA op with shift value
mlir::tosa::MulOp createMulOpAndCast(PatternRewriter &rewriter, Operation *op,
                                     TensorType outType, Value lhs, Value rhs,
                                     int32_t shift);

// Create TOSA elementwise binary op with type conversion if necessary.
template <typename TosaOpT>
TosaOpT createBinaryOpAndCast(PatternRewriter &rewriter, Operation *op,
                              TensorType outType, Value lhs, Value rhs) {
  lhs = tosa::tosaCastTensorToType(rewriter, lhs, outType).value();
  rhs = tosa::tosaCastTensorToType(rewriter, rhs, outType).value();
  return CreateOpAndInfer<TosaOpT>(rewriter, op->getLoc(), outType, lhs, rhs);
}

// This specialization is for Div op. Unlike other binary ops, it doesn't
// support floating type.
template <>
tosa::IntDivOp
createBinaryOpAndCast<IntDivOp>(PatternRewriter &rewriter, Operation *op,
                                TensorType outType, Value lhs, Value rhs);

std::optional<Value> convertTorchIndexToTfIndices(PatternRewriter &rewriter,
                                                  Operation *op,
                                                  Value params_value,
                                                  Value index_value,
                                                  int32_t axis);

// Lowers torch.aten.Gather operators to a sequence of TOSA ops.
// Revised from
// https://github.com/tensorflow/tensorflow/blob/master/tensorflow/compiler/mlir/tosa/transforms/legalize_common.cc
std::optional<Value> convertGatherNdOp(PatternRewriter &rewriter, Operation *op,
                                       Type out_type, Value params_value,
                                       Value indices_value);

std::optional<Value> convertScatterNdOp(PatternRewriter &rewriter,
                                        Operation *op, Type outType,
                                        Value paramsValue, Value indicesValue,
                                        Value fillValues,
                                        bool accumulate = false);

// Lowers ReduceAll to a sequence of TOSA ops.
std::optional<Value>
convertReduceAllOp(PatternRewriter &rewriter, Operation *op,
                   RankedTensorType output_type, Value input_value,
                   ElementsAttr axes_elems, bool keep_dims);

// Lowers ReduceAny to a sequence of TOSA ops.
std::optional<Value>
convertReduceAnyOp(PatternRewriter &rewriter, Operation *op,
                   RankedTensorType output_type, Value input_value,
                   ElementsAttr axes_elems, bool keep_dims);

// Lowers ReduceMin to a sequence of TOSA ops.
std::optional<Value>
convertReduceMinOp(PatternRewriter &rewriter, Operation *op,
                   RankedTensorType output_type, Value input_value,
                   ElementsAttr axes_elems, bool keep_dims);

// Lowers ReduceMax to a sequence of TOSA ops.
std::optional<Value>
convertReduceMaxOp(PatternRewriter &rewriter, Operation *op,
                   RankedTensorType output_type, Value input_value,
                   ElementsAttr axes_elems, bool keep_dims);

// Lowers ReduceProd to a sequence of TOSA ops.
std::optional<Value>
convertReduceProdOp(PatternRewriter &rewriter, Operation *op,
                    RankedTensorType output_type, Value input_value,
                    ElementsAttr axes_elems, bool keep_dims);

// Lowers ReduceSum to a sequence of TOSA ops.
std::optional<Value>
convertReduceSumOp(PatternRewriter &rewriter, Operation *op,
                   RankedTensorType output_type, Value input_value,
                   ElementsAttr axes_elems, bool keep_dims);

// Lowers ReduceMean to a sequence of TOSA ops.
std::optional<Value>
convertReduceMeanOp(PatternRewriter &rewriter, Operation *op,
                    RankedTensorType output_type, Value input_value,
                    ElementsAttr axes_elems, bool keep_dims);

// Lowers LinalgVectorNorm to a sequence of TOSA ops.
std::optional<Value>
convertLinalgVectorNormOp(PatternRewriter &rewriter, Operation *op,
                          RankedTensorType output_type, Value input_value,
                          ElementsAttr axes_elems, bool keep_dims);

// Creates IntegerAttrs for clamping, using provided min/max values or the
// numeric limits of the element type if the values are not provided.
LogicalResult getIntegerClampAttrs(ConversionPatternRewriter &rewriter,
                                   Operation *op, Type elemTy,
                                   std::optional<int64_t> minInt,
                                   std::optional<int64_t> maxInt,
                                   IntegerAttr &minAttr, IntegerAttr &maxAttr);

// Creates FloatAttrs for clamping, using provided min/max values or the numeric
// limits of the element type if the values are not provided.
LogicalResult getFloatClampAttrs(ConversionPatternRewriter &rewriter,
                                 Operation *op, Type elemTy,
                                 std::optional<double> minFloat,
                                 std::optional<double> maxFloat,
                                 FloatAttr &minAttr, FloatAttr &maxAttr);

// Implements "round half to even" logic for aten.round using TOSA ops.
// if (frac < 0.5 || (frac == 0.5 && floor(input) % 2 == 0)):
//   res = floor(input)
// else:
//   res = ceil(input)
std::optional<Value> createRoundHalfToEven(ConversionPatternRewriter &rewriter,
                                           Operation *op, Value input,
                                           RankedTensorType resultTy);

Value convertResizeOp(ConversionPatternRewriter &rewriter, Operation *op,
                      const TypeConverter *typeConverter, Value input,
                      RankedTensorType inputTy, RankedTensorType resultTy,
                      int64_t outputHeight, int64_t outputWidth,
                      bool alignCorners, tosa::ResizeMode mode);

} // namespace tosa
} // namespace mlir

#endif // TORCHMLIR_CONVERSION_TORCHTOTOSA_TOSALEGALIZECOMMON_H
