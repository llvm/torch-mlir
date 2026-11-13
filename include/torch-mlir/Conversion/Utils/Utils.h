//===------------------------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#ifndef TORCHMLIR_CONVERSION_UTILS_H
#define TORCHMLIR_CONVERSION_UTILS_H

#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
namespace torch {
namespace Torch {

// Define constants
// Float 16 limits
constexpr float Float16Max = 65504.0f;
constexpr float Float16Lowest = -65504.0f;

// BFloat 16 limits
constexpr float BFloat16Max = 3.38953139e38f;
constexpr float BFloat16Lowest = -3.38953139e38f;

// Define utility methods
LogicalResult verifyLinalgCompatibleTypes(Operation *op,
                                          PatternRewriter &rewriter);

LogicalResult checkNotNone(PatternRewriter &rewriter, Operation *op, Value v);

Value toPositiveDimDynamic(OpBuilder &b, Location loc, Value dim,
                           Value inputRank);

void assertIsValidDim(OpBuilder &b, Location loc, Value dim, Value inputRank);

bool isConstantIntListMatching(Value value, SmallVectorImpl<int64_t> &expects);

void checkDimEqualHelper(OpBuilder &b, Location loc, Value lhsDim,
                         Value rhsDim);

// Creates a tensor with required `sizes` and `elemTy` and fills it with
// initElem.
Value createInitTensor(OpBuilder &b, Location loc, ValueRange sizes,
                       Type elemTy, Value initElem);

Value createZeroInitTensor(OpBuilder &b, Location loc, ValueRange sizes,
                           Type elemTy);
Value createOneInitTensor(OpBuilder &b, Location loc, ValueRange sizes,
                          Type elemTy);

Value castIntToIndex(OpBuilder &b, Location loc, Value v);

Value castIndexToInt64(OpBuilder &b, Location loc, Value idx);

SmallVector<Value>
castIntVectorToIndexVector(OpBuilder &b, Location loc,
                           SmallVectorImpl<Value> &intValues);

SmallVector<Value>
castIndexVectorToInt64Vector(OpBuilder &b, Location loc,
                             SmallVectorImpl<Value> &indexValues);

Value getDimOp(OpBuilder &b, Location loc, Value v, int dim);

SmallVector<Value> getTensorSizesUntilDim(OpBuilder &b, Location loc,
                                          Value tensor, int dim);

SmallVector<Value> getTensorSizes(OpBuilder &b, Location loc, Value tensor);

Value getTensorSize(OpBuilder &b, Location loc, Value tensor);

// Creates a constant of type `elemType` with value `val`.
Value getConstant(OpBuilder &b, Location loc, int64_t val, Type elemType);

SmallVector<Value> getAsConstantIntValues(OpBuilder &b, Location loc,
                                          SmallVectorImpl<int64_t> &ints);

SmallVector<Value> getAsConstantIndexValues(OpBuilder &b, Location loc,
                                            SmallVectorImpl<int64_t> &ints);

// This is a temporary solution to deal with types that are not fully supported
// like list, dict. For those container tyes, this helper can be used to
// convert their elements to valid target type.
// TODO: remove this when list gets full support.
SmallVector<Value> getTypeConvertedValues(OpBuilder &b, Location loc,
                                          const TypeConverter *converter,
                                          SmallVectorImpl<Value> &vs);

mlir::RankedTensorType GetTypeFromTensorShape(llvm::ArrayRef<int64_t> shape,
                                              mlir::Type elementType,
                                              mlir::Attribute encoding = {});

// Convert a scalar value to the target type. The scalar value can be an element
// from a tensor or a scalar in the pytorch dialect. Both the scalar and dtype
// should be converted builtin types.
Value convertScalarToDtype(OpBuilder &b, Location loc, Value scalar, Type dtype,
                           std::optional<Type> srcOriginalDtype = std::nullopt,
                           std::optional<Type> dstOriginalDtype = std::nullopt,
                           std::optional<Value> originalScalar = std::nullopt);

// Materialize a dialect scalar using the type converter, then convert the
// resulting builtin scalar to the requested builtin dtype.
Value materializeScalarToDtype(OpBuilder &b, Location loc,
                               const TypeConverter *converter, Value scalar,
                               Type dtype, Type srcOriginalDtype = {});

/// Returns `lhs % rhs` like `torch.remainder`: a non-zero result takes the
/// sign of `rhs`. Both operands must have the same float or integer type.
/// `isUnsigned` selects unsigned integer semantics for signless integers.
Value createRemainder(OpBuilder &b, Location loc, Value lhs, Value rhs,
                      bool isUnsigned = false);

Value toPositiveValidDim(ConversionPatternRewriter &rewriter, Location loc,
                         Value torchOptionalInt, Value builtinInt,
                         Value defaultValue, Value dimSize);

// Helper function to unsqueeze the input tensor at given dim.
// Returns the unsqueezed tensor or failure.
FailureOr<Value> unsqueezeTensor(PatternRewriter &rewriter, Operation *op,
                                 Value input, int64_t dim);

// Helper function to squeeze the input tensor at given dim.
// Returns the squeezed tensor or failure.
FailureOr<Value> squeezeTensor(PatternRewriter &rewriter, Operation *op,
                               Value input, int64_t dim);

void getZeroPoint(Value value, Value &zeropoint);

LogicalResult getQuantizationParams(Value value, Value &zeropoint, Value &scale,
                                    int64_t &axis);

// Constant per-tensor quantization parameters extracted from the scalar
// operands of a PT2E quantized_decomposed.{quantize,dequantize}_per_tensor op.
struct PerTensorQParams {
  double scale;
  int64_t zeroPoint;
  int64_t quantMin;
  int64_t quantMax;
};

// Extracts constant per-tensor quantization params from the given Torch scalar
// operands (the original `!torch.float` / `!torch.int` values, not adaptor
// values) via matchPattern. Emits a clean notifyMatchFailure and returns
// failure() if any required operand is not a compile-time constant.
//
// - requireNonZeroScale: reject scale == 0 (quantize divides by scale; a zero
//   scale would emit inf/wrong output). Dequantize multiplies by scale, so a
//   zero scale is harmless there and this can be false.
// - requireClampRange: also require quant_min / quant_max to be constants.
//   Quantize needs them for the output clamp; dequantize does not use them
//   (its math is (x - zp) * scale), so this can be false to avoid rejecting
//   otherwise-legalizable ops with dynamic quant_min / quant_max.
LogicalResult
getConstantPerTensorQParams(PatternRewriter &rewriter, Operation *op,
                            Value scale, Value zeroPoint, Value quantMin,
                            Value quantMax, bool requireNonZeroScale,
                            bool requireClampRange, PerTensorQParams &qparams);

APFloat getFloatInf(mlir::FloatType fpType, bool negative,
                    bool allowNonFinites);

void forwardUserDiscardableAttrs(Operation *from, Operation *to);

// Forwards the per-result `mlir.user` annotations of `from` onto the values in
// `replacement` that replace each of its results. For result `i`, the
// dictionary `from.mlir.user[i]` is merged into the `mlir.user` attribute of
// whatever produces `replacement[i]` (after looking through `tensor.cast` and
// single-input `unrealized_conversion_cast`): slot `j` of the defining op's
// `mlir.user` array if it is op result `j`, or the function argument's
// `mlir.user` dictionary if it is an entry-block argument. Keys already present
// on the target take precedence. Null replacement values are skipped.
//
// Passes that replace ops without going through a pattern driver can call this
// directly; pattern-based passes should prefer `wrapPatternsWithForwarding` and
// `createConversionForwardingListener`.
void forwardUserAttrs(Operation *from, ValueRange replacement);

void wrapPatternsWithForwarding(RewritePatternSet &patterns);

// Creates a listener for attribute forwarding during conversions.
// This should be installed before calling applyPartialConversion.
std::unique_ptr<RewriterBase::Listener> createConversionForwardingListener();

} // namespace Torch
} // namespace torch
} // namespace mlir

#endif // TORCHMLIR_CONVERSION_UTILS_H
