//===------------------------------------------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Traits.h"
#include "mlir/IR/TypeUtilities.h"
#include "torch-mlir/Conversion/TorchOnnxToTorch/Patterns.h"
#include "torch-mlir/Conversion/TorchOnnxToTorch/Utils.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::onnx_c;

namespace {

/// A successful match supplies everything needed to build DQ without
/// classifying the qparam types again. Matching does not create IR. The
/// storage dtype, quantization bounds and result type are derived from `input`
/// by the shared dequantize helpers in Utils.
struct QuantizedTensorInfo {
  Value input;
  Value scale;
  /// Null when the zero point is omitted.
  Value zeroPoint;
  int64_t axis;
  int64_t columns;
  int64_t scaleLength;
  int64_t zeroPointLength;
  bool scaleIsScalar;
  bool zeroPointIsScalar;

  bool isPerTensor() const { return scaleIsScalar && zeroPointIsScalar; }
};

/// What matchMatMulIntegerToFloat extracts from a supported
/// MatMulIntegerToFloat op.
struct MatMulIntegerToFloatInfo {
  QuantizedTensorInfo a;
  QuantizedTensorInfo b;
  /// Null when there is no bias.
  Value bias;
  Torch::ValueTensorType resultType;
};

} // namespace

/// Return the qparam length as well as verifying it. A scalar and a singleton
/// vector both have length one for the per-tensor/per-column classification.
static FailureOr<int64_t> matchQParam(OpBinder binder,
                                      ConversionPatternRewriter &rewriter,
                                      Value param, Type dtype,
                                      int64_t columns) {
  auto type = cast<Torch::ValueTensorType>(param.getType());
  if (!type.hasDtype() || type.getDtype() != dtype ||
      type.getSizes().size() > 1)
    return rewriter.notifyMatchFailure(
        binder.op, "expected scalar or rank-1 qparams with matching dtype");
  int64_t length = type.getSizes().empty() ? 1 : type.getSizes()[0];
  // Treat [?] qparams as per-column when the column count is also dynamic.
  // DQ construction will assert length == columns; this does not support
  // runtime singleton broadcasting when columns > 1.
  if (length == Torch::kUnknownSize && columns != Torch::kUnknownSize)
    return rewriter.notifyMatchFailure(
        binder.op, "requires statically known qparam length");
  // Dynamic matrix dimensions are still supported: if columns is unknown,
  // DQ construction will assert columns == length for per-column qparams.
  if (length != 1 && columns != Torch::kUnknownSize && length != columns)
    return rewriter.notifyMatchFailure(
        binder.op, "per-column qparam length must match input's last dim");
  return length;
}

/// Matches an 8-bit MatMulIntegerToFloat input with its scale of `scaleDtype`
/// and optional zero point.
static FailureOr<QuantizedTensorInfo>
matchQuantizedTensor(OpBinder binder, ConversionPatternRewriter &rewriter,
                     Value input, Value scale, Value zeroPoint,
                     Type scaleDtype) {
  auto inputType = cast<Torch::ValueTensorType>(input.getType());
  if (inputType.getSizes().empty() || !inputType.hasDtype() ||
      !(inputType.getDtype().isSignedInteger(8) ||
        inputType.getDtype().isUnsignedInteger(8)))
    return rewriter.notifyMatchFailure(
        binder.op, "expected ranked int8 or uint8 matrix inputs");

  int64_t columns = inputType.getSizes().back();
  FailureOr<int64_t> scaleLength =
      matchQParam(binder, rewriter, scale, scaleDtype, columns);
  if (failed(scaleLength))
    return failure();
  int64_t zeroPointLength = 1;
  if (zeroPoint) {
    FailureOr<int64_t> length =
        matchQParam(binder, rewriter, zeroPoint, inputType.getDtype(), columns);
    if (failed(length))
      return failure();
    zeroPointLength = *length;
  }
  if (*scaleLength != 1 && zeroPointLength != 1 &&
      *scaleLength != Torch::kUnknownSize &&
      zeroPointLength != Torch::kUnknownSize && *scaleLength != zeroPointLength)
    return rewriter.notifyMatchFailure(
        binder.op, "per-column scale and zero point lengths must match");

  // The spec's per-column parameters index the last input dimension,
  // independently for A and B, including when the inputs are batched.
  int64_t axis = inputType.getSizes().size() - 1;
  return QuantizedTensorInfo{input,
                             scale,
                             zeroPoint,
                             axis,
                             columns,
                             *scaleLength,
                             zeroPointLength,
                             *scaleLength == 1,
                             zeroPointLength == 1};
}

/// Binds and verifies the operands of a MatMulIntegerToFloat op. Matching does
/// not create IR.
static FailureOr<MatMulIntegerToFloatInfo>
matchMatMulIntegerToFloat(OpBinder binder,
                          ConversionPatternRewriter &rewriter) {
  Value a, b, aScale, bScale, aZeroPoint, bZeroPoint, bias;
  Torch::ValueTensorType resultType;
  if (binder.getNumOperands() < 4 || binder.getNumOperands() > 7 ||
      binder.tensorOperandAtIndex(a, 0) || binder.tensorOperandAtIndex(b, 1) ||
      binder.tensorOperandAtIndex(aScale, 2) ||
      binder.tensorOperandAtIndex(bScale, 3) ||
      binder.tensorResultType(resultType))
    return rewriter.notifyMatchFailure(
        binder.op,
        "expected four required inputs and up to three optional inputs");

  Value *optionalInputs[] = {&aZeroPoint, &bZeroPoint, &bias};
  // Empty ONNX input names become None without shifting later inputs, so bias
  // may be present even when either zero point is omitted.
  for (int64_t i = 4; i < binder.getNumOperands(); ++i) {
    if (isa<Torch::NoneType>(binder.op->getOperand(i).getType()))
      continue;
    if (binder.tensorOperandAtIndex(*optionalInputs[i - 4], i))
      return rewriter.notifyMatchFailure(
          binder.op, "expected tensor or None optional inputs");
  }
  // The scales, the bias and the result share one float dtype.
  if (!isa_and_present<Float32Type, Float16Type>(resultType.getOptionalDtype()))
    return rewriter.notifyMatchFailure(binder.op,
                                       "expected float32 or float16 result");
  Type resultDtype = resultType.getDtype();
  FailureOr<QuantizedTensorInfo> aInfo = matchQuantizedTensor(
      binder, rewriter, a, aScale, aZeroPoint, resultDtype);
  FailureOr<QuantizedTensorInfo> bInfo = matchQuantizedTensor(
      binder, rewriter, b, bScale, bZeroPoint, resultDtype);
  if (failed(aInfo) || failed(bInfo))
    return failure();
  if (bias) {
    auto biasType = cast<Torch::ValueTensorType>(bias.getType());
    if (!biasType.hasDtype() || biasType.getDtype() != resultDtype ||
        biasType.getSizes().size() != 1)
      return rewriter.notifyMatchFailure(
          binder.op, "expected rank-1 bias of the result dtype");
    int64_t biasLength = biasType.getSizes()[0];
    if (biasLength != Torch::kUnknownSize &&
        bInfo->columns != Torch::kUnknownSize && biasLength != bInfo->columns)
      return rewriter.notifyMatchFailure(
          binder.op, "bias length must match B's last dimension");
  }
  return MatMulIntegerToFloatInfo{*aInfo, *bInfo, bias, resultType};
}

/// qparam_vector[i] = qparam_scalar, for i in [0, input.size(-1)).
/// Per-channel DQ requires rank-1 scales/zero points. Expand a scalar qparam
/// when the other qparam is per-column, preserving its runtime value.
static Value expandScalarQParam(ConversionPatternRewriter &rewriter,
                                Location loc, const QuantizedTensorInfo &info,
                                Value param, Value axis) {
  Value size = Torch::AtenSizeIntOp::create(rewriter, loc, info.input, axis);
  Value sizes = Torch::PrimListConstructOp::create(
      rewriter, loc,
      rewriter.getType<Torch::ListType>(rewriter.getType<Torch::IntType>()),
      SmallVector<Value>{size});
  auto paramType = cast<Torch::ValueTensorType>(param.getType());
  auto expandedType = rewriter.getType<Torch::ValueTensorType>(
      ArrayRef<int64_t>{info.columns}, paramType.getOptionalDtype());
  Value implicit = Torch::ConstantBoolOp::create(rewriter, loc, false);
  return Torch::AtenExpandOp::create(rewriter, loc, expandedType, param, sizes,
                                     implicit);
}

/// input.size(-1) == qparam.size(0), using a constant for known qparam lengths.
static void assertQParamLength(ConversionPatternRewriter &rewriter,
                               Location loc, Value columns, Value param,
                               int64_t length) {
  Value qparamLength;
  if (length == Torch::kUnknownSize) {
    Value zero = Torch::ConstantIntOp::create(rewriter, loc, 0);
    qparamLength = Torch::AtenSizeIntOp::create(rewriter, loc, param, zero);
  } else {
    qparamLength = Torch::ConstantIntOp::create(rewriter, loc, length);
  }
  Value matches =
      Torch::AtenEqIntOp::create(rewriter, loc, columns, qparamLength);
  Torch::RuntimeAssertOp::create(
      rewriter, loc, matches,
      rewriter.getStringAttr("MatMulIntegerToFloat: per-column qparam length "
                             "must match input's last dimension"));
}

/// DQ(input) = (cast<f32>(input) - zero_point) * scale, built with the shared
/// PT2E dequantize helpers. Matching has already verified the input and qparam
/// types, so the helpers are not expected to fail.
static FailureOr<Value>
createMatMulIntegerToFloatDequantize(ConversionPatternRewriter &rewriter,
                                     Location loc,
                                     const QuantizedTensorInfo &info) {
  FloatType outFloatTy = rewriter.getF32Type();
  Value scale = info.scale;
  Value zeroPoint = info.zeroPoint;
  Value output;

  if (info.isPerTensor()) {
    // ONNX carries scalar qparams as tensors, but the PT2E per-tensor op
    // accepts Torch scalars. A missing zero point becomes the constant 0.
    if (failed(extractPerTensorQuantizationArguments(
            rewriter, loc, scale, zeroPoint, scale, zeroPoint)) ||
        failed(createDequantizeTensor(rewriter, loc, info.input, scale,
                                      zeroPoint, output, outFloatTy)))
      return failure();
    return output;
  }

  // The per-column path only needs the axis as an SSA value to query the
  // column count, i.e. for runtime length checks and scalar qparam expansion.
  bool needsColumns = info.columns == Torch::kUnknownSize ||
                      info.scaleIsScalar ||
                      (zeroPoint && info.zeroPointIsScalar);
  Value axis;
  if (needsColumns)
    axis = Torch::ConstantIntOp::create(rewriter, loc, info.axis);
  if (info.columns == Torch::kUnknownSize) {
    Value columns =
        Torch::AtenSizeIntOp::create(rewriter, loc, info.input, axis);
    if (!info.scaleIsScalar)
      assertQParamLength(rewriter, loc, columns, scale, info.scaleLength);
    // Known equal vector lengths share one check. Unknown lengths must each
    // match columns, even when both qparam types are [?].
    if (!info.zeroPointIsScalar &&
        (info.zeroPointLength == Torch::kUnknownSize ||
         info.zeroPointLength != info.scaleLength))
      assertQParamLength(rewriter, loc, columns, zeroPoint,
                         info.zeroPointLength);
  }
  if (info.scaleIsScalar)
    scale = expandScalarQParam(rewriter, loc, info, scale, axis);
  if (zeroPoint) {
    if (info.zeroPointIsScalar)
      zeroPoint = expandScalarQParam(rewriter, loc, info, zeroPoint, axis);
  } else {
    // None is PT2E per-channel DQ's representation of a zero zero point.
    zeroPoint = Torch::ConstantNoneOp::create(rewriter, loc);
  }
  if (failed(createDequantizePerChannelTensor(rewriter, loc, info.input, scale,
                                              zeroPoint, info.axis, output,
                                              outFloatTy)))
    return failure();
  return output;
}

namespace {

/// The weight layout that the MatMulNBits attributes determine, as the
/// com.microsoft.MatMulNBits spec defines it.
struct NBitsLayout {
  /// Input features: A's last dimension.
  int64_t k;
  /// Output features: the rows of the stored weight.
  int64_t n;
  /// Width of one quantized weight value, 2, 4 or 8.
  int64_t bits;
  /// Number of consecutive values along K that share a scale and zero point.
  int64_t blockSize;

  /// ceil(K / block_size): the blocks per row of B.
  int64_t getKBlocks() const { return llvm::divideCeilSigned(k, blockSize); }
  /// K including the padding of the last block.
  int64_t getPaddedK() const { return getKBlocks() * blockSize; }
  /// 8 / bits values share a byte of B and of bit-packed zero points.
  int64_t getValuesPerByte() const { return 8 / bits; }
  /// block_size * bits / 8: the bytes per block of B.
  int64_t getBlobSize() const { return blockSize / getValuesPerByte(); }
  /// ceil(k_blocks * bits / 8): the bytes per row of bit-packed zero points.
  int64_t getZeroPointBytesPerRow() const {
    return llvm::divideCeilSigned(getKBlocks(), getValuesPerByte());
  }
};

/// What matchMatMulNBits extracts from a supported MatMulNBits op.
struct MatMulNBitsInfo {
  Value a;
  Value weight;
  Value scales;
  /// Null when the default zero point 2^(bits - 1) applies.
  Value zeroPoints;
  /// Null when there is no bias.
  Value bias;
  Torch::ValueTensorType resultType;
  /// Whether A is quantized dynamically to int8 before the matmul.
  bool quantizeA;
  NBitsLayout layout;
};

} // namespace

/// Returns whether `value` has the shape `sizes`. The MatMulNBits attributes
/// fix the shapes of B, scales, zero points and bias, so a dynamic dimension
/// does not match.
static bool hasShape(Value value, ArrayRef<int64_t> sizes) {
  auto type = cast<Torch::ValueTensorType>(value.getType());
  return type.hasSizes() && type.getSizes() == sizes;
}

/// Returns whether `value` has the per-block shape [rows, columns] or its
/// flattened form [rows * columns]. The spec gives only [rows, columns]; the
/// flattened form is accepted because onnxruntime's HQQ quantizer emits it.
static bool hasBlockShape(Value value, int64_t rows, int64_t columns) {
  return hasShape(value, {rows, columns}) || hasShape(value, {rows * columns});
}

/// Binds and verifies the operands and attributes of a MatMulNBits op. Matching
/// does not create IR.
static FailureOr<MatMulNBitsInfo>
matchMatMulNBits(OpBinder binder, ConversionPatternRewriter &rewriter) {
  Value a, weight, scales, zeroPoints, groupIndex, bias;
  Torch::ValueTensorType resultType;
  int64_t k, n, bits, blockSize, accuracyLevel, weightPrepacked;
  if (binder.getNumOperands() < 3 || binder.getNumOperands() > 6 ||
      binder.tensorOperandAtIndex(a, 0) ||
      binder.tensorOperandAtIndex(weight, 1) ||
      binder.tensorOperandAtIndex(scales, 2) ||
      binder.tensorResultType(resultType) ||
      binder.optionalS64IntegerAttr(k, "K") ||
      binder.optionalS64IntegerAttr(n, "N") ||
      binder.s64IntegerAttr(bits, "bits", 4) ||
      binder.optionalS64IntegerAttr(blockSize, "block_size") ||
      binder.s64IntegerAttr(accuracyLevel, "accuracy_level", 0) ||
      binder.s64IntegerAttr(weightPrepacked, "weight_prepacked", 0)) {
    return rewriter.notifyMatchFailure(
        binder.op, "expected A, B, scales, up to three optional inputs, "
                   "and the K, N and block_size attributes");
  }
  Value *optionalInputs[] = {&zeroPoints, &groupIndex, &bias};
  // Empty ONNX input names become None without shifting later inputs, so bias
  // may be present even when zero_points or g_idx is omitted.
  for (int64_t i = 3; i < binder.getNumOperands(); ++i) {
    if (isa<Torch::NoneType>(binder.op->getOperand(i).getType()))
      continue;
    if (binder.tensorOperandAtIndex(*optionalInputs[i - 3], i))
      return rewriter.notifyMatchFailure(
          binder.op, "expected tensor or None optional inputs");
  }

  if (!llvm::is_contained({2, 4, 8}, bits))
    return rewriter.notifyMatchFailure(binder.op, "bits must be 2, 4 or 8");
  if (blockSize < 16 || !llvm::isPowerOf2_64(blockSize))
    return rewriter.notifyMatchFailure(
        binder.op, "block_size must be a power of two of at least 16");
  if (k <= 0 || n <= 0)
    return rewriter.notifyMatchFailure(binder.op, "K and N must be positive");
  if (accuracyLevel < 0 || accuracyLevel > 4)
    return rewriter.notifyMatchFailure(binder.op,
                                       "accuracy_level must be in [0, 4]");
  if (weightPrepacked != 0)
    return rewriter.notifyMatchFailure(
        binder.op, "unsupported: weight_prepacked selects an "
                   "execution-provider specific layout of B");
  // g_idx is deprecated, and the spec defines no semantics for it.
  if (groupIndex)
    return rewriter.notifyMatchFailure(binder.op, "unsupported: g_idx input");

  NBitsLayout layout{k, n, bits, blockSize};
  auto aType = cast<Torch::ValueTensorType>(a.getType());
  if (!aType.hasDtype() || aType.getSizes().empty() ||
      !isa<Float32Type, Float16Type, BFloat16Type>(aType.getDtype()))
    return rewriter.notifyMatchFailure(
        binder.op, "expected float32, float16 or bfloat16 A");
  Type floatType = aType.getDtype();
  if (aType.getSizes().back() != k)
    return rewriter.notifyMatchFailure(
        binder.op, "expected A's last dimension to be the static K");
  if (!resultType.hasDtype() || resultType.getDtype() != floatType)
    return rewriter.notifyMatchFailure(binder.op,
                                       "expected the result dtype to match A");

  auto weightType = cast<Torch::ValueTensorType>(weight.getType());
  if (!weightType.hasDtype() || !weightType.getDtype().isUnsignedInteger(8) ||
      !hasShape(weight, {n, layout.getKBlocks(), layout.getBlobSize()}))
    return rewriter.notifyMatchFailure(
        binder.op, "expected uint8 B of shape [N, ceil(K / block_size), "
                   "block_size * bits / 8]");
  auto scalesType = cast<Torch::ValueTensorType>(scales.getType());
  if (!scalesType.hasDtype() || scalesType.getDtype() != floatType ||
      !hasBlockShape(scales, n, layout.getKBlocks()))
    return rewriter.notifyMatchFailure(binder.op,
                                       "expected scales of A's dtype and shape "
                                       "[N, ceil(K / block_size)]");
  bool unpackedZeroPoints = false;
  if (zeroPoints) {
    auto zeroPointsType = cast<Torch::ValueTensorType>(zeroPoints.getType());
    bool packed =
        zeroPointsType.hasDtype() &&
        zeroPointsType.getDtype().isUnsignedInteger(8) &&
        hasBlockShape(zeroPoints, n, layout.getZeroPointBytesPerRow());
    unpackedZeroPoints = zeroPointsType.hasDtype() &&
                         zeroPointsType.getDtype() == floatType &&
                         hasBlockShape(zeroPoints, n, layout.getKBlocks());
    if (!packed && !unpackedZeroPoints)
      return rewriter.notifyMatchFailure(
          binder.op, "expected bit-packed uint8 zero points of shape [N, "
                     "ceil(ceil(K / block_size) * bits / 8)] or zero points of "
                     "A's dtype and shape [N, ceil(K / block_size)]");
  }
  if (bias) {
    auto biasType = cast<Torch::ValueTensorType>(bias.getType());
    if (!biasType.hasDtype() || biasType.getDtype() != floatType ||
        !hasShape(bias, {n}))
      return rewriter.notifyMatchFailure(
          binder.op, "expected bias of A's dtype and shape [N]");
  }
  // onnxruntime's CPU kernel quantizes A for accuracy_level 4 only
  // (GetComputeType in matmul_nbits.cc), and its PrePack keeps A in floating
  // point for floating-point zero points, which have no int8 path.
  bool quantizeA = accuracyLevel == 4 && !unpackedZeroPoints;
  return MatMulNBitsInfo{a,    weight,     scales,    zeroPoints,
                         bias, resultType, quantizeA, layout};
}

/// Reshapes a per-block parameter accepted by hasBlockShape to [rows, columns].
static Value reshapeToBlockShape(ConversionPatternRewriter &rewriter,
                                 Location loc, Value value, int64_t rows,
                                 int64_t columns) {
  assert(hasBlockShape(value, rows, columns) &&
         "expected a [rows, columns] or [rows * columns] parameter");
  if (hasShape(value, {rows, columns}))
    return value;
  Type dtype = cast<Torch::ValueTensorType>(value.getType()).getDtype();
  return Torch::AtenReshapeOp::create(
      rewriter, loc,
      rewriter.getType<Torch::ValueTensorType>(ArrayRef<int64_t>{rows, columns},
                                               dtype),
      value, Torch::toIntListConstruct(rewriter, loc, {rows, columns}));
}

/// Unpacks `packed`, whose ui8 elements each hold 8 / bits values of `bits`
/// bits along the last dimension, lowest bits first, into one ui8 element per
/// value. The last dimension grows by 8 / bits:
///   (packed[..., None] >> [0, bits, 2 * bits, ...]) & (2^bits - 1)
static Value unpackLastDimension(ConversionPatternRewriter &rewriter,
                                 Location loc, Value packed, int64_t bits) {
  assert(llvm::is_contained({2, 4, 8}, bits) && "expected 2, 4 or 8 bits");
  // 8-bit values already take one byte each.
  if (bits == 8)
    return packed;
  auto uint8 = rewriter.getIntegerType(8, /*isSigned=*/false);
  int64_t valuesPerByte = 8 / bits;
  SmallVector<int64_t> sizes(
      cast<Torch::ValueTensorType>(packed.getType()).getSizes());

  SmallVector<int64_t> expandedSizes(sizes);
  expandedSizes.push_back(1);
  Value minusOne = Torch::ConstantIntOp::create(rewriter, loc, -1);
  Value expanded = Torch::AtenUnsqueezeOp::create(
      rewriter, loc,
      rewriter.getType<Torch::ValueTensorType>(expandedSizes, uint8), packed,
      minusOne);

  SmallVector<APInt> shiftValues;
  for (int64_t i = 0; i < valuesPerByte; ++i)
    shiftValues.push_back(APInt(8, i * bits));
  Value shifts = Torch::ValueTensorLiteralOp::create(
      rewriter, loc,
      DenseElementsAttr::get(RankedTensorType::get({valuesPerByte}, uint8),
                             shiftValues));
  expandedSizes.back() = valuesPerByte;
  auto valuesType =
      rewriter.getType<Torch::ValueTensorType>(expandedSizes, uint8);
  Value shifted = Torch::AtenBitwiseRightShiftTensorOp::create(
      rewriter, loc, valuesType, expanded, shifts);
  Value mask =
      Torch::ConstantIntOp::create(rewriter, loc, llvm::maxUIntN(bits));
  Value values = Torch::AtenBitwiseAndScalarOp::create(
      rewriter, loc, valuesType, shifted, mask);

  sizes.back() *= valuesPerByte;
  Value minusTwo = Torch::ConstantIntOp::create(rewriter, loc, -2);
  return Torch::AtenFlattenUsingIntsOp::create(
      rewriter, loc, rewriter.getType<Torch::ValueTensorType>(sizes, uint8),
      values, minusTwo, minusOne);
}

/// Returns the dequantized [N, paddedK] weight of MatMulNBits:
///   W[i, j] = (q[i, j] - zero_points[i, j / block_size]) *
///             scales[i, j / block_size]
/// as one dequantize_per_channel_group. Columns from K on dequantize the
/// padding of the last block; they are finite and meet zero padding in A.
/// `weight`, `scales` and `zeroPoints` satisfy the shapes checked by
/// matchMatMulNBits; a null `zeroPoints` selects the default zero point
/// 2^(bits - 1).
static Value createNBitsWeight(ConversionPatternRewriter &rewriter,
                               Location loc, const NBitsLayout &layout,
                               Value weight, Value scales, Value zeroPoints,
                               Type floatType) {
  auto uint8 = rewriter.getIntegerType(8, /*isSigned=*/false);
  int64_t n = layout.n;

  Value quantized = unpackLastDimension(rewriter, loc, weight, layout.bits);
  Value one = Torch::ConstantIntOp::create(rewriter, loc, 1);
  Value two = Torch::ConstantIntOp::create(rewriter, loc, 2);
  quantized = Torch::AtenFlattenUsingIntsOp::create(
      rewriter, loc,
      rewriter.getType<Torch::ValueTensorType>(
          ArrayRef<int64_t>{n, layout.getPaddedK()}, uint8),
      quantized, one, two);

  scales = reshapeToBlockShape(rewriter, loc, scales, n, layout.getKBlocks());

  if (!zeroPoints) {
    int64_t defaultZeroPoint = int64_t(1) << (layout.bits - 1);
    auto zeroPointsType =
        RankedTensorType::get({n, layout.getKBlocks()}, uint8);
    zeroPoints = Torch::ValueTensorLiteralOp::create(
        rewriter, loc,
        DenseElementsAttr::get(zeroPointsType, APInt(8, defaultZeroPoint)));
  } else if (cast<Torch::ValueTensorType>(zeroPoints.getType())
                 .getDtype()
                 .isUnsignedInteger(8)) {
    zeroPoints = reshapeToBlockShape(rewriter, loc, zeroPoints, n,
                                     layout.getZeroPointBytesPerRow());
    zeroPoints = unpackLastDimension(rewriter, loc, zeroPoints, layout.bits);
    // Rows of packed zero points are padded to whole bytes.
    if (layout.getZeroPointBytesPerRow() * layout.getValuesPerByte() !=
        layout.getKBlocks()) {
      Value zero = Torch::ConstantIntOp::create(rewriter, loc, 0);
      Value end =
          Torch::ConstantIntOp::create(rewriter, loc, layout.getKBlocks());
      zeroPoints = Torch::AtenSliceTensorOp::create(
          rewriter, loc,
          rewriter.getType<Torch::ValueTensorType>(
              ArrayRef<int64_t>{n, layout.getKBlocks()}, uint8),
          zeroPoints, one, zero, end, one);
    }
  } else {
    assert(isa<mlir::FloatType>(
               cast<Torch::ValueTensorType>(zeroPoints.getType()).getDtype()) &&
           "expected unpacked floating-point zero points");
    zeroPoints =
        reshapeToBlockShape(rewriter, loc, zeroPoints, n, layout.getKBlocks());
  }

  auto [quantMin, quantMax] = createQuantizationBounds(
      rewriter, loc, rewriter.getIntegerType(layout.bits, /*isSigned=*/false));
  Value storageDtype = Torch::getDtypeIntValueForType(rewriter, loc, uint8);
  Value groupSize =
      Torch::ConstantIntOp::create(rewriter, loc, layout.blockSize);
  Value outDtype = Torch::getDtypeIntValueForType(rewriter, loc, floatType);
  return Torch::QuantizedDecomposedDequantizePerChannelGroupOp::create(
      rewriter, loc,
      rewriter.getType<Torch::ValueTensorType>(
          ArrayRef<int64_t>{n, layout.getPaddedK()}, floatType),
      quantized, scales, zeroPoints, quantMin, quantMax, storageDtype,
      groupSize, outDtype);
}

/// Returns A', the activation that linear multiplies with the dequantized
/// weight: `a` zero padded from K to paddedK, so the padding of B's last block
/// meets zeros. With `quantizeA`, A' is also quantized to int8 and dequantized
/// again, as accuracy_level 4 permits: per block of block_size along K, with
/// the symmetric scale max(|a|) / 127 that choose_qparams_per_token picks. The
/// zero padding leaves the max of the last block unchanged.
static Value createNBitsActivation(ConversionPatternRewriter &rewriter,
                                   Location loc, const NBitsLayout &layout,
                                   Value a, bool quantizeA) {
  auto aType = cast<Torch::ValueTensorType>(a.getType());
  assert(aType.getSizes().back() == layout.k &&
         "expected A's last dimension to be K");
  Type floatType = aType.getDtype();
  SmallVector<int64_t> paddedSizes(aType.getSizes());
  paddedSizes.back() = layout.getPaddedK();
  auto paddedType =
      rewriter.getType<Torch::ValueTensorType>(paddedSizes, floatType);
  if (layout.getPaddedK() != layout.k) {
    Value padding = Torch::toIntListConstruct(
        rewriter, loc, {0, layout.getPaddedK() - layout.k});
    Value zero = Torch::ConstantFloatOp::create(rewriter, loc,
                                                rewriter.getF64FloatAttr(0.0));
    a = Torch::AtenConstantPadNdOp::create(rewriter, loc, paddedType, a,
                                           padding, zero);
  }
  if (!quantizeA)
    return a;

  SmallVector<int64_t> blockedSizes(paddedSizes);
  blockedSizes.back() = layout.getKBlocks();
  blockedSizes.push_back(layout.blockSize);
  Value minusOne = Torch::ConstantIntOp::create(rewriter, loc, -1);
  Value blocked = Torch::AtenUnflattenIntOp::create(
      rewriter, loc,
      rewriter.getType<Torch::ValueTensorType>(blockedSizes, floatType), a,
      minusOne,
      Torch::toIntListConstruct(rewriter, loc,
                                {layout.getKBlocks(), layout.blockSize}));

  auto int8 = rewriter.getIntegerType(8, /*isSigned=*/true);
  SmallVector<int64_t> qparamSizes(blockedSizes);
  qparamSizes.back() = 1;
  // onnxruntime's CPU kernel computes the activation scales in f32, also for
  // f16 A.
  auto scalesType = rewriter.getType<Torch::ValueTensorType>(
      qparamSizes, rewriter.getF32Type());
  auto zeroPointsType = rewriter.getType<Torch::ValueTensorType>(
      qparamSizes, rewriter.getIntegerType(64, /*isSigned=*/true));
  Value storageDtype = Torch::getDtypeIntValueForType(rewriter, loc, int8);
  auto qparams = Torch::QuantizedDecomposedChooseQparamsPerTokenOp::create(
      rewriter, loc, scalesType, zeroPointsType, blocked, storageDtype);
  auto [quantMin, quantMax] = createQuantizationBounds(rewriter, loc, int8);
  Value quantized = Torch::QuantizedDecomposedQuantizePerTokenOp::create(
      rewriter, loc,
      rewriter.getType<Torch::ValueTensorType>(blockedSizes, int8), blocked,
      qparams.getScale(), qparams.getZeroPoint(), quantMin, quantMax,
      storageDtype);
  Value outDtype = Torch::getDtypeIntValueForType(rewriter, loc, floatType);
  Value dequantized = Torch::QuantizedDecomposedDequantizePerTokenOp::create(
      rewriter, loc,
      rewriter.getType<Torch::ValueTensorType>(blockedSizes, floatType),
      quantized, qparams.getScale(), qparams.getZeroPoint(), quantMin, quantMax,
      storageDtype, outDtype);

  Value minusTwo = Torch::ConstantIntOp::create(rewriter, loc, -2);
  return Torch::AtenFlattenUsingIntsOp::create(rewriter, loc, paddedType,
                                               dequantized, minusTwo, minusOne);
}

/// Returns `x * invStdVar * scale` and `invStdVar`, where
/// `invStdVar = rsqrt(mean(x^2) + epsilon)` reduces the dimensions of `x` from
/// the non-negative `axis` on and keeps them with size 1. Both results have the
/// dtype of `x`. `aten.rms_norm` does not return `invStdVar`, so the norm is
/// built from it instead of computing it twice. `epsilon` is a float constant.
static std::pair<Value, Value>
createRMSNormWithInvStdVar(ConversionPatternRewriter &rewriter, Location loc,
                           Value x, Value scale, int64_t axis, Value epsilon) {
  auto xType = cast<Torch::ValueTensorType>(x.getType());
  ArrayRef<int64_t> sizes = xType.getSizes();
  int64_t rank = sizes.size();
  // Squares with a multiplication, because TOSA leaves pow undefined for a
  // negative base.
  Value squared = Torch::AtenMulTensorOp::create(rewriter, loc, xType, x, x);
  Value dimList = Torch::toIntListConstruct(
      rewriter, loc, llvm::to_vector(llvm::seq<int64_t>(axis - rank, 0)));
  Value keepDim = Torch::ConstantBoolOp::create(rewriter, loc, true);
  Value none = Torch::ConstantNoneOp::create(rewriter, loc);
  SmallVector<int64_t> reducedSizes(sizes);
  llvm::fill(llvm::drop_begin(reducedSizes, axis), 1);
  auto reducedType = Torch::ValueTensorType::get(
      rewriter.getContext(), reducedSizes, xType.getOptionalDtype());
  Value meanSquare = Torch::AtenMeanDimOp::create(
      rewriter, loc, reducedType, squared, dimList, keepDim, /*dtype=*/none);
  Value one = Torch::ConstantIntOp::create(rewriter, loc, 1);
  Value meanSquarePlusEpsilon = Torch::AtenAddScalarOp::create(
      rewriter, loc, reducedType, meanSquare, epsilon, one);
  Value invStdVar = Torch::AtenRsqrtOp::create(rewriter, loc, reducedType,
                                               meanSquarePlusEpsilon);
  Value normalized =
      Torch::AtenMulTensorOp::create(rewriter, loc, xType, x, invStdVar);
  if (cast<Torch::ValueTensorType>(scale.getType()).getOptionalDtype() !=
      xType.getOptionalDtype())
    scale = Torch::convertTensorToDtype(rewriter, loc, scale, xType.getDtype());
  Value output =
      Torch::AtenMulTensorOp::create(rewriter, loc, xType, normalized, scale);
  return {output, invStdVar};
}

void mlir::torch::onnx_c::populateComMicrosoftDomain(
    OnnxCustomOpConversionPattern &patterns) {
  patterns.onOp(
      "FastGelu", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Value input, bias;
        Torch::ValueTensorType resultType;
        if (binder.getNumOperands() < 1 || binder.getNumOperands() > 2 ||
            binder.tensorOperandAtIndex(input, 0) ||
            binder.tensorResultType(resultType)) {
          return rewriter.notifyMatchFailure(
              binder.op, "expected one input and an optional bias");
        }

        // Empty ONNX input names are imported as None.
        if (binder.getNumOperands() == 2 &&
            !isa<Torch::NoneType>(binder.op->getOperand(1).getType()) &&
            binder.tensorOperandAtIndex(bias, 1)) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "expected tensor or None bias");
        }
        if (!resultType.hasDtype() ||
            !(resultType.getDtype().isF16() || resultType.getDtype().isBF16() ||
              resultType.getDtype().isF32() || resultType.getDtype().isF64())) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "expected floating-point result");
        }

        Location loc = binder.getLoc();
        Type computeType = resultType;
        if (bias) {
          // Keep the bias addition in f32 as part of FastGelu's opmath; an
          // intermediate f16/bf16 rounding changes the activation's result.
          if (resultType.getDtype().isF16() || resultType.getDtype().isBF16()) {
            auto f32 = rewriter.getF32Type();
            input = Torch::convertTensorToDtype(rewriter, loc, input, f32);
            bias = Torch::convertTensorToDtype(rewriter, loc, bias, f32);
            computeType = resultType.getWithSizesAndDtype(
                resultType.getOptionalSizes(), f32);
          }
          Value one = Torch::ConstantIntOp::create(rewriter, loc, 1);
          input = Torch::AtenAddTensorOp::create(rewriter, loc, computeType,
                                                 input, bias, one);
        }
        // FastGelu is the tanh GELU approximation, with bias added first.
        Value approximate = Torch::ConstantStrOp::create(rewriter, loc, "tanh");
        Value result = Torch::AtenGeluOp::create(rewriter, loc, computeType,
                                                 input, approximate);
        if (computeType != resultType)
          result = Torch::convertTensorToDtype(rewriter, loc, result,
                                               resultType.getDtype());
        rewriter.replaceOp(binder.op, result);
        return success();
      });
  patterns.onOp(
      "QuickGelu", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Value input;
        float alpha;
        Torch::ValueTensorType resultType;
        if (binder.tensorOperand(input) ||
            binder.f32FloatAttr(alpha, "alpha", 1.702f) ||
            binder.tensorResultType(resultType))
          return rewriter.notifyMatchFailure(
              binder.op, "expected one tensor input and a float alpha");
        if (!isa_and_present<Float16Type, BFloat16Type, Float32Type,
                             Float64Type>(resultType.getOptionalDtype()))
          return rewriter.notifyMatchFailure(binder.op,
                                             "expected floating-point result");

        // Computes x * sigmoid(alpha * x), in f32 for f16 and bf16.
        Location loc = binder.getLoc();
        Type computeType = resultType;
        if (isa<Float16Type, BFloat16Type>(resultType.getDtype())) {
          Type f32Type = rewriter.getF32Type();
          input = Torch::convertTensorToDtype(rewriter, loc, input, f32Type);
          computeType = resultType.getWithSizesAndDtype(
              resultType.getOptionalSizes(), f32Type);
        }
        Value cstAlpha = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(alpha));
        Value scaled = Torch::AtenMulScalarOp::create(
            rewriter, loc, computeType, input, cstAlpha);
        Value sigmoid =
            Torch::AtenSigmoidOp::create(rewriter, loc, computeType, scaled);
        Value result = Torch::AtenMulTensorOp::create(
            rewriter, loc, computeType, input, sigmoid);
        if (computeType != resultType)
          result = Torch::convertTensorToDtype(rewriter, loc, result,
                                               resultType.getDtype());
        rewriter.replaceOp(binder.op, result);
        return success();
      });
  patterns.onOp(
      "MatMulIntegerToFloat", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        FailureOr<MatMulIntegerToFloatInfo> info =
            matchMatMulIntegerToFloat(binder, rewriter);
        if (failed(info))
          return failure();
        Location loc = binder.getLoc();
        // All match failures are detected above. These checks are defensive
        // only, since the shared helpers accept every matched input.
        FailureOr<Value> aFloat =
            createMatMulIntegerToFloatDequantize(rewriter, loc, info->a);
        if (failed(aFloat))
          return rewriter.notifyMatchFailure(binder.op,
                                             "failed to dequantize A");
        FailureOr<Value> bFloat =
            createMatMulIntegerToFloatDequantize(rewriter, loc, info->b);
        if (failed(bFloat))
          return rewriter.notifyMatchFailure(binder.op,
                                             "failed to dequantize B");
        // A_f = DQ(A); B_f = DQ(B); Y = matmul(A_f, B_f) [+ bias].
        // The inputs are already quantized and the result is float, so there
        // is no output quantization boundary to create. The matmul accumulates
        // over K, so an f16 result is computed in f32 and rounded once at the
        // end.
        Torch::ValueTensorType resultType = info->resultType;
        Value bias = info->bias;
        Type computeType = resultType;
        if (isa<Float16Type>(resultType.getDtype())) {
          Type f32Type = rewriter.getF32Type();
          if (bias)
            bias = Torch::convertTensorToDtype(rewriter, loc, bias, f32Type);
          computeType = resultType.getWithSizesAndDtype(
              resultType.getOptionalSizes(), f32Type);
        }
        Value result = Torch::AtenMatmulOp::create(rewriter, loc, computeType,
                                                   *aFloat, *bFloat);
        if (bias) {
          Value one = Torch::ConstantIntOp::create(rewriter, loc, 1);
          result = Torch::AtenAddTensorOp::create(rewriter, loc, computeType,
                                                  result, bias, one);
        }
        if (computeType != resultType)
          result = Torch::convertTensorToDtype(rewriter, loc, result,
                                               resultType.getDtype());
        rewriter.replaceOp(binder.op, result);
        return success();
      });
  patterns.onOp("MatMulNBits", 1,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  FailureOr<MatMulNBitsInfo> info =
                      matchMatMulNBits(binder, rewriter);
                  if (failed(info))
                    return failure();
                  Location loc = binder.getLoc();
                  const NBitsLayout &layout = info->layout;
                  Type floatType = info->resultType.getDtype();

                  // Y = linear(A', W, bias) computes A' @ W^T + bias for the
                  // stored weight. Both operands span the padded K.
                  Value weight = createNBitsWeight(rewriter, loc, layout,
                                                   info->weight, info->scales,
                                                   info->zeroPoints, floatType);
                  Value activation = createNBitsActivation(
                      rewriter, loc, layout, info->a, info->quantizeA);
                  Value bias = info->bias;
                  if (!bias)
                    bias = Torch::ConstantNoneOp::create(rewriter, loc);
                  rewriter.replaceOpWithNewOp<Torch::AtenLinearOp>(
                      binder.op, info->resultType, activation, weight, bias);
                  return success();
                });
  patterns.onOp(
      "RotaryEmbedding", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        int64_t interleaved, isPackedBatching, numHeads, rotaryEmbeddingDim;
        float scale;
        Value input, positionIds, cosCache, sinCache;
        if (binder.tensorOperandAtIndex(input, 0) ||
            binder.tensorOperandAtIndex(positionIds, 1) ||
            binder.tensorOperandAtIndex(cosCache, 2) ||
            binder.tensorOperandAtIndex(sinCache, 3) ||
            binder.s64IntegerAttr(interleaved, "interleaved", 0) ||
            binder.s64IntegerAttr(isPackedBatching, "is_packed_batching", 0) ||
            binder.s64IntegerAttr(numHeads, "num_heads", 0) ||
            binder.s64IntegerAttr(rotaryEmbeddingDim, "rotary_embedding_dim",
                                  0) ||
            binder.f32FloatAttr(scale, "scale", 1.0)) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "Failed to get required inputs");
        }

        Torch::ValueTensorType resultType;
        if (binder.tensorResultType(resultType)) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "result type bind failure");
        }

        Value cstInterleaved = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(interleaved));
        Value cstIsPackedBatching = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(isPackedBatching));
        Value cstNumHeads = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(numHeads));
        Value cstRotaryEmbeddingDim = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(rotaryEmbeddingDim));
        Value cstScale = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(scale));

        rewriter.replaceOpWithNewOp<Torch::OnnxVariantRotaryEmbeddingOp>(
            binder.op, resultType, input, positionIds, cosCache, sinCache,
            cstInterleaved, cstIsPackedBatching, cstNumHeads,
            cstRotaryEmbeddingDim, cstScale);
        return success();
      });
  patterns.onOp(
      "SimplifiedLayerNormalization", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Value input, scale;
        Torch::ValueTensorType outputType;
        float epsilon;
        int64_t axis, stashType;
        if (binder.tensorOperandAtIndex(input, 0) ||
            binder.tensorOperandAtIndex(scale, 1) ||
            binder.tensorResultTypeAtIndex(outputType, 0) ||
            binder.f32FloatAttr(epsilon, "epsilon", 1e-5f) ||
            binder.s64IntegerAttr(axis, "axis", -1) ||
            binder.s64IntegerAttr(stashType, "stash_type", 1))
          return rewriter.notifyMatchFailure(
              binder.op, "failed to bind inputs, attributes or the output");

        // An unused inv_std_var output is a !torch.none result.
        unsigned numResults = binder.op->getNumResults();
        if (numResults > 2)
          return rewriter.notifyMatchFailure(binder.op,
                                             "expected at most two results");
        bool hasInvStdVar =
            numResults == 2 &&
            !isa<Torch::NoneType>(binder.op->getResult(1).getType());
        Torch::ValueTensorType invStdVarType;
        if (hasInvStdVar && binder.tensorResultTypeAtIndex(invStdVarType, 1))
          return rewriter.notifyMatchFailure(
              binder.op,
              "expected inv_std_var to be a tensor with sizes or none");
        if (!outputType.hasDtype() ||
            (hasInvStdVar && !invStdVarType.hasDtype()))
          return rewriter.notifyMatchFailure(binder.op,
                                             "expected results with a dtype");

        std::optional<int64_t> stashTorchDtype =
            onnxDtypeIntToTorchDtypeInt(stashType);
        if (!stashTorchDtype)
          return rewriter.notifyMatchFailure(binder.op,
                                             "unsupported stash_type");
        FailureOr<Type> stashDtype = Torch::getTypeForScalarType(
            binder.op->getContext(),
            static_cast<torch_upstream::ScalarType>(*stashTorchDtype));
        if (failed(stashDtype))
          return rewriter.notifyMatchFailure(binder.op,
                                             "unsupported stash_type");

        auto inputType = cast<Torch::ValueTensorType>(input.getType());
        if (!inputType.hasDtype())
          return rewriter.notifyMatchFailure(binder.op,
                                             "expected an input with a dtype");
        ArrayRef<int64_t> inputSizes = inputType.getSizes();
        int64_t inputRank = inputSizes.size();
        axis = Torch::toPositiveDim(axis, inputRank);
        if (!Torch::isValidDim(axis, inputRank))
          return rewriter.notifyMatchFailure(
              binder.op, "expected axis within the input rank");

        // ORT requires a scale that broadcasts to the input.
        auto scaleType = cast<Torch::ValueTensorType>(scale.getType());
        SmallVector<int64_t> llvmInputSizes =
            Torch::makeShapeLLVMCompatible(inputSizes);
        SmallVector<int64_t> broadcastSizes;
        if (!OpTrait::util::getBroadcastedShape(
                llvmInputSizes,
                Torch::makeShapeLLVMCompatible(scaleType.getSizes()),
                broadcastSizes) ||
            failed(verifyCompatibleShape(broadcastSizes, llvmInputSizes)))
          return rewriter.notifyMatchFailure(
              binder.op, "expected a scale that broadcasts to the input");

        // Declared result shapes may be less static than the computed ones,
        // but must not contradict them.
        SmallVector<int64_t> reducedSizes(inputSizes);
        llvm::fill(llvm::drop_begin(reducedSizes, axis), 1);
        if (failed(verifyCompatibleShape(
                Torch::makeShapeLLVMCompatible(outputType.getSizes()),
                llvmInputSizes)) ||
            (hasInvStdVar &&
             failed(verifyCompatibleShape(
                 Torch::makeShapeLLVMCompatible(invStdVarType.getSizes()),
                 Torch::makeShapeLLVMCompatible(reducedSizes)))))
          return rewriter.notifyMatchFailure(
              binder.op, "expected result shapes compatible with the input");

        // Upcasts to stash_type for numerical stability.
        Location loc = binder.getLoc();
        if (inputType.getDtype() != *stashDtype)
          input =
              Torch::convertTensorToDtype(rewriter, loc, input, *stashDtype);

        Value cstEpsilon = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(epsilon));
        ArrayRef<int64_t> normalizedSizes = inputSizes.drop_front(axis);
        Value output, invStdVar;
        // The aten.rms_norm decomposition needs a scale of exactly the static
        // normalized shape, which a dynamic or broadcast dimension breaks.
        if (hasInvStdVar || !scaleType.areAllSizesKnown() ||
            scaleType.getSizes() != normalizedSizes) {
          std::tie(output, invStdVar) = createRMSNormWithInvStdVar(
              rewriter, loc, input, scale, axis, cstEpsilon);
        } else {
          Value normalizedShape =
              Torch::toIntListConstruct(rewriter, loc, normalizedSizes);
          output = Torch::AtenRmsNormOp::create(rewriter, loc, input.getType(),
                                                input, normalizedShape, scale,
                                                cstEpsilon);
        }
        Type outputDtype = outputType.getDtype();
        if (outputDtype != *stashDtype)
          output =
              Torch::convertTensorToDtype(rewriter, loc, output, outputDtype);
        if (output.getType() != outputType)
          output = Torch::TensorStaticInfoCastOp::create(rewriter, loc,
                                                         outputType, output);

        SmallVector<Value> results = {output};
        if (hasInvStdVar) {
          Type invStdVarDtype = invStdVarType.getDtype();
          if (invStdVarDtype != *stashDtype)
            invStdVar = Torch::convertTensorToDtype(rewriter, loc, invStdVar,
                                                    invStdVarDtype);
          if (invStdVar.getType() != invStdVarType)
            invStdVar = Torch::TensorStaticInfoCastOp::create(
                rewriter, loc, invStdVarType, invStdVar);
          results.push_back(invStdVar);
        } else if (numResults == 2) {
          results.push_back(Torch::ConstantNoneOp::create(rewriter, loc));
        }
        rewriter.replaceOp(binder.op, results);
        return success();
      });
  patterns.onOp(
      "SkipSimplifiedLayerNormalization", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();

        Value input, skip, gamma;
        float epsilon;
        int64_t stashType;
        if (binder.tensorOperandAtIndex(input, 0) ||
            binder.tensorOperandAtIndex(skip, 1) ||
            binder.tensorOperandAtIndex(gamma, 2) ||
            binder.f32FloatAttr(epsilon, "epsilon", 1e-5f) ||
            binder.s64IntegerAttr(stashType, "stash_type", 1))
          return rewriter.notifyMatchFailure(binder.op,
                                             "Failed to bind inputs/attrs");

        // Gather result types directly from the op rather than via
        // binder.tensorResultTypes: unused optional outputs are imported as
        // !torch.none typed results, which tensorResultTypes rejects. We must
        // accept and preserve those none-typed slots so they can be emitted as
        // torch.constant.none below.
        SmallVector<Type> resultTypes(binder.op->getResultTypes());

        // ORT's SkipSimplifiedLayerNormalization defines up to 4 outputs, in
        // order: output, mean, inv_std_var, input_skip_bias_sum. Unused
        // (optional) outputs are imported as !torch.none typed results and are
        // handled below by emitting a torch.constant.none in that slot.
        if (resultTypes.size() > 4)
          return rewriter.notifyMatchFailure(binder.op,
                                             "unsupported number of results");

        // Optional bias (index 3)
        Value bias;
        bool hasBias = !binder.tensorOperandAtIndex(bias, 3);

        // Convert stash_type to torch dtype
        std::optional<int64_t> stashTypeIntTorch =
            onnxDtypeIntToTorchDtypeInt(stashType);
        if (!stashTypeIntTorch.has_value())
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented support for the given stash_type");
        FailureOr<Type> stashDtype = Torch::getTypeForScalarType(
            binder.op->getContext(),
            (torch_upstream::ScalarType)stashTypeIntTorch.value());
        if (failed(stashDtype))
          return failure();

        // Get input type to determine shapes and dtype
        Torch::ValueTensorType inputType =
            cast<Torch::ValueTensorType>(input.getType());
        if (!inputType.hasDtype() || !inputType.hasSizes())
          return rewriter.notifyMatchFailure(
              binder.op, "input should have dtype and sizes");

        // Get tensor rank to compute last dimension
        std::optional<unsigned> maybeRank = Torch::getTensorRank(input);
        if (!maybeRank || *maybeRank == 0)
          return rewriter.notifyMatchFailure(binder.op,
                                             "unranked or scalar input tensor");
        unsigned inputRank = *maybeRank;

        Value cstOne = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(1.0));
        Value cstEpsilon = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(epsilon));

        // Upcast inputs to stash_type for numerical stability
        Type origDtype = inputType.getOptionalDtype();
        if (*stashDtype != origDtype) {
          input =
              Torch::convertTensorToDtype(rewriter, loc, input, *stashDtype);
          skip = Torch::convertTensorToDtype(rewriter, loc, skip, *stashDtype);
          if (hasBias)
            bias =
                Torch::convertTensorToDtype(rewriter, loc, bias, *stashDtype);
        }

        // Step 1: Compute s = input + skip + bias (if present)
        Value s = Torch::AtenAddTensorOp::create(rewriter, loc, input.getType(),
                                                 input, skip, cstOne);

        if (hasBias) {
          s = Torch::AtenAddTensorOp::create(rewriter, loc, input.getType(), s,
                                             bias, cstOne);
        }

        // Keep a stash-dtype copy of the residual sum. `s` itself is cast back
        // to origDtype below so that it can be returned as
        // input_skip_bias_sum; sStash is used for all normalization math.
        Value sStash = s;

        // inv_std_var (result 2) is only computed when the model requests it
        // with a concrete tensor type; unused outputs are !torch.none.
        bool wantInvStd =
            resultTypes.size() > 2 && !isa<Torch::NoneType>(resultTypes[2]);

        Value output;
        Value invStdStash;
        if (wantInvStd) {
          std::tie(output, invStdStash) = createRMSNormWithInvStdVar(
              rewriter, loc, sStash, gamma, inputRank - 1, cstEpsilon);
        } else {
          // Build normalized_shape for last dimension: [inputShape[-1]]
          auto castInput = cast<Torch::ValueTensorType>(input.getType());
          ArrayRef<int64_t> inputShape = castInput.getSizes();
          Value cstLastDimSize = Torch::ConstantIntOp::create(
              rewriter, loc,
              rewriter.getI64IntegerAttr(inputShape[inputRank - 1]));
          Value normalizedShape = Torch::PrimListConstructOp::create(
              rewriter, loc,
              Torch::ListType::get(
                  Torch::IntType::get(binder.op->getContext())),
              SmallVector<Value>{cstLastDimSize});

          // Emit aten.rms_norm (in stash dtype if upcasted)
          output =
              Torch::AtenRmsNormOp::create(rewriter, loc, input.getType(), s,
                                           normalizedShape, gamma, cstEpsilon);
        }

        // Cast results back to original dtype if upcasted
        if (*stashDtype != origDtype) {
          output =
              Torch::convertTensorToDtype(rewriter, loc, output, origDtype);
          s = Torch::convertTensorToDtype(rewriter, loc, s, origDtype);
        }

        // Emit the results positionally following the ORT output ordering:
        //   0: output
        //   1: mean
        //   2: inv_std_var
        //   3: input_skip_bias_sum
        // Any output that the model does not consume is imported as a
        // !torch.none typed result; for those we emit a torch.constant.none in
        // that slot and skip computing the corresponding value.
        auto isNoneResult = [](Type t) { return isa<Torch::NoneType>(t); };
        Value cstNone;
        auto getNone = [&]() -> Value {
          if (!cstNone)
            cstNone = Torch::ConstantNoneOp::create(rewriter, loc);
          return cstNone;
        };

        SmallVector<Value> results;
        results.reserve(resultTypes.size());

        // Result 0: output (always present).
        results.push_back(output);

        // Result 1: mean. The simplified (RMS) variant does not subtract a
        // mean, so this output is vestigial. When requested with a concrete
        // tensor type, materialize a zeros tensor of the expected shape/dtype.
        if (resultTypes.size() > 1) {
          if (isNoneResult(resultTypes[1])) {
            results.push_back(getNone());
          } else {
            auto meanType = cast<Torch::ValueTensorType>(resultTypes[1]);
            Value dtypeInt = Torch::ConstantIntOp::create(
                rewriter, loc,
                rewriter.getI64IntegerAttr(static_cast<int64_t>(
                    Torch::getScalarTypeForType(meanType.getDtype()))));
            // Build a zeros tensor with the reduced shape. Use aten.zeros with
            // the sizes taken from the requested result type. Dynamic dims
            // (kUnknownSize) cannot be baked into a constant, so resolve them
            // at runtime from the already-materialized residual sum (sStash),
            // whose leading dims match the mean output's dims by index.
            SmallVector<Value> meanShapeValues;
            ArrayRef<int64_t> meanShape = meanType.getSizes();
            for (auto [idx, dim] : llvm::enumerate(meanShape)) {
              Value dimSize;
              if (dim == Torch::kUnknownSize) {
                Value dimIndex = Torch::ConstantIntOp::create(
                    rewriter, loc, rewriter.getI64IntegerAttr(idx));
                dimSize = Torch::AtenSizeIntOp::create(rewriter, loc, sStash,
                                                       dimIndex);
              } else {
                dimSize = Torch::ConstantIntOp::create(
                    rewriter, loc, rewriter.getI64IntegerAttr(dim));
              }
              meanShapeValues.push_back(dimSize);
            }

            Value zerosSizeList = Torch::PrimListConstructOp::create(
                rewriter, loc,
                Torch::ListType::get(
                    Torch::IntType::get(binder.op->getContext())),
                meanShapeValues);
            Value cstNoneForZeros = getNone();
            Value mean = Torch::AtenZerosOp::create(
                rewriter, loc, meanType, zerosSizeList, dtypeInt,
                /*layout=*/cstNoneForZeros, /*device=*/cstNoneForZeros,
                /*pin_memory=*/cstNoneForZeros);
            results.push_back(mean);
          }
        }

        // Result 2: inv_std_var, computed above together with the output.
        if (resultTypes.size() > 2) {
          if (!wantInvStd) {
            results.push_back(getNone());
          } else {
            auto invStdType = cast<Torch::ValueTensorType>(resultTypes[2]);
            Value invStd = invStdStash;
            if (invStdType.getOptionalDtype() != *stashDtype)
              invStd = Torch::convertTensorToDtype(
                  rewriter, loc, invStd, invStdType.getOptionalDtype());
            results.push_back(invStd);
          }
        }

        // Result 3: input_skip_bias_sum = input + skip + bias.
        if (resultTypes.size() > 3) {
          if (isNoneResult(resultTypes[3])) {
            results.push_back(getNone());
          } else {
            results.push_back(s);
          }
        }

        rewriter.replaceOp(binder.op, results);
        return success();
      });

  patterns.onOp(
      "GroupQueryAttention", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        SmallVector<Value> operands;
        SmallVector<Type> resultTypes;
        int64_t doRotary, kvNumHeads, localWindowSize, numHeads,
            rotaryInterleaved, smoothSoftmax, causal;
        std::string kQuantType, vQuantType;
        float scale, softcap;
        if (binder.tensorOperandsList(operands))
          return rewriter.notifyMatchFailure(binder.op,
                                             "operands bind failure");

        if (binder.tensorResultTypes(resultTypes))
          return rewriter.notifyMatchFailure(binder.op,
                                             "result types bind failure");

        if (resultTypes.size() != 3)
          return rewriter.notifyMatchFailure(binder.op,
                                             "expected 3 result types");

        if (binder.s64IntegerAttr(doRotary, "do_rotary") ||
            binder.s64IntegerAttr(kvNumHeads, "kv_num_heads") ||
            binder.s64IntegerAttr(localWindowSize, "local_window_size", -1) ||
            binder.s64IntegerAttr(numHeads, "num_heads") ||
            binder.s64IntegerAttr(rotaryInterleaved, "rotary_interleaved") ||
            binder.f32FloatAttr(scale, "scale") ||
            binder.s64IntegerAttr(smoothSoftmax, "smooth_softmax") ||
            binder.f32FloatAttr(softcap, "softcap") ||
            binder.s64IntegerAttr(causal, "causal", 1) ||
            binder.customOpNameStringAttr(kQuantType, "k_quant_type", "NONE") ||
            binder.customOpNameStringAttr(vQuantType, "v_quant_type", "NONE"))
          return rewriter.notifyMatchFailure(binder.op,
                                             "op attributes bind failure");

        // The lowering always builds a causal mask over a floating-point KV
        // cache, which is what onnxruntime does with its default attributes.
        if (causal != 1)
          return rewriter.notifyMatchFailure(
              binder.op, "Unimplemented: only causal attention (causal = 1) "
                         "is supported");
        if (kQuantType != "NONE" || vQuantType != "NONE")
          return rewriter.notifyMatchFailure(
              binder.op, "Unimplemented: quantized KV cache (k_quant_type / "
                         "v_quant_type) is not supported");

        // This lowering supports two input formats:
        // 1. Separate Q, K, V inputs (9 operands with rotary, 7 without):
        //    query, key, value, past_key, past_value, seqlens_k, total_seq_len,
        //    [cos_cache, sin_cache]
        // 2. Packed QKV input using the ONNX positional layout, where key
        //    and value are omitted (imported as torch.constant.none):
        //    packed_qkv, none, none, past_key, past_value, seqlens_k,
        //    total_seq_len, [cos_cache, sin_cache]
        //    This matches onnxruntime, which detects packed QKV by checking
        //    whether the key input is absent.
        // Operands beyond the expected count (e.g. position_ids,
        // attention_bias, head_sink in newer onnxruntime versions, or empty
        // trailing inputs from exporters) are accepted only when they are
        // absent (torch.constant.none). Non-empty extra inputs are not
        // supported by this lowering and make the match fail.
        auto isNone = [](Value v) { return isa<Torch::NoneType>(v.getType()); };
        int numOperands = operands.size();
        int expectedNumOperands = doRotary ? 9 : 7;
        if (numOperands < expectedNumOperands)
          return rewriter.notifyMatchFailure(
              binder.op, "Expected at least " +
                             std::to_string(expectedNumOperands) +
                             " operands (query, key, value, past_key, "
                             "past_value, seqlens_k, total_sequence_length" +
                             (doRotary ? ", cos_cache, sin_cache)" : ")"));
        for (int idx = expectedNumOperands; idx < numOperands; ++idx)
          if (!isNone(operands[idx]))
            return rewriter.notifyMatchFailure(
                binder.op, "Unsupported non-empty optional input at operand "
                           "index " +
                               std::to_string(idx));
        // Fixed ONNX input positions, shared by both input formats.
        constexpr int queryIdx = 0;
        constexpr int keyIdx = 1;
        constexpr int valueIdx = 2;
        constexpr int pastKeyIdx = 3;
        constexpr int pastValueIdx = 4;
        constexpr int seqlensKIdx = 5;
        // index 6 (total_sequence_length) is unused
        constexpr int cosCacheIdx = 7;
        constexpr int sinCacheIdx = 8;

        bool keyIsNone = isNone(operands[keyIdx]);
        bool valueIsNone = isNone(operands[valueIdx]);
        if (keyIsNone != valueIsNone)
          return rewriter.notifyMatchFailure(
              binder.op, "Expected key and value to be both present or "
                         "both absent");
        bool isPackedQKV = keyIsNone;

        // Bind the required inputs; this fails the match if any of them is
        // absent.
        Value query, key, value, pastKey, pastValue, seqlensK;
        Value cosCache, sinCache;
        if (binder.tensorOperandAtIndex(query, queryIdx) ||
            binder.tensorOperandAtIndex(pastKey, pastKeyIdx) ||
            binder.tensorOperandAtIndex(pastValue, pastValueIdx) ||
            binder.tensorOperandAtIndex(seqlensK, seqlensKIdx))
          return rewriter.notifyMatchFailure(
              binder.op, "Expected query, past_key, past_value and seqlens_k "
                         "to be present");
        if (doRotary && (binder.tensorOperandAtIndex(cosCache, cosCacheIdx) ||
                         binder.tensorOperandAtIndex(sinCache, sinCacheIdx)))
          return rewriter.notifyMatchFailure(
              binder.op,
              "Expected cos_cache and sin_cache when do_rotary is enabled");

        if (kvNumHeads == 0)
          return rewriter.notifyMatchFailure(
              binder.op,
              "kv_num_heads is a required attribute and should be non-zero");

        if (localWindowSize != -1)
          return rewriter.notifyMatchFailure(
              binder.op,
              "Unimplemented: local_window_size attribute is not supported, "
              "hence it should have default value equal to -1");

        if (numHeads == 0)
          return rewriter.notifyMatchFailure(
              binder.op,
              "num_heads is a required attribute and should be non-zero");

        if (smoothSoftmax > 0)
          return rewriter.notifyMatchFailure(
              binder.op,
              "Unimplemented: smooth_softmax attribute is not supported, hence "
              "it should have a value <= 0 (disabled)");

        if (softcap != 0.0f)
          return rewriter.notifyMatchFailure(
              binder.op, "Unimplemented: softcap attribute is not supported, "
                         "hence it should have default value equal to 0.0");

        Location loc = binder.getLoc();
        MLIRContext *context = binder.op->getContext();

        if (isPackedQKV) {
          // Packed QKV mode: first operand contains Q, K, V concatenated
          Value packedQKV = query;

          // Split packed QKV into separate Q, K, V tensors
          // packed_qkv shape: [batch, seq, q_hidden + k_hidden + v_hidden]
          // where q_hidden = num_heads * head_size
          //       k_hidden = kv_num_heads * head_size
          //       v_hidden = kv_num_heads * head_size
          Torch::ValueTensorType packedType =
              cast<Torch::ValueTensorType>(packedQKV.getType());
          if (!packedType.hasSizes() || packedType.getSizes().size() != 3)
            return rewriter.notifyMatchFailure(
                binder.op, "Expected packed QKV input to have 3 dimensions");

          SmallVector<int64_t> packedDims{packedType.getSizes()};
          int64_t batchSize = packedDims[0];        // may be dynamic
          int64_t sequenceLength = packedDims[1];   // may be dynamic
          int64_t packedHiddenSize = packedDims[2]; // must be static

          if (packedHiddenSize == Torch::kUnknownSize)
            return rewriter.notifyMatchFailure(
                binder.op,
                "Expected packed QKV hidden dimension (dim 2) to be static");

          // Calculate head_size from past_key shape: [batch, kv_num_heads,
          // past_seq, head_size]
          Torch::ValueTensorType pastKeyType =
              cast<Torch::ValueTensorType>(pastKey.getType());
          if (!(pastKeyType.hasSizes() && pastKeyType.getSizes().size() == 4))
            return rewriter.notifyMatchFailure(
                binder.op, "Expected past_key to have 4 dimensions");

          int64_t headSize = pastKeyType.getSizes()[3];
          if (headSize == Torch::kUnknownSize)
            return rewriter.notifyMatchFailure(
                binder.op, "Expected past_key head_size (dim 3) to be static");

          int64_t qHiddenSize = numHeads * headSize;
          int64_t kvHiddenSize = kvNumHeads * headSize;

          // Validate packed hidden size
          if (packedHiddenSize != qHiddenSize + 2 * kvHiddenSize)
            return rewriter.notifyMatchFailure(
                binder.op, "Packed QKV hidden size mismatch: expected " +
                               std::to_string(qHiddenSize + 2 * kvHiddenSize) +
                               " but got " + std::to_string(packedHiddenSize));

          Value cstOne = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(1));
          Value cstTwo = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(2));
          Value cstZero = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(0));
          Value cstQHidden = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(qHiddenSize));
          Value cstQPlusKVHidden = Torch::ConstantIntOp::create(
              rewriter, loc,
              rewriter.getI64IntegerAttr(qHiddenSize + kvHiddenSize));
          Value cstPackedHidden = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(packedHiddenSize));

          // Slice Q: packed_qkv[:, :, 0:q_hidden]
          // batch and seq dimensions may be dynamic
          SmallVector<int64_t> querySizes{batchSize, sequenceLength,
                                          qHiddenSize};
          Torch::ValueTensorType queryType = Torch::ValueTensorType::get(
              context, querySizes, packedType.getOptionalDtype());
          query = Torch::AtenSliceTensorOp::create(
              rewriter, loc, queryType, packedQKV,
              /*dim=*/cstTwo, /*start=*/cstZero, /*end=*/cstQHidden,
              /*step=*/cstOne);

          // Slice K: packed_qkv[:, :, q_hidden:q_hidden+kv_hidden]
          SmallVector<int64_t> kvSizes{batchSize, sequenceLength, kvHiddenSize};
          Torch::ValueTensorType keyType = Torch::ValueTensorType::get(
              context, kvSizes, packedType.getOptionalDtype());
          key = Torch::AtenSliceTensorOp::create(rewriter, loc, keyType,
                                                 packedQKV,
                                                 /*dim=*/cstTwo,
                                                 /*start=*/cstQHidden,
                                                 /*end=*/cstQPlusKVHidden,
                                                 /*step=*/cstOne);

          // Slice V: packed_qkv[:, :, q_hidden+kv_hidden:]
          Torch::ValueTensorType valueType = Torch::ValueTensorType::get(
              context, kvSizes, packedType.getOptionalDtype());
          value = Torch::AtenSliceTensorOp::create(
              rewriter, loc, valueType, packedQKV,
              /*dim=*/cstTwo, /*start=*/cstQPlusKVHidden,
              /*end=*/cstPackedHidden,
              /*step=*/cstOne);
        } else {
          // Separate Q, K, V mode
          key = operands[keyIdx];
          value = operands[valueIdx];
        }

        Torch::ValueTensorType queryType =
            cast<Torch::ValueTensorType>(query.getType());
        if (!queryType.hasSizes() || queryType.getSizes().size() != 3)
          return rewriter.notifyMatchFailure(
              binder.op, "Expected `query` input to have 3 dimensions");

        SmallVector<int64_t> queryDims{queryType.getSizes()};
        int64_t batchSize = queryDims[0];
        int64_t sequenceLength = queryDims[1];
        int64_t hiddenSize = queryDims[2];
        if (hiddenSize == Torch::kUnknownSize)
          return rewriter.notifyMatchFailure(
              binder.op,
              "Expected `query` hidden dimension (dim 2) to be static");
        int64_t headSize = hiddenSize / numHeads;

        // For dynamic dimensions, use aten.size.int to get runtime values
        Value cstZeroDim = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(0));
        Value cstBatchSize =
            rewriter.createOrFold<Torch::AtenSizeIntOp>(loc, query, cstZeroDim);
        Value cstOneDim = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(1));
        Value cstSequenceLength =
            rewriter.createOrFold<Torch::AtenSizeIntOp>(loc, query, cstOneDim);

        Value cstHeadSize = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(headSize));
        Value cstNumHeads = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(numHeads));
        Value cstKVNumHeads = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(kvNumHeads));

        Value cstNone = Torch::ConstantNoneOp::create(rewriter, loc);
        Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
        Value cstIntZero = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(0));
        Value cstIntOne = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(1));
        Value cstDim1 = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(1));
        Value cstDim2 = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(2));
        Value cstInt64Dtype = Torch::ConstantIntOp::create(
            rewriter, loc,
            rewriter.getI64IntegerAttr((int)torch_upstream::ScalarType::Long));

        Type intListType = Torch::ListType::get(Torch::IntType::get(context));

        // Convert seqlens_k to int64 unconditionally (may be si32 from ONNX).
        Torch::ValueTensorType seqLensKType =
            cast<Torch::ValueTensorType>(seqlensK.getType());
        if (seqLensKType.getOptionalDtype() &&
            seqLensKType.getOptionalDtype().isInteger(32)) {
          seqlensK = Torch::AtenToDtypeOp::create(
              rewriter, loc,
              seqLensKType.getWithSizesAndDtype(
                  seqLensKType.getOptionalSizes(),
                  rewriter.getIntegerType(/*width=*/64, /*isSigned=*/true)),
              seqlensK, cstInt64Dtype, /*non_blocking=*/cstFalse,
              /*copy=*/cstFalse, /*memory_format=*/cstNone);
        }

        // Reshape Q/K/V from [batch, seq, hidden] to [batch, heads, seq,
        // head_size]. This requires:
        // 1. Reshape to [batch, seq, heads, head_size]
        // 2. Transpose dims 1 and 2 to get [batch, heads, seq, head_size]
        // A direct reshape would incorrectly interleave heads and sequence
        // positions.

        // Unflatten query: [batch, seq, hidden] -> [batch, seq, num_heads,
        // head_size]
        SmallVector<int64_t> queryIntermediateSizesInt{
            batchSize, sequenceLength, numHeads, headSize};
        Value unflattenSizesList = Torch::PrimListConstructOp::create(
            rewriter, loc, intListType,
            llvm::SmallVector<Value>{cstNumHeads, cstHeadSize});
        Value qIntermediate = Torch::AtenUnflattenIntOp::create(
            rewriter, loc,
            queryType.getWithSizesAndDtype(queryIntermediateSizesInt,
                                           queryType.getOptionalDtype()),
            query, /*dim=*/cstDim2, unflattenSizesList);

        // Transpose query: [batch, seq, num_heads, head_size] -> [batch,
        // num_heads, seq, head_size]
        SmallVector<int64_t> queryFinalSizesInt{batchSize, numHeads,
                                                sequenceLength, headSize};
        Value qInput = Torch::AtenTransposeIntOp::create(
            rewriter, loc,
            queryType.getWithSizesAndDtype(queryFinalSizesInt,
                                           queryType.getOptionalDtype()),
            qIntermediate, cstDim1, cstDim2);

        // Unflatten key: [batch, seq, kv_hidden] -> [batch, seq, kv_num_heads,
        // head_size]
        SmallVector<int64_t> kvIntermediateSizesInt{batchSize, sequenceLength,
                                                    kvNumHeads, headSize};
        Value kvUnflattenSizesList = Torch::PrimListConstructOp::create(
            rewriter, loc, intListType,
            llvm::SmallVector<Value>{cstKVNumHeads, cstHeadSize});
        Torch::ValueTensorType keyType =
            cast<Torch::ValueTensorType>(key.getType());
        Value kIntermediate = Torch::AtenUnflattenIntOp::create(
            rewriter, loc,
            keyType.getWithSizesAndDtype(kvIntermediateSizesInt,
                                         keyType.getOptionalDtype()),
            key, /*dim=*/cstDim2, kvUnflattenSizesList);

        // Transpose key: [batch, seq, kv_num_heads, head_size] -> [batch,
        // kv_num_heads, seq, head_size]
        SmallVector<int64_t> kvFinalSizesInt{batchSize, kvNumHeads,
                                             sequenceLength, headSize};
        Value kInput = Torch::AtenTransposeIntOp::create(
            rewriter, loc,
            keyType.getWithSizesAndDtype(kvFinalSizesInt,
                                         keyType.getOptionalDtype()),
            kIntermediate, cstDim1, cstDim2);

        // Unflatten value: [batch, seq, kv_hidden] -> [batch, seq,
        // kv_num_heads, head_size]
        Torch::ValueTensorType valueType =
            cast<Torch::ValueTensorType>(value.getType());
        Value vIntermediate = Torch::AtenUnflattenIntOp::create(
            rewriter, loc,
            valueType.getWithSizesAndDtype(kvIntermediateSizesInt,
                                           valueType.getOptionalDtype()),
            value, /*dim=*/cstDim2, kvUnflattenSizesList);

        // Transpose value: [batch, seq, kv_num_heads, head_size] -> [batch,
        // kv_num_heads, seq, head_size]
        Value vInput = Torch::AtenTransposeIntOp::create(
            rewriter, loc,
            valueType.getWithSizesAndDtype(kvFinalSizesInt,
                                           valueType.getOptionalDtype()),
            vIntermediate, cstDim1, cstDim2);

        Value qRotary = qInput, kRotary = kInput;
        if (doRotary) {

          // Generating position_ids for rotary_embedding:
          //   total_seqlens = seqlens_k + 1
          //   past_seqlens = total_seqlens - sequence_length
          //   pos_ids = torch.arange(sequence_length).repeat(batch_size, 1)
          //   pos_ids = pos_ids + past_seqlens.view(-1, 1)
          //
          // This works for all cases:
          // - Pure prefill: past_seqlens = 0, positions = [0, 1, ..., seq-1]
          // - Single decode: past_seqlens = past_len, positions = [past_len]
          // - Multi-token with past: positions = [past_len, ...,
          // past_len+seq-1]
          SmallVector<int64_t> positionIdsSizeInt{batchSize, sequenceLength};
          Torch::ValueTensorType positionIdsType = Torch::ValueTensorType::get(
              context, positionIdsSizeInt,
              IntegerType::get(context, 64, IntegerType::Signed));

          Value cstInterleaved = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(rotaryInterleaved));
          Value cstFloatOne = Torch::ConstantFloatOp::create(
              rewriter, loc, rewriter.getType<Torch::FloatType>(),
              rewriter.getF64FloatAttr(1.0));

          // total_seqlens = seqlens_k + 1 (per ONNX spec, seqlens_k = total -
          // 1)
          Value totalSeqLens = Torch::AtenAddScalarOp::create(
              rewriter, loc, seqlensK.getType(), /*self=*/seqlensK,
              /*other=*/cstIntOne,
              /*alpha=*/cstIntOne);

          // past_seqlens = total_seqlens - sequence_length
          Value pastSeqLens = Torch::AtenSubScalarOp::create(
              rewriter, loc, totalSeqLens.getType(), /*self=*/totalSeqLens,
              /*other=*/cstSequenceLength, /*alpha=*/cstIntOne);

          // Create position IDs: arange(seq_len).repeat(batch, 1) +
          // past_seqlens
          Torch::ValueTensorType initPosIdsType = Torch::ValueTensorType::get(
              context, {sequenceLength},
              IntegerType::get(context, 64, IntegerType::Signed));
          Value initPosIds = Torch::AtenArangeOp::create(
              rewriter, loc, initPosIdsType, cstSequenceLength, cstInt64Dtype,
              /*layout=*/cstNone,
              /*device=*/cstNone, /*pin_memory=*/cstNone);
          Value repeatValuesList = Torch::PrimListConstructOp::create(
              rewriter, loc, intListType,
              llvm::SmallVector<Value>{cstBatchSize, cstIntOne});
          Value positionIds = Torch::AtenRepeatOp::create(
              rewriter, loc, positionIdsType, initPosIds,
              /*repeats=*/repeatValuesList);

          // Unsqueeze past_seqlens: [batch] -> [batch, 1] for broadcasting
          Torch::ValueTensorType seqLensViewType = Torch::ValueTensorType::get(
              context, llvm::SmallVector<int64_t>{batchSize, 1},
              IntegerType::get(context, 64, IntegerType::Signed));
          pastSeqLens = Torch::AtenUnsqueezeOp::create(
              rewriter, loc, seqLensViewType, pastSeqLens, cstDim1);

          // Add past_seqlens to get final position IDs
          positionIds = Torch::AtenAddTensorOp::create(
              rewriter, loc, positionIdsType, positionIds, pastSeqLens,
              /*alpha=*/cstIntOne);

          // GQA rotates the first 2 * cos_cache.dim(1) values of each head, so
          // a cache narrower than head_size / 2 gives a partial rotation.
          int64_t rotaryEmbeddingDim = 0;
          auto cosCacheType = cast<Torch::ValueTensorType>(cosCache.getType());
          if (cosCacheType.hasSizes() && cosCacheType.getSizes().size() == 2 &&
              cosCacheType.getSizes()[1] != Torch::kUnknownSize)
            rotaryEmbeddingDim = 2 * cosCacheType.getSizes()[1];
          Value cstRotaryEmbeddingDim = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(rotaryEmbeddingDim));

          // Performing RotaryEmbedding over Query and Key.
          qRotary = Torch::OnnxVariantRotaryEmbeddingOp::create(
              rewriter, loc, qInput.getType(), qInput, positionIds, cosCache,
              sinCache, cstInterleaved, /*is_packed_batching=*/cstIntZero,
              /*num_heads=*/cstNumHeads,
              /*rotary_embedding_dim=*/cstRotaryEmbeddingDim,
              /*scale=*/cstFloatOne);

          kRotary = Torch::OnnxVariantRotaryEmbeddingOp::create(
              rewriter, loc, kInput.getType(), kInput, positionIds, cosCache,
              sinCache, cstInterleaved, /*is_packed_batching=*/cstIntZero,
              /*num_heads=*/cstKVNumHeads,
              /*rotary_embedding_dim=*/cstRotaryEmbeddingDim,
              /*scale=*/cstFloatOne);
        }

        // Build present_key/present_value by padding past with zeros, then
        // scattering current K/V into the correct per-batch position.
        //
        // Why pad instead of cat? With cat(past, current), the current token
        // ends up at position past_seq_len. With variable seqlens_k, ORT places
        // the current token at seqlens_k[b] and leaves position past_seq_len as
        // zero/uninitialized. Using cat+scatter leaves a stale copy of the
        // current token at past_seq_len which doesn't match ORT's output.
        // Padding with zeros then scattering avoids this.
        //
        // constant_pad_nd pads innermost dims first: [0, 0, 0, seq_len]
        //   dim 3 (head_size): [0, 0]  -- no padding
        //   dim 2 (seq):       [0, seq_len] -- extend by seq_len on the right
        Value cstFloatZero = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getType<Torch::FloatType>(),
            rewriter.getF64FloatAttr(0.0));
        Value padList = Torch::PrimListConstructOp::create(
            rewriter, loc, intListType,
            SmallVector<Value>{cstIntZero, cstIntZero, cstIntZero,
                               cstSequenceLength});
        Value presentKey = Torch::AtenConstantPadNdOp::create(
            rewriter, loc, resultTypes[1], pastKey, padList, cstFloatZero);
        Value presentValue = Torch::AtenConstantPadNdOp::create(
            rewriter, loc, resultTypes[2], pastValue, padList, cstFloatZero);

        // Scatter current K/V into the padded buffer at position pastLen[b]+q.
        // pastLen = seqlens_k + 1 - seq_len
        Value totalSeqForScatter = Torch::AtenAddScalarOp::create(
            rewriter, loc, seqlensK.getType(), seqlensK, cstIntOne, cstIntOne);
        Value pastLen = Torch::AtenSubScalarOp::create(
            rewriter, loc, totalSeqForScatter.getType(), totalSeqForScatter,
            cstSequenceLength, cstIntOne);

        // qRange: [0, 1, ..., seqLen-1] — shared by scatter and mask.
        Torch::ValueTensorType qRangeType = Torch::ValueTensorType::get(
            context, {sequenceLength},
            rewriter.getIntegerType(64, /*isSigned=*/true));
        Value qRange = Torch::AtenArangeOp::create(
            rewriter, loc, qRangeType, cstSequenceLength, cstInt64Dtype,
            /*layout=*/cstNone, /*device=*/cstNone, /*pin_memory=*/cstNone);

        // pastLen -> [B, 1, 1, 1] via unsqueeze chain for 4D scatter index
        // broadcasting
        auto intSiType = rewriter.getIntegerType(64, /*isSigned=*/true);
        Value cstDim3 = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(3));
        // [batch] -> [batch, 1]
        Torch::ValueTensorType pastLenUnsq1Type = Torch::ValueTensorType::get(
            context, SmallVector<int64_t>{batchSize, 1}, intSiType);
        Value pastLenUnsq1 = Torch::AtenUnsqueezeOp::create(
            rewriter, loc, pastLenUnsq1Type, pastLen, cstDim1);
        // [batch, 1] -> [batch, 1, 1]
        Torch::ValueTensorType pastLenUnsq2Type = Torch::ValueTensorType::get(
            context, SmallVector<int64_t>{batchSize, 1, 1}, intSiType);
        Value pastLenUnsq2 = Torch::AtenUnsqueezeOp::create(
            rewriter, loc, pastLenUnsq2Type, pastLenUnsq1, cstDim2);
        // [batch, 1, 1] -> [batch, 1, 1, 1]
        Torch::ValueTensorType pastLenView4dType = Torch::ValueTensorType::get(
            context, SmallVector<int64_t>{batchSize, 1, 1, 1}, intSiType);
        Value pastLenView4d = Torch::AtenUnsqueezeOp::create(
            rewriter, loc, pastLenView4dType, pastLenUnsq2, cstDim3);

        // qRange -> [1, 1, seq, 1] via unsqueeze chain for scatter
        // [seq] -> [1, seq]
        Torch::ValueTensorType qUnsq0Type = Torch::ValueTensorType::get(
            context, SmallVector<int64_t>{1, sequenceLength}, intSiType);
        Value qUnsq0 = Torch::AtenUnsqueezeOp::create(rewriter, loc, qUnsq0Type,
                                                      qRange, cstIntZero);
        // [1, seq] -> [1, 1, seq]
        Torch::ValueTensorType qUnsq1Type = Torch::ValueTensorType::get(
            context, SmallVector<int64_t>{1, 1, sequenceLength}, intSiType);
        Value qUnsq1 = Torch::AtenUnsqueezeOp::create(rewriter, loc, qUnsq1Type,
                                                      qUnsq0, cstIntZero);
        // [1, 1, seq] -> [1, 1, seq, 1]
        Torch::ValueTensorType scatterQViewType = Torch::ValueTensorType::get(
            context, SmallVector<int64_t>{1, 1, sequenceLength, 1}, intSiType);
        Value scatterQRangeView = Torch::AtenUnsqueezeOp::create(
            rewriter, loc, scatterQViewType, qUnsq1, cstDim3);

        // scatterIdxBase = pastLen[B,1,1,1] + qRange[1,1,seq,1]
        //               -> [B, 1, seq, 1]
        SmallVector<int64_t> scatterIdxBaseSizes{batchSize, 1, sequenceLength,
                                                 1};
        Torch::ValueTensorType scatterIdxBaseType = Torch::ValueTensorType::get(
            context, scatterIdxBaseSizes,
            rewriter.getIntegerType(64, /*isSigned=*/true));
        Value scatterIdxBase = Torch::AtenAddTensorOp::create(
            rewriter, loc, scatterIdxBaseType, pastLenView4d, scatterQRangeView,
            cstIntOne);

        // Expand to [B, kv_heads, seq, head_size] to match current K/V shape
        SmallVector<int64_t> scatterExpandSizes{batchSize, kvNumHeads,
                                                sequenceLength, headSize};
        Torch::ValueTensorType scatterIdxType = Torch::ValueTensorType::get(
            context, scatterExpandSizes,
            rewriter.getIntegerType(64, /*isSigned=*/true));
        Value scatterExpandSizeList = Torch::PrimListConstructOp::create(
            rewriter, loc, intListType,
            SmallVector<Value>{cstBatchSize, cstKVNumHeads, cstSequenceLength,
                               cstHeadSize});
        Value scatterIdx = Torch::AtenExpandOp::create(
            rewriter, loc, scatterIdxType, scatterIdxBase,
            scatterExpandSizeList, /*implicit=*/cstFalse);

        // Scatter current K/V into buffer at position pastLen[b] + q
        presentKey = Torch::AtenScatterSrcOp::create(
            rewriter, loc, resultTypes[1], presentKey, cstDim2, scatterIdx,
            kRotary);
        presentValue = Torch::AtenScatterSrcOp::create(
            rewriter, loc, resultTypes[2], presentValue, cstDim2, scatterIdx,
            vInput);

        // Generate causal attention mask.
        // With scatter, KV layout matches ORT: current at pastLen[b].
        // Simple boolean mask: k <= pastLen[b] + q
        // Mask shape: [batch, 1, seqLen, kvSeqLen] (i1).
        Value attnMask = cstNone;

        // Get the KV sequence length from presentKey shape
        Torch::ValueTensorType presentKeyType =
            cast<Torch::ValueTensorType>(presentKey.getType());
        if (presentKeyType.hasSizes() &&
            presentKeyType.getSizes().size() == 4) {
          int64_t kvSeqLen = presentKeyType.getSizes()[2];

          // Only generate mask if KV sequence length is dynamic or > 0
          // For dynamic shapes or non-trivial sequences, we need to mask
          if (kvSeqLen == Torch::kUnknownSize || kvSeqLen > 0) {
            // Get KV sequence dimension size
            Value kvSeqLenVal = Torch::AtenSizeIntOp::create(
                rewriter, loc, rewriter.getType<Torch::IntType>(), presentKey,
                cstDim2);

            // kRange: [0, 1, 2, ..., kvSeqLen-1] shape [kvSeqLen]
            Torch::ValueTensorType kRangeType = Torch::ValueTensorType::get(
                context, {kvSeqLen},
                rewriter.getIntegerType(64, /*isSigned=*/true));
            Value kRange = Torch::AtenArangeOp::create(
                rewriter, loc, kRangeType, kvSeqLenVal, cstInt64Dtype,
                /*layout=*/cstNone, /*device=*/cstNone, /*pin_memory=*/cstNone);

            // Reshape for broadcasting:
            // pastLen: [batch] -> [batch, 1, 1]
            // qRange: [seqLen] -> [1, seqLen, 1]  (reuses qRange from above)
            // kRange: [kvSeqLen] -> [1, 1, kvSeqLen]

            // pastLen -> [batch, 1, 1] via unsqueeze chain
            // [batch] -> [batch, 1]
            Torch::ValueTensorType pastLenMaskUnsq1Type =
                Torch::ValueTensorType::get(
                    context, SmallVector<int64_t>{batchSize, 1}, intSiType);
            Value pastLenMaskUnsq1 = Torch::AtenUnsqueezeOp::create(
                rewriter, loc, pastLenMaskUnsq1Type, pastLen, cstDim1);
            // [batch, 1] -> [batch, 1, 1]
            Torch::ValueTensorType seqlensViewType =
                Torch::ValueTensorType::get(
                    context, SmallVector<int64_t>{batchSize, 1, 1}, intSiType);
            Value pastLenView = Torch::AtenUnsqueezeOp::create(
                rewriter, loc, seqlensViewType, pastLenMaskUnsq1, cstDim2);

            // qRange -> [1, seqLen, 1] via unsqueeze chain
            // [seqLen] -> [1, seqLen]
            Torch::ValueTensorType qMaskUnsq0Type = Torch::ValueTensorType::get(
                context, SmallVector<int64_t>{1, sequenceLength}, intSiType);
            Value qMaskUnsq0 = Torch::AtenUnsqueezeOp::create(
                rewriter, loc, qMaskUnsq0Type, qRange, cstIntZero);
            // [1, seqLen] -> [1, seqLen, 1]
            Torch::ValueTensorType qViewType = Torch::ValueTensorType::get(
                context, SmallVector<int64_t>{1, sequenceLength, 1}, intSiType);
            Value qRangeView = Torch::AtenUnsqueezeOp::create(
                rewriter, loc, qViewType, qMaskUnsq0, cstDim2);

            // kRange -> [1, 1, kvSeqLen] via unsqueeze chain
            // [kvSeqLen] -> [1, kvSeqLen]
            Torch::ValueTensorType kUnsq0Type = Torch::ValueTensorType::get(
                context, SmallVector<int64_t>{1, kvSeqLen}, intSiType);
            Value kUnsq0 = Torch::AtenUnsqueezeOp::create(
                rewriter, loc, kUnsq0Type, kRange, cstIntZero);
            // [1, kvSeqLen] -> [1, 1, kvSeqLen]
            Torch::ValueTensorType kViewType = Torch::ValueTensorType::get(
                context, SmallVector<int64_t>{1, 1, kvSeqLen}, intSiType);
            Value kRangeView = Torch::AtenUnsqueezeOp::create(
                rewriter, loc, kViewType, kUnsq0, cstIntZero);

            // Causal mask: k <= pastLen + q
            // pastLenView[batch,1,1] + qRangeView[1,seqLen,1]
            // -> [batch, seqLen, 1]
            SmallVector<int64_t> pastLenPlusQSizes{batchSize, sequenceLength,
                                                   1};
            Torch::ValueTensorType pastLenPlusQType =
                Torch::ValueTensorType::get(
                    context, pastLenPlusQSizes,
                    rewriter.getIntegerType(64, /*isSigned=*/true));
            Value pastLenPlusQ = Torch::AtenAddTensorOp::create(
                rewriter, loc, pastLenPlusQType, pastLenView, qRangeView,
                cstIntOne);

            // kRangeView[1,1,kvSeqLen] <= pastLenPlusQ[batch,seqLen,1]
            // -> [batch, seqLen, kvSeqLen]
            SmallVector<int64_t> maskBoolSizes{batchSize, sequenceLength,
                                               kvSeqLen};
            Torch::ValueTensorType maskBoolType = Torch::ValueTensorType::get(
                context, maskBoolSizes, rewriter.getI1Type());
            Value causalMask = Torch::AtenLeTensorOp::create(
                rewriter, loc, maskBoolType, kRangeView, pastLenPlusQ);

            // Unsqueeze to [batch, 1, seqLen, kvSeqLen] for SDPA.
            // Pass the boolean mask directly — downstream backends (e.g.
            // IREE's iree_linalg_ext.attention) handle bool-to-float
            // conversion internally.
            SmallVector<int64_t> attnMaskSizes{batchSize, 1, sequenceLength,
                                               kvSeqLen};
            Torch::ValueTensorType attnMaskType = Torch::ValueTensorType::get(
                context, attnMaskSizes, rewriter.getI1Type());
            attnMask = Torch::AtenUnsqueezeOp::create(
                rewriter, loc, attnMaskType, causalMask, cstDim1);
          }
        }

        // Do attention with full KV cache (past + current) and mask.
        Value cstEnableGQA = Torch::ConstantBoolOp::create(rewriter, loc, true);
        Value cstScale = cstNone;
        if (scale != 0.0f)
          cstScale = Torch::ConstantFloatOp::create(
              rewriter, loc, rewriter.getType<Torch::FloatType>(),
              rewriter.getF64FloatAttr(scale));

        // Use presentKey/presentValue (full KV cache) for attention, not just
        // the current token's K/V. This is essential for proper KV caching.
        Value attention = Torch::AtenScaledDotProductAttentionOp::create(
            rewriter, loc, qRotary.getType(), qRotary, presentKey, presentValue,
            /*attn_mask=*/attnMask,
            /*dropout_p=*/cstFloatZero, /*is_causal=*/cstFalse, cstScale,
            cstEnableGQA);

        // Reshaping the attention result from:
        //    (batch_size, num_heads, sequence_length, head_size)
        // -> (batch_size, sequence_length, hidden_size)
        // This requires:
        // 1. Transpose dims 1 and 2: [batch, num_heads, seq, head_size]
        //                         -> [batch, seq, num_heads, head_size]
        // 2. Reshape: [batch, seq, num_heads, head_size] -> [batch, seq,
        // hidden]
        // Transpose: [batch, num_heads, seq, head_size] -> [batch, seq,
        // num_heads, head_size]
        SmallVector<int64_t> attnTransposedSizes{batchSize, sequenceLength,
                                                 numHeads, headSize};
        Torch::ValueTensorType attnType =
            cast<Torch::ValueTensorType>(attention.getType());
        Value attnTransposed = Torch::AtenTransposeIntOp::create(
            rewriter, loc,
            attnType.getWithSizesAndDtype(attnTransposedSizes,
                                          attnType.getOptionalDtype()),
            attention, cstDim1, cstDim2);

        // Flatten: [batch, seq, num_heads, head_size] -> [batch, seq, hidden]
        attention = Torch::AtenFlattenUsingIntsOp::create(
            rewriter, loc, resultTypes[0], attnTransposed, cstDim2, cstDim3);

        rewriter.replaceOp(binder.op, {attention, presentKey, presentValue});
        return success();
      });
  patterns.onOp(
      "QLinearAdd", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        llvm::SmallVector<Value> operands;
        if (binder.tensorOperandsList(operands) ||
            binder.tensorResultType(resultType))
          return failure();

        if (operands.size() != 8)
          return rewriter.notifyMatchFailure(
              binder.op, "Unimplemented: expected 8 input operands");

        Value a, aScale, aZp, b, bScale, bZp, cScale, cZp;

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[1],
                /*zero_point=*/operands[2], aScale, aZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[4],
                /*zero_point=*/operands[5], bScale, bZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[6],
                /*zero_point=*/operands[7], cScale, cZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(createDequantizeTensor(rewriter, loc, /*input=*/operands[0],
                                          /*scale=*/aScale, /*zero_point=*/aZp,
                                          /*output=*/a)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to dequantize the input tensor `a` because of "
                         "missing sizes");

        if (failed(createDequantizeTensor(rewriter, loc, /*input=*/operands[3],
                                          /*scale=*/bScale, /*zero_point=*/bZp,
                                          /*output=*/b)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to dequantize the input tensor `b` because of "
                         "missing sizes");

        // Computing the result of "Add".
        auto cTy = rewriter.getType<Torch::ValueTensorType>(
            resultType.getOptionalSizes(), rewriter.getF32Type());
        Value alpha = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(1.0));
        Value c = Torch::AtenAddTensorOp::create(rewriter, binder.getLoc(), cTy,
                                                 a, b, alpha);

        // Quantizing the result of "Add" operation.
        Value quantizedC;
        if (failed(createQuantizeTensor(rewriter, loc, c, cScale, cZp,
                                        resultType, quantizedC)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to quantize the result tensor `c`");
        rewriter.replaceOp(binder.op, quantizedC);
        return success();
      });
  patterns.onOp(
      "QLinearLeakyRelu", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        llvm::SmallVector<Value> operands;
        float alpha;
        if (binder.tensorOperandsList(operands) ||
            binder.tensorResultType(resultType) ||
            binder.f32FloatAttr(alpha, "alpha"))
          return failure();

        if (operands.size() != 5)
          return rewriter.notifyMatchFailure(
              binder.op, "Unimplemented: expected 5 input operands");

        Value x, xScale, xZp, yScale, yZp;

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[1],
                /*zero_point=*/operands[2], xScale, xZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[3],
                /*zero_point=*/operands[4], yScale, yZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(createDequantizeTensor(rewriter, loc, /*input=*/operands[0],
                                          /*scale=*/xScale, /*zero_point=*/xZp,
                                          /*output=*/x)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to dequantize the input tensor `x` because of "
                         "missing sizes");

        // Computing the LeakyRelu result.
        Value constAlpha = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getType<Torch::FloatType>(),
            rewriter.getF64FloatAttr((double)alpha));
        auto yTy = rewriter.getType<Torch::ValueTensorType>(
            resultType.getOptionalSizes(), rewriter.getF32Type());
        Value y =
            Torch::AtenLeakyReluOp::create(rewriter, loc, yTy, x, constAlpha);

        // Quantizing the result of LeakyRelu op.
        Value quantizedY;
        if (failed(createQuantizeTensor(rewriter, loc, y, yScale, yZp,
                                        resultType, quantizedY)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to quantize the result tensor `y`");
        rewriter.replaceOp(binder.op, quantizedY);
        return success();
      });
  patterns.onOp(
      "QLinearConcat", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        SmallVector<Value> operands;
        int64_t axis;
        if (binder.tensorOperandsList(operands) ||
            binder.s64IntegerAttr(axis, "axis") ||
            binder.tensorResultType(resultType))
          return failure();

        SmallVector<Value> inputs, inputScales, inputZeroPoints;
        for (unsigned i = 2; i < operands.size(); i = i + 3) {
          inputs.push_back(operands[i]);
          inputScales.push_back(operands[i + 1]);
          inputZeroPoints.push_back(operands[i + 2]);
        }

        unsigned numInputs = (operands.size() - 2) / 3;
        if (!(llvm::all_equal({inputs.size(), inputScales.size(),
                               inputZeroPoints.size()}) &&
              inputs.size() == numInputs))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible number of input operands, scales and/or "
                         "zero-points");

        // Preparing the dequantized inputs.
        SmallVector<Value> dequantizedInputs;
        for (unsigned i = 0; i < numInputs; i++) {
          Value scale, zeroPoint;
          if (failed(extractPerTensorQuantizationArguments(
                  rewriter, loc, /*scale=*/inputScales[i],
                  /*zero_point=*/inputZeroPoints[i], scale, zeroPoint)))
            return rewriter.notifyMatchFailure(
                binder.op, "Incompatible scale and zero-points argument for "
                           "per-tensor quantization");

          Value dequantizedInput;
          if (failed(createDequantizeTensor(rewriter, loc, inputs[i], scale,
                                            zeroPoint,
                                            /*output=*/dequantizedInput)))
            return rewriter.notifyMatchFailure(
                binder.op, "Failed to dequantize the input tensor because of "
                           "missing sizes");

          dequantizedInputs.push_back(dequantizedInput);
        }

        // Concatenating the inputs.
        Type listElemType =
            cast<Torch::BaseTensorType>(dequantizedInputs[0].getType())
                .getWithSizesAndDtype(/*optionalSizes=*/std::nullopt,
                                      /*optionalDtype=*/nullptr);
        Type listType = Torch::ListType::get(listElemType);
        Value tensorList = Torch::PrimListConstructOp::create(
            rewriter, binder.op->getLoc(), listType, dequantizedInputs);
        Value cstAxis = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(axis));
        auto concatTy = rewriter.getType<Torch::ValueTensorType>(
            resultType.getOptionalSizes(), rewriter.getF32Type());
        Value concat = Torch::AtenCatOp::create(rewriter, loc, concatTy,
                                                tensorList, cstAxis);

        // Quantizing the result of concatenated inputs.
        Value yScale, yZp;
        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[0],
                /*zero_point=*/operands[1], yScale, yZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible scale and zero-points argument for "
                         "per-tensor quantization");
        Value quantizedResult;
        if (failed(createQuantizeTensor(rewriter, loc, concat, yScale, yZp,
                                        resultType, quantizedResult)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to quantize the concatenated result tensor");
        rewriter.replaceOp(binder.op, quantizedResult);
        return success();
      });
  patterns.onOp(
      "QLinearGlobalAveragePool", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        llvm::SmallVector<Value> operands;
        int64_t channelsLast;
        if (binder.tensorOperands(operands, 5) ||
            binder.tensorResultType(resultType) ||
            binder.s64IntegerAttr(channelsLast, "channels_last"))
          return failure();

        // TODO: Add support for channels_last attribute.
        if (channelsLast)
          return rewriter.notifyMatchFailure(
              binder.op,
              "Unimplemented: support not present for channels_last attribute");

        auto xTy = dyn_cast<Torch::ValueTensorType>(operands[0].getType());
        if (!xTy || !xTy.hasSizes())
          return rewriter.notifyMatchFailure(
              binder.op, "Expected input argument `x` to have sizes");
        ArrayRef<int64_t> inputShape = xTy.getSizes();

        if (!resultType || !resultType.hasSizes()) {
          return rewriter.notifyMatchFailure(
              binder.op, "Expected result type having sizes");
        }
        ArrayRef<int64_t> resultShape = resultType.getSizes();

        Value x, xScale, xZp, yScale, yZp;

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[1],
                /*zero_point=*/operands[2], xScale, xZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[3],
                /*zero_point=*/operands[4], yScale, yZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(createDequantizeTensor(rewriter, loc, /*input=*/operands[0],
                                          /*scale=*/xScale, /*zero_point=*/xZp,
                                          /*output=*/x)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to dequantize the input tensor `x` because of "
                         "missing sizes");

        // Computing the AvgPool result.
        SmallVector<Value> cstKernel, cstPadding, cstStrides;
        Value cstZero = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(0));
        Value cstOne = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(1));
        unsigned inputRank = inputShape.size();
        for (unsigned i = 2; i < inputRank; i++) {
          if (inputShape[i] == Torch::kUnknownSize) {
            Value dim = Torch::ConstantIntOp::create(
                rewriter, loc, rewriter.getI64IntegerAttr(i));
            Value inputDimSize =
                Torch::AtenSizeIntOp::create(rewriter, loc, x, dim);
            cstKernel.push_back(inputDimSize);
          } else {
            int64_t kernelSize = inputShape[i] - resultShape[i] + 1;
            cstKernel.push_back(Torch::ConstantIntOp::create(
                rewriter, loc, rewriter.getI64IntegerAttr(kernelSize)));
          }
          cstPadding.push_back(cstZero);
          cstStrides.push_back(cstOne);
        }
        Value kernelSizeList = Torch::PrimListConstructOp::create(
            rewriter, loc,
            Torch::ListType::get(Torch::IntType::get(binder.op->getContext())),
            cstKernel);
        Value paddingList = Torch::PrimListConstructOp::create(
            rewriter, loc,
            Torch::ListType::get(Torch::IntType::get(binder.op->getContext())),
            cstPadding);
        Value stridesList = Torch::PrimListConstructOp::create(
            rewriter, loc,
            Torch::ListType::get(Torch::IntType::get(binder.op->getContext())),
            cstStrides);
        Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
        Value cstCeilMode = cstFalse;
        Value cstCountIncludePad = cstFalse;
        Value cstNone = Torch::ConstantNoneOp::create(rewriter, loc);

        auto yTy = rewriter.getType<Torch::ValueTensorType>(
            resultShape, rewriter.getF32Type());
        Value avgpool;
        if (inputRank == 3) {
          avgpool = Torch::AtenAvgPool1dOp::create(
              rewriter, loc, yTy, x, kernelSizeList, stridesList, paddingList,
              cstCeilMode, cstCountIncludePad);
        } else if (inputRank == 4) {
          avgpool = Torch::AtenAvgPool2dOp::create(
              rewriter, loc, yTy, x, kernelSizeList, stridesList, paddingList,
              cstCeilMode, cstCountIncludePad,
              /*divisor_override=*/cstNone);
        } else if (inputRank == 5) {
          avgpool = Torch::AtenAvgPool3dOp::create(
              rewriter, loc, yTy, x, kernelSizeList, stridesList, paddingList,
              cstCeilMode, cstCountIncludePad,
              /*divisor_override=*/cstNone);
        } else {
          return failure();
        }

        // Quantizing the result of AvgPool op.
        Value quantizedAvgpool;
        if (failed(createQuantizeTensor(rewriter, loc, avgpool, yScale, yZp,
                                        resultType, quantizedAvgpool)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to quantize the AvgPool result tensor");
        rewriter.replaceOp(binder.op, quantizedAvgpool);
        return success();
      });
  patterns.onOp(
      "QLinearSigmoid", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        llvm::SmallVector<Value> operands;
        if (binder.tensorOperandsList(operands) ||
            binder.tensorResultType(resultType))
          return failure();

        if (operands.size() != 5)
          return rewriter.notifyMatchFailure(
              binder.op, "Unimplemented: expected 5 input operands");

        Value x, xScale, xZp, yScale, yZp;

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[1],
                /*zero_point=*/operands[2], xScale, xZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[3],
                /*zero_point=*/operands[4], yScale, yZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(createDequantizeTensor(rewriter, loc, /*input=*/operands[0],
                                          /*scale=*/xScale, /*zero_point=*/xZp,
                                          /*output=*/x)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to dequantize the input tensor `x` because of "
                         "missing sizes");

        // Computing the Sigmoid result.
        auto yTy = rewriter.getType<Torch::ValueTensorType>(
            resultType.getOptionalSizes(), rewriter.getF32Type());
        Value y = Torch::AtenSigmoidOp::create(rewriter, loc, yTy, x);

        // Quantizing the result of Sigmoid op.
        Value quantizedY;
        if (failed(createQuantizeTensor(rewriter, loc, y, yScale, yZp,
                                        resultType, quantizedY)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to quantize the Sigmoid result tensor");
        rewriter.replaceOp(binder.op, quantizedY);
        return success();
      });
  patterns.onOp(
      "QLinearAveragePool", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        llvm::SmallVector<Value> operands;
        int64_t channelsLast;
        if (binder.tensorOperandsList(operands) ||
            binder.tensorResultType(resultType) ||
            binder.s64IntegerAttr(channelsLast, "channels_last"))
          return failure();

        // TODO: Add support for channels_last attribute.
        if (channelsLast)
          return rewriter.notifyMatchFailure(
              binder.op,
              "Unimplemented: support not present for channels_last attribute");

        if (operands.size() != 5)
          return rewriter.notifyMatchFailure(
              binder.op, "Unimplemented: expected 5 input operands");

        Value x, xScale, xZp, yScale, yZp;

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[1],
                /*zero_point=*/operands[2], xScale, xZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[3],
                /*zero_point=*/operands[4], yScale, yZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(createDequantizeTensor(rewriter, loc, /*input=*/operands[0],
                                          /*scale=*/xScale, /*zero_point=*/xZp,
                                          /*output=*/x)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to dequantize the input tensor `x` because of "
                         "missing sizes");

        // Creating Onnx.AveragePool op.
        llvm::SmallVector<Value> newOperands = {x};
        llvm::SmallVector<NamedAttribute> newAttributes;
        for (auto namedAttr : binder.op->getAttrDictionary()) {
          if (namedAttr.getName().getValue().compare("name") == 0)
            continue;
          newAttributes.push_back(namedAttr);
        }

        auto yTy = rewriter.getType<Torch::ValueTensorType>(
            resultType.getOptionalSizes(), rewriter.getF32Type());
        Torch::OperatorOp::Properties properties;
        properties.name = rewriter.getStringAttr("onnx.AveragePool");
        Value averagePool =
            Torch::OperatorOp::create(rewriter, binder.getLoc(), yTy,
                                      newOperands, properties, newAttributes,
                                      binder.op->getRegions().size())
                .getResult(0);

        // Quantizing the result of AveragePool op.
        Value quantizedAveragePool;
        if (failed(createQuantizeTensor(rewriter, loc, averagePool, yScale, yZp,
                                        resultType, quantizedAveragePool)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to quantize the AveragePool result tensor");
        rewriter.replaceOp(binder.op, quantizedAveragePool);
        return success();
      });
  patterns.onOp(
      "FusedMatMul", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value lhs, rhs;
        int64_t transA, transB, transBatchA, transBatchB;
        if (binder.tensorOperands(lhs, rhs) ||
            binder.s64IntegerAttr(transA, "transA", 0) ||
            binder.s64IntegerAttr(transB, "transB", 0) ||
            binder.s64IntegerAttr(transBatchA, "transBatchA", 0) ||
            binder.s64IntegerAttr(transBatchB, "transBatchB", 0) ||
            binder.tensorResultType(resultType))
          return failure();

        // Transposing the LHS argument.
        Value transposedLhs = lhs;
        if (transA) {
          // Determine the rank of lhs tensor.
          std::optional<unsigned> maybeRank = Torch::getTensorRank(lhs);
          if (!maybeRank)
            return rewriter.notifyMatchFailure(
                binder.op, "Unimplemented: unranked lhs tensor");
          unsigned lhsRank = *maybeRank;
          if (failed(createTorchTransposeOp(
                  rewriter, binder.getLoc(), lhs,
                  /*dimA=*/lhsRank - 2, /*dimB=*/lhsRank - 1, transposedLhs)))
            return rewriter.notifyMatchFailure(
                binder.op, "Failed to create TorchTranspose op for lhs");
        }

        // Transposing the RHS argument.
        Value transposedRhs = rhs;
        if (transB) {
          std::optional<unsigned> maybeRank = Torch::getTensorRank(rhs);
          if (!maybeRank)
            return rewriter.notifyMatchFailure(
                binder.op, "Unimplemented: unranked rhs tensor");
          unsigned rhsRank = *maybeRank;
          if (failed(createTorchTransposeOp(
                  rewriter, binder.getLoc(), rhs,
                  /*dimA=*/rhsRank - 2, /*dimB=*/rhsRank - 1, transposedRhs)))
            return rewriter.notifyMatchFailure(
                binder.op, "Failed to create TorchTranspose op for rhs");
        }

        // TODO: Add support for `transBatchA` and `transBatchB`
        // attribute.
        if (transBatchA || transBatchB)
          return rewriter.notifyMatchFailure(
              binder.op, "Unimplemented: support not present for "
                         "transBatchA and transBatchB attribute");

        rewriter.replaceOpWithNewOp<Torch::AtenMatmulOp>(
            binder.op, resultType, transposedLhs, transposedRhs);
        return success();
      });
  patterns.onOp(
      "QLinearMul", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        llvm::SmallVector<Value> operands;
        if (binder.tensorOperandsList(operands) ||
            binder.tensorResultType(resultType))
          return failure();

        if (operands.size() != 8)
          return rewriter.notifyMatchFailure(
              binder.op, "Unimplemented: expected 8 input operands");

        Value a, b, aScale, aZp, bScale, bZp, cScale, cZp;

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[1],
                /*zero_point=*/operands[2], aScale, aZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[4],
                /*zero_point=*/operands[5], bScale, bZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, /*scale=*/operands[6],
                /*zero_point=*/operands[7], cScale, cZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible arguments for per-tensor quantization");

        if (failed(createDequantizeTensor(rewriter, loc, /*input=*/operands[0],
                                          /*scale=*/aScale, /*zero_point=*/aZp,
                                          /*output=*/a)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to dequantize the input tensor `a` because of "
                         "missing sizes");

        if (failed(createDequantizeTensor(rewriter, loc, /*input=*/operands[3],
                                          /*scale=*/bScale, /*zero_point=*/bZp,
                                          /*output=*/b)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to dequantize the input tensor `b` because of "
                         "missing sizes");

        // Computing the Mul result.
        auto cTy = rewriter.getType<Torch::ValueTensorType>(
            resultType.getOptionalSizes(), rewriter.getF32Type());
        Value c = Torch::AtenMulTensorOp::create(rewriter, binder.getLoc(), cTy,
                                                 a, b);

        // Quantizing the result of Mul operation.
        Value quantizedC;
        if (failed(createQuantizeTensor(rewriter, loc, c, cScale, cZp,
                                        resultType, quantizedC)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to quantize the result tensor `c`");
        rewriter.replaceOp(binder.op, quantizedC);
        return success();
      });
}
