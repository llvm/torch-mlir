//===------------------------------------------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#include "torch-mlir/Conversion/TorchOnnxToTorch/Patterns.h"
#include "torch-mlir/Conversion/TorchOnnxToTorch/Utils.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include <numeric>

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::onnx_c;

namespace {
LogicalResult windowFunctionImpl(OpBinder binder,
                                 ConversionPatternRewriter &rewriter,
                                 Value size, Value a0, Value a1, Value a2,
                                 Torch::ValueTensorType resultType,
                                 int64_t output_datatype, int64_t periodic) {

  Location loc = binder.getLoc();
  ImplicitLocOpBuilder b(loc, rewriter);

  double isPeriodicFp = static_cast<double>(periodic);

  Value zero = Torch::ConstantFloatOp::create(b, rewriter.getF64FloatAttr(0.0));
  Value one = Torch::ConstantFloatOp::create(b, rewriter.getF64FloatAttr(1.0));
  Value two = Torch::ConstantFloatOp::create(b, rewriter.getF64FloatAttr(2.0));

  constexpr double pi = llvm::numbers::pi;
  Value tau = Torch::ConstantFloatOp::create(
      b, rewriter.getFloatAttr(rewriter.getF64Type(), 2.0 * pi));

  Value noneVal = Torch::ConstantNoneOp::create(b);
  Value cstFalse = Torch::ConstantBoolOp::create(b, false);
  Value float32Type = Torch::ConstantIntOp::create(b, /*float32Type*/ 6);

  // Create an f32 ValueTensorType with thse same size as size, the
  // operand
  auto shapeOfOperand =
      dyn_cast<Torch::ValueTensorType>(size.getType()).getOptionalSizes();
  auto f32ResultType = rewriter.getType<Torch::ValueTensorType>(
      shapeOfOperand, rewriter.getF32Type());
  Value periodicSizeFloat = Torch::AtenToDtypeOp::create(
      b, f32ResultType, size, float32Type, cstFalse, cstFalse, noneVal);
  Value symmetricSizeFloat = Torch::AtenSubScalarOp::create(
      b, periodicSizeFloat.getType(), periodicSizeFloat, one, one);

  Value isPeriodic =
      Torch::ConstantFloatOp::create(b, rewriter.getF64FloatAttr(isPeriodicFp));
  Value isSymmetricFloat = Torch::ConstantFloatOp::create(
      b, rewriter.getF64FloatAttr(1.0 - isPeriodicFp));

  Value periodicComponent = Torch::AtenMulScalarOp::create(
      b, periodicSizeFloat.getType(), periodicSizeFloat, isPeriodic);
  Value symmetricComponent = Torch::AtenMulScalarOp::create(
      b, symmetricSizeFloat.getType(), symmetricSizeFloat, isSymmetricFloat);
  Value sizeFloat = Torch::AtenAddTensorOp::create(
      b, symmetricComponent.getType(), symmetricComponent, periodicComponent,
      one);

  // Here, size can be used in the place of periodicSizeFloat, as the
  // latter is just a float representation of the former.
  Value scalarLimit = getItemOp<Torch::IntType>(binder, rewriter, size);

  Value rangeArr = Torch::AtenArangeStartStepOp::create(
      b, resultType, zero, scalarLimit, one, noneVal, noneVal, noneVal,
      noneVal);

  Value rangeTimesTau =
      Torch::AtenMulScalarOp::create(b, resultType, rangeArr, tau);
  Value rangeAngular =
      Torch::AtenDivTensorOp::create(b, resultType, rangeTimesTau, sizeFloat);
  Value twoRangeAngular =
      Torch::AtenMulScalarOp::create(b, resultType, rangeAngular, two);

  Value cosRangeAngular = Torch::AtenCosOp::create(b, resultType, rangeAngular);
  Value cosTwoRangeAngular =
      Torch::AtenCosOp::create(b, resultType, twoRangeAngular);

  Value a1Component =
      Torch::AtenMulScalarOp::create(b, resultType, cosRangeAngular, a1);
  Value a2Component =
      Torch::AtenMulScalarOp::create(b, resultType, cosTwoRangeAngular, a2);

  // AtenSubScalarOp actually requires a tensor operand as the LHS, that
  // is, operand #1. Therefore, to avoid errors, the onnx implementation
  // has been modified. a1 has been changed to negative half, and the
  // AtenSubScalarOp has been replaced with AtenAddScalarOp, as the add
  // operation is commutative.
  Value subA1Component =
      Torch::AtenAddScalarOp::create(b, resultType, a1Component, a0, one);
  Value result = Torch::AtenAddTensorOp::create(b, resultType, subA1Component,
                                                a2Component, one);

  std::optional<int64_t> dtypeIntTorch =
      onnxDtypeIntToTorchDtypeInt(output_datatype);
  if (!dtypeIntTorch.has_value()) {
    return rewriter.notifyMatchFailure(
        binder.op, "unimplemented support for the given dtype conversion");
  }
  Value outputDtype = Torch::ConstantIntOp::create(
      b, rewriter.getType<Torch::IntType>(), dtypeIntTorch.value());

  rewriter.replaceOpWithNewOp<Torch::AtenToDtypeOp>(
      binder.op, resultType, result, outputDtype,
      /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
      /*memory_format=*/noneVal);

  return success();
}

} // namespace

namespace {
/// The elements ONNX crops off the begin and end of one spatial axis of the
/// full transposed convolution. A negative end extends the axis with zeros.
struct ConvTransposeCrop {
  int64_t begin;
  int64_t end;
};

/// What matchConvTranspose extracts from an ONNX ConvTranspose op.
struct ConvTransposeInfo {
  Value input;
  Value weight;
  /// Null when there is no bias operand.
  Value bias;
  Torch::ValueTensorType resultType;
  int64_t group;
  std::string autoPad;
  /// Dynamic where the weight is dynamic and there is no `kernel_shape`.
  SmallVector<int64_t> kernelShape;
  SmallVector<int64_t> dilations;
  SmallVector<int64_t> strides;
  SmallVector<int64_t> outputPadding;
  /// Empty when there is no `output_shape`.
  SmallVector<int64_t> outputShape;
  /// The crop of each spatial axis, std::nullopt when it depends on a dynamic
  /// size.
  SmallVector<std::optional<ConvTransposeCrop>> crops;
};
} // namespace

/// Returns the largest number of zeros that an `output_shape` larger than the
/// full transposed convolution may append to the axis `axis`. ONNX Runtime
/// rejects the node once these zeros and `output_padding` reach the stride.
static int64_t getMaxZeroExtension(const ConvTransposeInfo &info, size_t axis) {
  return std::max<int64_t>(info.strides[axis] - info.outputPadding[axis] - 1,
                           0);
}

/// Binds and verifies the operands and attributes of an ONNX ConvTranspose op
/// and computes the crop of each spatial axis. Matching does not create IR.
static FailureOr<ConvTransposeInfo>
matchConvTranspose(OpBinder binder, ConversionPatternRewriter &rewriter) {
  ConvTransposeInfo info;
  if (binder.tensorOperandAtIndex(info.input, 0) ||
      binder.tensorOperandAtIndex(info.weight, 1) ||
      binder.s64IntegerAttr(info.group, "group", 1) ||
      binder.customOpNameStringAttr(info.autoPad, "auto_pad", "NOTSET") ||
      binder.tensorResultType(info.resultType))
    return failure();
  // An empty optional bias is imported as a none value, which
  // aten.convolution takes as no bias.
  if (binder.getNumOperands() == 3) {
    info.bias = binder.op->getOperand(2);
    if (!isa<Torch::NoneType>(info.bias.getType()) &&
        binder.tensorOperandAtIndex(info.bias, 2))
      return failure();
  }

  ArrayRef<int64_t> inputShape =
      cast<Torch::ValueTensorType>(info.input.getType()).getSizes();
  ArrayRef<int64_t> weightShape =
      cast<Torch::ValueTensorType>(info.weight.getType()).getSizes();
  ArrayRef<int64_t> resultShape = info.resultType.getSizes();
  if (inputShape.size() < 3 || weightShape.size() != inputShape.size() ||
      resultShape.size() != inputShape.size())
    return rewriter.notifyMatchFailure(
        binder.op, "expected input, weight and result of the same rank with "
                   "at least one spatial axis");
  size_t numSpatialDims = inputShape.size() - 2;
  ArrayRef<int64_t> weightKernelShape = weightShape.drop_front(2);
  SmallVector<int64_t> ones(numSpatialDims, 1), zeros(numSpatialDims, 0);
  SmallVector<int64_t> pads;
  if (binder.s64IntegerArrayAttr(info.kernelShape, "kernel_shape",
                                 weightKernelShape) ||
      binder.s64IntegerArrayAttr(info.dilations, "dilations", ones) ||
      binder.s64IntegerArrayAttr(info.strides, "strides", ones) ||
      binder.s64IntegerArrayAttr(info.outputPadding, "output_padding", zeros) ||
      binder.s64IntegerArrayAttr(info.outputShape, "output_shape", {}) ||
      binder.s64IntegerArrayAttr(pads, "pads", {}))
    return failure();
  // `kernel_shape` gives the kernel size where the weight is dynamic.
  auto matchesWeight = [](auto sizes) {
    auto [weightSize, kernelSize] = sizes;
    return weightSize == Torch::kUnknownSize || weightSize == kernelSize;
  };
  if (info.kernelShape.size() != numSpatialDims ||
      info.dilations.size() != numSpatialDims ||
      info.strides.size() != numSpatialDims ||
      info.outputPadding.size() != numSpatialDims ||
      (!info.outputShape.empty() &&
       info.outputShape.size() != numSpatialDims) ||
      (!pads.empty() && pads.size() != 2 * numSpatialDims) ||
      !llvm::all_of(llvm::zip_equal(weightKernelShape, info.kernelShape),
                    matchesWeight))
    return rewriter.notifyMatchFailure(
        binder.op, "attributes do not match the input and weight shapes");

  // Reject the values the spec forbids instead of giving them a meaning.
  StringRef autoPad = info.autoPad;
  bool isSameAutoPad = autoPad == "SAME_UPPER" || autoPad == "SAME_LOWER";
  // Only a dynamic weight without `kernel_shape` leaves a kernel size unknown.
  bool hasKernelShape = binder.op->hasAttr("torch.onnx.kernel_shape");
  auto isPositive = [](int64_t value) { return value > 0; };
  auto isNonNegative = [](int64_t value) { return value >= 0; };
  auto isBelowStrideOrDilation = [](auto values) {
    auto [outputPadding, stride, dilation] = values;
    return outputPadding < std::max(stride, dilation);
  };
  if ((!isSameAutoPad && autoPad != "NOTSET" && autoPad != "VALID") ||
      (!pads.empty() && autoPad != "NOTSET") || info.group <= 0 ||
      !llvm::all_of(info.strides, isPositive) ||
      !llvm::all_of(info.dilations, isPositive) ||
      !llvm::all_of(info.kernelShape,
                    [&](int64_t size) {
                      return size > 0 ||
                             (!hasKernelShape && size == Torch::kUnknownSize);
                    }) ||
      !llvm::all_of(pads, isNonNegative) ||
      !llvm::all_of(info.outputPadding, isNonNegative) ||
      !llvm::all_of(
          llvm::zip_equal(info.outputPadding, info.strides, info.dilations),
          isBelowStrideOrDilation))
    return rewriter.notifyMatchFailure(
        binder.op, "attribute values outside the ONNX spec");
  if (pads.empty())
    pads.assign(2 * numSpatialDims, 0);

  // Explicit pads give the crop directly. Otherwise it splits a total padding
  // that follows from `output_shape` or, for SAME_*, from an output of
  // input * stride, with an odd unit at the end for SAME_UPPER and at the
  // begin otherwise. A negative total from `output_shape` extends the end with
  // zeros, as far as ONNX Runtime allows. The SAME_* total is clamped at zero,
  // as in ONNX Runtime and ONNX shape inference.
  for (size_t i = 0; i < numSpatialDims; ++i) {
    int64_t inputSize = inputShape[i + 2];
    bool isKernelStatic = info.kernelShape[i] != Torch::kUnknownSize;
    int64_t kernelExtent = (info.kernelShape[i] - 1) * info.dilations[i] + 1;
    std::optional<int64_t> fullSize;
    if (isKernelStatic && inputSize != Torch::kUnknownSize)
      fullSize = info.strides[i] * (inputSize - 1) + kernelExtent +
                 info.outputPadding[i];
    std::optional<ConvTransposeCrop> crop;
    if (info.outputShape.empty() && !isSameAutoPad) {
      crop = ConvTransposeCrop{pads[i], pads[i + numSpatialDims]};
    } else if (info.outputShape.empty() ? isKernelStatic
                                        : fullSize.has_value()) {
      int64_t totalPadding =
          info.outputShape.empty()
              ? std::max<int64_t>(
                    kernelExtent + info.outputPadding[i] - info.strides[i], 0)
              : *fullSize - info.outputShape[i];
      if (-totalPadding > getMaxZeroExtension(info, i))
        return rewriter.notifyMatchFailure(
            binder.op, "output_shape is too large for the input size");
      int64_t begin = 0;
      if (totalPadding > 0)
        begin = autoPad == "SAME_UPPER" ? totalPadding / 2
                                        : totalPadding - totalPadding / 2;
      crop = ConvTransposeCrop{begin, totalPadding - begin};
    }

    std::optional<int64_t> outputSize;
    if (!info.outputShape.empty())
      outputSize = info.outputShape[i];
    else if (crop && fullSize)
      outputSize = *fullSize - crop->begin - crop->end;
    if (outputSize && *outputSize < 0)
      return rewriter.notifyMatchFailure(binder.op,
                                         "the output size is negative");
    // The declared result type comes from ONNX shape inference, which
    // disagrees with the spec for SAME_* with output_padding. Reject a
    // mismatch instead of mistyping the convolution.
    if (outputSize && resultShape[i + 2] != Torch::kUnknownSize &&
        *outputSize != resultShape[i + 2])
      return rewriter.notifyMatchFailure(
          binder.op,
          "result size does not match the input, weight and attributes");
    info.crops.push_back(crop);
  }
  return info;
}

/// Crops the spatial axis `axis` of the transposed convolution `conv` as
/// matchConvTranspose does, for an axis whose total padding depends on a
/// dynamic input or kernel size. With `output_shape`, `conv` ends with the
/// largest zero extension that getMaxZeroExtension allows.
static Value cropConvTransposeAtRuntime(ConversionPatternRewriter &rewriter,
                                        Location loc,
                                        const ConvTransposeInfo &info,
                                        size_t axis, Value conv,
                                        Type croppedType) {
  int64_t dim = axis + 2;
  Value cstZero = Torch::ConstantIntOp::create(rewriter, loc, 0);
  Value convSize = Torch::getTensorDimSize(rewriter, conv, dim);
  bool hasOutputShape = !info.outputShape.empty();
  Value totalPadding, outputSize;
  if (hasOutputShape) {
    Value fullSize = Torch::AtenSubIntOp::create(
        rewriter, loc, convSize,
        Torch::ConstantIntOp::create(rewriter, loc,
                                     getMaxZeroExtension(info, axis)));
    outputSize =
        Torch::ConstantIntOp::create(rewriter, loc, info.outputShape[axis]);
    totalPadding =
        Torch::AtenSubIntOp::create(rewriter, loc, fullSize, outputSize);
  } else {
    // The full size is input * stride + kernelExtent + output_padding - stride,
    // so this is the clamped SAME_* total.
    Value inputSize = Torch::getTensorDimSize(rewriter, info.input, dim);
    Value sameSize = Torch::AtenMulIntOp::create(
        rewriter, loc, inputSize,
        Torch::ConstantIntOp::create(rewriter, loc, info.strides[axis]));
    totalPadding = Torch::PrimMaxIntOp::create(
        rewriter, loc,
        Torch::AtenSubIntOp::create(rewriter, loc, convSize, sameSize),
        cstZero);
    outputSize =
        Torch::AtenSubIntOp::create(rewriter, loc, convSize, totalPadding);
  }
  Value half = Torch::AtenFloordivIntOp::create(
      rewriter, loc, totalPadding,
      Torch::ConstantIntOp::create(rewriter, loc, 2));
  Value begin =
      info.autoPad == "SAME_UPPER"
          ? half
          : Torch::AtenSubIntOp::create(rewriter, loc, totalPadding, half);
  // A negative total from `output_shape` keeps the whole full output and takes
  // the extension from the zeros after it.
  if (hasOutputShape)
    begin = Torch::PrimMaxIntOp::create(rewriter, loc, begin, cstZero);
  Value end = Torch::AtenAddIntOp::create(rewriter, loc, begin, outputSize);

  // These are the checks that matchConvTranspose does for static sizes. An
  // `output_shape` that ends past the zero extension is too large for ONNX
  // Runtime, and the SAME_* clamp gives less than the declared size for a
  // kernel smaller than the stride.
  int64_t declaredSize = info.resultType.getSizes()[dim];
  if (hasOutputShape) {
    Value isInBounds = Torch::AtenLeIntOp::create(rewriter, loc, end, convSize);
    Torch::RuntimeAssertOp::create(
        rewriter, loc, isInBounds,
        rewriter.getStringAttr(
            "onnx.ConvTranspose output_shape is too large for the input size"));
  } else if (declaredSize != Torch::kUnknownSize) {
    Value isDeclaredSize = Torch::AtenEqIntOp::create(
        rewriter, loc, outputSize,
        Torch::ConstantIntOp::create(rewriter, loc, declaredSize));
    Torch::RuntimeAssertOp::create(
        rewriter, loc, isDeclaredSize,
        rewriter.getStringAttr("onnx.ConvTranspose result size does not match "
                               "the input, weight and attributes"));
  }
  Value cstDim = Torch::ConstantIntOp::create(rewriter, loc, dim);
  Value cstOne = Torch::ConstantIntOp::create(rewriter, loc, 1);
  return Torch::AtenSliceTensorOp::create(rewriter, loc, croppedType, conv,
                                          cstDim, begin, end, cstOne);
}

// Simple rewrites for the default domain.
// See: https://onnx.ai/onnx/operators/
// For operators that are effectively version invariant, we register with
// sinceVersion==1. We interpret this to include the following spec
// diffs that are irrelevant to this level of lowering:
//   * Supported element types.
//   * Limited broadcasting to full broadcasting support.
//
// There are a lot of spec revisions that basically generalized elementwise
// to be more normal and a direct translation vs a special case. This
// results in a lot of ONNX test cases that all reduce to the exact same
// thing here, so we simplify.
void mlir::torch::onnx_c::populateDefaultDomainAtoF(
    OnnxCustomOpConversionPattern &patterns) {
  patterns.onOp("Abs", 1,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenAbsOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  // Add became forward compatible with Torch in version 7.
  patterns.onOp(
      "Add", 7, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value lhs, rhs;
        if (binder.tensorOperands(lhs, rhs) ||
            binder.tensorResultType(resultType))
          return failure();
        Value const1 = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(), 1);
        rewriter.replaceOpWithNewOp<Torch::AtenAddTensorOp>(
            binder.op, resultType, lhs, rhs, const1);
        return success();
      });
  // TODO: AffineGrid
  patterns.onOp("And", 1,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value lhs, rhs;
                  if (binder.tensorOperands(lhs, rhs) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenLogicalAndOp>(
                      binder.op, resultType, lhs, rhs);
                  return success();
                });
  patterns.onOp(
      "ArgMax", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand;
        bool keepDims;
        int64_t axis;
        bool selectLastIndex;
        if (binder.tensorOperand(operand) ||
            binder.tensorResultType(resultType) ||
            binder.s64BoolAttr(keepDims, "keepdims", true) ||
            binder.s64IntegerAttr(axis, "axis", 0) ||
            binder.s64BoolAttr(selectLastIndex, "select_last_index", false))
          return failure();

        // ONNX allows negative axis.
        auto operandSizes =
            cast<Torch::ValueTensorType>(operand.getType()).getSizes();
        if (axis < 0)
          axis += operandSizes.size();

        Value constAxis = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            axis);
        Value constKeepDims = Torch::ConstantBoolOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::BoolType>(),
            rewriter.getBoolAttr(keepDims));

        if (selectLastIndex) {
          Value dims = createConstantIntList(binder, rewriter, {axis});
          auto operandTy = dyn_cast<Torch::ValueTensorType>(operand.getType());
          operand = Torch::AtenFlipOp::create(rewriter, binder.getLoc(),
                                              operandTy, operand, dims);
          Value argmax =
              Torch::AtenArgmaxOp::create(rewriter, binder.getLoc(), resultType,
                                          operand, constAxis, constKeepDims);
          Value offset = Torch::ConstantIntOp::create(rewriter, binder.getLoc(),
                                                      operandSizes[axis] - 1);
          Value alpha =
              Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 1);
          Value sub = Torch::AtenSubScalarOp::create(
              rewriter, binder.getLoc(), resultType, argmax, offset, alpha);
          rewriter.replaceOpWithNewOp<Torch::AtenAbsOp>(binder.op, resultType,
                                                        sub);
          return success();
        }

        rewriter.replaceOpWithNewOp<Torch::AtenArgmaxOp>(
            binder.op, resultType, operand, constAxis, constKeepDims);
        return success();
      });
  patterns.onOp(
      "ArgMin", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand;
        bool keepDims;
        int64_t axis;
        bool selectLastIndex;
        if (binder.tensorOperand(operand) ||
            binder.tensorResultType(resultType) ||
            binder.s64BoolAttr(keepDims, "keepdims", true) ||
            binder.s64IntegerAttr(axis, "axis", 0) ||
            binder.s64BoolAttr(selectLastIndex, "select_last_index", false))
          return failure();

        // ONNX allows negative axis.
        auto operandSizes =
            cast<Torch::ValueTensorType>(operand.getType()).getSizes();
        if (axis < 0)
          axis += operandSizes.size();

        Value constAxis = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            axis);
        Value constKeepDims = Torch::ConstantBoolOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::BoolType>(),
            rewriter.getBoolAttr(keepDims));

        if (selectLastIndex) {
          Value dims = createConstantIntList(binder, rewriter, {axis});
          auto operandTy = dyn_cast<Torch::ValueTensorType>(operand.getType());
          operand = Torch::AtenFlipOp::create(rewriter, binder.getLoc(),
                                              operandTy, operand, dims);
          Value argmin =
              Torch::AtenArgminOp::create(rewriter, binder.getLoc(), resultType,
                                          operand, constAxis, constKeepDims);
          Value offset = Torch::ConstantIntOp::create(rewriter, binder.getLoc(),
                                                      operandSizes[axis] - 1);
          Value alpha =
              Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 1);
          Value sub = Torch::AtenSubScalarOp::create(
              rewriter, binder.getLoc(), resultType, argmin, offset, alpha);
          rewriter.replaceOpWithNewOp<Torch::AtenAbsOp>(binder.op, resultType,
                                                        sub);
          return success();
        }

        rewriter.replaceOpWithNewOp<Torch::AtenArgminOp>(
            binder.op, resultType, operand, constAxis, constKeepDims);
        return success();
      });
  patterns.onOp("Asin", 7,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenAsinOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp("Asinh", 9,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenAsinhOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp("Atan", 7,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenAtanOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp("Atanh", 9,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenAtanhOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp("Acos", 7,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenAcosOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp("Acosh", 9,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenAcoshOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp(
      "BatchNormalization", 15,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value input, weight, bias, inputMean, inputVar;
        bool training;
        float momentum, eps;
        if (binder.tensorOperandAtIndex(input, 0) ||
            binder.tensorOperandAtIndex(weight, 1) ||
            binder.tensorOperandAtIndex(bias, 2) ||
            binder.tensorOperandAtIndex(inputMean, 3) ||
            binder.tensorOperandAtIndex(inputVar, 4) ||
            binder.f32FloatAttr(momentum, "momentum", 0.9f) ||
            binder.f32FloatAttr(eps, "epsilon", 1e-05f) ||
            binder.s64BoolAttr(training, "training_mode", 0) ||
            binder.tensorResultTypeAtIndex(resultType, 0))
          return failure();

        Location loc = binder.getLoc();
        Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
        Value cstMomentum = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(momentum));
        Value cstEps = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(eps));

        // When training_mode=False, the op outputs only Y, where
        // Y = (X - input_mean) / sqrt(input_var + epsilon) * scale +
        // B
        if (!training) {
          rewriter.replaceOpWithNewOp<Torch::AtenBatchNormOp>(
              binder.op, resultType, input, weight, bias, inputMean, inputVar,
              /*training=*/cstFalse, cstMomentum, cstEps,
              /*cudnn_enabled=*/cstFalse);
          return success();
        }

        Torch::ValueTensorType meanResultType, varResultType;
        if (binder.tensorResultTypeAtIndex(meanResultType, 1) ||
            binder.tensorResultTypeAtIndex(varResultType, 2))
          return failure();

        // When training_mode=True, the outputs are as follows:
        // Y, running_mean, running_var.
        // Y = (X - current_mean) / sqrt(current_var + epsilon) *
        // scale + B
        // running_mean = input_mean * momentum + current_mean * (1 -
        // momentum)
        // running_var = input_var * momentum + current_var * (1 -
        // momentum)
        // and
        // current_mean = ReduceMean(X, axis=all_except_channel_index)
        // current_var = ReduceVar(X, axis=all_except_channel_index)

        Torch::ValueTensorType inputType =
            cast<Torch::ValueTensorType>(input.getType());
        if (!inputType.hasSizes())
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: expected input to have sizes");

        // Computing current_mean and current_var.
        int64_t inputRank = inputType.getSizes().size();
        // Reduce all dimensions except channel dim.
        SmallVector<Value> dimsToReduce;
        for (int64_t i = 0; i < inputRank; i++) {
          if (i != 1)
            dimsToReduce.push_back(
                Torch::ConstantIntOp::create(rewriter, binder.getLoc(), i));
        }
        Value reduceDimsList = Torch::PrimListConstructOp::create(
            rewriter, binder.getLoc(),
            Torch::ListType::get(Torch::IntType::get(binder.op->getContext())),
            dimsToReduce);
        Value noneVal =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value currentMean = Torch::AtenMeanDimOp::create(
            rewriter, loc, meanResultType, input, reduceDimsList,
            /*keepdim=*/cstFalse,
            /*dtype=*/noneVal);
        Value currentVar = Torch::AtenVarDimOp::create(
            rewriter, loc, varResultType, input, reduceDimsList,
            /*unbiased=*/cstFalse,
            /*keepdim=*/cstFalse);

        // Computing running_mean.
        Value inputMeanMulMomentum = Torch::AtenMulScalarOp::create(
            rewriter, loc, meanResultType, inputMean, cstMomentum);
        Value currentMeanMulMomentum = Torch::AtenMulScalarOp::create(
            rewriter, loc, varResultType, currentMean, cstMomentum);
        Value constantOne = Torch::ConstantIntOp::create(rewriter, loc, 1);
        Value inpMeanMMSubCurMeanMM = Torch::AtenSubTensorOp::create(
            rewriter, loc, meanResultType, inputMeanMulMomentum,
            currentMeanMulMomentum, constantOne);
        Value runningMean = Torch::AtenAddTensorOp::create(
            rewriter, loc, meanResultType, inpMeanMMSubCurMeanMM, currentMean,
            constantOne);

        // Computing running_var.
        Value inputVarMulMomentum = Torch::AtenMulScalarOp::create(
            rewriter, loc, varResultType, inputVar, cstMomentum);
        Value currentVarMulMomentum = Torch::AtenMulScalarOp::create(
            rewriter, loc, varResultType, currentVar, cstMomentum);
        Value inpVarMMSubCurVarMM = Torch::AtenSubTensorOp::create(
            rewriter, loc, varResultType, inputVarMulMomentum,
            currentVarMulMomentum, constantOne);
        Value runningVar = Torch::AtenAddTensorOp::create(
            rewriter, loc, varResultType, inpVarMMSubCurVarMM, currentVar,
            constantOne);

        // Computing Y.
        Value y = Torch::AtenBatchNormOp::create(
            rewriter, loc, resultType, input, weight, bias, currentMean,
            currentVar,
            /*training=*/cstFalse, cstMomentum, cstEps,
            /*cudnn_enabled=*/cstFalse);

        rewriter.replaceOp(binder.op, {y, runningMean, runningVar});
        return success();
      });
  patterns.onOp(
      "AveragePool", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand;
        bool ceilMode, countIncludePad;
        std::string autoPad;
        if (binder.tensorOperand(operand) ||
            binder.s64BoolAttr(ceilMode, "ceil_mode", false) ||
            binder.s64BoolAttr(countIncludePad, "count_include_pad", false) ||
            binder.customOpNameStringAttr(autoPad, "auto_pad", "NOTSET") ||
            binder.tensorResultType(resultType))
          return rewriter.notifyMatchFailure(
              binder.op, "operand/ceil_mode/count_include_pad/auto_pad/"
                         "resultType bind failure");

        // Determine the rank of input tensor.
        std::optional<unsigned> maybeRank = Torch::getTensorRank(operand);
        if (!maybeRank)
          return rewriter.notifyMatchFailure(binder.op,
                                             "Unimplemented: unranked tensor");
        unsigned rank = *maybeRank;

        int64_t spatialRank = rank - 2;
        SmallVector<int64_t> kernel, padding, strides, dilations;

        if (binder.s64IntegerArrayAttr(kernel, "kernel_shape", {}))
          return rewriter.notifyMatchFailure(binder.op,
                                             "kernel_shape bind failure");
        if (kernel.size() != static_cast<size_t>(spatialRank))
          return rewriter.notifyMatchFailure(
              binder.op, "kernel list size does not match the number of axes");

        if (binder.s64IntegerArrayAttr(padding, "pads", {}))
          return rewriter.notifyMatchFailure(binder.op, "pads bind failure");
        if (!padding.empty() &&
            padding.size() != static_cast<size_t>(2 * spatialRank))
          return rewriter.notifyMatchFailure(
              binder.op, "padding list must contain (begin,end) pair for each "
                         "spatial axis");

        if (binder.s64IntegerArrayAttr(strides, "strides", {}))
          return rewriter.notifyMatchFailure(binder.op, "strides bind failure");
        if (!strides.empty() &&
            strides.size() != static_cast<size_t>(spatialRank))
          return rewriter.notifyMatchFailure(
              binder.op, "strides list size does not match the number of axes");

        if (binder.s64IntegerArrayAttr(dilations, "dilations", {}))
          return rewriter.notifyMatchFailure(binder.op,
                                             "dilations bind failure");

        // set default values for padding, strides, and dilations.
        if (padding.empty())
          padding.resize(spatialRank, 0);
        if (strides.empty())
          strides.resize(spatialRank, 1);
        if (dilations.empty())
          dilations.resize(spatialRank, 1);

        // Padding for the beginning and ending along each spatial axis, it can
        // take any value greater than or equal to 0. The value represent the
        // number of pixels added to the beginning and end part of the
        // corresponding axis. pads format should be as follow [x1_begin,
        // x2_begin…x1_end, x2_end,…], where xi_begin the number of pixels added
        // at the beginning of axis i and xi_end, the number of pixels added at
        // the end of axis i.
        auto inputTensorType = cast<Torch::ValueTensorType>(operand.getType());
        if (autoPad != "NOTSET" && autoPad != "VALID") {
          const bool isSameLower = autoPad == "SAME_LOWER";
          ArrayRef<int64_t> inputShape = inputTensorType.getSizes();
          padding.resize_for_overwrite(2 * spatialRank);
          for (unsigned dimIdx = 0; dimIdx < spatialRank; dimIdx++) {
            const int64_t dilatedKernelSize =
                dilations[dimIdx] * (kernel[dimIdx] - 1) + 1;
            int64_t totalPad = ((inputShape[dimIdx + 2] + strides[dimIdx] - 1) /
                                    strides[dimIdx] -
                                1) *
                                   strides[dimIdx] +
                               dilatedKernelSize - inputShape[dimIdx + 2];
            totalPad = totalPad >= 0 ? totalPad : 0;
            padding[dimIdx] =
                isSameLower ? ((totalPad + 1) / 2) : (totalPad / 2);
            padding[spatialRank + dimIdx] = totalPad - padding[dimIdx];
          }
        }

        // ONNX ceil_mode splits the ceil slack between the leading and trailing
        // edges; PyTorch (aten.avg_pool) appends it to the trailing edge only,
        // so passing ceil_mode through is ONNX-wrong when ceil grows the
        // output. Resolve the split into explicit padding + floor mode instead.
        ArrayRef<int64_t> spatialShape =
            inputTensorType.getSizes().drop_front(2);
        auto isDynamicDim = [](int64_t d) { return d == Torch::kUnknownSize; };
        // In ceil mode ONNX drops any trailing window that would begin entirely
        // inside the padding. The result type reflects that drop (shape
        // inference applied it), so use it as the output extent -- the injected
        // padding below is sized to reproduce it.
        ArrayRef<int64_t> resultSpatialShape =
            resultType.getSizes().drop_front(2);
        // The static "bake the split into the pad attr" branch below needs both
        // the input and the result extent of every spatial dim; if either is
        // unknown, take the runtime `constant_pad_nd` path (buildSplitPadList
        // handles the mixed case per dim).
        bool anyDynamicSpatial = llvm::any_of(spatialShape, isDynamicDim) ||
                                 llvm::any_of(resultSpatialShape, isDynamicDim);

        // Expand a collapsed one-value-per-dim padding (used when the input
        // pads are symmetric) into the explicit per-dim begin/end form the ceil
        // split needs: padding[i] = begin, padding[i + spatialRank] = end.
        auto toBeginEndPadding = [spatialRank](SmallVector<int64_t> &pads) {
          if (pads.size() != static_cast<size_t>(spatialRank))
            return;
          pads.resize_for_overwrite(2 * spatialRank);
          for (int i = spatialRank - 1; i >= 0; --i)
            pads[i + spatialRank] = pads[i];
        };

        // Resolve the ONNX ceil split for one static spatial dim: the extra
        // ceil extent (actualPadded - inDim - pBegin - pEnd) is halved onto the
        // leading edge and the remainder onto the trailing edge. Updates pBegin
        // / pEnd in place. Kept as the single source of the static split so the
        // two static call sites below cannot drift (an earlier divergence
        // between them was a bug). Requires inDim and outDim to be static.
        auto staticSplitPad = [](int64_t inDim, int64_t outDim, int64_t stride,
                                 int64_t dilatedKernel, int64_t &pBegin,
                                 int64_t &pEnd) {
          int64_t actualPadded = (outDim - 1) * stride + dilatedKernel;
          int64_t extra = actualPadded - inDim - pBegin - pEnd;
          if (extra > 0) {
            pBegin += extra / 2;
            pEnd += extra - extra / 2;
          }
        };

        // Build the aten.constant_pad_nd pad list for the ONNX ceil split
        // (begin = p + extra/2, end = p + extra - extra/2), emitted as runtime
        // arithmetic for dynamic dims and constants otherwise. Order is
        // innermost spatial dim first.
        auto buildSplitPadList = [&]() -> Value {
          Location loc = binder.getLoc();
          SmallVector<int64_t> normPad(padding);
          toBeginEndPadding(normPad);
          // Per spatial dim, outermost first: [beginPad, endPad].
          SmallVector<Value> padPairsFront;
          for (int i = 0; i < spatialRank; ++i) {
            int64_t dilatedKernel = dilations[i] * (kernel[i] - 1) + 1;
            int64_t stride = strides[i];
            int64_t pBeginI = normPad[i];
            int64_t pEndI = normPad[i + spatialRank];
            if (!isDynamicDim(spatialShape[i]) &&
                !isDynamicDim(resultSpatialShape[i])) {
              staticSplitPad(spatialShape[i], resultSpatialShape[i], stride,
                             dilatedKernel, pBeginI, pEndI);
              padPairsFront.push_back(
                  Torch::ConstantIntOp::create(rewriter, loc, pBeginI));
              padPairsFront.push_back(
                  Torch::ConstantIntOp::create(rewriter, loc, pEndI));
            } else {
              // Dynamic dim: emit the split as runtime int arithmetic.
              Value cstZeroInt = Torch::ConstantIntOp::create(rewriter, loc, 0);
              Value cstTwoInt = Torch::ConstantIntOp::create(rewriter, loc, 2);
              Value cstStride =
                  Torch::ConstantIntOp::create(rewriter, loc, stride);
              Value cstDilatedKernel =
                  Torch::ConstantIntOp::create(rewriter, loc, dilatedKernel);
              Value cstStaticPad =
                  Torch::ConstantIntOp::create(rewriter, loc, pBeginI + pEndI);
              Value pBegin =
                  Torch::ConstantIntOp::create(rewriter, loc, pBeginI);
              Value pEnd = Torch::ConstantIntOp::create(rewriter, loc, pEndI);
              Value inDim = Torch::getTensorDimSize(rewriter, operand, i + 2);
              Value padded = Torch::AtenAddIntOp::create(rewriter, loc, inDim,
                                                         cstStaticPad);
              Value numer = Torch::AtenSubIntOp::create(rewriter, loc, padded,
                                                        cstDilatedKernel);
              // outDimMinusOne = ceildiv(numer, stride) = (numer+stride-1) /
              // stride
              Value strideMinusOne = Torch::AtenSubIntOp::create(
                  rewriter, loc, cstStride,
                  Torch::ConstantIntOp::create(rewriter, loc, 1));
              Value ceilNumer = Torch::AtenAddIntOp::create(
                  rewriter, loc, numer, strideMinusOne);
              Value outDimMinusOne = Torch::AtenFloordivIntOp::create(
                  rewriter, loc, ceilNumer, cstStride);
              // Drop the trailing ceil window when it starts in the padding:
              // outDimMinusOne -= (outDimMinusOne*stride >= inDim + pBegin).
              Value startLast = Torch::AtenMulIntOp::create(
                  rewriter, loc, outDimMinusOne, cstStride);
              Value inDimPlusPBegin =
                  Torch::AtenAddIntOp::create(rewriter, loc, inDim, pBegin);
              Value dropCond = Torch::AtenGeIntOp::create(
                  rewriter, loc, startLast, inDimPlusPBegin);
              Value dropInt =
                  Torch::AtenIntBoolOp::create(rewriter, loc, dropCond);
              outDimMinusOne = Torch::AtenSubIntOp::create(
                  rewriter, loc, outDimMinusOne, dropInt);
              Value actualPadded = Torch::AtenMulIntOp::create(
                  rewriter, loc, outDimMinusOne, cstStride);
              actualPadded = Torch::AtenAddIntOp::create(
                  rewriter, loc, actualPadded, cstDilatedKernel);
              Value extra = Torch::AtenSubIntOp::create(rewriter, loc,
                                                        actualPadded, padded);
              extra =
                  Torch::PrimMaxIntOp::create(rewriter, loc, extra, cstZeroInt);
              Value half = Torch::AtenFloordivIntOp::create(rewriter, loc,
                                                            extra, cstTwoInt);
              Value newBegin =
                  Torch::AtenAddIntOp::create(rewriter, loc, pBegin, half);
              Value otherHalf =
                  Torch::AtenSubIntOp::create(rewriter, loc, extra, half);
              Value newEnd =
                  Torch::AtenAddIntOp::create(rewriter, loc, pEnd, otherHalf);
              padPairsFront.push_back(newBegin);
              padPairsFront.push_back(newEnd);
            }
          }
          // Reverse dim order for constant_pad_nd (innermost first).
          SmallVector<Value> padListVals;
          for (int i = spatialRank - 1; i >= 0; --i) {
            padListVals.push_back(padPairsFront[2 * i]);
            padListVals.push_back(padPairsFront[2 * i + 1]);
          }
          Type intListType = Torch::ListType::get(
              Torch::IntType::get(binder.op->getContext()));
          return Torch::PrimListConstructOp::create(rewriter, loc, intListType,
                                                    padListVals);
        };

        // The ceil-resolution branches below emit rank-specific pools; bail
        // before creating any IR if the rank is unsupported.
        if (ceilMode && rank != 3 && rank != 4 && rank != 5)
          return rewriter.notifyMatchFailure(
              binder.op, "unsupported rank for AveragePool");

        if (ceilMode && countIncludePad && anyDynamicSpatial) {
          // Dynamic dim: the split depends on the runtime extent, so
          // materialize it as an aten.constant_pad_nd (runtime pad amounts) in
          // front of a floor-mode zero-padded pool. count_include_pad=1 counts
          // the injected zeros in the divisor, matching ONNX.
          Location loc = binder.getLoc();
          Value padList = buildSplitPadList();
          Value cstZeroFloat = Torch::ConstantFloatOp::create(
              rewriter, loc, rewriter.getF64FloatAttr(0.0));
          SmallVector<int64_t> paddedSizes(inputTensorType.getSizes());
          for (unsigned i = 0; i < spatialRank; ++i)
            paddedSizes[i + 2] = Torch::kUnknownSize;
          Type paddedType = inputTensorType.getWithSizesAndDtype(
              paddedSizes, inputTensorType.getOptionalDtype());
          operand = Torch::AtenConstantPadNdOp::create(
              rewriter, loc, paddedType, operand, padList, cstZeroFloat);
          padding.assign(spatialRank, 0);
          ceilMode = false;
        } else if (ceilMode && countIncludePad) {
          // Static dim: bake the ONNX split into the pool's asymmetric padding
          // attr, then emit floor mode.
          toBeginEndPadding(padding);
          for (int i = 0; i < spatialRank; ++i) {
            int64_t dilatedKernel = dilations[i] * (kernel[i] - 1) + 1;
            staticSplitPad(spatialShape[i], resultSpatialShape[i], strides[i],
                           dilatedKernel, padding[i], padding[i + spatialRank]);
          }
          ceilMode = false;
        } else if (ceilMode && !countIncludePad) {
          // count_include_pad=0: the divisor is the valid (non-pad) element
          // count, which
          // explicit padding cannot express. Decompose into a ones-mask ratio
          //   avg_pool(pad(input), count_include_pad=1)
          //     / avg_pool(pad(ones_like), count_include_pad=1)
          // so the full-kernel divisor cancels, leaving sum_valid/count_valid
          // (all-pad windows give 0/0 = NaN, matching ONNX).
          Location loc = binder.getLoc();
          Value padList = buildSplitPadList();
          Value cstZeroFloat = Torch::ConstantFloatOp::create(
              rewriter, loc, rewriter.getF64FloatAttr(0.0));
          Value cstNoneV = Torch::ConstantNoneOp::create(rewriter, loc);
          Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
          Value cstTrue = Torch::ConstantBoolOp::create(rewriter, loc, true);

          SmallVector<int64_t> paddedSizes(inputTensorType.getSizes());
          for (unsigned i = 0; i < spatialRank; ++i)
            paddedSizes[i + 2] = Torch::kUnknownSize;
          Type paddedType = inputTensorType.getWithSizesAndDtype(
              paddedSizes, inputTensorType.getOptionalDtype());

          Value paddedInput = Torch::AtenConstantPadNdOp::create(
              rewriter, loc, paddedType, operand, padList, cstZeroFloat);
          Value ones = Torch::AtenOnesLikeOp::create(
              rewriter, loc, inputTensorType, operand, cstNoneV, cstNoneV,
              cstNoneV, cstNoneV, cstNoneV);
          Value paddedOnes = Torch::AtenConstantPadNdOp::create(
              rewriter, loc, paddedType, ones, padList, cstZeroFloat);

          SmallVector<int64_t> stridesDilations = strides;
          stridesDilations.append(dilations);
          Value kernelSizeList =
              createConstantIntList(binder, rewriter, kernel);
          Value stridesDilationsList =
              createConstantIntList(binder, rewriter, stridesDilations);
          SmallVector<int64_t> zeroPad(spatialRank, 0);
          Value zeroPadList = createConstantIntList(binder, rewriter, zeroPad);

          auto emitPool = [&](Value in) -> Value {
            if (rank == 3)
              return Torch::AtenAvgPool1dOp::create(
                  rewriter, loc, resultType, in, kernelSizeList,
                  stridesDilationsList, zeroPadList, cstFalse, cstTrue);
            if (rank == 4)
              return Torch::AtenAvgPool2dOp::create(
                  rewriter, loc, resultType, in, kernelSizeList,
                  stridesDilationsList, zeroPadList, cstFalse, cstTrue,
                  /*divisor_override=*/cstNoneV);
            return Torch::AtenAvgPool3dOp::create(
                rewriter, loc, resultType, in, kernelSizeList,
                stridesDilationsList, zeroPadList, cstFalse, cstTrue,
                /*divisor_override=*/cstNoneV);
          };
          Value num = emitPool(paddedInput);
          Value den = emitPool(paddedOnes);
          rewriter.replaceOpWithNewOp<Torch::AtenDivTensorOp>(
              binder.op, resultType, num, den);
          return success();
        }

        // If the padding is symmetric then we don't need seperate low/high
        // padding values.
        if (padding.size() == static_cast<size_t>(2 * spatialRank)) {
          bool equal = true;
          for (int i = 0; i < spatialRank; ++i) {
            equal = equal && (padding[i] == padding[i + spatialRank]);
          }
          if (equal)
            padding.resize(spatialRank);
        }

        // Since the PyTorch AvgPool op does not contain the `dilation` arg,
        // hence we use the trick of encoding dilation into strides. Then,
        // during the torch->linalg lowering of the `AvgPool` op we decode the
        // `strides` arg into strides values followed by dilation like:
        // [strideDim1,strideDim2,...,dilationDim1,dilationDim2,...]
        SmallVector<int64_t> stridesDilations = strides;
        stridesDilations.append(dilations);

        Value kernelSizeList = createConstantIntList(binder, rewriter, kernel);
        Value paddingList = createConstantIntList(binder, rewriter, padding);
        Value stridesDilationsList =
            createConstantIntList(binder, rewriter, stridesDilations);
        Value cstCeilMode =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), ceilMode);
        Value cstCountIncludePad = Torch::ConstantBoolOp::create(
            rewriter, binder.getLoc(), countIncludePad);
        Value cstNone =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());

        if (rank == 3) {
          rewriter.replaceOpWithNewOp<Torch::AtenAvgPool1dOp>(
              binder.op, resultType, operand, kernelSizeList,
              stridesDilationsList, paddingList, cstCeilMode,
              cstCountIncludePad);
          return success();
        } else if (rank == 4) {
          rewriter.replaceOpWithNewOp<Torch::AtenAvgPool2dOp>(
              binder.op, resultType, operand, kernelSizeList,
              stridesDilationsList, paddingList, cstCeilMode,
              cstCountIncludePad,
              /*divisor_override=*/cstNone);
          return success();
        } else if (rank == 5) {
          rewriter.replaceOpWithNewOp<Torch::AtenAvgPool3dOp>(
              binder.op, resultType, operand, kernelSizeList,
              stridesDilationsList, paddingList, cstCeilMode,
              cstCountIncludePad,
              /*divisor_override=*/cstNone);
          return success();
        }
        return failure();
      });
  patterns.onOp(
      "Bernoulli", 15,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value input;
        int64_t dtypeIntOnnx;
        if (binder.tensorOperand(input) ||
            binder.s64IntegerAttr(dtypeIntOnnx, "dtype", -1) ||
            binder.tensorResultType(resultType))
          return failure();

        SmallString<64> name("torch.onnx.");
        name.append("seed");
        auto attr = binder.op->getAttr(name);
        if (attr) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented: support not present for seed attribute");
        }

        Value none = Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value bernoulli = Torch::AtenBernoulliOp::create(
            rewriter, binder.getLoc(), input.getType(), input,
            /*generator=*/none);

        if (dtypeIntOnnx == -1) {
          // True, if dtype attribute value is not present.
          rewriter.replaceOp(binder.op, bernoulli);
          return success();
        }
        std::optional<int64_t> dtypeIntTorch =
            onnxDtypeIntToTorchDtypeInt(dtypeIntOnnx);
        if (!dtypeIntTorch.has_value()) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented support for the given dtype conversion");
        }
        Value constDtype = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), dtypeIntTorch.value());
        Value cstFalse =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), false);
        rewriter.replaceOpWithNewOp<Torch::AtenToDtypeOp>(
            binder.op, resultType, bernoulli, constDtype,
            /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
            /*memory_format=*/none);
        return success();
      });
  patterns.onOp(
      "BitShift", 11, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value lhs, rhs;
        std::string direction;
        if (binder.tensorOperands(lhs, rhs) ||
            binder.tensorResultType(resultType) ||
            binder.customOpNameStringAttr(direction, "direction", ""))
          return failure();
        if (direction == "LEFT") {
          rewriter.replaceOpWithNewOp<Torch::AtenBitwiseLeftShiftTensorOp>(
              binder.op, resultType, lhs, rhs);
        } else {
          rewriter.replaceOpWithNewOp<Torch::AtenBitwiseRightShiftTensorOp>(
              binder.op, resultType, lhs, rhs);
        }
        return success();
      });
  patterns.onOp("BitwiseAnd", 18,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value lhs, rhs;
                  std::string direction;
                  if (binder.tensorOperands(lhs, rhs) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenBitwiseAndTensorOp>(
                      binder.op, resultType, lhs, rhs);
                  return success();
                });
  patterns.onOp("BitwiseOr", 18,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value lhs, rhs;
                  std::string direction;
                  if (binder.tensorOperands(lhs, rhs) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenBitwiseOrTensorOp>(
                      binder.op, resultType, lhs, rhs);
                  return success();
                });
  patterns.onOp("BitwiseNot", 18,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenBitwiseNotOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp("BitwiseXor", 18,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value lhs, rhs;
                  std::string direction;
                  if (binder.tensorOperands(lhs, rhs) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenBitwiseXorTensorOp>(
                      binder.op, resultType, lhs, rhs);
                  return success();
                });
  patterns.onOp(
      "Cast", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand;
        int64_t dtypeIntOnnx;
        if (binder.tensorOperand(operand) ||
            binder.s64IntegerAttr(dtypeIntOnnx, "to") ||
            binder.tensorResultType(resultType))
          return failure();

        std::optional<int64_t> dtypeIntTorch =
            onnxDtypeIntToTorchDtypeInt(dtypeIntOnnx);
        if (!dtypeIntTorch.has_value()) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented support for the given dtype conversion");
        }
        Value constDtype = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), dtypeIntTorch.value());
        Value none = Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value cstFalse =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), false);
        rewriter.replaceOpWithNewOp<Torch::AtenToDtypeOp>(
            binder.op, resultType, operand, constDtype,
            /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
            /*memory_format=*/none);
        return success();
      });
  patterns.onOp(
      "CastLike", 15, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value input, target;
        if (binder.tensorOperands(input, target) ||
            binder.tensorResultType(resultType))
          return failure();

        // TODO: Add support to handle the `saturate` attribute.
        // Ignoring it right now, since it's only using during the float8
        // conversions which are not supported in Torch-MLIR right now.

        Torch::ValueTensorType targetTy =
            cast<Torch::ValueTensorType>(target.getType());
        if (!targetTy.hasDtype()) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "target tensor must have a dtype");
        }
        Type targetDtype = targetTy.getDtype();
        Value constDtype = Torch::getDtypeIntValueForType(
            rewriter, binder.getLoc(), targetDtype);
        Value none = Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value cstFalse =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), false);
        rewriter.replaceOpWithNewOp<Torch::AtenToDtypeOp>(
            binder.op, resultType, input, constDtype,
            /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
            /*memory_format=*/none);
        return success();
      });
  patterns.onOp("Ceil", 13,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenCeilOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp(
      "Celu", 12, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand;
        float alpha;
        if (binder.tensorOperand(operand) ||
            binder.tensorResultType(resultType) ||
            binder.f32FloatAttr(alpha, "alpha", 1.0f))
          return failure();
        // exp(x/alpha)
        Value constAlpha = Torch::ConstantFloatOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
            rewriter.getF64FloatAttr(alpha));
        Value xDivAlpha = Torch::AtenDivScalarOp::create(
            rewriter, binder.getLoc(), resultType, operand, constAlpha);
        Value expXDivAlpha = Torch::AtenExpOp::create(rewriter, binder.getLoc(),
                                                      resultType, xDivAlpha);
        // alpha * (exp(x/alpha) - 1)
        Value constantOne =
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 1);
        Value subOne = Torch::AtenSubScalarOp::create(rewriter, binder.getLoc(),
                                                      resultType, expXDivAlpha,
                                                      constantOne, constantOne);
        Value mulAlpha = Torch::AtenMulScalarOp::create(
            rewriter, binder.getLoc(), resultType, subOne, constAlpha);
        Value constantZero =
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 0);
        Value zeroTensor = createRank0Tensor(rewriter, binder.getLoc(),
                                             resultType, constantZero);
        // min(0, alpha * (exp(x/alpha) - 1))
        Value minExpression = Torch::AtenMinimumOp::create(
            rewriter, binder.getLoc(), resultType, zeroTensor, mulAlpha);

        // max(0, x)
        Value maxExpression = Torch::AtenMaximumOp::create(
            rewriter, binder.getLoc(), resultType, zeroTensor, operand);
        // max(0,x) + min(0, alpha * (exp(x/alpha) - 1))
        rewriter.replaceOpWithNewOp<Torch::AtenAddTensorOp>(
            binder.op, resultType, maxExpression, minExpression, constantOne);
        return success();
      });
  patterns.onOp(
      "CenterCropPad", 18,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value input, shape;
        if (binder.tensorOperands(input, shape) ||
            binder.tensorResultType(resultType))
          return failure();

        auto inputTy = cast<Torch::ValueTensorType>(input.getType());
        SmallVector<int64_t> inputShape(inputTy.getSizes());
        SmallVector<int64_t> resultShape(resultType.getSizes());
        int64_t rank = inputShape.size();

        SmallVector<int64_t> axes, defaultAxes(rank);
        std::iota(defaultAxes.begin(), defaultAxes.end(), 0);
        if (binder.s64IntegerArrayAttr(axes, "axes", defaultAxes)) {
          return failure();
        }
        int64_t axesSize = axes.size();

        Value none = Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value cstZero =
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 0);
        Value cstOne =
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 1);
        Value cstTwo =
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 2);
        auto scalarTensorType = rewriter.getType<Torch::ValueTensorType>(
            ArrayRef<int64_t>{}, rewriter.getIntegerType(64, /*signed*/ 1));
        auto selectTensorType = rewriter.getType<Torch::ValueTensorType>(
            ArrayRef<int64_t>{1}, rewriter.getIntegerType(64, /*signed*/ 1));

        int64_t lastChangeDim = 0;
        llvm::SmallVector<int64_t> interShape(inputShape);
        for (int i = 0; i < rank; i++) {
          if (inputShape[i] != resultShape[i]) {
            interShape[i] = -1;
            lastChangeDim = i;
          }
          if (interShape[i] == ShapedType::kDynamic)
            interShape[i] = Torch::kUnknownSize;
        }
        auto interType = rewriter.getType<Torch::ValueTensorType>(
            interShape, resultType.getOptionalDtype());

        Value modeVal = Torch::ConstantStrOp::create(
            rewriter, binder.getLoc(), rewriter.getStringAttr("floor"));
        for (int i = 0; i < axesSize; i++) {
          if (axes[i] < 0)
            axes[i] += rank;
          if (inputShape[axes[i]] == resultShape[axes[i]])
            continue;

          auto opType = axes[i] == lastChangeDim ? resultType : interType;
          Value axis =
              Torch::ConstantIntOp::create(rewriter, binder.getLoc(), axes[i]);
          Value k = Torch::ConstantIntOp::create(rewriter, binder.getLoc(), i);
          Value kTensor = Torch::PrimNumToTensorScalarOp::create(
              rewriter, binder.getLoc(), scalarTensorType, k);
          Value sel = Torch::AtenIndexSelectOp::create(
              rewriter, binder.getLoc(), selectTensorType, shape, cstZero,
              kTensor);
          Value outputDimSize = Torch::AtenItemOp::create(
              rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
              sel);
          Value inputDimSize = Torch::AtenSizeIntOp::create(
              rewriter, binder.getLoc(), input,
              Torch::ConstantIntOp::create(rewriter, binder.getLoc(), axes[i]));

          if (inputShape[axes[i]] > resultShape[axes[i]]) {
            Value sub = Torch::AtenSubIntOp::create(
                rewriter, binder.getLoc(), inputDimSize, outputDimSize);
            Value subTensor = Torch::PrimNumToTensorScalarOp::create(
                rewriter, binder.getLoc(), scalarTensorType, sub);
            Value div = Torch::AtenDivScalarModeOp::create(
                rewriter, binder.getLoc(), scalarTensorType, subTensor, cstTwo,
                modeVal);
            Value start = Torch::AtenItemOp::create(
                rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
                div);
            Value end = Torch::AtenAddIntOp::create(rewriter, binder.getLoc(),
                                                    start, outputDimSize);
            input = Torch::AtenSliceTensorOp::create(rewriter, binder.getLoc(),
                                                     opType, input, axis, start,
                                                     end, cstOne);
          } else {
            Value sub = Torch::AtenSubIntOp::create(
                rewriter, binder.getLoc(), outputDimSize, inputDimSize);
            Value subTensor = Torch::PrimNumToTensorScalarOp::create(
                rewriter, binder.getLoc(), scalarTensorType, sub);
            Value div = Torch::AtenDivScalarModeOp::create(
                rewriter, binder.getLoc(), scalarTensorType, subTensor, cstTwo,
                modeVal);
            Value start = Torch::AtenItemOp::create(
                rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
                div);
            Value end = Torch::AtenAddIntOp::create(rewriter, binder.getLoc(),
                                                    start, inputDimSize);

            SmallVector<Value> zerosShapeValues;
            for (int j = 0; j < rank; j++) {
              if (j == axes[i]) {
                zerosShapeValues.push_back(outputDimSize);
              } else {
                Value dimSize = Torch::AtenSizeIntOp::create(
                    rewriter, binder.getLoc(), input,
                    Torch::ConstantIntOp::create(rewriter, binder.getLoc(), j));
                zerosShapeValues.push_back(dimSize);
              }
            }
            Value zerosShapeList = Torch::PrimListConstructOp::create(
                rewriter, binder.getLoc(),
                rewriter.getType<Torch::ListType>(
                    rewriter.getType<Torch::IntType>()),
                zerosShapeValues);
            Value zeros = Torch::AtenZerosOp::create(rewriter, binder.getLoc(),
                                                     opType, zerosShapeList,
                                                     none, none, none, none);
            input = Torch::AtenSliceScatterOp::create(rewriter, binder.getLoc(),
                                                      opType, zeros, input,
                                                      axis, start, end, cstOne);
          }
        }

        rewriter.replaceOp(binder.op, input);
        return success();
      });
  patterns.onOp(
      "Clip", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        // https://onnx.ai/onnx/operators/onnx__Clip.html

        // Inputs and outputs must be tensors.
        Value source;
        Torch::ValueTensorType resultType;
        if (binder.tensorOperandAtIndex(source, 0) ||
            binder.tensorResultType(resultType)) {
          return failure();
        }

        // Min and max can be args (version 11+) or attributes (version 6-).
        // They default to numeric_limits::lowest() and numeric_limits::max().
        Value min;
        Value max;
        if (binder.op->getNumOperands() >= 2)
          min = binder.op->getOperand(1);
        if (binder.op->getNumOperands() == 3)
          max = binder.op->getOperand(2);

        // Note: attribute versions of the op only support float types.
        auto resultDtype = resultType.getDtype();
        if (!min && binder.op->hasAttr("torch.onnx.min")) {
          float minValue;
          if (binder.f32FloatAttr(minValue, "min",
                                  std::numeric_limits<float>::lowest()))
            return failure();
          auto minSplatAttr = SplatElementsAttr::get(
              resultType.toBuiltinTensor(),
              rewriter.getFloatAttr(resultDtype, minValue));
          min = Torch::ValueTensorLiteralOp::create(rewriter, binder.getLoc(),
                                                    resultType, minSplatAttr);
        }
        if (!max && binder.op->hasAttr("torch.onnx.max")) {
          float maxValue;
          if (binder.f32FloatAttr(maxValue, "max",
                                  std::numeric_limits<float>::max()))
            return failure();
          auto maxSplatAttr = SplatElementsAttr::get(
              resultType.toBuiltinTensor(),
              rewriter.getFloatAttr(resultDtype, maxValue));
          max = Torch::ValueTensorLiteralOp::create(rewriter, binder.getLoc(),
                                                    resultType, maxSplatAttr);
        }

        if (!min && !max) {
          // Cliping with no limits is a no-op.
          rewriter.replaceOp(binder.op, source);
          return success();
        }

        if (!max) {
          rewriter.replaceOpWithNewOp<Torch::AtenClampMinTensorOp>(
              binder.op, resultType, source, min);
          return success();
        }

        rewriter.replaceOpWithNewOp<Torch::AtenClampTensorOp>(
            binder.op, resultType, source, min, max);
        return success();
      });
  patterns.onOp(
      "Compress", 9, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand, conditionTensor;
        int64_t axis;
        if (binder.tensorOperands(operand, conditionTensor) ||
            binder.s64IntegerAttr(axis, "axis", INT64_MAX) ||
            binder.tensorResultType(resultType))
          return failure();

        auto shapeSizes =
            dyn_cast<Torch::ValueTensorType>(operand.getType()).getSizes();
        auto resultSizes = resultType.getSizes();

        // flatten input tensor if using default axis
        if (axis == INT64_MAX) {
          SmallVector<int64_t> nonzeroShape = {resultSizes[0]};
          auto dtype =
              dyn_cast<Torch::ValueTensorType>(conditionTensor.getType())
                  .getDtype();
          auto nonzeroType =
              rewriter.getType<Torch::ValueTensorType>(nonzeroShape, dtype);
          Value indexVal = Torch::AtenNonzeroOp::create(
              rewriter, binder.getLoc(), nonzeroType, conditionTensor);
          Value cstZero =
              Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 0);
          Value cstNegOne =
              Torch::ConstantIntOp::create(rewriter, binder.getLoc(), -1);
          int64_t numElements = 1;
          for (auto i : shapeSizes) {
            numElements *= i;
          }
          SmallVector<int64_t> flattenShape = {numElements};
          auto flattenType = rewriter.getType<Torch::ValueTensorType>(
              flattenShape, resultType.getDtype());
          Value flattenTensor = Torch::AtenFlattenUsingIntsOp::create(
              rewriter, binder.getLoc(), flattenType, operand, cstZero,
              cstNegOne);
          rewriter.replaceOpWithNewOp<Torch::AtenIndexSelectOp>(
              binder.op, resultType, flattenTensor, cstZero, indexVal);
          return success();
        }

        // Negative axis value means counting dimensions from the back
        if (axis < 0)
          axis += shapeSizes.size();
        SmallVector<int64_t> nonzeroShape = {resultSizes[axis]};
        auto dtype = dyn_cast<Torch::ValueTensorType>(conditionTensor.getType())
                         .getDtype();
        auto nonzeroType =
            rewriter.getType<Torch::ValueTensorType>(nonzeroShape, dtype);
        Value indexVal = Torch::AtenNonzeroOp::create(
            rewriter, binder.getLoc(), nonzeroType, conditionTensor);
        Value dimVal =
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), axis);
        rewriter.replaceOpWithNewOp<Torch::AtenIndexSelectOp>(
            binder.op, resultType, operand, dimVal, indexVal);
        return success();
      });
  patterns.onOp(
      "Concat", 11, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        SmallVector<Value> tensors;
        int64_t dim;
        if (binder.tensorOperands(tensors, binder.op->getNumOperands()) ||
            binder.s64IntegerAttr(dim, "axis", 0) ||
            binder.tensorResultType(resultType))
          return failure();
        Type listElemType =
            cast<Torch::BaseTensorType>(tensors[0].getType())
                .getWithSizesAndDtype(/*optionalSizes=*/std::nullopt,
                                      /*optionalDtype=*/nullptr);
        Type listType = Torch::ListType::get(listElemType);
        Value tensorList = Torch::PrimListConstructOp::create(
            rewriter, binder.op->getLoc(), listType, tensors);
        Value cstDim =
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), dim);
        rewriter.replaceOpWithNewOp<Torch::AtenCatOp>(binder.op, resultType,
                                                      tensorList, cstDim);
        return success();
      });
  patterns.onOp(
      "Constant", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        if (binder.tensorResultType(resultType))
          return failure();
        auto dtype = resultType.getDtype();

        float floatValue;
        if (binder.op->hasAttr("torch.onnx.value_float") &&
            !binder.f32FloatAttr(floatValue, "value_float", 0.0)) {
          auto splatAttr =
              SplatElementsAttr::get(resultType.toBuiltinTensor(),
                                     rewriter.getFloatAttr(dtype, floatValue));
          rewriter.replaceOpWithNewOp<Torch::ValueTensorLiteralOp>(
              binder.op, resultType, splatAttr);
          return success();
        }

        int64_t intValue;
        if (binder.op->hasAttr("torch.onnx.value_int") &&
            !binder.s64IntegerAttr(intValue, "value_int", 0)) {
          auto splatAttr =
              SplatElementsAttr::get(resultType.toBuiltinTensor(),
                                     rewriter.getIntegerAttr(dtype, intValue));
          rewriter.replaceOpWithNewOp<Torch::ValueTensorLiteralOp>(
              binder.op, resultType, splatAttr);
          return success();
        }

        if (DenseResourceElementsAttr attr =
                dyn_cast_or_null<DenseResourceElementsAttr>(
                    binder.op->getAttr("torch.onnx.value"))) {
          // Bytes are stored in little endian order. Big endian support will
          // require swizzling.
          if (!Endian::little) {
            binder.op->emitError(
                "unimplemented: importing on big endian systems");
            return failure();
          }

          auto ty = cast<ShapedType>(attr.getType());
          ElementsAttr denseAttr;
          auto ptr = attr.getRawHandle().getBlob();
          if (!ptr) {
            denseAttr = DenseResourceElementsAttr::get(
                ty, "__onnx_constant_not_found_possibly_due_to_being_elided__",
                AsmResourceBlob());
            rewriter.replaceOpWithNewOp<Torch::ValueTensorLiteralOp>(
                binder.op, resultType, denseAttr);
            return success();
          }
          auto data = ptr->getData();
          if (cast<ShapedType>(attr.getType()).getElementType().isInteger(1)) {
            llvm::SmallVector<APInt> newContents;
            for (auto val : data) {
              APInt apval(1, val);
              newContents.push_back(apval);
            }
            denseAttr = DenseElementsAttr::get(ty, newContents);
          } else {
            denseAttr = DenseElementsAttr::getFromRawBuffer(ty, data);
          }

          rewriter.replaceOpWithNewOp<Torch::ValueTensorLiteralOp>(
              binder.op, resultType, denseAttr);
          return success();
        }

        if (ElementsAttr attr = dyn_cast_or_null<ElementsAttr>(
                binder.op->getAttr("torch.onnx.value"))) {
          rewriter.replaceOpWithNewOp<Torch::ValueTensorLiteralOp>(
              binder.op, resultType, attr);
          return success();
        }

        llvm::SmallVector<int64_t> intValues;
        if (!binder.s64IntegerArrayAttr(intValues, "value_ints", {}) &&
            !intValues.empty()) {
          llvm::SmallVector<APInt> apValues;
          for (auto intVal : intValues) {
            apValues.push_back(APInt(dtype.getIntOrFloatBitWidth(), intVal));
          }
          auto attr =
              DenseElementsAttr::get(resultType.toBuiltinTensor(), apValues);
          rewriter.replaceOpWithNewOp<Torch::ValueTensorLiteralOp>(
              binder.op, resultType, attr);
          return success();
        }

        return failure();
      });
  patterns.onOp(
      "Col2Im", 18, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value input, blockShape, imageShape;
        SmallVector<int64_t> dilations, strides, pads;

        // TODO: The length of dilations should be len(imageShape), and the same
        // goes for strides. The length of pads should be 2 * len(imageShape).
        // But, as at the moment we are only supporting 3D or 4D input,
        // len(imageShape) must necessarily be 2, hence the lengths of the
        // default values.
        if (binder.tensorOperandAtIndex(input, 0) ||
            binder.tensorOperandAtIndex(imageShape, 1) ||
            binder.tensorOperandAtIndex(blockShape, 2) ||
            binder.tensorResultType(resultType) ||
            binder.s64IntegerArrayAttr(dilations, "dilations",
                                       SmallVector<int64_t>{1, 1}) ||
            binder.s64IntegerArrayAttr(strides, "strides",
                                       SmallVector<int64_t>{1, 1}) ||
            binder.s64IntegerArrayAttr(pads, "pads",
                                       SmallVector<int64_t>{0, 0, 0, 0}))
          return failure();

        auto imageShapeTy = cast<Torch::ValueTensorType>(imageShape.getType());
        auto imageShapeSizes = imageShapeTy.getSizes();

        auto blockShapeTy = cast<Torch::ValueTensorType>(blockShape.getType());
        auto blockShapeSizes = blockShapeTy.getSizes();

        // Check that neither imageShape nor blockShape have dynamic shapes.
        if (imageShapeSizes[0] == Torch::kUnknownSize ||
            blockShapeSizes[0] == Torch::kUnknownSize) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "Dynamic shapes are not allowed for imageShape and blockShape");
        }

        // TODO: Add support for 5D input tensors.
        if (imageShapeSizes[0] != 2) {
          return rewriter.notifyMatchFailure(
              binder.op, "Expected length of imageShape to be equal to 2");
        }
        if (blockShapeSizes[0] != 2) {
          return rewriter.notifyMatchFailure(
              binder.op, "Expected length of blockShape to be equal to 2");
        }
        if (dilations.size() != 2) {
          return rewriter.notifyMatchFailure(
              binder.op, "Expected length of dilations to be equal to 2");
        }
        if (strides.size() != 2) {
          return rewriter.notifyMatchFailure(
              binder.op, "Expected length of strides to be equal to 2");
        }

        // TODO: Disable this check and add support for different
        // paddings on lower and higher ends of each axis.
        // Because we have already checked that imageShape has 2 elements,
        // we can safely assume that len(padding) will be 4.
        if (pads[0] != pads[2] || pads[1] != pads[3])
          return rewriter.notifyMatchFailure(
              binder.op, "padding on the lower end and the higher end "
                         "on each axis should be the same");

        // Since we know that the padding on the lower end and the higher
        // end on each axis is the same, we can reduce the size of the
        // padding list, and filter out the duplicate elements.
        // (Also, Torch::AtenCol2imOp requires len(padding) to be 2).
        SmallVector<int64_t> padOnEachAxis = {pads[0], pads[1]};
        Value dilationsList =
            createConstantIntList(binder, rewriter, dilations);
        Value stridesList = createConstantIntList(binder, rewriter, strides);
        Value paddingList =
            createConstantIntList(binder, rewriter, padOnEachAxis);

        Value zero = Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 0);

        // Index the imageShape and blockShape tensors, as AtenCol2imOp expects
        // them to be int lists.
        auto select = [&](Value v, Value k,
                          Torch::ValueTensorType ty) -> Value {
          Value kTensor = Torch::PrimNumToTensorScalarOp::create(
              rewriter, binder.getLoc(),
              Torch::ValueTensorType::get(
                  binder.op->getContext(), ArrayRef<int64_t>{1},
                  rewriter.getIntegerType(64, /*signed*/ 1)),
              k);

          auto sel = Torch::AtenIndexSelectOp::create(
              rewriter, binder.getLoc(),
              Torch::ValueTensorType::get(ty.getContext(), ArrayRef<int64_t>{1},
                                          ty.getOptionalDtype()),
              v, zero, kTensor);
          Value item = Torch::AtenItemOp::create(
              rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
              sel);
          return item;
        };

        SmallVector<Value> imageShapeContainer, blockShapeContainer;
        for (int64_t i = 0; i < imageShapeSizes[0]; ++i) {
          Value k = Torch::ConstantIntOp::create(rewriter, binder.getLoc(), i);

          // Passing in the shapeType of each of these tensors avoids
          // repeated casts, as these have already been calculated.
          imageShapeContainer.push_back(select(imageShape, k, imageShapeTy));
          blockShapeContainer.push_back(select(blockShape, k, blockShapeTy));
        }

        Value imageShapeAsList = Torch::PrimListConstructOp::create(
            rewriter, binder.getLoc(),
            Torch::ListType::get(Torch::IntType::get(binder.op->getContext())),
            imageShapeContainer);
        Value blockShapeAsList = Torch::PrimListConstructOp::create(
            rewriter, binder.getLoc(),
            Torch::ListType::get(Torch::IntType::get(binder.op->getContext())),
            blockShapeContainer);

        rewriter.replaceOpWithNewOp<Torch::AtenCol2imOp>(
            binder.op, resultType, input, imageShapeAsList, blockShapeAsList,
            dilationsList, paddingList, stridesList);
        return success();
      });
  patterns.onOp(
      "Conv", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        Value input, weight;
        int64_t group;
        if (binder.tensorOperandAtIndex(input, 0) ||
            binder.tensorOperandAtIndex(weight, 1) ||
            binder.s64IntegerAttr(group, "group", 1) ||
            binder.tensorResultType(resultType))
          return failure();

        auto weightTensorType = cast<Torch::ValueTensorType>(weight.getType());
        if (!weightTensorType || !weightTensorType.hasSizes()) {
          return rewriter.notifyMatchFailure(
              binder.op, "Expected weight type having sizes");
        }
        ArrayRef<int64_t> weightShape = weightTensorType.getSizes();
        SmallVector<int64_t> kernelShape;
        if (binder.s64IntegerArrayAttr(kernelShape, "kernel_shape", {}))
          return failure();
        if (kernelShape.size()) {
          if (kernelShape.size() != weightShape.size() - 2) {
            return rewriter.notifyMatchFailure(
                binder.op,
                "unsupported conversion: kernel_shape list size should have "
                "number of values equal to weight_rank - 2");
          }
        }

        // Determine the rank of input tensor.
        std::optional<unsigned> maybeRank = Torch::getTensorRank(input);
        if (!maybeRank)
          return rewriter.notifyMatchFailure(binder.op,
                                             "Unimplemented: unranked tensor");
        unsigned rank = *maybeRank;

        SmallVector<int64_t> padding, strides, dilations;
        SmallVector<int64_t> defaultPadding, defaultStrides, defaultDilations;
        SmallVector<Value> paddingValues;

        for (unsigned i = 0; i < rank - 2; i++) {
          defaultPadding.push_back(0);
          defaultStrides.push_back(1);
          defaultDilations.push_back(1);
        }
        if (binder.s64IntegerArrayAttr(dilations, "dilations",
                                       defaultDilations)) {
          return failure();
        }
        if (dilations.size() != rank - 2) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "dilations list size does not match the number of axes");
        }
        if (binder.s64IntegerArrayAttr(strides, "strides", defaultStrides)) {
          return failure();
        }
        if (strides.size() != rank - 2) {
          return rewriter.notifyMatchFailure(
              binder.op, "strides list size does not match the number of axes");
        }
        std::string autoPad;
        if (binder.customOpNameStringAttr(autoPad, "auto_pad", "NOTSET"))
          return failure();
        auto inputTensorType = cast<Torch::ValueTensorType>(input.getType());
        // Padding for the beginning and ending along each spatial axis, it can
        // take any value greater than or equal to 0. The value represent the
        // number of pixels added to the beginning and end part of the
        // corresponding axis. pads format should be as follow [x1_begin,
        // x2_begin…x1_end, x2_end,…], where xi_begin the number of pixels added
        // at the beginning of axis i and xi_end, the number of pixels added at
        // the end of axis i.
        if (autoPad == "NOTSET") {
          if (binder.s64IntegerArrayAttr(padding, "pads", defaultPadding))
            return failure();

          // Use the padding values
          for (int64_t pad : padding)
            paddingValues.push_back(
                Torch::ConstantIntOp::create(rewriter, loc, pad));
        } else if (autoPad == "VALID") {
          for (int64_t pad : defaultPadding)
            paddingValues.push_back(
                Torch::ConstantIntOp::create(rewriter, loc, pad));
        } else {
          const bool isSameLower = autoPad == "SAME_LOWER";
          const unsigned spatialRank = rank - 2;
          paddingValues.resize_for_overwrite(2 * spatialRank);

          for (unsigned dimIdx = 0; dimIdx < spatialRank; dimIdx++) {
            // dilatedSize = dilations[dimIdx]*(weightShape[dimIdx + 2] - 1) + 1
            Value cstOne = Torch::ConstantIntOp::create(rewriter, loc, 1);
            Value dilationValue =
                Torch::ConstantIntOp::create(rewriter, loc, dilations[dimIdx]);
            Value weightDimSize =
                Torch::getTensorDimSize(rewriter, weight, dimIdx + 2);
            Value weightMinusOne = Torch::AtenSubIntOp::create(
                rewriter, loc, weightDimSize, cstOne);
            Value dilationMulWeight = Torch::AtenMulIntOp::create(
                rewriter, loc, dilationValue, weightMinusOne);
            Value dilatedKernelSize = Torch::AtenAddIntOp::create(
                rewriter, loc, dilationMulWeight, cstOne);

            // totalPad = (((inputShape[dimIdx + 2] + strides[dimIdx] -1) /
            //              strides[dimIdx]) - 1) * strides[dimIdx] +
            //              dilatedKernelSize - inputShape[dimIdx + 2];

            Value stridesValue =
                Torch::ConstantIntOp::create(rewriter, loc, strides[dimIdx]);
            Value inputDimSize =
                Torch::getTensorDimSize(rewriter, input, dimIdx + 2);
            Value stridesMinusOne = Torch::AtenSubIntOp::create(
                rewriter, loc, stridesValue, cstOne);
            Value inputStrides = Torch::AtenAddIntOp::create(
                rewriter, loc, inputDimSize, stridesMinusOne);
            inputStrides = Torch::AtenFloordivIntOp::create(
                rewriter, loc, inputStrides, stridesValue);
            inputStrides = Torch::AtenSubIntOp::create(rewriter, loc,
                                                       inputStrides, cstOne);
            inputStrides = Torch::AtenMulIntOp::create(
                rewriter, loc, inputStrides, stridesValue);
            Value strideWithDilation = Torch::AtenAddIntOp::create(
                rewriter, loc, inputStrides, dilatedKernelSize);
            Value totalPad = Torch::AtenSubIntOp::create(
                rewriter, loc, strideWithDilation, inputDimSize);

            // totalPad = totalPad > 0 ? totalPad : 0;
            Value cstZero = Torch::ConstantIntOp::create(rewriter, loc, 0);
            totalPad =
                Torch::PrimMaxIntOp::create(rewriter, loc, totalPad, cstZero);

            // padding[dimIdx] =
            //     isSameLower ? ((totalPad + 1) / 2) : (totalPad / 2);
            // padding[spatialRank + dimIdx] = totalPad - padding[dimIdx];
            Value cstTwo = Torch::ConstantIntOp::create(rewriter, loc, 2);
            if (isSameLower) {
              auto padPlusOne =
                  Torch::AtenAddIntOp::create(rewriter, loc, totalPad, cstOne);
              paddingValues[dimIdx] = Torch::AtenFloordivIntOp::create(
                  rewriter, loc, padPlusOne, cstTwo);
            } else {
              paddingValues[dimIdx] = Torch::AtenFloordivIntOp::create(
                  rewriter, loc, totalPad, cstTwo);
            }
            paddingValues[spatialRank + dimIdx] = Torch::AtenSubIntOp::create(
                rewriter, loc, totalPad, paddingValues[dimIdx]);
          }
        }

        if (paddingValues.size() != rank - 2 &&
            paddingValues.size() != 2 * (rank - 2)) {
          return rewriter.notifyMatchFailure(
              binder.op, "padding list size does not match the number of axes");
        }

        SmallVector<Value> cstPadding, cstStrides, cstDilations,
            cstOutputPadding;
        Value paddedInput = input;
        Value paddingList;

        Value cstZero = Torch::ConstantIntOp::create(rewriter, loc, 0);

        if (paddingValues.size() != 2 * (rank - 2)) {
          cstPadding = paddingValues;
          paddingList = Torch::PrimListConstructOp::create(
              rewriter, loc,
              Torch::ListType::get(
                  Torch::IntType::get(binder.op->getContext())),
              cstPadding);
        } else {
          // ONNX offers pads in the format listing all starting dims, then all
          // ending dims, e.g. {t, l, b, r} for conv2d. Torch by default accepts
          // only starting dims, e.g. {t, l}. However, we can support padding at
          // the beginning and end of each dimension by first performing
          // torch.nn.functional.pad on the input. But this requires the pad
          // values to be rearranged since torch pad() takes pads in the order
          // rightmost dim start and end, then next to last, and so on, e.g. {l,
          // r, t, b}.
          bool matchedPads = true;
          for (unsigned i = 0; i < paddingValues.size() / 2; i++) {
            int64_t padLow, padHigh;
            if (!matchPattern(paddingValues[i],
                              Torch::m_TorchConstantInt(&padLow)) ||
                !matchPattern(paddingValues[i + (paddingValues.size() / 2)],
                              Torch::m_TorchConstantInt(&padHigh)) ||
                padLow != padHigh) {
              matchedPads = false;
              break;
            }
          }
          if (matchedPads) {
            for (unsigned i = 0; i < paddingValues.size() / 2; i++)
              cstPadding.push_back(paddingValues[i]);
            paddingList = Torch::PrimListConstructOp::create(
                rewriter, loc,
                Torch::ListType::get(
                    Torch::IntType::get(binder.op->getContext())),
                cstPadding);
          } else {
            SmallVector<Value> padsRearrange;
            SmallVector<Value> inputPaddingList;
            for (uint32_t i = 0; i < paddingValues.size() / 2; i++) {
              padsRearrange.emplace_back(
                  paddingValues[paddingValues.size() / 2 - i - 1]);
              padsRearrange.emplace_back(
                  (paddingValues[paddingValues.size() - i - 1]));
              inputPaddingList.emplace_back(cstZero);
            }
            // The conv op itself will have no padding since the actual padding
            // is performed using the torch.pad preceding it.
            paddingList = Torch::PrimListConstructOp::create(
                rewriter, loc,
                Torch::ListType::get(
                    Torch::IntType::get(binder.op->getContext())),
                inputPaddingList);
            Value padsSizeList =
                Torch::PrimListConstructOp::create(
                    rewriter, loc,
                    Torch::ListType::get(rewriter.getType<Torch::IntType>()),
                    padsRearrange)
                    .getResult();
            Value modeVal = Torch::ConstantStrOp::create(
                rewriter, loc, rewriter.getStringAttr("constant"));
            Value constantValue;

            if (isa<IntegerType>(inputTensorType.getDtype()))
              constantValue = cstZero;
            if (isa<FloatType>(inputTensorType.getDtype()))
              constantValue = Torch::ConstantFloatOp::create(
                  rewriter, loc, rewriter.getF64FloatAttr(0.0f));

            auto getPadOutputSizeForInput = [&](int64_t low, int64_t high,
                                                int64_t inputSize) {
              int64_t padLow, padHigh;
              if (inputSize == Torch::kUnknownSize ||
                  !matchPattern(paddingValues[low],
                                Torch::m_TorchConstantInt(&padLow)) ||
                  !matchPattern(paddingValues[high],
                                Torch::m_TorchConstantInt(&padHigh)))
                return Torch::kUnknownSize;
              return inputSize + padLow + padHigh;
            };

            // Pad output shape must be computed explicitly from the pad values
            // for static dims
            SmallVector<int64_t> newInputShape(inputTensorType.getSizes());
            for (uint32_t i = 0; i < paddingValues.size() / 2; i++) {
              newInputShape[2 + i] = getPadOutputSizeForInput(
                  i, (paddingValues.size() / 2) + i, newInputShape[2 + i]);
            }

            auto padTy = rewriter.getType<Torch::ValueTensorType>(
                newInputShape, inputTensorType.getDtype());
            paddedInput =
                Torch::AtenPadOp::create(rewriter, loc, padTy, input,
                                         padsSizeList, modeVal, constantValue);
          }
        }

        for (int64_t i : dilations) {
          cstDilations.push_back(
              Torch::ConstantIntOp::create(rewriter, loc, i));
        }
        for (int64_t i : strides) {
          cstStrides.push_back(Torch::ConstantIntOp::create(rewriter, loc, i));
        }

        cstOutputPadding = {cstZero, cstZero};

        Value dilationsList = Torch::PrimListConstructOp::create(
            rewriter, loc,
            Torch::ListType::get(Torch::IntType::get(binder.op->getContext())),
            cstDilations);
        Value stridesList = Torch::PrimListConstructOp::create(
            rewriter, loc,
            Torch::ListType::get(Torch::IntType::get(binder.op->getContext())),
            cstStrides);
        Value outputPaddingList = Torch::PrimListConstructOp::create(
            rewriter, loc,
            Torch::ListType::get(Torch::IntType::get(binder.op->getContext())),
            cstOutputPadding);
        Value transposed = Torch::ConstantBoolOp::create(rewriter, loc, false);
        Value bias;
        if (binder.op->getNumOperands() == 3) {
          if (binder.tensorOperandAtIndex(bias, 2)) {
            return failure();
          }
        } else {
          bias = Torch::ConstantNoneOp::create(rewriter, loc);
        }
        Value cstGroup = Torch::ConstantIntOp::create(rewriter, loc, group);

        rewriter.replaceOpWithNewOp<Torch::AtenConvolutionOp>(
            binder.op, resultType, paddedInput, weight, bias, stridesList,
            paddingList, dilationsList, transposed, outputPaddingList,
            cstGroup);
        return success();
      });
  patterns.onOp(
      "ConvInteger", 10,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        std::string autoPad;
        if (binder.customOpNameStringAttr(autoPad, "auto_pad", "NOTSET"))
          return failure();
        if (autoPad != "NOTSET" && autoPad != "VALID")
          // TODO: Add support for "SAME_UPPER" and "SAME_LOWER" auto_pad
          return rewriter.notifyMatchFailure(
              binder.op, "unsupported conversion: only NOTSET and VALID "
                         "auto_pad supported");

        Torch::ValueTensorType resultType;
        Value input, weight, inputZp, weightZp;
        int64_t group;
        if (binder.tensorOperandAtIndex(input, 0) ||
            binder.tensorOperandAtIndex(weight, 1) ||
            binder.s64IntegerAttr(group, "group", 1) ||
            binder.tensorResultType(resultType))
          return failure();

        auto weightTy = dyn_cast<Torch::ValueTensorType>(weight.getType());
        if (!weightTy || !weightTy.hasSizes())
          return rewriter.notifyMatchFailure(
              binder.op, "Expected weight type having sizes");
        ArrayRef<int64_t> weightShape = weightTy.getSizes();
        SmallVector<int64_t> kernelShape;
        if (binder.s64IntegerArrayAttr(kernelShape, "kernel_shape", {}))
          return failure();
        if (kernelShape.size()) {
          if (kernelShape.size() != weightShape.size() - 2) {
            return rewriter.notifyMatchFailure(
                binder.op,
                "unsupported conversion: kernel_shape list size should have "
                "number of values equal to weight_rank - 2");
          } else {
            for (unsigned i = 0; i < kernelShape.size(); i++) {
              if (weightShape[i + 2] != kernelShape[i])
                return rewriter.notifyMatchFailure(
                    binder.op, "unsupported conversion: kernel_shape value "
                               "should be equal to the weight tensor shape");
            }
          }
        }

        // Determine the rank of input tensor.
        std::optional<unsigned> maybeRank = Torch::getTensorRank(input);
        if (!maybeRank)
          return rewriter.notifyMatchFailure(binder.op,
                                             "Unimplemented: unranked tensor");
        unsigned rank = *maybeRank;

        SmallVector<int64_t> padding, strides, dilations;
        SmallVector<int64_t> defaultPadding(rank - 2, 0),
            defaultStrides(rank - 2, 1), defaultDilations(rank - 2, 1);
        // Padding for the beginning and ending along each spatial axis, it can
        // take any value greater than or equal to 0. The value represent the
        // number of pixels added to the beginning and end part of the
        // corresponding axis. pads format should be as follow [x1_begin,
        // x2_begin…x1_end, x2_end,…], where xi_begin the number of pixels added
        // at the beginning of axis i and xi_end, the number of pixels added at
        // the end of axis i.
        if (autoPad == "VALID")
          padding = defaultPadding;
        else if (autoPad == "NOTSET") {
          if (binder.s64IntegerArrayAttr(padding, "pads", defaultPadding))
            return failure();
          if (padding.size() != rank - 2 && padding.size() != 2 * (rank - 2))
            return rewriter.notifyMatchFailure(
                binder.op,
                "padding list size does not match the number of axes");
        }
        if (binder.s64IntegerArrayAttr(dilations, "dilations",
                                       defaultDilations))
          return failure();
        if (dilations.size() != rank - 2)
          return rewriter.notifyMatchFailure(
              binder.op,
              "dilations list size does not match the number of axes");
        if (binder.s64IntegerArrayAttr(strides, "strides", defaultStrides))
          return failure();
        if (strides.size() != rank - 2)
          return rewriter.notifyMatchFailure(
              binder.op, "strides list size does not match the number of axes");

        auto loc = binder.getLoc();

        Value scale = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getType<Torch::FloatType>(),
            rewriter.getF64FloatAttr(1.0));
        if (binder.tensorOperandAtIndex(inputZp, 2)) {
          inputZp = Torch::ConstantIntOp::create(rewriter, loc, 0);
        } else {
          inputZp = Torch::AtenItemOp::create(
              rewriter, loc, rewriter.getType<Torch::IntType>(), inputZp);
        }

        // Determine whether weight zero-point is per-tensor or per-channel.
        // w_zero_point in ONNX is optional and, when present, can
        // be a scalar (per-tensor) or a 1-D tensor whose size equals the
        // number of output channels (per-channel).
        bool isPerChannelWeight = false;
        if (binder.tensorOperandAtIndex(weightZp, 3)) {
          // w_zero_point not provided: default to scalar 0.
          weightZp = Torch::ConstantIntOp::create(rewriter, loc, 0);
        } else if (auto zpTy =
                       dyn_cast<Torch::ValueTensorType>(weightZp.getType())) {
          if (!zpTy.hasSizes())
            return rewriter.notifyMatchFailure(
                binder.op, "expected w_zero_point type having sizes");
          auto zpSizes = zpTy.getSizes();
          if (zpSizes.size() > 1)
            return rewriter.notifyMatchFailure(
                binder.op, "w_zero_point must be a scalar or 1-D tensor");
          bool isScalar = zpSizes.empty() || zpSizes[0] == 1;
          if (isScalar) {
            // Scalar or single-element 1-D tensor: extract as a single int
            // for per-tensor dequantization.
            weightZp = Torch::AtenItemOp::create(
                rewriter, loc, rewriter.getType<Torch::IntType>(), weightZp);
          } else {
            // 1-D tensor with size > 1: per-channel zero-point.
            if (zpSizes[0] == Torch::kUnknownSize ||
                weightShape[0] == Torch::kUnknownSize)
              return rewriter.notifyMatchFailure(
                  binder.op, "unsupported conversion: per-channel "
                             "w_zero_point requires static output channels");
            if (zpSizes[0] != weightShape[0])
              return rewriter.notifyMatchFailure(
                  binder.op, "w_zero_point length must match the number of "
                             "output channels");
            isPerChannelWeight = true;
          }
        }

        SmallVector<Value> cstPadding;
        if (padding.size() != 2 * (rank - 2)) {
          for (int64_t i : padding) {
            cstPadding.push_back(
                Torch::ConstantIntOp::create(rewriter, binder.getLoc(), i));
          }
        } else {
          for (unsigned i = 0; i < padding.size() / 2; i++) {
            if (padding[i] != padding[i + (padding.size() / 2)])
              // TODO: Add support for different padding values for the
              // beginning and ending along each spatial axis
              return rewriter.notifyMatchFailure(
                  binder.op,
                  "unsupported conversion: padding values for the beginning "
                  "and ending along each spatial axis must be equal");
            cstPadding.push_back(Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(), padding[i]));
          }
        }

        Value paddingList = Torch::PrimListConstructOp::create(
            rewriter, loc,
            rewriter.getType<Torch::ListType>(
                rewriter.getType<Torch::IntType>()),
            cstPadding);
        Value dilationsList =
            createConstantIntList(binder, rewriter, dilations);
        Value stridesList = createConstantIntList(binder, rewriter, strides);
        Value outputPaddingList =
            createConstantIntList(binder, rewriter, {0, 0});
        Value transposed = Torch::ConstantBoolOp::create(rewriter, loc, false);
        Value bias = Torch::ConstantNoneOp::create(rewriter, loc);
        Value cstGroup = Torch::ConstantIntOp::create(rewriter, loc, group);

        // ConvInteger accumulates in int32. Dequantize to f64 and run the conv
        // in f64 so that every int32 accumulator value is exactly
        // representable (f32 is only exact up to 2^24).
        FloatType computeTy = rewriter.getF64Type();

        // Dequantize input (always per-tensor).
        Value dequantizedInput;
        if (failed(createDequantizeTensor(rewriter, loc, input, scale, inputZp,
                                          dequantizedInput, computeTy)))
          return rewriter.notifyMatchFailure(
              binder.op, "failed to dequantize input tensor");

        // Dequantize weight (per-tensor or per-channel).
        Value dequantizedWeight;
        if (isPerChannelWeight) {
          int64_t numChannels = weightShape[0];
          auto onesAttr = DenseElementsAttr::get(
              RankedTensorType::get({numChannels}, rewriter.getF32Type()),
              1.0f);
          auto scalesTensorTy = rewriter.getType<Torch::ValueTensorType>(
              ArrayRef<int64_t>{numChannels}, rewriter.getF32Type());
          Value weightScales = Torch::ValueTensorLiteralOp::create(
              rewriter, loc, scalesTensorTy, onesAttr);
          if (failed(createDequantizePerChannelTensor(
                  rewriter, loc, weight, weightScales, weightZp,
                  /*axis=*/0, dequantizedWeight, computeTy)))
            return rewriter.notifyMatchFailure(
                binder.op, "failed to dequantize weight tensor (per-channel)");
        } else {
          if (failed(createDequantizeTensor(rewriter, loc, weight, scale,
                                            weightZp, dequantizedWeight,
                                            computeTy)))
            return rewriter.notifyMatchFailure(
                binder.op, "failed to dequantize weight tensor");
        }

        auto floatResultTy = rewriter.getType<Torch::ValueTensorType>(
            resultType.getSizes(), computeTy);
        Value conv = Torch::AtenConvolutionOp::create(
            rewriter, loc, floatResultTy, dequantizedInput, dequantizedWeight,
            bias, stridesList, paddingList, dilationsList, transposed,
            outputPaddingList, cstGroup);

        rewriter.replaceOp(binder.op,
                           Torch::convertTensorToDtype(rewriter, loc, conv,
                                                       resultType.getDtype()));
        return success();
      });
  patterns.onOp(
      "ConvTranspose", 11,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        FailureOr<ConvTransposeInfo> info =
            matchConvTranspose(binder, rewriter);
        if (failed(info))
          return failure();
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType = info->resultType;
        ArrayRef<int64_t> resultSizes = resultType.getSizes();

        // Torch crops `padding` from both ends and extends the end by
        // `output_padding`. So pass the ONNX begin crop as `padding`, fold the
        // difference of the ends into `output_padding`, and slice off the end
        // when that difference is negative. An axis whose crop depends on a
        // dynamic size gets the full convolution and is cropped afterwards.
        // With `output_shape`, that convolution already appends the largest
        // zero extension the crop may need, so it adds the bias there too.
        SmallVector<int64_t> padding, torchOutputPadding, endCrop;
        SmallVector<int64_t> uncroppedSizes(resultSizes);
        for (auto [i, crop] : llvm::enumerate(info->crops)) {
          int64_t extraEnd = info->outputPadding[i];
          if (crop) {
            extraEnd += crop->begin - crop->end;
          } else {
            if (!info->outputShape.empty())
              extraEnd += getMaxZeroExtension(*info, i);
            uncroppedSizes[i + 2] = Torch::kUnknownSize;
          }
          padding.push_back(crop ? crop->begin : 0);
          torchOutputPadding.push_back(std::max<int64_t>(extraEnd, 0));
          endCrop.push_back(std::max<int64_t>(-extraEnd, 0));
          if (uncroppedSizes[i + 2] != Torch::kUnknownSize)
            uncroppedSizes[i + 2] += endCrop.back();
        }

        Value paddingList = createConstantIntList(binder, rewriter, padding);
        Value dilationsList =
            createConstantIntList(binder, rewriter, info->dilations);
        Value stridesList =
            createConstantIntList(binder, rewriter, info->strides);
        Value outputPaddingList =
            createConstantIntList(binder, rewriter, torchOutputPadding);
        Value transposed = Torch::ConstantBoolOp::create(rewriter, loc, true);
        Value bias = info->bias;
        if (!bias)
          bias = Torch::ConstantNoneOp::create(rewriter, loc);
        Value cstGroup =
            Torch::ConstantIntOp::create(rewriter, loc, info->group);
        // TorchToStablehlo needs a static kernel size, and with one
        // TorchToLinalg applies `padding` at compile time, so a dynamic weight
        // gets the size from `kernel_shape`. ONNX Runtime rejects a weight of
        // another size at runtime.
        Value weight = info->weight;
        auto weightType = cast<Torch::ValueTensorType>(weight.getType());
        SmallVector<int64_t> weightSizes(weightType.getSizes());
        for (auto [i, kernelSize] : llvm::enumerate(info->kernelShape)) {
          int64_t dim = i + 2;
          if (weightSizes[dim] == kernelSize)
            continue;
          weightSizes[dim] = kernelSize;
          Value weightSize = Torch::getTensorDimSize(rewriter, weight, dim);
          Value cstKernelSize =
              Torch::ConstantIntOp::create(rewriter, loc, kernelSize);
          Value isKernelSize = Torch::AtenEqIntOp::create(
              rewriter, loc, weightSize, cstKernelSize);
          Torch::RuntimeAssertOp::create(
              rewriter, loc, isKernelSize,
              rewriter.getStringAttr(
                  "onnx.ConvTranspose kernel_shape does not match the weight"));
        }
        if (!llvm::equal(weightSizes, weightType.getSizes()))
          weight = Torch::TensorStaticInfoCastOp::create(
              rewriter, loc,
              weightType.getWithSizesAndDtype(weightSizes,
                                              weightType.getOptionalDtype()),
              weight);

        Value result = Torch::AtenConvolutionOp::create(
            rewriter, loc,
            resultType.getWithSizesAndDtype(uncroppedSizes,
                                            resultType.getOptionalDtype()),
            info->input, weight, bias, stridesList, paddingList, dilationsList,
            transposed, outputPaddingList, cstGroup);
        SmallVector<int64_t> croppedSizes(uncroppedSizes);
        for (auto [i, crop] : llvm::enumerate(info->crops)) {
          if (crop && !endCrop[i])
            continue;
          int64_t dim = i + 2;
          croppedSizes[dim] = resultSizes[dim];
          Type croppedType = resultType.getWithSizesAndDtype(
              croppedSizes, resultType.getOptionalDtype());
          if (!crop) {
            result = cropConvTransposeAtRuntime(rewriter, loc, *info, i, result,
                                                croppedType);
            continue;
          }
          Value cstDim = Torch::ConstantIntOp::create(rewriter, loc, dim);
          Value cstStart = Torch::ConstantIntOp::create(rewriter, loc, 0);
          Value cstEnd =
              Torch::ConstantIntOp::create(rewriter, loc, -endCrop[i]);
          Value cstStep = Torch::ConstantIntOp::create(rewriter, loc, 1);
          result = Torch::AtenSliceTensorOp::create(rewriter, loc, croppedType,
                                                    result, cstDim, cstStart,
                                                    cstEnd, cstStep);
        }
        rewriter.replaceOp(binder.op, result);
        return success();
      });
  patterns.onOp("Cos", 7,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenCosOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp("Cosh", 9,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenCoshOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp(
      "CumSum", 11, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand, axisTensor;
        int64_t exclusive, reverse;
        if (binder.tensorOperands(operand, axisTensor) ||
            binder.s64IntegerAttr(exclusive, "exclusive", 0) ||
            binder.s64IntegerAttr(reverse, "reverse", 0) ||
            binder.tensorResultType(resultType))
          return failure();

        Torch::BaseTensorType resultTensorType =
            cast<Torch::BaseTensorType>(resultType);
        if (!resultTensorType.hasDtype()) {
          return rewriter.notifyMatchFailure(
              binder.op, "expected result type to have a dtype");
        }

        // deal with neg axis: if (axis < 0) axis += rank
        int64_t rank =
            cast<Torch::ValueTensorType>(operand.getType()).getSizes().size();
        Value rankVal = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            rank);
        Value cstZero =
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 0);
        Value cstOne =
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 1);

        Value axisScalar = Torch::AtenItemOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            axisTensor);
        Value isNegative = Torch::AtenLtIntOp::create(rewriter, binder.getLoc(),
                                                      axisScalar, cstZero);
        isNegative =
            Torch::AtenIntBoolOp::create(rewriter, binder.getLoc(), isNegative);
        Value finalOffset = Torch::AtenMulIntOp::create(
            rewriter, binder.getLoc(), isNegative, rankVal);
        Value axis = Torch::AtenAddIntOp::create(rewriter, binder.getLoc(),
                                                 axisScalar, finalOffset);
        Value none = Torch::ConstantNoneOp::create(rewriter, binder.getLoc());

        Value res;
        if (reverse) {
          Value dims = Torch::PrimListConstructOp::create(
              rewriter, binder.getLoc(),
              rewriter.getType<Torch::ListType>(
                  rewriter.getType<Torch::IntType>()),
              SmallVector<Value>{axis});
          Value flip = Torch::AtenFlipOp::create(rewriter, binder.getLoc(),
                                                 resultType, operand, dims);
          Value cumsum = Torch::AtenCumsumOp::create(
              rewriter, binder.getLoc(), resultType, flip, axis, none);
          res = Torch::AtenFlipOp::create(rewriter, binder.getLoc(), resultType,
                                          cumsum, dims);
        } else {
          res = Torch::AtenCumsumOp::create(rewriter, binder.getLoc(),
                                            resultType, operand, axis, none);
        }

        if (exclusive)
          res = Torch::AtenSubTensorOp::create(
              rewriter, binder.getLoc(), resultType, res, operand, cstOne);
        rewriter.replaceOp(binder.op, res);
        return success();
      });
  patterns.onOp(
      "DepthToSpace", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value input;
        int64_t blockSize;
        std::string mode;
        if (binder.tensorOperand(input) ||
            binder.s64IntegerAttr(blockSize, "blocksize") ||
            binder.customOpNameStringAttr(mode, "mode", "DCR") ||
            binder.tensorResultType(resultType))
          return failure();
        auto inputTy = dyn_cast<Torch::BaseTensorType>(input.getType());
        if (!inputTy || !inputTy.hasSizes()) {
          return rewriter.notifyMatchFailure(
              binder.op, "Expected input type having sizes");
        }
        SmallVector<int64_t> inputSizes{inputTy.getSizes()};
        if (inputSizes.size() != 4) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "Expected input rank to be 4");
        }
        Value b = Torch::AtenSizeIntOp::create(
            rewriter, binder.getLoc(), input,
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 0));
        Value c = Torch::AtenSizeIntOp::create(
            rewriter, binder.getLoc(), input,
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 1));
        Value h = Torch::AtenSizeIntOp::create(
            rewriter, binder.getLoc(), input,
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 2));
        Value w = Torch::AtenSizeIntOp::create(
            rewriter, binder.getLoc(), input,
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 3));
        Value cstBlockSize =
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), blockSize);
        Value cstBlockSizeSquare = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), blockSize * blockSize);
        Value cDivBlockSizeSquare = Torch::AtenDivIntOp::create(
            rewriter, binder.getLoc(), c, cstBlockSizeSquare);
        cDivBlockSizeSquare = Torch::AtenIntFloatOp::create(
            rewriter, binder.getLoc(), cDivBlockSizeSquare);
        // DCR splits the channels as (blockSize, blockSize, C), CRD as
        // (C, blockSize, blockSize).
        llvm::SmallVector<Value> reshapeSizes{
            b, cstBlockSize, cstBlockSize, cDivBlockSizeSquare, h, w};
        if (mode == "CRD") {
          reshapeSizes = {b, cDivBlockSizeSquare, cstBlockSize, cstBlockSize, h,
                          w};
        }
        Value reshapeSizesList = Torch::PrimListConstructOp::create(
            rewriter, binder.getLoc(),
            Torch::ListType::get(Torch::IntType::get(input.getContext())),
            reshapeSizes);
        int64_t cDivBlockSizeSquareInt =
            inputSizes[1] == Torch::kUnknownSize
                ? Torch::kUnknownSize
                : inputSizes[1] / (blockSize * blockSize);
        SmallVector<int64_t, 6> reshapeSizesInt{
            inputSizes[0],          blockSize,     blockSize,
            cDivBlockSizeSquareInt, inputSizes[2], inputSizes[3]};
        if (mode == "CRD") {
          reshapeSizesInt = {inputSizes[0], cDivBlockSizeSquareInt,
                             blockSize,     blockSize,
                             inputSizes[2], inputSizes[3]};
        }
        Value reshapedInput = Torch::AtenReshapeOp::create(
            rewriter, binder.getLoc(),
            inputTy.getWithSizesAndDtype(reshapeSizesInt,
                                         inputTy.getOptionalDtype()),
            input, reshapeSizesList);

        Value transposedInput;
        if (mode == "DCR") {
          if (failed(createTorchTransposeOp(
                  rewriter, binder.getLoc(), reshapedInput,
                  /*dimA=*/1, /*dimB=*/3, transposedInput)))
            return rewriter.notifyMatchFailure(
                binder.op, "Failed to create TorchTranspose op");
          if (failed(createTorchTransposeOp(
                  rewriter, binder.getLoc(), transposedInput,
                  /*dimA=*/2, /*dimB=*/4, transposedInput)))
            return rewriter.notifyMatchFailure(
                binder.op, "Failed to create TorchTranspose op");
        } else {
          // mode == "CRD"
          if (failed(createTorchTransposeOp(
                  rewriter, binder.getLoc(), reshapedInput,
                  /*dimA=*/2, /*dimB=*/4, transposedInput)))
            return rewriter.notifyMatchFailure(
                binder.op, "Failed to create TorchTranspose op");
          if (failed(createTorchTransposeOp(
                  rewriter, binder.getLoc(), transposedInput,
                  /*dimA=*/3, /*dimB=*/4, transposedInput)))
            return rewriter.notifyMatchFailure(
                binder.op, "Failed to create TorchTranspose op");
        }
        if (failed(createTorchTransposeOp(
                rewriter, binder.getLoc(), transposedInput,
                /*dimA=*/4, /*dimB=*/5, transposedInput)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to create TorchTranspose op");

        Value hMulBlockSize = Torch::AtenMulIntOp::create(
            rewriter, binder.getLoc(), h, cstBlockSize);
        Value wMulBlockSize = Torch::AtenMulIntOp::create(
            rewriter, binder.getLoc(), w, cstBlockSize);
        reshapeSizesList = Torch::PrimListConstructOp::create(
            rewriter, binder.getLoc(),
            Torch::ListType::get(Torch::IntType::get(input.getContext())),
            llvm::SmallVector<Value>{b, cDivBlockSizeSquare, hMulBlockSize,
                                     wMulBlockSize});
        rewriter.replaceOpWithNewOp<Torch::AtenReshapeOp>(
            binder.op, resultType, transposedInput, reshapeSizesList);
        return success();
      });
  patterns.onOp(
      "DeformConv", 19,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        auto loc = binder.getLoc();

        // get operands
        llvm::SmallVector<Value> operands;
        Torch::ValueTensorType resultType;
        if (binder.tensorOperandsList(operands) ||
            binder.tensorResultType(resultType))
          return failure();
        if (operands.size() < 3 || operands.size() > 5)
          return failure();
        auto inputType =
            dyn_cast<Torch::ValueTensorType>(operands[0].getType());
        if (!inputType || !inputType.hasSizes() ||
            inputType.getSizes().size() != 4)
          return rewriter.notifyMatchFailure(
              binder.op, "Unsupported: DeformConv with input rank != 4");
        unsigned rank = inputType.getSizes().size();
        auto weightType =
            dyn_cast<Torch::ValueTensorType>(operands[1].getType());
        if (!weightType || !weightType.hasSizes())
          return failure();
        auto offsetType =
            dyn_cast<Torch::ValueTensorType>(operands[2].getType());
        if (!offsetType || !offsetType.hasSizes())
          return failure();

        // get attributes
        SmallVector<int64_t> dilations, kernelShape, pads, strides;
        SmallVector<int64_t> defaultDilations(rank - 2, 0);
        SmallVector<int64_t> defaultPads(2 * (rank - 2), 0);
        SmallVector<int64_t> defaultStrides(rank - 2, 1);
        int64_t group, offsetGroup;
        if (binder.s64IntegerArrayAttr(dilations, "dilations",
                                       defaultDilations) ||
            binder.s64IntegerArrayAttr(kernelShape, "kernel_shape", {}) ||
            binder.s64IntegerArrayAttr(pads, "pads", defaultPads) ||
            binder.s64IntegerArrayAttr(strides, "strides", defaultStrides) ||
            binder.s64IntegerAttr(group, "group", 1) ||
            binder.s64IntegerAttr(offsetGroup, "offset_group", 1))
          return failure();

        for (unsigned i = 0; i < rank - 2; i++) {
          if (pads[i] != pads[rank + i - 2])
            return rewriter.notifyMatchFailure(
                binder.op, "unsupported: asymmetric padding");
        }

        // Identify and assign names to operands
        Value input, weight, offset, bias, mask;
        bool useMask = false;
        input = operands[0];
        weight = operands[1];
        offset = operands[2];
        if (operands.size() == 4) {
          auto unknownOpdRank = Torch::getTensorRank(operands[3]);
          if (!unknownOpdRank)
            return failure();
          if (*unknownOpdRank == 1)
            bias = operands[3];
          else if (*unknownOpdRank == rank) {
            mask = operands[3];
            useMask = true;
          } else
            llvm_unreachable("onnx.DeformConv: optional 4th operand of "
                             "unexpected rank encountered");
        }
        if (operands.size() == 5) {
          bias = operands[3];
          mask = operands[4];
          useMask = true;
        }

        // assign default operand values if necessary
        ArrayRef<int64_t> weightSizes = weightType.getSizes();
        ArrayRef<int64_t> offsetSizes = offsetType.getSizes();
        if (!bias) {
          int64_t outputChannels = weightSizes[0];
          SmallVector<int64_t> biasShape(1, outputChannels);
          Value biasShapeList = mlir::torch::onnx_c::createConstantIntList(
              binder, rewriter, biasShape);
          Value cstZero = Torch::getConstantWithGivenDtypeAndValue(
              rewriter, loc, 0.0f, inputType.getDtype());
          bias =
              Torch::createInitTensor(rewriter, loc,
                                      rewriter.getType<Torch::ValueTensorType>(
                                          biasShape, inputType.getDtype()),
                                      cstZero, biasShapeList);
        }
        if (!mask) {
          int64_t batchSize = inputType.getSizes()[0];
          int64_t kernelHeight = weightSizes[2];
          int64_t kernelWidth = weightSizes[3];
          int64_t outputHeight = offsetSizes[2];
          int64_t outputWidth = offsetSizes[3];
          int64_t maskDimOne = offsetGroup * kernelHeight * kernelWidth;
          SmallVector<int64_t> maskShape(
              {batchSize, maskDimOne, outputHeight, outputWidth});
          Value cstOne = Torch::getConstantWithGivenDtypeAndValue(
              rewriter, loc, 1.0f, inputType.getDtype());
          Value maskShapeList = mlir::torch::onnx_c::createConstantIntList(
              binder, rewriter, maskShape);
          mask =
              Torch::createInitTensor(rewriter, loc,
                                      rewriter.getType<Torch::ValueTensorType>(
                                          maskShape, inputType.getDtype()),
                                      cstOne, maskShapeList);
        }

        // get attributes as constant values
        SmallVector<Value> dilationValues, padValues, strideValues;
        for (auto i : dilations)
          dilationValues.push_back(
              Torch::ConstantIntOp::create(rewriter, loc, i));
        for (auto i : pads)
          padValues.push_back(Torch::ConstantIntOp::create(rewriter, loc, i));
        for (auto i : strides)
          strideValues.push_back(
              Torch::ConstantIntOp::create(rewriter, loc, i));
        Value groupValue = Torch::ConstantIntOp::create(rewriter, loc, group);
        Value offsetGroupValue =
            Torch::ConstantIntOp::create(rewriter, loc, offsetGroup);
        Value useMaskValue = Torch::ConstantBoolOp::create(
            rewriter, loc, rewriter.getBoolAttr(useMask));
        rewriter.replaceOpWithNewOp<Torch::TorchvisionDeformConv2dOp>(
            binder.op, resultType, input, weight, offset, mask, bias,
            strideValues[0], strideValues[1], padValues[0], padValues[1],
            dilationValues[0], dilationValues[1], groupValue, offsetGroupValue,
            useMaskValue);
        return success();
      });
  patterns.onOp(
      "Det", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value input;
        if (binder.tensorOperand(input) || binder.tensorResultType(resultType))
          return failure();
        rewriter.replaceOpWithNewOp<Torch::AtenLinalgDetOp>(binder.op,
                                                            resultType, input);
        return success();
      });
  patterns.onOp(
      "DequantizeLinear", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand, scale, zeropoint;
        if (binder.getNumOperands() < 2 || binder.getNumOperands() > 3 ||
            binder.tensorOperandAtIndex(operand, 0) ||
            binder.tensorOperandAtIndex(scale, 1) ||
            binder.tensorResultType(resultType))
          return failure();

        auto loc = binder.getLoc();
        if (binder.getNumOperands() == 3 &&
            !isa<Torch::NoneType>(binder.op->getOperand(2).getType())) {
          if (binder.tensorOperandAtIndex(zeropoint, 2))
            return failure();
        }

        auto operandTy = cast<Torch::ValueTensorType>(operand.getType());
        auto typedOperand = cast<TypedValue<Torch::ValueTensorType>>(operand);
        auto scaleTy = dyn_cast<Torch::ValueTensorType>(scale.getType());
        if (!scaleTy || !scaleTy.hasSizes())
          return rewriter.notifyMatchFailure(binder.op, "requires known rank");
        if (!resultType.hasDtype())
          return rewriter.notifyMatchFailure(binder.op,
                                             "requires known result dtype");

        // Check for block quantization (block_size > 0).
        // Note: block quantization with 2 operands (no zero_point) is not
        // yet supported because the handler requires exactly 3 operands
        // (tensorOperands(operands, 3) above). When needed, add a
        // 2-operand path that uses a zero constant for zero_point.
        int64_t blockSize = 0;
        (void)binder.s64IntegerAttr(blockSize, "block_size", 0);
        if (blockSize > 0) {
          if (!operandTy.hasSizes())
            return rewriter.notifyMatchFailure(
                binder.op, "block quantization requires known operand rank");

          int64_t axis = 1;
          (void)binder.s64IntegerAttr(axis, "axis", 1);

          auto operandSizes = operandTy.getSizes();
          int64_t rank = operandSizes.size();
          if (axis < 0)
            axis += rank;
          if (axis < 0 || axis >= rank)
            return rewriter.notifyMatchFailure(
                binder.op, "axis out of range for operand rank");

          int64_t K = operandSizes[axis];
          if (K == Torch::kUnknownSize)
            return rewriter.notifyMatchFailure(
                binder.op,
                "block quantization requires static size on quantized axis");
          if (K % blockSize != 0)
            return rewriter.notifyMatchFailure(
                binder.op, "axis size not divisible by block_size");
          int64_t G = K / blockSize;

          auto zpTy = cast<Torch::ValueTensorType>(zeropoint.getType());
          if (!zpTy.hasSizes())
            return rewriter.notifyMatchFailure(
                binder.op, "block quantization requires known zero_point rank");

          // Build reshaped sizes: [..., G, blockSize, ...]
          SmallVector<int64_t> reshapedSizes(operandSizes);
          reshapedSizes[axis] = G;
          reshapedSizes.insert(reshapedSizes.begin() + axis + 1, blockSize);

          // Helper to build a dim value: use aten.size.int for dynamic dims,
          // constant for static dims. Reads sizes from the tensor type itself.
          auto getDimValue = [&](TypedValue<Torch::ValueTensorType> tensor,
                                 int64_t dimIdx) -> Value {
            auto sizes = tensor.getType().getSizes();
            if (sizes[dimIdx] != Torch::kUnknownSize)
              return Torch::ConstantIntOp::create(
                  rewriter, loc, rewriter.getI64IntegerAttr(sizes[dimIdx]));
            Value dimConst = Torch::ConstantIntOp::create(
                rewriter, loc, rewriter.getI64IntegerAttr(dimIdx));
            return Torch::AtenSizeIntOp::create(
                rewriter, loc, rewriter.getType<Torch::IntType>(), tensor,
                dimConst);
          };

          // Build reshape dim list, using size.int for dynamic dims.
          SmallVector<Value> reshapeDimValues;
          for (int64_t i = 0; i < (int64_t)reshapedSizes.size(); ++i) {
            if (i < axis) {
              reshapeDimValues.push_back(getDimValue(typedOperand, i));
            } else if (i == axis) {
              reshapeDimValues.push_back(Torch::ConstantIntOp::create(
                  rewriter, loc, rewriter.getI64IntegerAttr(G)));
            } else if (i == axis + 1) {
              reshapeDimValues.push_back(Torch::ConstantIntOp::create(
                  rewriter, loc, rewriter.getI64IntegerAttr(blockSize)));
            } else {
              // Dims after the inserted blockSize dim: original index is i-1.
              reshapeDimValues.push_back(getDimValue(typedOperand, i - 1));
            }
          }
          Value reshapeDimsList = Torch::PrimListConstructOp::create(
              rewriter, loc,
              Torch::ListType::get(
                  Torch::IntType::get(binder.op->getContext())),
              reshapeDimValues);

          // Block dequantization: y = (x - zero_point) * scale
          // where each block of `blockSize` elements along `axis` shares
          // one scale and zero_point value.
          //
          // Running example: x:[4,8] ui8, scale:[4,2] f32, zp:[4,2] ui8,
          //                  axis=1, block_size=4, G=2

          // Step 1: Reshape x: [4,8] -> [4,2,4] (split axis into G groups
          // of blockSize).
          auto reshapedTy = operandTy.getWithSizesAndDtype(
              reshapedSizes, operandTy.getOptionalDtype());
          Value reshaped = Torch::AtenReshapeOp::create(
              rewriter, loc, reshapedTy, operand, reshapeDimsList);

          // Step 2: Cast x to output dtype: [4,2,4] ui8 -> [4,2,4] f32.
          Value none = Torch::ConstantNoneOp::create(rewriter, loc);
          Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
          auto outScalarTy = Torch::getScalarTypeForType(resultType.getDtype());
          Value outDtypeConst = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getType<Torch::IntType>(),
              rewriter.getIntegerAttr(rewriter.getIntegerType(64),
                                      static_cast<int64_t>(outScalarTy)));
          auto reshapedCastTy = operandTy.getWithSizesAndDtype(
              reshapedSizes, resultType.getDtype());
          Value castedX = Torch::AtenToDtypeOp::create(
              rewriter, loc, reshapedCastTy, reshaped, outDtypeConst,
              /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
              /*memory_format=*/none);

          // Step 3: Unsqueeze zero_point and cast: [4,2] ui8 -> [4,2,1] f32.
          // The inserted dim=1 broadcasts against blockSize in step 4.
          Value cstAxisP1 = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(axis + 1));
          SmallVector<int64_t> zpUnsqSizes(zpTy.getSizes());
          zpUnsqSizes.insert(zpUnsqSizes.begin() + axis + 1, 1);
          auto zpUnsqTy =
              zpTy.getWithSizesAndDtype(zpUnsqSizes, zpTy.getOptionalDtype());
          Value zpUnsq = Torch::AtenUnsqueezeOp::create(rewriter, loc, zpUnsqTy,
                                                        zeropoint, cstAxisP1);
          auto zpCastTy =
              zpTy.getWithSizesAndDtype(zpUnsqSizes, resultType.getDtype());
          Value zpCasted = Torch::AtenToDtypeOp::create(
              rewriter, loc, zpCastTy, zpUnsq, outDtypeConst,
              /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
              /*memory_format=*/none);

          // Step 4: Sub x - zero_point: [4,2,4] - [4,2,1] -> [4,2,4]
          // (broadcasts zp along block dim).
          Value one = Torch::ConstantFloatOp::create(
              rewriter, loc, rewriter.getF64FloatAttr(1.0));
          Value diff = Torch::AtenSubTensorOp::create(
              rewriter, loc, reshapedCastTy, castedX, zpCasted, one);

          // Step 5: Unsqueeze scale: [4,2] f32 -> [4,2,1] f32.
          SmallVector<int64_t> scaleUnsqSizes(scaleTy.getSizes());
          scaleUnsqSizes.insert(scaleUnsqSizes.begin() + axis + 1, 1);
          auto scaleUnsqTy = scaleTy.getWithSizesAndDtype(
              scaleUnsqSizes, scaleTy.getOptionalDtype());
          Value scaleUnsq = Torch::AtenUnsqueezeOp::create(
              rewriter, loc, scaleUnsqTy, scale, cstAxisP1);

          // Step 6: Mul diff * scale: [4,2,4] * [4,2,1] -> [4,2,4]
          // (broadcasts scale along block dim).
          Value scaled = Torch::AtenMulTensorOp::create(
              rewriter, loc, reshapedCastTy, diff, scaleUnsq);

          // Step 7: Reshape back: [4,2,4] -> [4,8].
          SmallVector<Value> origDimValues;
          for (int64_t i = 0; i < rank; ++i)
            origDimValues.push_back(getDimValue(typedOperand, i));
          Value origDimsList = Torch::PrimListConstructOp::create(
              rewriter, loc,
              Torch::ListType::get(
                  Torch::IntType::get(binder.op->getContext())),
              origDimValues);
          rewriter.replaceOpWithNewOp<Torch::AtenReshapeOp>(
              binder.op, resultType, scaled, origDimsList);
          return success();
        }

        int64_t scaleRank = scaleTy.getSizes().size();
        if (scaleRank > 1)
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: only per-tensor or per-axis "
                         "quantization supported");

        if (!operandTy.hasDtype())
          return rewriter.notifyMatchFailure(binder.op,
                                             "requires known input dtype");
        auto operandETy = operandTy.getDtype();
        if (!isSupportedQuantizeDequantizeLinearDtype(operandETy))
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: unsupported quantized input dtype");
        bool fpOperand = isa<mlir::FloatType>(operandETy);
        bool isPerTensorQuantization = false;
        if (scaleRank == 0 ||
            llvm::all_of(scaleTy.getSizes(), [](int64_t s) { return s == 1; }))
          isPerTensorQuantization = true;

        // (TODO) Case: Per-Channel Quantization for floating point input.
        if (scaleRank == 1 && fpOperand)
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: support for per-Channel Quantization "
                         "for floating point input not present");

        if (isPerTensorQuantization) {
          scale = Torch::AtenItemOp::create(
              rewriter, loc, rewriter.getType<Torch::FloatType>(), scale);

          if (zeropoint) {
            Type zeropointTy = rewriter.getType<Torch::IntType>();
            if (fpOperand)
              zeropointTy = rewriter.getType<Torch::FloatType>();
            zeropoint = Torch::AtenItemOp::create(rewriter, loc, zeropointTy,
                                                  zeropoint);
          } else {
            zeropoint = Torch::ConstantIntOp::create(rewriter, loc, 0);
          }
        } else if (!zeropoint) {
          // dequantize_per_channel uses None for a default zero point of zero.
          zeropoint = Torch::ConstantNoneOp::create(rewriter, loc);
        }

        auto resultETy = resultType.getDtype();
        Value resultETyConst =
            Torch::getDtypeIntValueForType(rewriter, loc, resultETy);

        Value operandETyConst =
            Torch::getDtypeIntValueForType(rewriter, loc, operandETy);

        if (!fpOperand) {
          auto [minInt, maxInt] = createQuantizationBounds(
              rewriter, loc, cast<IntegerType>(operandETy));

          Value dequantize;
          // Case 1: Per-Tensor Quantization for non-floating point input.
          if (isPerTensorQuantization) {
            dequantize =
                Torch::QuantizedDecomposedDequantizePerTensorOp::create(
                    rewriter, loc, resultType, operand, scale, zeropoint,
                    minInt, maxInt, operandETyConst, resultETyConst);
          } else {
            // Case 2: Per-Channel Quantization for non-floating point input.
            int64_t axis;
            if (binder.s64IntegerAttr(axis, "axis", 1))
              return failure();

            Value cstAxis = Torch::ConstantIntOp::create(rewriter, loc, axis);

            dequantize =
                Torch::QuantizedDecomposedDequantizePerChannelOp::create(
                    rewriter, loc, resultType, operand, scale, zeropoint,
                    cstAxis, minInt, maxInt, operandETyConst, resultETyConst);
          }
          rewriter.replaceOp(binder.op, dequantize);
          return success();
        }

        // Case 3: Per-Tensor Quantization for floating point input.
        Value none = Torch::ConstantNoneOp::create(rewriter, loc);
        Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
        Value tyConst =
            Torch::getDtypeIntValueForType(rewriter, loc, resultETy);
        Value toDtype = Torch::AtenToDtypeOp::create(
            rewriter, loc, resultType, operand, tyConst,
            /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
            /*memory_format=*/none);

        Value one = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(1.0));
        Value sub = Torch::AtenSubScalarOp::create(rewriter, loc, resultType,
                                                   toDtype, zeropoint, one);
        rewriter.replaceOpWithNewOp<Torch::AtenMulScalarOp>(
            binder.op, resultType, sub, scale);
        return success();
      });
  patterns.onOp("Div", 7,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value lhs, rhs;
                  if (binder.tensorOperands(lhs, rhs) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenDivTensorOp>(
                      binder.op, resultType, lhs, rhs);
                  return success();
                });
  patterns.onOp(
      "Dropout", 12, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        int64_t numOperands = binder.op->getNumOperands();
        SmallVector<Value> operands;
        int64_t seed;
        if (binder.tensorOperands(operands, numOperands) ||
            binder.s64IntegerAttr(seed, "seed", 0) ||
            binder.tensorResultTypeAtIndex(resultType, 0))
          return failure();

        // Global Seed value is 0.
        if (seed != 0) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "expected seed value to be 0");
        }

        Value ratio, trainingMode;
        if (numOperands == 3) {
          ratio =
              Torch::AtenFloatImplicitOp::create(rewriter, loc, operands[1]);
          Value trainVal = operands[2];
          auto trainTensorType =
              dyn_cast<Torch::BaseTensorType>(trainVal.getType());
          if (!trainTensorType)
            return rewriter.notifyMatchFailure(binder.op,
                                               "train tensor must have a type");

          Type inputDtype = trainTensorType.getOptionalDtype();
          if (!inputDtype || !inputDtype.isInteger(1))
            return rewriter.notifyMatchFailure(
                binder.op,
                "train tensor must have an integer dtype of width 1");

          std::optional<unsigned> inputRank = Torch::getTensorRank(trainVal);
          if (!inputRank || *inputRank != 0)
            return rewriter.notifyMatchFailure(binder.op,
                                               "train tensor must have rank 0");

          if (auto valueTensorLiteralOp =
                  trainVal.getDefiningOp<Torch::ValueTensorLiteralOp>()) {
            auto val = cast<DenseElementsAttr>(valueTensorLiteralOp.getValue())
                           .getSplatValue<bool>();
            trainingMode = Torch::ConstantBoolOp::create(rewriter, loc, val);
          } else {
            Value trainingModeScalar =
                Torch::AtenIntImplicitOp::create(rewriter, loc, operands[2]);
            Value cstOne = Torch::ConstantIntOp::create(rewriter, loc, 1);
            trainingMode = Torch::AtenEqIntOp::create(
                rewriter, loc, trainingModeScalar, cstOne);
          }
        } else if (numOperands == 2) {
          ratio =
              Torch::AtenFloatImplicitOp::create(rewriter, loc, operands[1]);
          trainingMode = Torch::ConstantBoolOp::create(rewriter, loc, false);
        } else {
          ratio = Torch::ConstantFloatOp::create(rewriter, loc,
                                                 rewriter.getF64FloatAttr(0.5));
          trainingMode = Torch::ConstantBoolOp::create(rewriter, loc, false);
        }

        Value dropout = Torch::AtenDropoutOp::create(rewriter, loc, resultType,
                                                     /*input=*/operands[0],
                                                     ratio, trainingMode);

        if (binder.op->getNumResults() == 1) {
          rewriter.replaceOp(binder.op, dropout);
          return success();
        }
        Torch::ValueTensorType maskType;
        if (binder.tensorResultTypeAtIndex(maskType, 1))
          return failure();
        Value dtype = Torch::ConstantIntOp::create(
            rewriter, loc, (int64_t)torch_upstream::ScalarType::Bool);
        Value none = Torch::ConstantNoneOp::create(rewriter, loc);
        Value mask = Torch::AtenOnesLikeOp::create(
            rewriter, loc, maskType, operands[0], dtype, /*layout=*/none,
            /*device=*/none, /*pin_memory=*/none, /*memory_format=*/none);
        rewriter.replaceOp(binder.op, {dropout, mask});
        return success();
      });
  patterns.onOp(
      "DynamicQuantizeLinear", 11,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Value input;
        Torch::ValueTensorType resultType, scaleType, zeroPointType;
        if (binder.tensorOperand(input) ||
            binder.tensorResultTypeAtIndex(resultType, 0) ||
            binder.tensorResultTypeAtIndex(scaleType, 1) ||
            binder.tensorResultTypeAtIndex(zeroPointType, 2))
          return failure();

        Value scale, zeroPoint;

        // scale = ( max(0, max(input)) - min(0, min(input)) ) / 255
        Value inputMax =
            Torch::AtenMaxOp::create(rewriter, loc, scaleType, input);
        Value inputMin =
            Torch::AtenMinOp::create(rewriter, loc, scaleType, input);
        Value constantZero = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(0));
        Value constantOne = Torch::ConstantIntOp::create(rewriter, loc, 1);
        Value zeroTensor =
            createRank0Tensor(rewriter, loc, scaleType, constantZero);
        Value inputMaxW0 = Torch::AtenMaximumOp::create(
            rewriter, loc, scaleType, inputMax, zeroTensor);
        Value inputMinW0 = Torch::AtenMinimumOp::create(
            rewriter, loc, scaleType, inputMin, zeroTensor);
        Value scaleTensor = Torch::AtenSubTensorOp::create(
            rewriter, loc, scaleType, inputMaxW0, inputMinW0, constantOne);
        // Note: the following is hard-coded for ui8
        Value width = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(255));
        Value widthTensor = createRank0Tensor(rewriter, loc, scaleType, width);
        scaleTensor = Torch::AtenDivTensorOp::create(rewriter, loc, scaleType,
                                                     scaleTensor, widthTensor);
        // compute the preZeroPoint = 0 - (inputMin/scale)
        // compute the zeroPoint = cast ( round (clip or saturate
        // (preZeroPoint)))
        Value preZeroPoint = Torch::AtenDivTensorOp::create(
            rewriter, loc, scaleType, inputMin, scaleTensor);
        preZeroPoint = Torch::AtenSubTensorOp::create(
            rewriter, loc, scaleType, zeroTensor, preZeroPoint, constantOne);
        // saturate to interval [0, 255]
        preZeroPoint =
            Torch::AtenClampOp::create(rewriter, loc, scaleType, preZeroPoint,
                                       /*min=*/constantZero, /*max=*/width);
        // round, then cast to uint8
        preZeroPoint =
            Torch::AtenRoundOp::create(rewriter, loc, scaleType, preZeroPoint);
        auto zpElemTy = cast<IntegerType>(zeroPointType.getDtype());
        Value tyConst = Torch::getDtypeIntValueForType(rewriter, loc, zpElemTy);

        Value none = Torch::ConstantNoneOp::create(rewriter, loc);
        Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
        Value zeroPointTensor = Torch::AtenToDtypeOp::create(
            rewriter, loc, zeroPointType, preZeroPoint, tyConst,
            /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
            /*memory_format=*/none);

        // extract scale and zeroPoint scalars to pass to createQuantizeTensor
        zeroPoint = Torch::AtenItemOp::create(
            rewriter, loc, rewriter.getType<Torch::IntType>(), zeroPointTensor);
        scale = Torch::AtenItemOp::create(
            rewriter, loc, rewriter.getType<Torch::FloatType>(), scaleTensor);
        // get tensor output
        Value output;
        if (failed(createQuantizeTensor(rewriter, loc, input, scale, zeroPoint,
                                        resultType, output)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to create quantized output tensor");
        rewriter.replaceOp(binder.op, {output, scaleTensor, zeroPointTensor});
        return success();
      });
  patterns.onOp("Equal", 1,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value lhs, rhs;
                  std::string direction;
                  if (binder.tensorOperands(lhs, rhs) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenEqTensorOp>(
                      binder.op, resultType, lhs, rhs);
                  return success();
                });
  patterns.onOp(
      "Elu", 6, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        Value input;
        float alpha;
        if (binder.tensorOperand(input) ||
            binder.f32FloatAttr(alpha, "alpha", kEluAlpha) ||
            binder.tensorResultType(resultType))
          return failure();
        rewriter.replaceOp(binder.op,
                           createElu(rewriter, loc, resultType, input, alpha));
        return success();
      });
  patterns.onOp("Erf", 13,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  std::string direction;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenErfOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp("Exp", 6,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenExpOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp(
      "Expand", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        // uses ideas and code from onnx.Reshape
        auto loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        Value data, shape;
        if (binder.tensorOperands(data, shape) ||
            binder.tensorResultType(resultType))
          return failure();

        auto dataType = cast<Torch::BaseTensorType>(data.getType());
        auto shapeType = cast<Torch::BaseTensorType>(shape.getType());
        if (!dataType.hasSizes() || !shapeType.hasSizes())
          return failure();

        auto shapeSizes = shapeType.getSizes();
        ArrayRef<int64_t> dataShape = dataType.getSizes();
        int64_t dataRank = dataShape.size();
        int64_t shapeRank = shapeSizes.size();
        if (shapeRank != 1 || shapeSizes[0] == Torch::kUnknownSize)
          return failure();

        auto rankDifference = dataRank - shapeSizes[0];

        SmallVector<int64_t> selectSizes;
        Type selectResultType = shapeType.getWithSizesAndDtype(
            llvm::ArrayRef(selectSizes), shapeType.getOptionalDtype());
        // Variable to store 1-D onnx shape tensor, shapeSizes[0] has the
        // dimension size
        // A constant zero value
        Value zero = Torch::ConstantIntOp::create(rewriter, loc, 0);
        // Variable to store pytorch int list of shape (dimension)
        SmallVector<Value> dimList;

        // Convert the shape tensor from vector of int64_t to torch int list as
        // we are using torch implementation Torch::AtenBroadcastToOp which
        // takes list of int
        for (int i = 0; i < shapeSizes[0]; i++) {
          // extract dim from shape
          Value selectIndex = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getType<Torch::IntType>(), i);
          Value extract = Torch::AtenSelectIntOp::create(
              rewriter, loc, selectResultType, shape, zero, selectIndex);
          Value selectDim = Torch::AtenItemOp::create(
              rewriter, loc, rewriter.getType<Torch::IntType>(), extract);
          // compute dim to pass to broadcast op. For non-broadcastable dims,
          // pass -1
          Value dim;
          if (i + rankDifference >= 0 && dataShape[i + rankDifference] != 1) {
            // 1. if dataShape[i + rankDiff] > 1, then this cannot be
            // broadcasted
            // 2. we will explicitly disallow broadcasting dynamic dims that are
            // secretly 1.
            dim = Torch::ConstantIntOp::create(rewriter, loc, -1);
            // Assert dataShape[i + rankDiff] >= selectDim. If both are
            // constant, this should fold out.
            Value iv =
                Torch::ConstantIntOp::create(rewriter, loc, i + rankDifference);
            auto sz = Torch::AtenSizeIntOp::create(
                rewriter, loc, rewriter.getType<Torch::IntType>(), data, iv);
            Value gtSelect =
                Torch::AtenGeIntOp::create(rewriter, loc, sz, selectDim);
            Torch::RuntimeAssertOp::create(
                rewriter, loc, gtSelect,
                rewriter.getStringAttr(
                    "onnx.Expand input has a dim that is not statically 1; "
                    "expected this dim >= dim provided shape."));
          } else {
            // 1. excess selectDims get included in broadcast (shapeSizes[0] >
            // dataRank)
            // 2. selectDims which correspond to dataShape == 1 get included in
            // broadcast
            dim = selectDim;
          }
          dimList.push_back(dim);
        }
        Value dimValueList = Torch::PrimListConstructOp::create(
            rewriter, binder.getLoc(),
            Torch::ListType::get(Torch::IntType::get(binder.op->getContext())),
            dimList);
        rewriter.replaceOpWithNewOp<Torch::AtenBroadcastToOp>(
            binder.op, resultType, data, dimValueList);
        return success();
      });
  patterns.onOp(
      "EyeLike", 9, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand;
        int64_t dtypeIntOnnx, diagonalIndex;
        if (binder.tensorOperand(operand) ||
            binder.s64IntegerAttr(dtypeIntOnnx, "dtype", 1) ||
            binder.s64IntegerAttr(diagonalIndex, "k", 0) ||
            binder.tensorResultType(resultType))
          return failure();

        auto operandTy = cast<Torch::ValueTensorType>(operand.getType());
        SmallVector<int64_t> shape(operandTy.getSizes());
        for (unsigned i = 0; i < shape.size(); i++) {
          if (shape[i] == ShapedType::kDynamic)
            shape[i] = Torch::kUnknownSize;
        }

        Value cst0 = Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 0);
        Value cst1 = Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 1);
        Value nVal = Torch::AtenSizeIntOp::create(rewriter, binder.getLoc(),
                                                  operand, cst0);
        Value mVal = Torch::AtenSizeIntOp::create(rewriter, binder.getLoc(),
                                                  operand, cst1);
        Value noneVal =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        std::optional<int64_t> dtypeIntTorch =
            onnxDtypeIntToTorchDtypeInt(dtypeIntOnnx);
        if (!dtypeIntTorch.has_value()) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented support for the given dtype conversion");
        }
        Value dtypeVal = Torch::ConstantIntOp::create(rewriter, binder.getLoc(),
                                                      dtypeIntTorch.value());

        // diagonalIndex = 0 populates the main diagonal
        // diagonalIndex > 0 populates an upper diagonal
        // diagonalIndex < 0 populates a lower diagonal
        if (diagonalIndex == 0) {
          rewriter.replaceOpWithNewOp<Torch::AtenEyeMOp>(
              binder.op, resultType, nVal, mVal, dtypeVal, noneVal, noneVal,
              noneVal);
          return success();
        }

        Value diagVal = Torch::ConstantIntOp::create(rewriter, binder.getLoc(),
                                                     std::abs(diagonalIndex));
        Value newN, newM, dimVal, startVal;
        // get shapes of main diag eye op and zeros op
        if (diagonalIndex > 0) {
          newN = nVal;
          newM = Torch::AtenSubIntOp::create(rewriter, binder.getLoc(), mVal,
                                             diagVal);
          if (shape[1] != Torch::kUnknownSize) {
            shape[1] -= diagonalIndex;
          }
          dimVal = cst1;
          startVal = mVal;
        } else {
          newN = Torch::AtenSubIntOp::create(rewriter, binder.getLoc(), nVal,
                                             diagVal);
          newM = mVal;
          if (shape[0] != Torch::kUnknownSize) {
            shape[0] += diagonalIndex;
          }
          dimVal = cst0;
          startVal = nVal;
        }

        // create main diag eye op
        auto eyeResultType = rewriter.getType<Torch::ValueTensorType>(
            shape, resultType.getOptionalDtype());
        Value eyeOp = Torch::AtenEyeMOp::create(
            rewriter, binder.getLoc(), eyeResultType, newN, newM, dtypeVal,
            noneVal, noneVal, noneVal);
        // create zeros op
        SmallVector<Value> zerosShapeValues = {nVal, mVal};
        Value zerosShapeList = Torch::PrimListConstructOp::create(
            rewriter, binder.getLoc(),
            rewriter.getType<Torch::ListType>(
                rewriter.getType<Torch::IntType>()),
            zerosShapeValues);
        Value zerosOp = Torch::AtenZerosOp::create(
            rewriter, binder.getLoc(), resultType, zerosShapeList, dtypeVal,
            noneVal, noneVal, noneVal);

        // embeds the values of the eye matrix into zeros
        rewriter.replaceOpWithNewOp<Torch::AtenSliceScatterOp>(
            binder.op, resultType, zerosOp, eyeOp, dimVal,
            /*start=*/diagVal, /*end=*/startVal, /*step=*/cst1);
        return success();
      });
  patterns.onOp(
      "Flatten", 11, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        // Flatten means to partition the input tensor's dimensions
        // into a "left range" spanning 0 to axis - 1 and a "right range"
        // spanning axis to rank - 1.  Each range is then collapsed
        // into a single dimension, resulting in a 2-D tensor.
        // If either range is empty, it is replaced with a single
        // dimension of size 1.
        //
        // For example, for a 4-D input tensor of shape (a, b, c, d)
        // and axis==2, flatten produces a 2-D tensor of shape
        // (a*b, c*d).
        //
        // If instead axis==0, the left range is empty, and the result
        // is (1, a*b*c*d).

        Torch::ValueTensorType resultType;
        Value operand;
        int64_t axis;
        if (binder.tensorOperand(operand) ||
            binder.s64IntegerAttr(axis, "axis", 1) ||
            binder.tensorResultType(resultType))
          return failure();

        auto operandTy = cast<Torch::ValueTensorType>(operand.getType());
        llvm::SmallVector<int64_t> shape(operandTy.getSizes());
        int64_t rank = shape.size();

        // If axis is negative, count from the right instead of left
        if (axis < 0)
          axis = rank + axis;

        // We collapse in the dimensions to the right of the axis.
        for (int i = axis + 1; i < rank; ++i) {
          bool dynamic = shape[axis] == Torch::kUnknownSize ||
                         shape[i] == Torch::kUnknownSize;
          if (dynamic) {
            shape[axis] = Torch::kUnknownSize;
          } else {
            shape[axis] = shape[axis] * shape[i];
          }
        }

        shape.resize(axis + 1, 1);

        auto baseType = rewriter.getType<Torch::ValueTensorType>(
            shape, operandTy.getDtype());
        Value collapsedRight;
        if (axis >= rank) {
          // If the right range is empty, add a dim of size 1 to the
          // right side of the shape:
          // cr = torch.unsqueeze(x, x.ndim)
          Value rankConst =
              Torch::ConstantIntOp::create(rewriter, binder.getLoc(), rank);
          collapsedRight = Torch::AtenUnsqueezeOp::create(
              rewriter, binder.getLoc(), baseType, operand, rankConst);
        } else {
          // Otherwise, collapse the right range into a single dimension:
          // cr = torch._prims.collapse(x, axis, x.ndim - 1)
          Value axisConst =
              Torch::ConstantIntOp::create(rewriter, binder.getLoc(), axis);
          Value rankLess1Const =
              Torch::ConstantIntOp::create(rewriter, binder.getLoc(), rank - 1);
          collapsedRight = Torch::PrimsCollapseOp::create(
              rewriter, binder.getLoc(), baseType, operand, axisConst,
              rankLess1Const);
        }

        Value zero = Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 0);

        if (axis <= 0) {
          // If the left range is empty, add a dim of size 1 to the
          // left side of the shape:
          // torch.unsqueeze(cr, 0)
          rewriter.replaceOpWithNewOp<Torch::AtenUnsqueezeOp>(
              binder.op, resultType, collapsedRight, zero);
          return success();
        }

        // Otherwise, collapse the left range into a single dimension:
        // torch._prims.collapse(cr, 0, axis - 1)
        Value axisLess1Const =
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(), axis - 1);
        rewriter.replaceOpWithNewOp<Torch::PrimsCollapseOp>(
            binder.op, resultType, collapsedRight, zero, axisLess1Const);
        return success();
      });
  patterns.onOp("Floor", 13,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenFloorOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp(
      "ConstantOfShape", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value shape;
        if (binder.tensorOperand(shape) || binder.tensorResultType(resultType))
          return failure();

        // convert shape tensor to list of ints
        auto shapeSizes =
            dyn_cast<Torch::ValueTensorType>(shape.getType()).getSizes();
        SmallVector<Value> dimList;
        Torch::BaseTensorType shapeType =
            cast<Torch::BaseTensorType>(shape.getType());
        Type selectResultType = rewriter.getType<Torch::ValueTensorType>(
            ArrayRef<int64_t>({}), shapeType.getOptionalDtype());
        Value zero = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(), 0);

        for (int i = 0; i < shapeSizes[0]; i++) {
          Value selectIndex = Torch::ConstantIntOp::create(
              rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(), i);
          Value extract = Torch::AtenSelectIntOp::create(
              rewriter, binder.getLoc(), selectResultType, shape, zero,
              selectIndex);
          Value dim = Torch::AtenItemOp::create(
              rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
              extract);
          dimList.push_back(dim);
        }

        Value dimValueList = Torch::PrimListConstructOp::create(
            rewriter, binder.getLoc(),
            Torch::ListType::get(Torch::IntType::get(binder.op->getContext())),
            dimList);
        Value noneVal =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value dtypeVal = noneVal;
        if (resultType.hasDtype()) {
          dtypeVal = Torch::getDtypeIntValueForType(rewriter, binder.getLoc(),
                                                    resultType.getDtype());
        }

        // Get fill_value if it is present.
        // Assumption : resultDType and value attr type match.
        auto attr = binder.op->getAttr("torch.onnx.value");

        // Extract the fill value and dtype
        // ONNX requires value attr to be a tensor
        Value splatvalue;
        // if no value attr is provided, default is 0.0 float value
        if (!attr) {
          splatvalue = Torch::ConstantFloatOp::create(
              rewriter, binder.getLoc(), rewriter.getF64FloatAttr(0.0));
        }

        // If its a dense resource attr we need to convert to a dense type:
        if (DenseResourceElementsAttr rattr =
                dyn_cast_or_null<DenseResourceElementsAttr>(attr)) {
          // Bytes are stored in little endian order. Big endian support will
          // require swizzling.
          if (!Endian::little) {
            binder.op->emitError(
                "unimplemented: importing on big endian systems");
            return failure();
          }

          auto ty = cast<ShapedType>(rattr.getType());
          auto ptr = rattr.getRawHandle().getBlob()->getData();
          auto denseAttr = DenseElementsAttr::getFromRawBuffer(ty, ptr);
          attr = dyn_cast_or_null<SplatElementsAttr>(denseAttr);
        }

        Attribute splattr;
        if (attr && isa<SplatElementsAttr>(attr)) {
          auto denseAttr = cast<DenseElementsAttr>(attr);
          splattr = denseAttr.getSplatValue<Attribute>();
        }

        if (splattr && !isa<FloatAttr, IntegerAttr>(splattr)) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "`value` attr tensor only supports types int and float for now.");
        }

        if (auto intattr = dyn_cast_or_null<IntegerAttr>(splattr)) {
          IntegerType intty = cast<IntegerType>(intattr.getType());
          int64_t value;
          if (intty.isUnsignedInteger()) {
            value = intattr.getUInt();
          } else if (intty.isSignedInteger()) {
            value = intattr.getSInt();
          } else {
            value = intattr.getInt();
          }
          splatvalue =
              Torch::ConstantIntOp::create(rewriter, binder.getLoc(), value);
        }

        if (auto fpattr = dyn_cast_or_null<FloatAttr>(splattr))
          splatvalue = Torch::ConstantFloatOp::create(
              rewriter, binder.getLoc(),
              rewriter.getF64FloatAttr(fpattr.getValueAsDouble()));

        rewriter.replaceOpWithNewOp<Torch::AtenFullOp>(
            binder.op, resultType, dimValueList, splatvalue, /*dtype=*/dtypeVal,
            /*layout=*/noneVal, /*device=*/noneVal, /*pin_memory=*/noneVal);
        return success();
      });
  patterns.onOp(
      "Einsum", 12, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        SmallVector<Value> tensors;
        std::string equation;
        if (binder.tensorOperands(tensors, binder.op->getNumOperands()) ||
            binder.customOpNameStringAttr(equation, "equation") ||
            binder.tensorResultType(resultType))
          return failure();
        Type listElemType =
            cast<Torch::BaseTensorType>(tensors[0].getType())
                .getWithSizesAndDtype(/*optionalSizes=*/std::nullopt,
                                      /*optionalDtype=*/nullptr);
        Type listType = Torch::ListType::get(listElemType);
        Value tensorList = Torch::PrimListConstructOp::create(
            rewriter, binder.op->getLoc(), listType, tensors);
        Value cstEquation = Torch::ConstantStrOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::StringType>(),
            rewriter.getStringAttr(equation));
        Value cstNone =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        rewriter.replaceOpWithNewOp<Torch::AtenEinsumOp>(
            binder.op, resultType, cstEquation, tensorList, /*path=*/cstNone);
        return success();
      });
  patterns.onOp(
      "BlackmanWindow", 17,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Value size;
        Torch::ValueTensorType resultType;
        int64_t periodic, output_datatype;
        if (binder.tensorOperand(size) ||
            binder.s64IntegerAttr(output_datatype, "output_datatype", 1) ||
            binder.s64IntegerAttr(periodic, "periodic", 1) ||
            binder.tensorResultType(resultType)) {
          return failure();
        }

        Location loc = binder.getLoc();
        Value a0 = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(0.42));
        Value a1 = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(-0.5));
        Value a2 = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(0.08));

        auto windowFunctionResult =
            windowFunctionImpl(binder, rewriter, size, a0, a1, a2, resultType,
                               output_datatype, periodic);

        if (failed(windowFunctionResult))
          return failure();

        return success();
      });

  patterns.onOp(
      "HannWindow", 17,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Value size;
        Torch::ValueTensorType resultType;
        int64_t periodic, output_datatype;
        if (binder.tensorOperand(size) ||
            binder.s64IntegerAttr(output_datatype, "output_datatype", 1) ||
            binder.s64IntegerAttr(periodic, "periodic", 1) ||
            binder.tensorResultType(resultType)) {
          return failure();
        }

        Location loc = binder.getLoc();
        Value a0 = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(0.5));
        Value a1 = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(-0.5));
        Value a2 = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(0.0));

        auto windowFunctionResult =
            windowFunctionImpl(binder, rewriter, size, a0, a1, a2, resultType,
                               output_datatype, periodic);

        if (failed(windowFunctionResult))
          return failure();

        return success();
      });

  patterns.onOp(
      "HammingWindow", 17,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Value size;
        Torch::ValueTensorType resultType;
        int64_t periodic, output_datatype;
        if (binder.tensorOperand(size) ||
            binder.s64IntegerAttr(output_datatype, "output_datatype", 1) ||
            binder.s64IntegerAttr(periodic, "periodic", 1) ||
            binder.tensorResultType(resultType)) {
          return failure();
        }

        Location loc = binder.getLoc();
        Value a0 = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(0.543478));
        Value a1 = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(-0.456522));
        Value a2 = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(0.0));

        auto windowFunctionResult =
            windowFunctionImpl(binder, rewriter, size, a0, a1, a2, resultType,
                               output_datatype, periodic);

        if (failed(windowFunctionResult))
          return failure();

        return success();
      });

  patterns.onOp(
      "DFT", 20, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Value inTensor, dftLength, axis;
        Torch::ValueTensorType resultType;
        int64_t inverse, onesided;
        if (binder.tensorOperandAtIndex(inTensor, 0) ||
            binder.s64IntegerAttr(inverse, "inverse", 0) ||
            binder.s64IntegerAttr(onesided, "onesided", 0) ||
            binder.tensorResultType(resultType))
          return rewriter.notifyMatchFailure(
              binder.op, "Input Tensor / attrs / resultType bind failed");
        if (!binder.tensorOperandAtIndex(dftLength, 1)) {
          // Convert to int and pass as n
          dftLength = Torch::AtenItemOp::create(
              rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
              dftLength);
        } else {
          // Default for torch is None
          dftLength = Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        }
        // Default is same for onnx and torch
        if (!binder.tensorOperandAtIndex(axis, 2)) {
          // convert to int and pass to dims
          axis = Torch::AtenItemOp::create(rewriter, binder.getLoc(),
                                           rewriter.getType<Torch::IntType>(),
                                           axis);
        } else {
          // Default in torch is -1 and onnx is -2 (since -1 is for real / img)
          axis = Torch::ConstantIntOp::create(rewriter, binder.getLoc(), -2);
        }

        if (onesided == 1)
          return rewriter.notifyMatchFailure(binder.op,
                                             "Unsupported option : onesided");
        // norm default string attr
        Value norm = Torch::ConstantStrOp::create(
            rewriter, binder.getLoc(),
            rewriter.getStringAttr(Twine("backward")));
        // Convert from [....., 2] complex number repr for fft consumption.
        Torch::ValueTensorType inType =
            binder.toValidTensorType(inTensor.getType());
        int64_t lastIndex = inType.getSizes().back();
        if (lastIndex != 1 && lastIndex != 2)
          return rewriter.notifyMatchFailure(
              binder.op,
              "Expected input tensor to have dims [..., 1] or [..., 2]");

        // concat with zeros to make it [..., 2]
        Value inForComplexVal = inTensor;
        ArrayRef<int64_t> inForComplexSizes = inType.getSizes().drop_back();
        if (lastIndex == 1) {
          Value constZeroVal = Torch::ConstantFloatOp::create(
              rewriter, binder.getLoc(), rewriter.getF64FloatAttr(0));
          Value constOne =
              Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 1);
          Value constZero =
              Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 0);
          Value padSizeList =
              Torch::PrimListConstructOp::create(
                  rewriter, binder.getLoc(),
                  Torch::ListType::get(rewriter.getType<Torch::IntType>()),
                  SmallVector<Value>({constZero, constOne}))
                  .getResult();
          Value modeVal = Torch::ConstantStrOp::create(
              rewriter, binder.getLoc(), rewriter.getStringAttr("constant"));
          SmallVector<int64_t> resSize(inForComplexSizes);
          resSize.push_back(2);
          inForComplexVal = Torch::AtenPadOp::create(
              rewriter, binder.getLoc(),
              inType.getWithSizesAndDtype(resSize, inType.getOptionalDtype()),
              inTensor, padSizeList, modeVal, constZeroVal);
        }
        Type inComplexTensorType = Torch::ValueTensorType::get(
            binder.op->getContext(), inForComplexSizes,
            mlir::ComplexType::get(inType.getDtype()));
        Value inComplexTensor = Torch::AtenViewAsComplexOp::create(
            rewriter, binder.getLoc(), inComplexTensorType, inForComplexVal);
        Value ftOp;
        if (inverse == 0) {
          ftOp = Torch::AtenFftFftOp::create(
              rewriter, binder.getLoc(), inComplexTensorType, inComplexTensor,
              /*n = */ dftLength, /*dim = */ axis, /*norm = */ norm);
        } else {
          ftOp = Torch::AtenFftIfftOp::create(
              rewriter, binder.getLoc(), inComplexTensorType, inComplexTensor,
              /*n = */ dftLength, /*dim = */ axis, /*norm = */ norm);
        }
        rewriter.replaceOpWithNewOp<Torch::AtenViewAsRealOp>(binder.op,
                                                             resultType, ftOp);
        return success();
      });
}
