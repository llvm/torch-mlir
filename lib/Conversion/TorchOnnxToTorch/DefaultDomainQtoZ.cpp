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
#include "torch-mlir/Conversion/Utils/Utils.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::onnx_c;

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

// utilities
namespace {
// In case the ReduceSum Op was not the first operation performed on the data,
// we provide the original operand through storeResult, which will be modified
// if the result will be passed onto another operation, and will be used for
// noop_with_empty_axes handling before that.
template <typename AtenReductionTypeOp>
LogicalResult reduceOpImpl(OpBinder binder, ConversionPatternRewriter &rewriter,
                           Value data, Torch::ValueTensorType resultType,
                           Value &storeResult, int64_t keepDims,
                           int64_t noop_with_empty_axes,
                           bool isIntermediateOp) {

  auto inputType = dyn_cast<Torch::ValueTensorType>(data.getType());
  if (!inputType)
    return failure();
  SmallVector<Value> axesList;
  Value axesVal;
  if (!binder.tensorOperandAtIndex(axesVal, 1)) {
    auto axesTy = dyn_cast<Torch::ValueTensorType>(axesVal.getType());
    if (!axesTy || !axesTy.areAllSizesKnown() || axesTy.getSizes().size() > 1)
      return failure();
    auto axesShape = axesTy.getSizes();
    uint64_t numAxes = (axesShape.empty()) ? 1 : axesShape.front();

    if (inputType.areAllSizesKnown() && resultType.areAllSizesKnown()) {
      SmallVector<int64_t> inputShape{inputType.getSizes()};
      SmallVector<int64_t> resultShape{resultType.getSizes()};
      // if the shapes are equal, none of the dims is reduced
      if (llvm::equal(inputShape, resultShape)) {
        // simply fill in the op and return
        rewriter.replaceOp(binder.op, data);
        return success();
      }
      if (areAllElementsDistinct(inputShape)) {
        // The check for the input shape elements to be distinct is added
        // for the cases like:
        // Input: [3, 2, 2] -> Output: [3, 2]
        // For the above case, from the input and output shape it can't be
        // inferred whether the dim:1 is reduced or dim:2. To avoid these
        // type of cases, the check has been placed.
        SmallVector<int64_t> reduceDims;
        unsigned resultShapeCounter = 0;
        for (unsigned i = 0; i < inputShape.size(); i++) {
          if (resultShapeCounter < resultShape.size() &&
              inputShape[i] == resultShape[resultShapeCounter]) {
            resultShapeCounter++;
          } else {
            reduceDims.push_back(i);
            if (resultShapeCounter < resultShape.size() &&
                resultShape[resultShapeCounter] == 1 && keepDims == 1)
              resultShapeCounter++;
          }
        }
        if (reduceDims.size() == numAxes) {
          for (auto i : reduceDims) {
            axesList.push_back(Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(i)));
          }
        } else
          binder.op->emitWarning(
              "Number of inferred reduce dims, " +
              std::to_string(reduceDims.size()) +
              ", does not match the provided number of axes, " +
              std::to_string(numAxes) + ".");
      }
    }
    if (axesList.empty()) {
      // Try to extract axes as compile-time constants, avoiding
      // unnecessary runtime AtenItemOp extraction.
      if (auto literalOp =
              axesVal.getDefiningOp<Torch::ValueTensorLiteralOp>()) {
        if (auto attr = dyn_cast<DenseElementsAttr>(literalOp.getValue())) {
          for (auto val : attr.getValues<llvm::APInt>())
            axesList.push_back(Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(),
                rewriter.getI64IntegerAttr(val.getSExtValue())));
        }
      }
    }
    if (axesList.empty()) {
      if (axesTy.getSizes()[0] == Torch::kUnknownSize)
        return failure();

      Value zero = Torch::ConstantIntOp::create(
          rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
          rewriter.getI64IntegerAttr(0));
      SmallVector<int64_t> selectSizes{1};
      auto selType = rewriter.getType<Torch::ValueTensorType>(
          selectSizes, axesTy.getOptionalDtype());
      for (uint64_t i = 0; i < numAxes; ++i) {
        Value iv = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            rewriter.getI64IntegerAttr(i));
        Value extract = Torch::AtenSelectIntOp::create(
            rewriter, binder.getLoc(), selType, axesVal, zero, iv);
        Value dim = Torch::AtenItemOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            extract);
        axesList.push_back(dim);
      }
    }
  }

  SmallVector<int64_t> axesInts;
  if (!binder.s64IntegerArrayAttr(axesInts, "axes", {})) {
    for (int64_t i : axesInts) {
      axesList.push_back(
          Torch::ConstantIntOp::create(rewriter, binder.getLoc(), i));
    }
  }

  // Do not include absolute value in the noop
  if (axesList.empty() && noop_with_empty_axes == 1) {
    if (!isIntermediateOp)
      rewriter.replaceOp(binder.op, data);
    else
      storeResult = data;
    return success();
  }

  // if the axes list is still empty, reduce everything.
  if (axesList.empty()) {
    if (keepDims == 0 && !resultType.getSizes().empty())
      return rewriter.notifyMatchFailure(
          binder.op,
          "no axes provided & no keepdim: expected result to be rank zero.");
    if (keepDims == 1 &&
        (resultType.getSizes().size() != inputType.getSizes().size() ||
         llvm::any_of(resultType.getSizes(),
                      [](int64_t size) { return size != 1; })))
      return rewriter.notifyMatchFailure(
          binder.op, "no axes provided & keepdim: expected result to have all "
                     "dimensions equal to 1.");
    for (uint64_t i = 0; i < inputType.getSizes().size(); i++) {
      axesList.push_back(
          Torch::ConstantIntOp::create(rewriter, binder.getLoc(), i));
    }
  }

  Value dimValueList = Torch::PrimListConstructOp::create(
      rewriter, binder.getLoc(),
      Torch::ListType::get(Torch::IntType::get(binder.op->getContext())),
      axesList);
  Value keepDimBool =
      Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), keepDims);
  // If we are using the reduction op as an intermediate op to be passed into
  // another operation, we might not want to replace the Op. So we create a new
  // Op and store the result in a variable.
  SmallVector<Value> operands = {data, dimValueList, keepDimBool};
  if (llvm::is_one_of<AtenReductionTypeOp, Torch::AtenSumDimIntListOp,
                      Torch::AtenMeanDimOp>())
    operands.push_back(
        /*dtype=*/Torch::ConstantNoneOp::create(rewriter, binder.getLoc()));
  if (!isIntermediateOp) {
    rewriter.replaceOpWithNewOp<AtenReductionTypeOp>(binder.op, resultType,
                                                     operands);
  } else {
    storeResult = AtenReductionTypeOp::create(rewriter, binder.getLoc(),
                                              resultType, operands);
  }
  return success();
}

Type getTorchScalarType(
    /* forElementIn */ Torch::BaseTensorType givenTensorType,
    /*        using */ ConversionPatternRewriter &rewriter) {
  auto elementTypeForGivenTensor = givenTensorType.getDtype();

  if (isa<IntegerType>(elementTypeForGivenTensor))
    return rewriter.getType<Torch::IntType>();
  if (isa<FloatType>(elementTypeForGivenTensor))
    return rewriter.getType<Torch::FloatType>();

  llvm_unreachable("dtype for given tensor expected to be either int or float");
}

Value extractTorchScalar(
    /*    at */ Location givenLoc,
    /*  from */ int64_t givenIndex,
    /*    in */ Value given1DTensor,
    /* using */ ConversionPatternRewriter &rewriter) {
  auto some1DTensorType = cast<Torch::BaseTensorType>(given1DTensor.getType());

  Type selectionTypeForSome1DTensor = some1DTensorType.getWithSizesAndDtype(
      ArrayRef<int64_t>{1}, some1DTensorType.getOptionalDtype());

  Value frontDim = Torch::ConstantIntOp::create(rewriter, givenLoc, 0);

  Value selectionIndex =
      Torch::ConstantIntOp::create(rewriter, givenLoc, givenIndex);

  auto someTorchScalarType = getTorchScalarType(some1DTensorType, rewriter);

  Value selectionFromGiven1DTensor = Torch::AtenSelectIntOp::create(
      rewriter, givenLoc, selectionTypeForSome1DTensor, given1DTensor, frontDim,
      selectionIndex);

  return Torch::AtenItemOp::create(rewriter, givenLoc, someTorchScalarType,
                                   selectionFromGiven1DTensor);
}

Value createScalarSublist(
    /*                    at */ Location givenLoc,
    /* movingForwardsThrough */ Value given1DTensor,
    /*            startingAt */ int64_t givenIndex,
    /*                 using */ ConversionPatternRewriter &rewriter) {
  auto some1DTensorType = cast<Torch::BaseTensorType>(given1DTensor.getType());
  auto sizesOfSome1DTensor = some1DTensorType.getSizes();
  auto lengthOfFullList = sizesOfSome1DTensor[0];

  SmallVector<Value> runningScalarSublist;

  for (int indexOfEachScalar = givenIndex; indexOfEachScalar < lengthOfFullList;
       indexOfEachScalar++) {
    Value eachScalar = extractTorchScalar(givenLoc, indexOfEachScalar,
                                          given1DTensor, rewriter);
    runningScalarSublist.push_back(eachScalar);
  }

  auto someTorchScalarType = runningScalarSublist.front().getType();
  Type someTorchScalarListType = Torch::ListType::get(someTorchScalarType);

  return Torch::PrimListConstructOp::create(
      rewriter, givenLoc, someTorchScalarListType, runningScalarSublist);
}
} // namespace

// Maps a Scan axis attribute to a non-negative dim of `type`. Axis 0 needs no
// rank, so unranked scan inputs keep working with the default axes.
static FailureOr<int64_t> normalizeScanAxis(int64_t axis, Type type) {
  auto tensorTy = dyn_cast<Torch::ValueTensorType>(type);
  if (!tensorTy)
    return failure();
  if (!tensorTy.hasSizes()) {
    if (axis != 0)
      return failure();
    return axis;
  }
  int64_t rank = tensorTy.getSizes().size();
  axis = Torch::toPositiveDim(axis, rank);
  if (!Torch::isValidDim(axis, rank))
    return failure();
  return axis;
}

namespace {
struct ScanAxesAndDirections {
  SmallVector<int64_t> inAxes, inDirs, outAxes, outDirs;
};
} // namespace

// Torch has no scalar type for some ONNX element types (e.g. uint16, uint64,
// int4, string), and building a buffer of one of them would abort.
static bool isSupportedScanOutputDtype(Type dtype) {
  if (auto intTy = dyn_cast<IntegerType>(dtype)) {
    unsigned width = intTy.getWidth();
    if (intTy.isUnsigned())
      return width == 8 || width == 32;
    if (intTy.isSignless())
      return width == 1;
    return llvm::is_contained({8u, 16u, 32u, 64u}, width);
  }
  return isa<FloatType, ComplexType>(dtype);
}

// A scan output buffer can be built only if its dtype and sizes are known; a
// dynamic size is allowed only on the scan axis, where the trip count fills it.
static bool hasBuildableScanOutputShape(Type type, int64_t outAxis) {
  auto outTy = cast<Torch::ValueTensorType>(type);
  if (!outTy.hasDtype() || !outTy.hasSizes() ||
      !isSupportedScanOutputDtype(outTy.getDtype()))
    return false;
  for (auto [dim, size] : llvm::enumerate(outTy.getSizes()))
    if (size == Torch::kUnknownSize && static_cast<int64_t>(dim) != outAxis)
      return false;
  return true;
}

// Reads scan_input_axes, scan_input_directions, scan_output_axes and
// scan_output_directions (all default to 0). Input axes are relative to each
// scan input and output axes to each stacked scan output. Also fails if a
// scan output buffer cannot be built.
static FailureOr<ScanAxesAndDirections>
getScanAxesAndDirections(OpBinder binder, ArrayRef<Value> scanInputs,
                         ArrayRef<Type> scanOutTypes) {
  ScanAxesAndDirections attrs;
  SmallVector<int64_t> inZeros(scanInputs.size(), 0);
  SmallVector<int64_t> outZeros(scanOutTypes.size(), 0);
  if (binder.s64IntegerArrayAttr(attrs.inAxes, "scan_input_axes", inZeros) ||
      binder.s64IntegerArrayAttr(attrs.inDirs, "scan_input_directions",
                                 inZeros) ||
      binder.s64IntegerArrayAttr(attrs.outAxes, "scan_output_axes", outZeros) ||
      binder.s64IntegerArrayAttr(attrs.outDirs, "scan_output_directions",
                                 outZeros))
    return failure();
  if (attrs.inAxes.size() != scanInputs.size() ||
      attrs.inDirs.size() != scanInputs.size() ||
      attrs.outAxes.size() != scanOutTypes.size() ||
      attrs.outDirs.size() != scanOutTypes.size())
    return failure();

  auto isDirection = [](int64_t d) { return d == 0 || d == 1; };
  if (!llvm::all_of(attrs.inDirs, isDirection) ||
      !llvm::all_of(attrs.outDirs, isDirection))
    return failure();

  for (auto [axis, input] : llvm::zip_equal(attrs.inAxes, scanInputs)) {
    FailureOr<int64_t> normalized = normalizeScanAxis(axis, input.getType());
    if (failed(normalized))
      return failure();
    axis = *normalized;
  }
  for (auto [axis, type] : llvm::zip_equal(attrs.outAxes, scanOutTypes)) {
    FailureOr<int64_t> normalized = normalizeScanAxis(axis, type);
    if (failed(normalized) || !hasBuildableScanOutputShape(type, *normalized))
      return failure();
    axis = *normalized;
  }
  return attrs;
}

// Index of the slice to read or write at iteration `loopInd`: forward scans
// use loopInd, reversed scans use (len - 1) - loopInd.
static Value getScanIndex(ConversionPatternRewriter &rewriter, Location loc,
                          Value loopInd, Value lenMinusOne, bool reversed) {
  if (!reversed)
    return loopInd;
  return Torch::AtenSubIntOp::create(rewriter, loc, lenMinusOne, loopInd);
}

// Builds the buffer a scan output is stacked into. Static dims stay constant;
// the dynamic scan-axis dim, if any, takes the trip count. The shape was
// checked by hasBuildableScanOutputShape.
static Value createScanOutputInit(ConversionPatternRewriter &rewriter,
                                  Location loc, Type type, Value tripCount,
                                  Value fillValue) {
  auto outTy = cast<Torch::ValueTensorType>(type);
  SmallVector<Value> dims;
  for (int64_t size : outTy.getSizes()) {
    if (size == Torch::kUnknownSize)
      dims.push_back(tripCount);
    else
      dims.push_back(Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(size)));
  }
  Value sizeList = Torch::PrimListConstructOp::create(
      rewriter, loc,
      Torch::ListType::get(Torch::IntType::get(rewriter.getContext())), dims);
  return Torch::createInitTensor(rewriter, loc, outTy, fillValue, sizeList);
}

void mlir::torch::onnx_c::populateDefaultDomainQtoZ(
    OnnxCustomOpConversionPattern &patterns,
    const OnnxTorchToTorchOptions &options) {

  patterns.onOp(
      "QuantizeLinear", 1,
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

        auto scaleTy = dyn_cast<Torch::ValueTensorType>(scale.getType());
        if (!scaleTy || !scaleTy.hasSizes())
          return rewriter.notifyMatchFailure(binder.op, "requires known rank");
        if (!resultType.hasDtype())
          return rewriter.notifyMatchFailure(binder.op,
                                             "requires known result dtype");

        int64_t scaleRank = scaleTy.getSizes().size();
        if (scaleRank > 1)
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: only per-tensor or per-axis "
                         "quantization supported");

        Type operandDtype =
            cast<Torch::ValueTensorType>(operand.getType()).getOptionalDtype();
        if (operandDtype && !isa<mlir::FloatType>(operandDtype))
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: non-floating-point input");
        Type scaleDtype = scaleTy.getOptionalDtype();
        if (scaleDtype && !isa<mlir::FloatType>(scaleDtype))
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: non-floating-point scale");

        auto resultETy = resultType.getDtype();
        if (!isSupportedQuantizeDequantizeLinearDtype(resultETy))
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: unsupported quantized result dtype");
        Value tyConst =
            Torch::getDtypeIntValueForType(rewriter, loc, resultETy);
        bool fpResult = isa<mlir::FloatType>(resultETy);
        bool isPerTensorQuantization = false;
        if (scaleRank == 0 ||
            llvm::all_of(scaleTy.getSizes(), [](int64_t s) { return s == 1; }))
          isPerTensorQuantization = true;

        // (TODO) Case: Per-Channel Quantization for floating point output.
        if (scaleRank == 1 && fpResult)
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: support for per-Channel Quantization "
                         "for floating point output.");

        if (isPerTensorQuantization) {
          scale = Torch::AtenItemOp::create(
              rewriter, loc, rewriter.getType<Torch::FloatType>(), scale);

          if (zeropoint) {
            Type zeropointTy = rewriter.getType<Torch::IntType>();
            if (fpResult)
              zeropointTy = rewriter.getType<Torch::FloatType>();
            zeropoint = Torch::AtenItemOp::create(rewriter, loc, zeropointTy,
                                                  zeropoint);
          }
        }

        if (!zeropoint) {
          if (isPerTensorQuantization) {
            zeropoint = Torch::ConstantIntOp::create(rewriter, loc, 0);
          } else {
            Value none = Torch::ConstantNoneOp::create(rewriter, loc);
            auto zpTy =
                scaleTy.getWithSizesAndDtype(scaleTy.getSizes(), resultETy);
            zeropoint = Torch::AtenZerosLikeOp::create(
                rewriter, loc, zpTy, scale,
                /*dtype=*/tyConst, /*layout=*/none, /*device=*/none,
                /*pin_memory=*/none, /*memory_format=*/none);
          }
        }

        if (!fpResult) {
          auto [minInt, maxInt] = createQuantizationBounds(
              rewriter, loc, cast<IntegerType>(resultETy));

          Value quantize;
          // Case 1: Per-Tensor Quantization for non-floating point output.
          if (isPerTensorQuantization) {
            quantize = Torch::QuantizedDecomposedQuantizePerTensorOp::create(
                rewriter, loc, resultType, operand, scale, zeropoint, minInt,
                maxInt, tyConst);

          } else {
            // Case 2: Per-Channel Quantization for non-floating point output.
            int64_t axis;
            if (binder.s64IntegerAttr(axis, "axis", 1))
              return failure();

            Value cstAxis = Torch::ConstantIntOp::create(
                rewriter, loc, rewriter.getI64IntegerAttr(axis));
            quantize = Torch::QuantizedDecomposedQuantizePerChannelOp::create(
                rewriter, loc, resultType, operand, scale, zeropoint, cstAxis,
                minInt, maxInt, tyConst);
          }
          rewriter.replaceOp(binder.op, quantize);
          return success();
        }

        // Case 3: Per-Tensor Quantization for floating point output.
        Value none = Torch::ConstantNoneOp::create(rewriter, loc);
        Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
        Value one = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(1.0));
        Value div = Torch::AtenDivScalarOp::create(
            rewriter, loc, operand.getType(), operand, scale);
        Value add = Torch::AtenAddScalarOp::create(
            rewriter, loc, operand.getType(), div, zeropoint, one);

        rewriter.replaceOpWithNewOp<Torch::AtenToDtypeOp>(
            binder.op, resultType, add, tyConst,
            /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
            /*memory_format=*/none);

        return success();
      });
  patterns.onOp(
      "QLinearConv", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        llvm::SmallVector<Value> operands;
        if ((binder.tensorOperands(operands, 8) &&
             binder.tensorOperands(operands, 9)) ||
            binder.tensorResultType(resultType))
          return failure();
        Value input = operands[0];
        Value inputScale = operands[1];
        Value inputZp = operands[2];
        Value weight = operands[3];
        Value weightScale = operands[4];
        Value weightZp = operands[5];
        Value outputScale = operands[6];
        Value outputZp = operands[7];
        Value bias = operands.size() == 9 ? operands[8] : nullptr;

        // ONNX QLinearConv allows the weight to be quantized either
        // per-tensor (scalar or single-element w_scale / w_zero_point) or
        // per-channel along the output-channel axis (axis = 0), in which case
        // w_scale and w_zero_point are 1-D tensors of size M.
        auto weightTy = dyn_cast<Torch::ValueTensorType>(weight.getType());
        auto weightScaleTy =
            dyn_cast<Torch::ValueTensorType>(weightScale.getType());
        auto weightZpTy = dyn_cast<Torch::ValueTensorType>(weightZp.getType());
        if (!weightTy || !weightScaleTy || !weightZpTy ||
            !weightTy.hasSizes() || !weightScaleTy.hasSizes() ||
            !weightZpTy.hasSizes())
          return rewriter.notifyMatchFailure(
              binder.op, "Expected weight, weight_scale, and weight_zero_point "
                         "arguments to have sizes");
        ArrayRef<int64_t> weightShape = weightTy.getSizes();
        ArrayRef<int64_t> weightScaleShape = weightScaleTy.getSizes();
        ArrayRef<int64_t> weightZpShape = weightZpTy.getSizes();
        auto isSingleElement = [](ArrayRef<int64_t> shape) {
          return llvm::all_of(shape, [](int64_t s) { return s == 1; });
        };
        bool isPerTensorWeight =
            isSingleElement(weightScaleShape) && isSingleElement(weightZpShape);
        bool isPerChannelWeight = !weightShape.empty() &&
                                  weightScaleShape.size() == 1 &&
                                  weightScaleShape[0] != Torch::kUnknownSize &&
                                  weightScaleShape[0] == weightShape[0] &&
                                  weightZpShape == weightScaleShape;
        if (!isPerTensorWeight && !isPerChannelWeight)
          return rewriter.notifyMatchFailure(
              binder.op, "Unsupported weight quantization: expected "
                         "per-tensor or per-channel (axis = 0) "
                         "weight_scale and weight_zero_point");

        // Input and output are always quantized per-tensor.
        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, inputScale, inputZp, inputScale, inputZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible input arguments for per-tensor "
                         "quantization");
        if (failed(extractPerTensorQuantizationArguments(
                rewriter, loc, outputScale, outputZp, outputScale, outputZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Incompatible output arguments for per-tensor "
                         "quantization");

        // Dequantize the input (per-tensor).
        Value dequantizedInput;
        if (failed(createDequantizeTensor(rewriter, loc, input, inputScale,
                                          inputZp, dequantizedInput)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to dequantize the input tensor");

        // Dequantize the weight (per-tensor or per-channel along axis 0).
        Value dequantizedWeight;
        if (isPerTensorWeight) {
          if (failed(extractPerTensorQuantizationArguments(
                  rewriter, loc, weightScale, weightZp, weightScale, weightZp)))
            return rewriter.notifyMatchFailure(
                binder.op, "Incompatible weight arguments for per-tensor "
                           "quantization");
          if (failed(createDequantizeTensor(rewriter, loc, weight, weightScale,
                                            weightZp, dequantizedWeight)))
            return rewriter.notifyMatchFailure(
                binder.op, "Failed to dequantize the weight tensor");
        } else {
          if (failed(createDequantizePerChannelTensor(
                  rewriter, loc, weight, weightScale, weightZp,
                  /*axis=*/0, dequantizedWeight)))
            return rewriter.notifyMatchFailure(
                binder.op,
                "Failed to dequantize the weight tensor (per-channel)");
        }

        // Dequantize the int32 bias. Per the ONNX spec the bias is quantized
        // with scale = x_scale * w_scale and zero point 0, so it follows the
        // granularity of the weight quantization.
        if (bias) {
          Value cstZero = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(0));
          Value dequantizedBias;
          if (isPerTensorWeight) {
            Value biasScale = Torch::AtenMulFloatOp::create(
                rewriter, loc, rewriter.getType<Torch::FloatType>(), inputScale,
                weightScale);
            if (failed(createDequantizeTensor(rewriter, loc, bias, biasScale,
                                              cstZero, dequantizedBias)))
              return rewriter.notifyMatchFailure(
                  binder.op, "Failed to dequantize the bias tensor");
          } else {
            Value biasScales = Torch::AtenMulScalarOp::create(
                rewriter, loc, weightScaleTy, weightScale, inputScale);
            Value none = Torch::ConstantNoneOp::create(rewriter, loc);
            if (failed(createDequantizePerChannelTensor(
                    rewriter, loc, bias, biasScales, /*zeroPoints=*/none,
                    /*axis=*/0, dequantizedBias)))
              return rewriter.notifyMatchFailure(
                  binder.op,
                  "Failed to dequantize the bias tensor (per-channel)");
          }
          bias = dequantizedBias;
        }

        // Run the convolution in floating point via onnx.Conv, forwarding
        // the original attributes (pads, strides, dilations, group, ...).
        // Unlike ConvInteger, which returns the raw int32 accumulator and
        // therefore runs in f64, the result here is requantized to 8 bits. So,
        // f32 accumulation error changes the output by at most one quantization
        // step, and only when it lies within that error of a rounding boundary.
        llvm::SmallVector<Value> newOperands = {dequantizedInput,
                                                dequantizedWeight};
        if (bias)
          newOperands.push_back(bias);

        llvm::SmallVector<NamedAttribute> newAttributes;
        for (auto namedAttr : binder.op->getAttrDictionary()) {
          if (namedAttr.getName().getValue().compare("name") == 0)
            continue;
          newAttributes.push_back(namedAttr);
        }

        auto convTy = rewriter.getType<Torch::ValueTensorType>(
            resultType.getOptionalSizes(), rewriter.getF32Type());
        Torch::OperatorOp::Properties properties;
        properties.name = rewriter.getStringAttr("onnx.Conv");
        Value conv = Torch::OperatorOp::create(
                         rewriter, loc, convTy, newOperands, properties,
                         newAttributes, binder.op->getRegions().size())
                         .getResult(0);

        // Quantize the float result to the output type (per-tensor).
        Value quantizedOutput;
        if (failed(createQuantizeTensor(rewriter, loc, conv, outputScale,
                                        outputZp, resultType, quantizedOutput)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to quantize the output tensor");
        rewriter.replaceOp(binder.op, quantizedOutput);
        return success();
      });
  patterns.onOp(
      "QLinearMatMul", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        llvm::SmallVector<Value> operands;
        if (binder.tensorOperands(operands, 8) ||
            binder.tensorResultType(resultType))
          return failure();
        Value a = operands[0];
        Value aScale = operands[1];
        Value aZp = operands[2];
        Value b = operands[3];
        Value bScale = operands[4];
        Value bZp = operands[5];
        Value cScale = operands[6];
        Value cZp = operands[7];

        // All checks are done up front so that no IR is created before a
        // match failure.
        auto aTy = dyn_cast<Torch::ValueTensorType>(a.getType());
        auto bTy = dyn_cast<Torch::ValueTensorType>(b.getType());
        if (!aTy || !aTy.hasSizes() || !bTy || !bTy.hasSizes() ||
            !resultType.hasSizes())
          return rewriter.notifyMatchFailure(
              binder.op, "Expected a, b and the result to have sizes");

        // QLinearMatMul behaves like numpy.matmul, so any operand rank >= 1
        // is allowed (mixed ranks, broadcast batch dims, rank 4+, 1-D).
        int64_t aRank = aTy.getSizes().size();
        int64_t bRank = bTy.getSizes().size();
        if (aRank < 1 || bRank < 1)
          return rewriter.notifyMatchFailure(
              binder.op, "Expected a and b to have rank >= 1");

        // The zero points must have the same dtype as the tensors they
        // belong to, since qmin/qmax/dtype are derived from those tensors.
        auto sameDtype = [](Value x, Value y) {
          auto xTy = dyn_cast<Torch::ValueTensorType>(x.getType());
          auto yTy = dyn_cast<Torch::ValueTensorType>(y.getType());
          return xTy && yTy && xTy.hasDtype() && yTy.hasDtype() &&
                 xTy.getDtype() == yTy.getDtype();
        };
        if (!sameDtype(a, aZp) || !sameDtype(b, bZp) ||
            !resultType.hasDtype() || !sameDtype(binder.op->getResult(0), cZp))
          return rewriter.notifyMatchFailure(
              binder.op, "Expected each zero point to have the same dtype as "
                         "its tensor");

        // Opset 21 also allows float8 types for `a`, `b` and `y`. The
        // quantize/dequantize helpers used below only support a subset of the
        // integer types (e.g. not ui16 or si64), and
        // isSupportedQuantizeDequantizeLinearDtype additionally accepts
        // float8/fp4, which this lowering does not handle. So the dtype must be
        // an integer type that passes that check. This is validated here,
        // before any IR is created.
        auto hasSupportedIntDtype = [](Torch::ValueTensorType ty) {
          Type dtype = ty.getDtype();
          return isa<IntegerType>(dtype) &&
                 isSupportedQuantizeDequantizeLinearDtype(dtype);
        };
        if (!hasSupportedIntDtype(aTy) || !hasSupportedIntDtype(bTy) ||
            !hasSupportedIntDtype(resultType))
          return rewriter.notifyMatchFailure(
              binder.op, "only 8/16/32-bit signed and uint8 integer quantized "
                         "types are supported for Onnx.QLinearMatMul");

        // The declared result rank must match numpy.matmul semantics, so that
        // the transposes and the result types created below are well formed.
        // For operands of rank >= 2 the result has the larger rank. A 1-D
        // operand is promoted to a matrix and the added dim is removed again.
        int64_t expectedResultRank = std::max(aRank, bRank);
        if (aRank == 1 && bRank == 1)
          expectedResultRank = 0;
        else if (aRank == 1 || bRank == 1)
          expectedResultRank = std::max(aRank, bRank) - 1;
        if (static_cast<int64_t>(resultType.getSizes().size()) !=
            expectedResultRank)
          return rewriter.notifyMatchFailure(
              binder.op, "Result rank does not match the ranks of a and b "
                         "(expected numpy.matmul semantics)");

        // Mirrors the checks done by extractPerTensorQuantizationArguments,
        // so that per-tensor parameters can be validated before any IR is
        // created.
        auto isPerTensorParam = [](Value v) {
          auto vTy = dyn_cast<Torch::ValueTensorType>(v.getType());
          return vTy && vTy.hasSizes() && vTy.hasDtype() &&
                 llvm::all_of(vTy.getSizes(), [](int64_t s) { return s == 1; });
        };

        // The output `y` only supports per-tensor quantization.
        if (!isPerTensorParam(cScale) || !isPerTensorParam(cZp))
          return rewriter.notifyMatchFailure(
              binder.op, "output not supported for non per-tensor "
                         "quantization");

        // The quantization parameters of `a` and `b` are classified following
        // the ONNX QLinearMatMul specification
        // (https://onnx.ai/onnx/operators/onnx__QLinearMatMul.html):
        //   - scale and zero point must have the same shape;
        //   - a scalar (all dims equal to 1) means per-tensor quantization;
        //   - otherwise `a` is quantized per row (along dim rank-2, i.e. M)
        //     and `b` per column (along dim rank-1, i.e. N). A 1-D parameter
        //     of length M (for `a`) or N (for `b`) refers to that axis
        //     directly. An N-D parameter must have shape [..., M, 1] for `a`
        //     and [..., 1, N] for `b`, where each leading (batch) dim is 1 or
        //     equal to the corresponding batch dim of the operand.
        // Any other shape (e.g. per-element parameters) is rejected, since it
        // is not allowed by the spec. The output `y` only supports per-tensor
        // quantization.
        enum class QuantKind { PerTensor, PerAxis, Batched };
        struct QuantInfo {
          QuantKind kind;
          int64_t axis;
          int64_t axisSize;
        };
        auto classify =
            [&isPerTensorParam](Value v, Value scale, Value zp,
                                bool perRow) -> FailureOr<QuantInfo> {
          auto vTy = cast<Torch::ValueTensorType>(v.getType());
          auto scaleTy = dyn_cast<Torch::ValueTensorType>(scale.getType());
          auto zpTy = dyn_cast<Torch::ValueTensorType>(zp.getType());
          if (!scaleTy || !scaleTy.hasSizes() || !scaleTy.hasDtype() || !zpTy ||
              !zpTy.hasSizes())
            return failure();
          ArrayRef<int64_t> shape = vTy.getSizes();
          ArrayRef<int64_t> scaleShape = scaleTy.getSizes();
          if (scaleShape != zpTy.getSizes())
            return failure();
          if (isPerTensorParam(scale) && isPerTensorParam(zp))
            return QuantInfo{QuantKind::PerTensor, 0, 1};

          // A 1-D operand has no row (for `a`) or column (for `b`) axis, so
          // only per-tensor quantization is meaningful for it.
          int64_t rank = shape.size();
          if (rank < 2)
            return failure();
          int64_t axis = perRow ? rank - 2 : rank - 1;
          int64_t otherAxis = perRow ? rank - 1 : rank - 2;
          int64_t axisSize = shape[axis];
          if (axisSize == Torch::kUnknownSize)
            return failure();

          // A 1-D parameter refers to the quantization axis directly. Note
          // that it cannot be handled by broadcasting for `a`, since numpy
          // broadcasting would align it with K instead of M.
          if (scaleShape.size() == 1) {
            if (scaleShape[0] != axisSize)
              return failure();
            return QuantInfo{QuantKind::PerAxis, axis, axisSize};
          }

          // An N-D parameter is aligned to the trailing dims of the operand.
          int64_t scaleRank = scaleShape.size();
          if (scaleRank > rank)
            return failure();
          int64_t offset = rank - scaleRank;
          bool batchVaries = false;
          for (int64_t i = 0; i < scaleRank; ++i) {
            int64_t dim = offset + i;
            int64_t size = scaleShape[i];
            if (dim == axis) {
              if (size != axisSize)
                return failure();
            } else if (dim == otherAxis) {
              if (size != 1)
                return failure();
            } else if (size != 1) {
              if (size == Torch::kUnknownSize || size != shape[dim])
                return failure();
              batchVaries = true;
            }
          }
          return QuantInfo{batchVaries ? QuantKind::Batched
                                       : QuantKind::PerAxis,
                           axis, axisSize};
        };

        FailureOr<QuantInfo> aInfo = classify(a, aScale, aZp, /*perRow=*/true);
        if (failed(aInfo))
          return rewriter.notifyMatchFailure(
              binder.op, "Unsupported quantization parameters for the `a` "
                         "argument of Onnx.QLinearMatMul op (expected "
                         "per-tensor or per-row parameters as defined by the "
                         "ONNX spec)");
        FailureOr<QuantInfo> bInfo = classify(b, bScale, bZp, /*perRow=*/false);
        if (failed(bInfo))
          return rewriter.notifyMatchFailure(
              binder.op, "Unsupported quantization parameters for the `b` "
                         "argument of Onnx.QLinearMatMul op (expected "
                         "per-tensor or per-column parameters as defined by "
                         "the ONNX spec)");

        // Brings the quantization parameters into the form expected by the
        // dequantize ops: scalars for per-tensor and rank-1 tensors for
        // per-axis quantization. Batched parameters are brought to the rank
        // of the operand, since dequantize_per_token requires it.
        auto prepare = [&](const QuantInfo &info, int64_t operandRank,
                           Value &scale, Value &zp) -> LogicalResult {
          if (info.kind == QuantKind::PerTensor)
            return extractPerTensorQuantizationArguments(rewriter, loc, scale,
                                                         zp, scale, zp);
          if (info.kind == QuantKind::Batched) {
            // classify() accepts N-D parameters aligned to the trailing dims
            // of the operand (e.g. [3,1,5] for a [2,3,4,5] operand). Leading
            // 1-dims are added (e.g. [1,3,1,5]). All sizes are static here,
            // since classify() rejects dynamic non-1 parameter dims.
            auto toFullRank = [&](Value v) -> Value {
              auto vTy = cast<Torch::ValueTensorType>(v.getType());
              ArrayRef<int64_t> sizes = vTy.getSizes();
              int64_t vRank = sizes.size();
              if (vRank == operandRank)
                return v;
              SmallVector<int64_t> newShape(operandRank - vRank, 1);
              newShape.append(sizes.begin(), sizes.end());
              Value shapeList =
                  createConstantIntList(binder, rewriter, newShape);
              auto newTy = rewriter.getType<Torch::ValueTensorType>(
                  newShape, vTy.getOptionalDtype());
              return Torch::AtenReshapeOp::create(rewriter, loc, newTy, v,
                                                  shapeList);
            };
            scale = toFullRank(scale);
            zp = toFullRank(zp);
            return success();
          }
          auto toRank1 = [&](Value v) -> Value {
            auto vTy = cast<Torch::ValueTensorType>(v.getType());
            if (vTy.getSizes().size() == 1)
              return v;
            Value shapeList =
                createConstantIntList(binder, rewriter, {info.axisSize});
            auto newTy = rewriter.getType<Torch::ValueTensorType>(
                ArrayRef<int64_t>{info.axisSize}, vTy.getOptionalDtype());
            return Torch::AtenReshapeOp::create(rewriter, loc, newTy, v,
                                                shapeList);
          };
          scale = toRank1(scale);
          zp = toRank1(zp);
          return success();
        };

        auto swapLastTwo = [](ArrayRef<int64_t> sizes) {
          assert(sizes.size() >= 2 && "expected rank >= 2");
          SmallVector<int64_t> result(sizes);
          std::swap(result[result.size() - 2], result[result.size() - 1]);
          return result;
        };
        // Transposes the last two dims of `v` (rank >= 2). The rank is
        // guaranteed by the up-front checks (the result rank is validated
        // against the operand ranks), so a failure here is not expected. IR may
        // already exist at this point, hence it is not reported as a match
        // failure. The constants are created by the shared helper in a fixed
        // order, so the IR does not depend on the compiler's argument
        // evaluation order.
        auto transposeLastDims = [&](Value v) -> Value {
          int64_t rank =
              cast<Torch::ValueTensorType>(v.getType()).getSizes().size();
          Value transposed;
          if (failed(createTorchTransposeOp(rewriter, loc, v, rank - 2,
                                            rank - 1, transposed)))
            llvm_unreachable("transposing the last two dims must not fail "
                             "after the up-front checks");
          return transposed;
        };

        // Dequantize to f32 and run the matmul in f32. The result is
        // requantized to 8 bits, so the f32 accumulation error can change the
        // output by at most one quantization step, and only when the value
        // lies within that error of a rounding boundary.
        FloatType computeTy = rewriter.getF32Type();

        // Dequantizes `v` to `computeTy` using the prepared quantization
        // parameters. `axis` is the quantization axis of `v` for per-axis
        // parameters. Batched parameters must already have the per-token
        // layout [..., X, 1] (see below).
        auto dequantize = [&](const QuantInfo &info, Value v, Value scale,
                              Value zp, int64_t axis,
                              Value &out) -> LogicalResult {
          if (info.kind == QuantKind::PerTensor)
            return createDequantizeTensor(rewriter, loc, v, scale, zp, out,
                                          computeTy);
          if (info.kind == QuantKind::PerAxis)
            return createDequantizePerChannelTensor(rewriter, loc, v, scale, zp,
                                                    axis, out, computeTy);
          return createDequantizePerTokenTensor(rewriter, loc, v, scale, zp,
                                                out, computeTy);
        };

        // Dequantizes `b` with batched parameters [..., 1, N] after
        // transposing `b` and its parameters in the integer domain, so that
        // the parameters have the per-token layout [..., N, 1]. The result is
        // the dequantized B^T of shape [..., N, K].
        auto dequantizeBatchedBT = [&](Value &out) -> LogicalResult {
          Value bT = transposeLastDims(b);
          Value scaleT = transposeLastDims(bScale);
          Value zpT = transposeLastDims(bZp);
          return createDequantizePerTokenTensor(rewriter, loc, bT, scaleT, zpT,
                                                out, computeTy);
        };

        // Both operands are dequantized f32 tensors when the matmul is
        // created. This is the standard PT2E dq -> matmul(f32) -> q form.
        // Backends are expected to pattern-match this sequence and fuse it
        // into an integer matmul kernel.

        // All match failures are detected above. The failure checks below
        // are defensive only and are not expected to trigger, since IR has
        // already been created at this point.
        if (failed(prepare(*aInfo, aRank, aScale, aZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to extract `a` quantization arguments");
        if (failed(extractPerTensorQuantizationArguments(rewriter, loc, cScale,
                                                         cZp, cScale, cZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to extract `y` quantization arguments");
        if (failed(prepare(*bInfo, bRank, bScale, bZp)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to extract `b` quantization arguments");

        // Batched quantization parameters (e.g. (B, M, 1) for `a` or
        // (B, 1, N) for `b` with B > 1) vary along two dims of the operand,
        // which `dequantize_per_channel` cannot express. They are lowered to
        // `dequantize_per_token`, whose parameters have the shape of the
        // operand with the last dim set to 1. For `a` this is exactly the
        // (B, M, 1) layout, so `a` is dequantized directly.
        //
        // The parameters of `b` vary along its last dim instead. To keep
        // every transpose in the integer domain, and the float part a clean
        // PT2E dq -> matmul -> q pattern, the transposed product
        // Y^T = B^T * A^T is computed:
        //   bT, scaleT, zpT = transpose(b, b_scale, b_zero_point)  (int)
        //   aT = transpose(a)                                       (int)
        //   cT = matmul(dq_per_token(bT, scaleT, zpT), dq(aT))     (f32)
        //   y  = transpose(quantize_per_tensor(cT))                 (int)
        // A 1-D `a` [K] is unsqueezed to a [K, 1] column instead of being
        // transposed, and the trailing unit dim of the quantized result is
        // squeezed instead of transposing it (both in the integer domain).
        // This keeps the matmul N-D x 2-D: an N-D x 1-D aten.matmul is valid
        // Torch IR, but it is not supported by the TorchToLinalg lowering.
        // This is exact: `y` is quantized per tensor, so the quantize is
        // elementwise and commutes with the transpose. Per-tensor `a` is not
        // affected by the transpose, and per-row `a` (axis rank-2) becomes
        // per-channel along axis rank-1 of aT with the same parameters. Only
        // the last two dims are swapped, so batch broadcasting is unchanged.
        //
        // If both `a` and `b` have batched parameters, there is no clean
        // PT2E form: dequantize_per_token requires K to be the last dim of
        // both dequantized operands, while matmul contracts the last dim of
        // the lhs with the second to last dim of the rhs. This case keeps the
        // A * B form with a single f32 transpose after the dequantize of `b`,
        // so it does NOT produce a clean dq -> matmul -> q pattern.
        bool aBatched = aInfo->kind == QuantKind::Batched;
        bool bBatched = bInfo->kind == QuantKind::Batched;

        Value output;
        if (bBatched && !aBatched) {
          // A 1-D `a` is always per-tensor quantized (see classify above), so
          // it is unsqueezed to [K, 1] without touching its parameters.
          bool aIs1D = aRank == 1;
          Value aT;
          if (aIs1D) {
            SmallVector<int64_t> aColSizes{aTy.getSizes()[0], 1};
            auto aColTy = cast<Torch::ValueTensorType>(
                aTy.getWithSizesAndDtype(aColSizes, aTy.getOptionalDtype()));
            Value cstOne = Torch::ConstantIntOp::create(rewriter, loc, 1);
            aT = Torch::AtenUnsqueezeOp::create(rewriter, loc, aColTy, a,
                                                cstOne);
          } else {
            aT = transposeLastDims(a);
          }
          Value dqA;
          if (failed(
                  dequantize(*aInfo, aT, aScale, aZp, /*axis=*/aRank - 1, dqA)))
            return rewriter.notifyMatchFailure(
                binder.op, "Failed to dequantize the `a` argument");
          // `b` is dequantized last, so that its dequantize directly
          // precedes the matmul.
          Value dqB;
          if (failed(dequantizeBatchedBT(dqB)))
            return rewriter.notifyMatchFailure(
                binder.op, "Failed to dequantize the `b` argument");

          // The transposed result is [..., N, M], or [..., N, 1] for 1-D `a`.
          SmallVector<int64_t> tSizes(resultType.getSizes());
          if (aIs1D)
            tSizes.push_back(1);
          else
            tSizes = swapLastTwo(tSizes);
          auto cTTy =
              rewriter.getType<Torch::ValueTensorType>(tSizes, computeTy);
          // aten.matmul has numpy.matmul semantics (any rank, broadcasting).
          // DecomposeAtenMatmulOp later specializes it to aten.mm / aten.bmm.
          Value cT = Torch::AtenMatmulOp::create(rewriter, loc, cTTy, dqB, dqA);

          auto qTTy =
              cast<Torch::ValueTensorType>(resultType.getWithSizesAndDtype(
                  tSizes, resultType.getOptionalDtype()));
          Value qT;
          if (failed(createQuantizeTensor(rewriter, loc, cT, cScale, cZp, qTTy,
                                          qT)))
            return rewriter.notifyMatchFailure(
                binder.op, "Failed to quantize the matmul result");
          if (aIs1D) {
            int64_t lastDim = static_cast<int64_t>(tSizes.size()) - 1;
            Value cstLastDim =
                Torch::ConstantIntOp::create(rewriter, loc, lastDim);
            output = Torch::AtenSqueezeDimOp::create(rewriter, loc, resultType,
                                                     qT, cstLastDim);
          } else {
            output = transposeLastDims(qT);
          }
          rewriter.replaceOp(binder.op, output);
          return success();
        }

        Value dqB;
        if (bBatched) {
          // Both `a` and `b` are batched, see above.
          Value dqBT;
          if (failed(dequantizeBatchedBT(dqBT)))
            return rewriter.notifyMatchFailure(
                binder.op, "Failed to dequantize the `b` argument");
          dqB = transposeLastDims(dqBT);
        } else if (failed(
                       dequantize(*bInfo, b, bScale, bZp, bInfo->axis, dqB))) {
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to dequantize the `b` argument");
        }
        Value dqA;
        if (failed(dequantize(*aInfo, a, aScale, aZp, aInfo->axis, dqA)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to dequantize the `a` argument");

        auto cTy = rewriter.getType<Torch::ValueTensorType>(
            resultType.getOptionalSizes(), computeTy);
        Value c = Torch::AtenMatmulOp::create(rewriter, loc, cTy, dqA, dqB);

        if (failed(createQuantizeTensor(rewriter, loc, c, cScale, cZp,
                                        resultType, output)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to quantize the matmul result");
        rewriter.replaceOp(binder.op, output);
        return success();
      });
  patterns.onOp("Reciprocal", 1,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenReciprocalOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp(
      "Relu", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value x;
        if (binder.tensorOperand(x) || binder.tensorResultType(resultType))
          return failure();

        rewriter.replaceOpWithNewOp<Torch::AtenReluOp>(binder.op, resultType,
                                                       x);
        return success();
      });
  patterns.onOp("Round", 11,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenRoundOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp("RNN", 1,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  return OnnxRnnExpander(binder, rewriter);
                });
  patterns.onOp(
      "Scatter", 9, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        int64_t axis;
        if (binder.s64IntegerAttr(axis, "axis", {}))
          return rewriter.notifyMatchFailure(binder.op, "axis bind failure");

        Torch::ValueTensorType resultTy;
        Value data, indices, updates;
        if (binder.tensorOperandAtIndex(data, 0) ||
            binder.tensorOperandAtIndex(indices, 1) ||
            binder.tensorOperandAtIndex(updates, 2) ||
            binder.tensorResultType(resultTy))
          return failure();

        auto dataTy = cast<Torch::ValueTensorType>(data.getType()),
             indicesTy = cast<Torch::ValueTensorType>(indices.getType()),
             updatesTy = cast<Torch::ValueTensorType>(updates.getType());

        int64_t dataRank = dataTy.getSizes().size(),
                indicesRank = indicesTy.getSizes().size(),
                updatesRank = updatesTy.getSizes().size();

        if ((dataRank < 1) || (indicesRank < 1) || (updatesRank < 1) ||
            (axis < -dataRank) || (axis >= dataRank))
          return failure();

        Value axisValue = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(axis));

        rewriter.replaceOpWithNewOp<Torch::AtenScatterSrcOp>(
            binder.op, resultTy, data, axisValue, indices, updates);

        return success();
      });
  patterns.onOp(
      "ScatterElements", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        SmallVector<Value> valList;
        int64_t axis;
        std::string reduction;
        int64_t numOperands = binder.op->getNumOperands();
        if (binder.tensorOperands(valList, numOperands) ||
            binder.s64IntegerAttr(axis, "axis", 0) ||
            binder.customOpNameStringAttr(reduction, "reduction", "none") ||
            binder.tensorResultType(resultType))
          return failure();

        auto loc = binder.getLoc();
        Value data = valList[0];
        Value indices = valList[1];
        Value updates = valList[2];

        // ONNX allows negative axis.
        if (axis < 0)
          axis +=
              cast<Torch::ValueTensorType>(data.getType()).getSizes().size();

        Value constAxis = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getType<Torch::IntType>(),
            rewriter.getIntegerAttr(rewriter.getIntegerType(64), axis));

        Value zero = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            rewriter.getI64IntegerAttr(0));
        Value one = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            rewriter.getI64IntegerAttr(1));

        Value axisSize = Torch::AtenSizeIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(), data,
            constAxis);

        auto indicesTy = cast<Torch::ValueTensorType>(indices.getType());
        Value indicesAdd = Torch::AtenAddScalarOp::create(
            rewriter, loc, indicesTy, indices, axisSize, one);

        Value inputNeg = Torch::AtenLtScalarOp::create(
            rewriter, loc,
            rewriter.getType<Torch::ValueTensorType>(indicesTy.getSizes(),
                                                     rewriter.getI1Type()),
            indices, zero);

        indices = Torch::AtenWhereSelfOp::create(rewriter, loc, indicesTy,
                                                 inputNeg, indicesAdd, indices);

        if (reduction == "none") {
          rewriter.replaceOpWithNewOp<Torch::AtenScatterSrcOp>(
              binder.op, resultType, data, constAxis, indices, updates);
          return success();
        }

        // TODO: Implement max and min cases
        if (reduction == "mul") {
          reduction = "prod";
        } else if (reduction == "max" || reduction == "min") {
          return rewriter.notifyMatchFailure(
              binder.op, "max/min reduction unsupported for scatter elements");
        } else if (reduction == "add") {
          reduction = "sum";
        }

        Value cstStrReduction =
            Torch::ConstantStrOp::create(rewriter, binder.getLoc(), reduction);
        Value cstTrue =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), true);
        rewriter.replaceOpWithNewOp<Torch::AtenScatterReduceTwoOp>(
            binder.op, resultType, data, constAxis, indices, updates,
            cstStrReduction, cstTrue);
        return success();
      });
  patterns.onOp(
      "SequenceConstruct", 11,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        SmallVector<Value> operands;
        Torch::ListType resultType;

        if (binder.tensorOperands(operands, binder.getNumOperands()) ||
            binder.tensorListResultType(resultType))
          return failure();

        rewriter.replaceOpWithNewOp<Torch::PrimListConstructOp>(
            binder.op, resultType, operands);
        return success();
      });
  patterns.onOp(
      "SequenceLength", 11,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        // onnx.SequenceLength takes a sequence(list) of tensors, and returns
        // a zero rank tensor with the length.
        Torch::ValueTensorType resultType;
        Value x;
        if (binder.tensorListOperand(x) || binder.tensorResultType(resultType))
          return failure();

        Value cstFalse =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), false);
        Value none = Torch::ConstantNoneOp::create(rewriter, binder.getLoc());

        Value len = Torch::AtenLenTOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(), x);

        // AtenLenTOp returns a torch.int, so we have to
        // put that in a tensor.
        rewriter.replaceOpWithNewOp<Torch::AtenTensorIntOp>(
            binder.op, resultType, len, none, none, cstFalse);

        return success();
      });
  patterns.onOp(
      "Sigmoid", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value x;
        if (binder.tensorOperand(x) || binder.tensorResultType(resultType))
          return failure();

        rewriter.replaceOpWithNewOp<Torch::AtenSigmoidOp>(binder.op, resultType,
                                                          x);
        return success();
      });
  patterns.onOp("Sin", 7,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenSinOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp("Tanh", 1,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenTanhOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp("Sqrt", 1,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenSqrtOp>(
                      binder.op, resultType, operand);
                  return success();
                });
  patterns.onOp(
      "Sub", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value x;
        Value y;
        if (binder.tensorOperands(x, y) || binder.tensorResultType(resultType))
          return failure();
        Value const1 = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            rewriter.getIntegerAttr(rewriter.getIntegerType(64), 1));
        rewriter.replaceOpWithNewOp<Torch::AtenSubTensorOp>(
            binder.op, resultType, x, y, const1);
        return success();
      });
  patterns.onOp(
      "Sum", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        if (binder.op->getNumOperands() == 1) {
          Torch::ValueTensorType resultType;
          Value x;
          if (binder.tensorOperand(x) || binder.tensorResultType(resultType))
            return failure();
          rewriter.replaceOp(binder.op, x);
          return success();
        }
        Torch::ValueTensorType resultType;
        SmallVector<Value> valList;
        int64_t numOperands = binder.op->getNumOperands();
        if (binder.tensorOperands(valList, numOperands) ||
            binder.tensorResultType(resultType))
          return failure();
        Value const1 = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            rewriter.getIntegerAttr(rewriter.getIntegerType(64), 1));
        // Short circuit to binary add
        if (numOperands == 2) {
          rewriter.replaceOpWithNewOp<Torch::AtenAddTensorOp>(
              binder.op, resultType, valList[0], valList[1], const1);
          return success();
        }
        // When binder.op->getNumOperands() > 2
        Value curr = Torch::AtenAddTensorOp::create(rewriter, binder.getLoc(),
                                                    resultType, valList[0],
                                                    valList[1], const1);
        for (int i = 2; i < numOperands; i++) {
          if (i == numOperands - 1) {
            curr = Torch::AtenAddTensorOp::create(rewriter, binder.getLoc(),
                                                  resultType, curr, valList[i],
                                                  const1);
          } else {
            SmallVector<int64_t> resultBroadcastShapeInt;
            SmallVector<Value> resultBroadcastShapeValue;
            Torch::computeBroadcastShape(
                rewriter, binder.getLoc(), {curr, valList[i]},
                resultBroadcastShapeInt, resultBroadcastShapeValue);
            auto baseType = Torch::ValueTensorType::get(
                binder.op->getContext(), resultBroadcastShapeInt,
                resultType.getOptionalDtype());
            curr = Torch::AtenAddTensorOp::create(
                rewriter, binder.getLoc(), baseType, curr, valList[i], const1);
          }
        }
        rewriter.replaceOp(binder.op, curr);
        return success();
      });
  patterns.onOp("Where", 1,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  SmallVector<Value> valList;
                  int64_t numOperands = binder.op->getNumOperands();
                  if (binder.tensorOperands(valList, numOperands) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  Value condition = valList[0];
                  Value x = valList[1];
                  Value y = valList[2];
                  rewriter.replaceOpWithNewOp<Torch::AtenWhereSelfOp>(
                      binder.op, resultType, condition, x, y);
                  return success();
                });
  patterns.onOp(
      "Xor", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value x;
        Value y;
        if (binder.tensorOperands(x, y) || binder.tensorResultType(resultType))
          return failure();
        rewriter.replaceOpWithNewOp<Torch::AtenLogicalXorOp>(binder.op,
                                                             resultType, x, y);
        return success();
      });
  patterns.onOp(
      "Squeeze", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        SmallVector<Value> inputOperands;
        if (binder.tensorOperands(inputOperands, binder.op->getNumOperands()) ||
            binder.tensorResultType(resultType))
          return failure();

        Value data = inputOperands[0];
        auto inputType = dyn_cast<Torch::ValueTensorType>(data.getType());
        if (!inputType.hasSizes() || !resultType.hasSizes())
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented: expected input and result to have shapes");

        int64_t inputRank = inputType.getSizes().size();
        int64_t resultRank = resultType.getSizes().size();
        int64_t rankDiff = inputRank - resultRank;
        if (rankDiff == 0) {
          // In this case, no dimension is squeezed. Hence just replace the op
          // with input.
          rewriter.replaceOp(binder.op, data);
          return success();
        }

        if (inputOperands.size() == 1) {
          // Case: `axes` value is not present which means squeeze all the
          // dimensions with shape value 1.
          rewriter.replaceOpWithNewOp<Torch::AtenSqueezeOp>(binder.op,
                                                            resultType, data);
          return success();
        }

        SmallVector<Value> dimList;
        if (inputType.areAllSizesKnown() && resultType.areAllSizesKnown()) {
          // If the input shape and result shape is statically known then the
          // list of dims to be squeezed can be derived from those shapes. As a
          // result, we don't have to wait for the dim values to be known at
          // runtime which is also expected by the downstream pipeline.
          SmallVector<int64_t> inputShape(inputType.getSizes());
          SmallVector<int64_t> resultShape(resultType.getSizes());
          SmallVector<int64_t> squeezeDims;
          unsigned resultShapeCounter = 0;
          for (unsigned i = 0; i < inputRank; i++) {
            if (resultShapeCounter < resultRank &&
                inputShape[i] == resultShape[resultShapeCounter]) {
              resultShapeCounter++;
            } else {
              squeezeDims.push_back(i);
            }
          }
          for (auto i : squeezeDims) {
            dimList.push_back(Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(i)));
          }
        }

        if (dimList.empty()) {
          Value axes = inputOperands[1];
          Torch::BaseTensorType axesType =
              cast<Torch::BaseTensorType>(axes.getType());
          SmallVector<int64_t> selectSizes{1};
          Type selectResultType = axesType.getWithSizesAndDtype(
              selectSizes, axesType.getOptionalDtype());
          Value zero = Torch::ConstantIntOp::create(
              rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
              rewriter.getIntegerAttr(rewriter.getIntegerType(64), 0));
          for (int i = 0; i < rankDiff; i++) {
            // Go through the axes list and get each dim in the list
            Value selectIndex = Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
                rewriter.getIntegerAttr(rewriter.getIntegerType(64), i));
            Value extract = Torch::AtenSelectIntOp::create(
                rewriter, binder.getLoc(), selectResultType, axes, zero,
                selectIndex);
            Value dim = Torch::AtenItemOp::create(
                rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
                extract);
            dimList.push_back(dim);
          }
        }
        Value dimValueList = Torch::PrimListConstructOp::create(
            rewriter, binder.getLoc(),
            rewriter.getType<Torch::ListType>(
                rewriter.getType<Torch::IntType>()),
            dimList);
        rewriter.replaceOpWithNewOp<Torch::PrimsSqueezeOp>(
            binder.op, resultType, data, dimValueList);
        return success();
      });
  patterns.onOp(
      "Unsqueeze", 13,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        // Unlike squeeze where we are able to lower to Torch::PrimsSqueezeOp,
        // pytorch does not support torch.unsqueeze to insert multiple new dims.
        // discussion can be found here:
        // https://github.com/pytorch/pytorch/issues/9410
        // So, for now, we unroll into multiple unsqueezes.
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        Value data, axes;
        if (binder.tensorOperands(data, axes) ||
            binder.tensorResultType(resultType))
          return failure();
        auto inputType = dyn_cast<Torch::ValueTensorType>(data.getType());
        if (!inputType.hasSizes() || !resultType.hasSizes())
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented: expected input and result to have shapes");

        int64_t inputRank = inputType.getSizes().size();
        int64_t resultRank = resultType.getSizes().size();
        int64_t rankDiff = resultRank - inputRank;
        if (rankDiff == 0) {
          // In this case, no dimension is unsqueezed. Hence just replace the op
          // with input.
          rewriter.replaceOp(binder.op, data);
          return success();
        }

        SmallVector<int64_t> unsqueezeDims;
        SmallVector<int64_t> inputShape(inputType.getSizes());
        if (inputType.areAllSizesKnown() && resultType.areAllSizesKnown()) {
          // If the input shape and result shape is statically known then the
          // list of dims to be squeezed can be derived from those shapes. As a
          // result, we don't have to wait for the dim values to be known at
          // runtime which is also expected by the downstream pipeline.
          SmallVector<int64_t> resultShape(resultType.getSizes());
          unsigned inputShapeCounter = 0;
          for (unsigned i = 0; i < resultRank; i++) {
            if (inputShapeCounter < inputRank &&
                inputShape[inputShapeCounter] == resultShape[i]) {
              inputShapeCounter++;
            } else {
              unsqueezeDims.push_back(i);
            }
          }
        } else {
          SmallVector<int64_t> unsqueezeDimsInts;
          if (!matchPattern(axes, m_OnnxListOfConstantInts(unsqueezeDimsInts)))
            return rewriter.notifyMatchFailure(
                binder.op, "only support constant int axes values");

          for (auto dim : unsqueezeDimsInts)
            unsqueezeDims.push_back(dim < 0 ? dim + resultRank : dim);
          // If we don't sort, unsqueezing first on 4 and then on 0 would fail
          // for shape = {x,y,z}, and axes [4,0]
          llvm::sort(unsqueezeDims.begin(), unsqueezeDims.end());
        }
        Value result = data;
        SmallVector<int64_t> unsqueezeShape = inputShape;
        for (auto dim : unsqueezeDims) {
          unsqueezeShape.insert(unsqueezeShape.begin() + dim, 1);
          Type unsqueezeType = resultType.getWithSizesAndDtype(
              unsqueezeShape, resultType.getOptionalDtype());
          Value cstDim = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(dim));
          result = Torch::AtenUnsqueezeOp::create(rewriter, loc, unsqueezeType,
                                                  result, cstDim);
        }
        if (result.getType() != resultType &&
            Torch::isValidSubtype(result.getType(), resultType)) {
          // "downcast" if the unsqueeze result type is strictly less precise
          // than the input type
          result = Torch::TensorStaticInfoCastOp::create(rewriter, loc,
                                                         resultType, result);
        }
        rewriter.replaceOp(binder.op, result);
        return success();
      });
  patterns.onOp(
      "Softmax", 13, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value input;
        int64_t axis;
        if (binder.tensorOperand(input) ||
            binder.s64IntegerAttr(axis, "axis", -1) ||
            binder.tensorResultType(resultType))
          return failure();

        // ONNX allows negative axis.
        if (axis < 0)
          axis +=
              cast<Torch::ValueTensorType>(input.getType()).getSizes().size();

        Value constAxis = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            rewriter.getIntegerAttr(rewriter.getIntegerType(64), axis));

        Value noneVal =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());

        rewriter.replaceOpWithNewOp<Torch::AtenSoftmaxIntOp>(
            binder.op, resultType, input, constAxis, /*dtype=*/noneVal);
        return success();
      });

  patterns.onOp(
      "Selu", 6, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        // y = gamma * (alpha * e^x - alpha) for x <= 0, y = gamma * x for x > 0
        Torch::ValueTensorType resultType;
        float alpha, gamma;
        Value operand;
        // Refer https://onnx.ai/onnx/operators/onnx__Selu.html for the default
        // alpha and gamma values.
        if (binder.tensorOperand(operand) ||
            binder.f32FloatAttr(alpha, "alpha", 1.67326) ||
            binder.f32FloatAttr(gamma, "gamma", 1.0507) ||
            binder.tensorResultType(resultType))
          return failure();

        Value vAlpha = Torch::ConstantFloatOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
            rewriter.getFloatAttr(rewriter.getF64Type(), alpha));

        Value vScale = Torch::ConstantFloatOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
            rewriter.getFloatAttr(rewriter.getF64Type(), gamma));

        Value vInputScale = Torch::ConstantFloatOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
            rewriter.getFloatAttr(rewriter.getF64Type(), 1.0));

        rewriter.replaceOpWithNewOp<Torch::AtenEluOp>(
            binder.op, resultType, operand, vAlpha, vScale, vInputScale);
        return success();
      });
  patterns.onOp(
      "ReduceL1", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        int64_t keepDims, noop_with_empty_axes;
        Value operand;
        if (binder.tensorOperandAtIndex(operand, 0) ||
            binder.tensorResultType(resultType) ||
            binder.s64IntegerAttr(keepDims, "keepdims", 1) ||
            binder.s64IntegerAttr(noop_with_empty_axes, "noop_with_empty_axes",
                                  0))
          return failure();

        Value data = Torch::AtenAbsOp::create(rewriter, binder.getLoc(),
                                              operand.getType(), operand);

        return reduceOpImpl<Torch::AtenSumDimIntListOp>(
            binder, rewriter, data, resultType,
            /*storeValue=*/operand, keepDims, noop_with_empty_axes, false);
      });
  patterns.onOp(
      "ReduceL2", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand;
        int64_t keepDims, noop_with_empty_axes;
        if (binder.tensorOperandAtIndex(operand, 0) ||
            binder.tensorResultType(resultType) ||
            binder.s64IntegerAttr(keepDims, "keepdims", 1) ||
            binder.s64IntegerAttr(noop_with_empty_axes, "noop_with_empty_axes",
                                  0))
          return failure();

        // A ReduceL2 op is equivalent to the following sequence of operations:
        // Mul(x, x) -> ReduceSum -> CastF32 -> Sqrt -> CastLike(resultType)
        Value squareOfOperand = Torch::AtenMulTensorOp::create(
            rewriter, binder.getLoc(), operand.getType(), operand, operand);

        auto reducedSum = reduceOpImpl<Torch::AtenSumDimIntListOp>(
            binder, rewriter, squareOfOperand, resultType, operand, keepDims,
            noop_with_empty_axes, true);
        if (failed(reducedSum))
          return rewriter.notifyMatchFailure(
              binder.op,
              "Failed to perform sum operation on square of operand");

        Value castDType = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(),
            rewriter.getI64IntegerAttr(/*Float32Type*/ 6));

        Value noneVal =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value constFalse =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), false);

        // Perform an AtenToDtype op on the squared sum of the operand, stored
        // now in operand itself.
        auto size = dyn_cast<Torch::ValueTensorType>(operand.getType())
                        .getOptionalSizes();
        auto f32ResultType = rewriter.getType<Torch::ValueTensorType>(
            size, rewriter.getF32Type());
        Value operandCast = Torch::AtenToDtypeOp::create(
            rewriter, binder.getLoc(), f32ResultType, operand, castDType,
            /*non_blocking=*/constFalse, /*copy=*/constFalse,
            /*memory_format=*/noneVal);

        Value operandSqrt = Torch::AtenSqrtOp::create(
            rewriter, binder.getLoc(), f32ResultType, operandCast);

        Value resultDtype = Torch::getDtypeIntValueForType(
            rewriter, binder.getLoc(), resultType.getDtype());
        rewriter.replaceOpWithNewOp<Torch::AtenToDtypeOp>(
            binder.op, resultType, operandSqrt, resultDtype,
            /*non_blocking=*/constFalse, /*copy=*/constFalse,
            /*memory_format=*/noneVal);
        return success();
      });
  patterns.onOp(
      "ReduceLogSum", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value data;
        int64_t keepDims, noop_with_empty_axes;
        if (binder.tensorOperandAtIndex(data, 0) ||
            binder.tensorResultType(resultType) ||
            binder.s64IntegerAttr(keepDims, "keepdims", 1) ||
            binder.s64IntegerAttr(noop_with_empty_axes, "noop_with_empty_axes",
                                  0))
          return failure();

        auto reducedSumBool = reduceOpImpl<Torch::AtenSumDimIntListOp>(
            binder, rewriter, data, resultType,
            /*storeValue=*/data, keepDims, noop_with_empty_axes, true);

        if (failed(reducedSumBool))
          return rewriter.notifyMatchFailure(
              binder.op,
              "Failed to perform sum operation on square of operand");

        rewriter.replaceOpWithNewOp<Torch::AtenLogOp>(binder.op, resultType,
                                                      data);
        return success();
      });
  patterns.onOp(
      "ReduceLogSumExp", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value data;
        int64_t keepDims, noop_with_empty_axes;
        if (binder.tensorOperandAtIndex(data, 0) ||
            binder.tensorResultType(resultType) ||
            binder.s64IntegerAttr(keepDims, "keepdims", 1) ||
            binder.s64IntegerAttr(noop_with_empty_axes, "noop_with_empty_axes",
                                  0))
          return failure();

        // out = Log(reducesum(exp(data)))
        Value castDType = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(),
            rewriter.getI64IntegerAttr(/*Float64Type*/ 7));
        Value noneVal =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value constFalse =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), false);
        auto size =
            dyn_cast<Torch::ValueTensorType>(data.getType()).getOptionalSizes();
        auto f64ResultType = rewriter.getType<Torch::ValueTensorType>(
            size, rewriter.getF64Type());
        Value dataCast = Torch::AtenToDtypeOp::create(
            rewriter, binder.getLoc(), f64ResultType, data, castDType,
            /*non_blocking=*/constFalse, /*copy=*/constFalse,
            /*memory_format=*/noneVal);
        Value dataExp = Torch::AtenExpOp::create(rewriter, binder.getLoc(),
                                                 f64ResultType, dataCast);
        auto f64ReduceType = rewriter.getType<Torch::ValueTensorType>(
            resultType.getOptionalSizes(), rewriter.getF64Type());
        auto reducedSumBool = reduceOpImpl<Torch::AtenSumDimIntListOp>(
            binder, rewriter, dataExp, f64ReduceType,
            /*storeValue=*/data, keepDims, noop_with_empty_axes, true);
        if (failed(reducedSumBool))
          return rewriter.notifyMatchFailure(
              binder.op,
              "Failed to perform sum operation on square of operand");
        Value finalResult = Torch::AtenLogOp::create(rewriter, binder.getLoc(),
                                                     f64ReduceType, data);
        Value resultDtype = Torch::getDtypeIntValueForType(
            rewriter, binder.getLoc(), resultType.getDtype());
        rewriter.replaceOpWithNewOp<Torch::AtenToDtypeOp>(
            binder.op, resultType, finalResult, resultDtype,
            /*non_blocking=*/constFalse, /*copy=*/constFalse,
            /*memory_format=*/noneVal);
        return success();
      });
  patterns.onOp(
      "ReduceSum", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value data;
        int64_t keepDims, noop_with_empty_axes;
        if (binder.tensorOperandAtIndex(data, 0) ||
            binder.tensorResultType(resultType) ||
            binder.s64IntegerAttr(keepDims, "keepdims", 1) ||
            binder.s64IntegerAttr(noop_with_empty_axes, "noop_with_empty_axes",
                                  0))
          return failure();

        return reduceOpImpl<Torch::AtenSumDimIntListOp>(
            binder, rewriter, data, resultType,
            /*storeValue=*/data, keepDims, noop_with_empty_axes, false);
      });
  patterns.onOp("ReduceSumSquare", 1,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value data;
                  int64_t keepDims, noop_with_empty_axes;
                  if (binder.tensorOperandAtIndex(data, 0) ||
                      binder.tensorResultType(resultType) ||
                      binder.s64IntegerAttr(keepDims, "keepdims", 1) ||
                      binder.s64IntegerAttr(noop_with_empty_axes,
                                            "noop_with_empty_axes", 0))
                    return failure();

                  Value dataSquare = Torch::AtenMulTensorOp::create(
                      rewriter, binder.getLoc(), data.getType(), data, data);

                  return reduceOpImpl<Torch::AtenSumDimIntListOp>(
                      binder, rewriter, dataSquare, resultType,
                      /*storeValue=*/data, keepDims, noop_with_empty_axes,
                      false);
                });
  patterns.onOp("ReduceMean", 1,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value data;
                  int64_t keepDims, noop_with_empty_axes;
                  if (binder.tensorOperandAtIndex(data, 0) ||
                      binder.tensorResultType(resultType) ||
                      binder.s64IntegerAttr(keepDims, "keepdims", 1) ||
                      binder.s64IntegerAttr(noop_with_empty_axes,
                                            "noop_with_empty_axes", 0))
                    return failure();

                  Value reduceSum = data;
                  return reduceOpImpl<Torch::AtenMeanDimOp>(
                      binder, rewriter, data, resultType,
                      /*storeValue=*/reduceSum, keepDims, noop_with_empty_axes,
                      false);
                });
  patterns.onOp(
      "ReduceMax", 13,
      [](OpBinder binder, ConversionPatternRewriter &rewriter,
         const OnnxTorchToTorchOptions &options) {
        // AtenAmaxOp allows us to pass a list of dims
        Torch::ValueTensorType resultType;
        Value data;
        int64_t keepDims;
        int64_t noop_with_empty_axes;
        if (binder.tensorOperandAtIndex(data, 0) ||
            binder.tensorResultType(resultType) ||
            binder.s64IntegerAttr(keepDims, "keepdims", 1) ||
            binder.s64IntegerAttr(noop_with_empty_axes, "noop_with_empty_axes",
                                  0))
          return failure();

        auto dataTy = cast<Torch::BaseTensorType>(data.getType());
        Torch::IntType torchIntTy = rewriter.getType<Torch::IntType>();

        // If any of the input dims are 0 we set to the lower limit:
        if (llvm::any_of(dataTy.getSizes(), [](int64_t d) { return d == 0; }) &&
            (llvm::any_of(dataTy.getSizes(),
                          [](int64_t d) { return d == Torch::kUnknownSize; }) ||
             keepDims)) {
          auto dty = dataTy.getDtype();
          Value scalar;
          if (FloatType fpTy = dyn_cast<FloatType>(dty)) {
            auto inf =
                Torch::getFloatInf(fpTy,
                                   /*Negative=*/true, options.allowNonFinites);
            scalar = Torch::ConstantFloatOp::create(
                rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
                rewriter.getFloatAttr(rewriter.getF64Type(),
                                      inf.convertToDouble()));
          }

          if (IntegerType intTy = dyn_cast<IntegerType>(dty)) {
            auto minInt =
                intTy.isSigned()
                    ? APInt::getSignedMinValue(intTy.getIntOrFloatBitWidth())
                    : APInt::getMinValue(intTy.getIntOrFloatBitWidth());
            scalar = Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(), torchIntTy,
                rewriter.getIntegerAttr(rewriter.getIntegerType(64),
                                        minInt.getSExtValue()));
          }

          llvm::SmallVector<Value> fillDims;
          for (int i = 0, s = resultType.getSizes().size(); i < s; ++i) {
            auto staticDim = resultType.getSizes()[i];
            if (staticDim != Torch::kUnknownSize) {
              fillDims.push_back(Torch::ConstantIntOp::create(
                  rewriter, binder.getLoc(), torchIntTy,
                  rewriter.getI64IntegerAttr(staticDim)));
              continue;
            }

            Value iv = Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(), torchIntTy,
                rewriter.getI64IntegerAttr(i));
            fillDims.push_back(Torch::AtenSizeIntOp::create(
                rewriter, binder.getLoc(), torchIntTy, data, iv));
          }

          Value none = Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
          Value fillDimsList = Torch::PrimListConstructOp::create(
              rewriter, binder.getLoc(), Torch::ListType::get(torchIntTy),
              fillDims);
          rewriter.replaceOpWithNewOp<Torch::AtenFullOp>(
              binder.op, resultType, fillDimsList, scalar, none, none, none,
              none);
          return success();
        }

        return reduceOpImpl<Torch::AtenAmaxOp>(
            binder, rewriter, data, resultType,
            /*storeValue=*/data, keepDims, noop_with_empty_axes, false);
      });

  patterns.onOp(
      "ReduceMin", 13,
      [](OpBinder binder, ConversionPatternRewriter &rewriter,
         const OnnxTorchToTorchOptions &options) {
        // AtenAminOp allows us to pass a list of dims
        Torch::ValueTensorType resultType;
        Value data;
        int64_t keepDims;
        int64_t noop_with_empty_axes;
        if (binder.tensorOperandAtIndex(data, 0) ||
            binder.tensorResultType(resultType) ||
            binder.s64IntegerAttr(keepDims, "keepdims", 1) ||
            binder.s64IntegerAttr(noop_with_empty_axes, "noop_with_empty_axes",
                                  0))
          return failure();

        auto dataTy = cast<Torch::BaseTensorType>(data.getType());
        Torch::IntType torchIntTy = rewriter.getType<Torch::IntType>();

        // If any of the input dims are 0 we set to the upper limit:
        if (llvm::any_of(dataTy.getSizes(), [](int64_t d) { return d == 0; }) &&
            (llvm::any_of(dataTy.getSizes(),
                          [](int64_t d) { return d == Torch::kUnknownSize; }) ||
             keepDims)) {
          auto dty = dataTy.getDtype();
          Value scalar;
          if (FloatType fpTy = dyn_cast<FloatType>(dty)) {
            auto inf = Torch::getFloatInf(fpTy, /*negative = */ false,
                                          options.allowNonFinites);
            scalar = Torch::ConstantFloatOp::create(
                rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
                rewriter.getFloatAttr(rewriter.getF64Type(),
                                      inf.convertToDouble()));
          }

          if (IntegerType intTy = dyn_cast<IntegerType>(dty)) {
            auto mx =
                intTy.isSigned()
                    ? APInt::getSignedMaxValue(intTy.getIntOrFloatBitWidth())
                    : APInt::getMaxValue(intTy.getIntOrFloatBitWidth());
            scalar = Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(), torchIntTy,
                rewriter.getIntegerAttr(rewriter.getIntegerType(64),
                                        mx.getSExtValue()));
          }

          llvm::SmallVector<Value> fillDims;
          for (int i = 0, s = resultType.getSizes().size(); i < s; ++i) {
            auto staticDim = resultType.getSizes()[i];
            if (staticDim != Torch::kUnknownSize) {
              fillDims.push_back(Torch::ConstantIntOp::create(
                  rewriter, binder.getLoc(), torchIntTy,
                  rewriter.getI64IntegerAttr(staticDim)));
              continue;
            }

            Value iv = Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(), torchIntTy,
                rewriter.getI64IntegerAttr(i));
            fillDims.push_back(Torch::AtenSizeIntOp::create(
                rewriter, binder.getLoc(), torchIntTy, data, iv));
          }

          Value none = Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
          Value fillDimsList = Torch::PrimListConstructOp::create(
              rewriter, binder.getLoc(), Torch::ListType::get(torchIntTy),
              fillDims);
          rewriter.replaceOpWithNewOp<Torch::AtenFullOp>(
              binder.op, resultType, fillDimsList, scalar, none, none, none,
              none);
          return success();
        }

        return reduceOpImpl<Torch::AtenAminOp>(
            binder, rewriter, data, resultType,
            /*storeValue=*/data, keepDims, noop_with_empty_axes, false);
      });

  patterns.onOp(
      "Shape", 9, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand;
        int64_t start, end;
        if (binder.tensorOperand(operand) ||
            binder.tensorResultType(resultType))
          return failure();

        auto inputType = dyn_cast<Torch::ValueTensorType>(operand.getType());
        if (!inputType || !inputType.hasSizes())
          return failure();

        int64_t inputRank = inputType.getSizes().size();

        if (binder.s64IntegerAttr(start, "start", 0) ||
            binder.s64IntegerAttr(end, "end", inputRank))
          return failure();

        auto shapeType = Torch::ValueTensorType::get(
            binder.op->getContext(), SmallVector<int64_t>{inputRank},
            resultType.getOptionalDtype());
        Value shape = Torch::Aten_ShapeAsTensorOp::create(
            rewriter, binder.getLoc(), shapeType, operand);

        if (inputRank == 0) {
          rewriter.replaceOpWithNewOp<Torch::TensorStaticInfoCastOp>(
              binder.op, resultType, shape);
          return success();
        }

        if (start == 0 && end == inputRank) {
          rewriter.replaceOp(binder.op, shape);
          return success();
        }

        Value sv = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(start));
        Value ev = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(end));
        Value step = Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 1);
        Value dim = Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 0);

        rewriter.replaceOpWithNewOp<Torch::AtenSliceTensorOp>(
            binder.op, resultType, shape, dim, sv, ev, step);
        return success();
      });

  patterns.onOp("Sinh", 9,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();

                  rewriter.replaceOpWithNewOp<Torch::AtenSinhOp>(
                      binder.op, resultType, operand);
                  return success();
                });

  // split with fixed-size parts
  // Arguments:
  // - input: the tensor to split
  // Attributes:
  // - axis: the axis along which to split the input
  // - num_outputs: the number of outputs to produce
  // Outputs:
  // - outputs: the produced outputs. Variadic with num_outputs elements.
  // Note: torch.aten gives a list of tensors, but ONNX gives a variadic list of
  // tensors
  //       so we need to unpack the list
  patterns.onOp(
      "Split", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Value self;
        int64_t axis;
        int64_t numOutputs;
        if (binder.tensorOperand(self))
          return rewriter.notifyMatchFailure(
              binder.op, "Not converting to AtenSplitTensorOp due to input "
                         "tensor mismatch");
        if (binder.s64IntegerAttr(axis, "axis", 0))
          return rewriter.notifyMatchFailure(binder.op,
                                             "Failed to get axis attribute");

        numOutputs = binder.op->getNumResults();
        if (binder.s64IntegerAttr(numOutputs, "num_outputs", numOutputs))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to get num_outputs attribute");

        auto loc = binder.getLoc();
        auto result0Ty =
            cast<Torch::ValueTensorType>(binder.op->getResult(0).getType());
        auto resultNTy = cast<Torch::ValueTensorType>(
            binder.op->getResults().back().getType());
        auto selfTy = cast<Torch::ValueTensorType>(self.getType());

        int64_t dim = axis;
        if (dim < 0)
          dim += selfTy.getSizes().size();

        Value dimValue = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getType<Torch::IntType>(),
            rewriter.getI64IntegerAttr(dim));

        Value vNumOutputs = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getType<Torch::IntType>(),
            rewriter.getI64IntegerAttr(numOutputs));

        Value one = Torch::ConstantIntOp::create(rewriter, loc,
                                                 rewriter.getI64IntegerAttr(1));
        Value zero = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(0));

        Value vDimSize = Torch::AtenSizeIntOp::create(
            rewriter, loc, rewriter.getType<Torch::IntType>(), self, dimValue);

        Value addNumOutputs =
            Torch::AtenAddIntOp::create(rewriter, loc, vDimSize, vNumOutputs);
        Value subOne =
            Torch::AtenSubIntOp::create(rewriter, loc, addNumOutputs, one);
        Value splitSize = Torch::AtenFloordivIntOp::create(rewriter, loc,
                                                           subOne, vNumOutputs);

        llvm::SmallVector<Value> outputs;
        Value step = one;
        Value start = zero;

        for (int i = 0; i < numOutputs - 1; ++i) {
          Value end =
              Torch::AtenAddIntOp::create(rewriter, loc, start, splitSize);
          Value slice = Torch::AtenSliceTensorOp::create(
              rewriter, loc, result0Ty, self, dimValue, start, end, step);
          start = end;
          outputs.push_back(slice);
        }

        Value end = vDimSize;
        Value lastSlice = Torch::AtenSliceTensorOp::create(
            rewriter, loc, resultNTy, self, dimValue, start, end, step);
        outputs.push_back(lastSlice);

        rewriter.replaceOp(binder.op, outputs);

        return success();
      });

  // split with variable parts
  // Arguments:
  // - input: the tensor to split
  // - split: the sizes of the splits to be produced
  // Attributes:
  // - axis: the axis along which to split the input
  // - num_outputs: the number of outputs to produce
  // Outputs:
  // - outputs: the produced outputs. Variadic with num_outputs elements.
  // Note: torch.aten gives a list of tensors, but ONNX gives a variadic list of
  // tensors
  //       so we need to unpack the list
  patterns.onOp(
      "Split", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Value self;
        Value split;
        int64_t axis;
        int64_t num_outputs;
        if (binder.tensorOperandAtIndex(self, 0) ||
            binder.tensorOperandAtIndex(split, 1))
          return rewriter.notifyMatchFailure(
              binder.op, "Not converting to AtenSplitWithSizesOp due to input "
                         "tensor mismatch");
        if (binder.s64IntegerAttr(axis, "axis", 0))
          return rewriter.notifyMatchFailure(binder.op,
                                             "Failed to get axis attribute");
        if (binder.s64IntegerAttr(num_outputs, "num_outputs", 0))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to get num_outputs attribute");

        auto result0Ty =
            cast<Torch::ValueTensorType>(binder.op->getResult(0).getType());
        auto selfTy =
            cast<Torch::ValueTensorType>(binder.op->getOperand(0).getType());

        int64_t dim = axis;
        if (dim < 0)
          dim += selfTy.getSizes().size();

        llvm::SmallVector<int64_t> intermediateShape(result0Ty.getSizes());
        for (auto result : binder.op->getResultTypes()) {
          int64_t d = cast<Torch::ValueTensorType>(result).getSizes()[dim];
          intermediateShape[dim] = d == intermediateShape[dim] ? d : -1;
        }

        Torch::PrimTolistOp splitToList = Torch::PrimTolistOp::create(
            rewriter, binder.getLoc(),
            Torch::ListType::get(rewriter.getType<Torch::IntType>()), split);

        Value dimValue = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            rewriter.getIntegerAttr(rewriter.getIntegerType(64), dim));

        // TODO: Attempting to use the shape expected by the ONNX mlir as ground
        // truth. For now just use dynamic shapes.
        auto resultOuterType =
            Torch::ListType::get(rewriter.getType<Torch::ValueTensorType>(
                /*std::optional<llvm::ArrayRef<int64_t>>=*/intermediateShape,
                result0Ty.getOptionalDtype()));
        Torch::AtenSplitWithSizesOp new_op =
            Torch::AtenSplitWithSizesOp::create(
                rewriter, binder.getLoc(), resultOuterType, self,
                splitToList.getResult(0), dimValue);

        // the onnx op is variadic with multiple results, but AtenSplitWithSizes
        // outputs a list so we need to unpack the list
        rewriter.replaceOpWithNewOp<Torch::PrimListUnpackOp>(
            binder.op, binder.op->getResults().getType(), new_op.getResult());

        return success();
      });

  patterns.onOp("Tan", 7,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value operand;
                  if (binder.tensorOperand(operand) ||
                      binder.tensorResultType(resultType))
                    return failure();
                  rewriter.replaceOpWithNewOp<Torch::AtenTanOp>(
                      binder.op, resultType, operand);
                  return success();
                });

  patterns.onOp(
      "Transpose", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        auto loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        Value operand;
        if (binder.tensorOperand(operand) ||
            binder.tensorResultType(resultType))
          return failure();
        auto operandType = cast<Torch::ValueTensorType>(operand.getType());
        TensorType tensorType = operandType.toBuiltinTensor();
        if (!tensorType || !tensorType.hasRank())
          return failure();

        // Default permutation is to reverse orders:
        int64_t rank = tensorType.getRank();
        llvm::SmallVector<int64_t> reverse(rank);
        for (int64_t i = 0; i < rank; ++i) {
          reverse[i] = rank - i - 1;
        }

        llvm::SmallVector<int64_t> permutations;
        if (failed(binder.s64IntegerArrayAttr(permutations, "perm", reverse)))
          return rewriter.notifyMatchFailure(binder.op,
                                             "Failed to obtain permutations");

        if (static_cast<int64_t>(permutations.size()) != rank)
          return rewriter.notifyMatchFailure(
              binder.op, "Permutation length does not match operand rank");

        llvm::SmallVector<int64_t> shape(tensorType.getShape());
        llvm::SmallVector<int64_t> current(rank);
        for (int64_t i = 0; i < rank; ++i) {
          current[i] = i;
        }

        for (auto &dim : permutations)
          dim = dim < 0 ? dim + rank : dim;

        // We need to override to the destination if known:
        if (resultType.hasSizes()) {
          for (int i = 0; i < rank; ++i) {
            shape[permutations[i]] = resultType.getSizes()[i];
          }
        }

        // Convert dynamic shape dimension:
        for (unsigned i = 0; i < shape.size(); i++) {
          if (shape[i] == ShapedType::kDynamic)
            shape[i] = Torch::kUnknownSize;
        }

        for (int64_t i = 0; i < rank; ++i) {
          if (current[i] == permutations[i])
            continue;

          int64_t target = i + 1;
          for (; target < rank; ++target) {
            if (current[target] == permutations[i])
              break;
          }

          std::swap(shape[i], shape[target]);
          std::swap(current[i], current[target]);

          Value dim0 = Torch::ConstantIntOp::create(
              rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
              rewriter.getIntegerAttr(rewriter.getIntegerType(64), i));

          Value dim1 = Torch::ConstantIntOp::create(
              rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
              rewriter.getIntegerAttr(rewriter.getIntegerType(64), target));

          operand = Torch::AtenTransposeIntOp::create(
              rewriter, loc,
              Torch::ValueTensorType::get(tensorType.getContext(), shape,
                                          operandType.getOptionalDtype()),
              operand, dim0, dim1);
        }

        rewriter.replaceOp(binder.op, operand);
        return success();
      });
  patterns.onOp(
      "Slice", 13, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultTorchType;
        Value operand, starts, ends;
        // Handle if axes are not provided

        if (binder.tensorOperandAtIndex(operand, 0) ||
            binder.tensorOperandAtIndex(starts, 1) ||
            binder.tensorOperandAtIndex(ends, 2) ||
            binder.tensorResultType(resultTorchType)) {
          return failure();
        }

        auto context = rewriter.getContext();
        auto operandTorchTy = cast<Torch::ValueTensorType>(operand.getType());
        auto operandTy =
            dyn_cast<RankedTensorType>(operandTorchTy.toBuiltinTensor());

        if (!operandTy)
          return rewriter.notifyMatchFailure(
              binder.op,
              "Expected tensor operator argument to be a ranked tensor type");

        auto startsTorchTy = cast<Torch::ValueTensorType>(starts.getType());
        auto startsTy =
            dyn_cast<RankedTensorType>(startsTorchTy.toBuiltinTensor());
        int startSize = startsTy.getDimSize(0);

        auto endsTorchTy = cast<Torch::ValueTensorType>(ends.getType());
        auto endsTy = dyn_cast<RankedTensorType>(endsTorchTy.toBuiltinTensor());
        int endSize = endsTy.getDimSize(0);
        auto resultTy =
            dyn_cast<RankedTensorType>(resultTorchType.toBuiltinTensor());
        if (!resultTy)
          return rewriter.notifyMatchFailure(
              binder.op, "Expected result type to be a ranked tensor type");

        Location loc = binder.getLoc();

        // Binding `axes` from its arguments or through a default value
        Value axes;
        if (binder.getNumOperands() >= 4) {
          if (binder.tensorOperandAtIndex(axes, 3)) {
            return failure();
          }
        }

        // Binding `steps` from its arguments or through a default value
        Value steps;
        if (binder.getNumOperands() >= 5) {
          if (binder.tensorOperandAtIndex(steps, 4)) {
            return failure();
          }
        } else {
          // The default `steps` value is a 1d tensor filled with ones with a
          // size equal to the size of `starts` and `ends`.
          Value none = Torch::ConstantNoneOp::create(rewriter, loc);
          Value sizeStepInput = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getType<Torch::IntType>(),
              rewriter.getIntegerAttr(rewriter.getIntegerType(64), startSize));
          Value sizeStepsInput = Torch::PrimListConstructOp::create(
              rewriter, loc,
              Torch::ListType::get(
                  Torch::IntType::get(binder.op->getContext())),
              sizeStepInput);
          steps =
              Torch::AtenOnesOp::create(rewriter, loc, startsTorchTy,
                                        sizeStepsInput, none, none, none, none);
        }

        if (!(endsTy.getRank() == 1 && startsTy.getRank() == 1 &&
              startSize == endSize))
          return rewriter.notifyMatchFailure(
              binder.op, "Expected the rank of starts and ends tensors to be 1 "
                         "and their dimensions to match");

        if (axes) {
          auto axesTorchTy = cast<Torch::ValueTensorType>(axes.getType());
          auto axesTy =
              dyn_cast<RankedTensorType>(axesTorchTy.toBuiltinTensor());
          int64_t numAxes = axesTy.getDimSize(0);

          if (!(axesTy && numAxes == endSize))
            return rewriter.notifyMatchFailure(
                binder.op, "Axes should be the same size of starts and ends");
        }

        auto stepsTy = dyn_cast<RankedTensorType>(
            cast<Torch::ValueTensorType>(steps.getType()).toBuiltinTensor());

        if (!(stepsTy && stepsTy.getDimSize(0) == endsTy.getDimSize(0)))
          return rewriter.notifyMatchFailure(
              binder.op, "Steps should be the same size of starts and ends");

        Value zero = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getType<Torch::IntType>(),
            rewriter.getIntegerAttr(rewriter.getIntegerType(64), 0));

        auto select = [&](Value v, Value k) -> Value {
          auto ty = cast<Torch::ValueTensorType>(v.getType());
          auto sel = Torch::AtenIndexSelectOp::create(
              rewriter, loc,
              Torch::ValueTensorType::get(ty.getContext(), ArrayRef<int64_t>{1},
                                          ty.getOptionalDtype()),
              v, zero, k);
          Value item = Torch::AtenItemOp::create(
              rewriter, loc, rewriter.getType<Torch::IntType>(), sel);
          return item;
        };

        llvm::SmallVector<int64_t> intermediateShape(operandTy.getShape());
        for (int i = 0, s = operandTy.getRank(); i < s; ++i) {
          if (operandTy.getDimSize(i) != resultTy.getDimSize(i))
            intermediateShape[i] = -1;
          if (intermediateShape[i] == ShapedType::kDynamic)
            intermediateShape[i] = Torch::kUnknownSize;
        }
        auto intermediateType = Torch::ValueTensorType::get(
            context, intermediateShape, resultTorchType.getOptionalDtype());
        for (int i = 0; i < endSize; ++i) {

          Value k = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getType<Torch::IntType>(),
              rewriter.getIntegerAttr(rewriter.getIntegerType(64), i));
          Value kTensor = Torch::PrimNumToTensorScalarOp::create(
              rewriter, loc,
              Torch::ValueTensorType::get(
                  context, ArrayRef<int64_t>{1},
                  rewriter.getIntegerType(64, /*signed*/ 1)),
              k);

          Value start = select(starts, kTensor);
          Value end = select(ends, kTensor);
          Value axis = axes ? select(axes, kTensor) : k;
          Value step = select(steps, kTensor);

          auto sliceType = intermediateType;
          sliceType = i == (endSize - 1) ? resultTorchType : sliceType;
          operand = Torch::AtenSliceTensorOp::create(
              rewriter, loc, sliceType, operand, axis, start, end, step);
        }

        rewriter.replaceOp(binder.op, operand);
        return success();
      });
  patterns.onOp(
      "Reshape", 5, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value data;
        Value shape;
        int64_t allowzero;
        if (binder.tensorOperands(data, shape) ||
            binder.tensorResultType(resultType) ||
            binder.s64IntegerAttr(allowzero, "allowzero", 0))
          return failure();

        // If the result shape is static then we can create a result shape list
        // directly using the result shape values (integers).
        if (resultType.hasSizes()) {
          bool hasStaticShape = resultType.areAllSizesKnown();
          ArrayRef<int64_t> resultShapeInt = resultType.getSizes();
          if (hasStaticShape) {
            SmallVector<Value> resultShape;
            for (int64_t dim : resultShapeInt) {
              resultShape.push_back(Torch::ConstantIntOp::create(
                  rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(dim)));
            }
            Value resultShapeList = Torch::PrimListConstructOp::create(
                rewriter, binder.getLoc(),
                Torch::ListType::get(
                    Torch::IntType::get(binder.op->getContext())),
                resultShape);
            rewriter.replaceOpWithNewOp<Torch::AtenReshapeOp>(
                binder.op, resultType, data, resultShapeList);
            return success();
          }
        }

        Torch::BaseTensorType shapeType =
            cast<Torch::BaseTensorType>(shape.getType());
        SmallVector<Value> dimList;
        SmallVector<int64_t> selectSizes;
        selectSizes.push_back(1);
        Type selectResultType = shapeType.getWithSizesAndDtype(
            llvm::ArrayRef(selectSizes), shapeType.getOptionalDtype());
        auto shapeSizes =
            dyn_cast<Torch::ValueTensorType>(shape.getType()).getSizes();
        auto dataSizes =
            dyn_cast<Torch::ValueTensorType>(data.getType()).getSizes();
        Value zero = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            rewriter.getIntegerAttr(rewriter.getIntegerType(64), 0));
        if (allowzero == 0) {
          // convert shape (tensor) into torch int list while dealing with zero
          // vals
          for (int i = 0; i < shapeSizes[0]; i++) {
            // Go through the shape list and get each dim in the list
            Value selectIndex = Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
                rewriter.getIntegerAttr(rewriter.getIntegerType(64), i));
            Value extract = Torch::AtenSelectIntOp::create(
                rewriter, binder.getLoc(), selectResultType, shape, zero,
                selectIndex);
            Value dim = Torch::AtenItemOp::create(
                rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
                extract);
            // deal with zero axis values: replace with original dim value in
            // input
            Value isZero = Torch::AtenEqIntOp::create(rewriter, binder.getLoc(),
                                                      dim, zero);
            isZero =
                Torch::AtenIntBoolOp::create(rewriter, binder.getLoc(), isZero);

            int64_t dataRank = dataSizes.size();
            if (i < dataRank) {
              auto torchIntTy = rewriter.getType<Torch::IntType>();
              auto int64Ty = rewriter.getIntegerType(64, true);
              auto dimTy = rewriter.getType<Torch::ValueTensorType>(
                  ArrayRef<int64_t>(), int64Ty);
              auto boolTy = rewriter.getType<Torch::ValueTensorType>(
                  ArrayRef<int64_t>(), rewriter.getI1Type());
              Value iv = Torch::ConstantIntOp::create(
                  rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(i));
              Value inDim = Torch::AtenSizeIntOp::create(
                  rewriter, binder.getLoc(), torchIntTy, data, iv);
              isZero = Torch::PrimNumToTensorScalarOp::create(
                  rewriter, binder.getLoc(), boolTy, isZero);
              inDim = Torch::PrimNumToTensorScalarOp::create(
                  rewriter, binder.getLoc(), dimTy, inDim);
              dim = Torch::PrimNumToTensorScalarOp::create(
                  rewriter, binder.getLoc(), dimTy, dim);
              Value finalDim = Torch::AtenWhereSelfOp::create(
                  rewriter, binder.getLoc(), dimTy, isZero, inDim, dim);
              dim = Torch::AtenItemOp::create(
                  rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
                  finalDim);
            }
            dimList.push_back(dim);
          }
          Value dimValueList = Torch::PrimListConstructOp::create(
              rewriter, binder.getLoc(),
              Torch::ListType::get(
                  Torch::IntType::get(binder.op->getContext())),
              dimList);
          rewriter.replaceOpWithNewOp<Torch::AtenReshapeOp>(
              binder.op, resultType, data, dimValueList);
          return success();
        }
        // convert axes (tensor) into torch int list
        for (int i = 0; i < shapeSizes[0]; i++) {
          // Go through the axes list and get each dim in the list
          Value selectIndex = Torch::ConstantIntOp::create(
              rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
              rewriter.getIntegerAttr(rewriter.getIntegerType(64), i));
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
        rewriter.replaceOpWithNewOp<Torch::AtenReshapeOp>(binder.op, resultType,
                                                          data, dimValueList);
        return success();
      });
  patterns.onOp(
      "ReduceProd", 13,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        // ReduceProd allows us to pass a list of dims but AtenProdDimIn only
        // allow one dim as input.
        Torch::ValueTensorType resultType;
        Value data;
        Value axes;
        int64_t keepDims;
        int64_t noop_with_empty_axes;
        if (binder.tensorOperandAtIndex(data, 0) ||
            binder.tensorResultType(resultType) ||
            binder.s64IntegerAttr(keepDims, "keepdims", 1) ||
            binder.s64IntegerAttr(noop_with_empty_axes, "noop_with_empty_axes",
                                  0))
          return failure();

        auto dataTy = cast<Torch::BaseTensorType>(data.getType());
        Torch::IntType torchIntTy = rewriter.getType<Torch::IntType>();

        if (!resultType.hasSizes() || !resultType.areAllSizesKnown() ||
            !dataTy.areAllSizesKnown())
          return rewriter.notifyMatchFailure(
              binder.op,
              "Expected the input and result type to have known sizes");

        int64_t rank = dataTy.getSizes().size();
        SmallVector<Value> axesList;
        Value zero = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(0));

        // Previous version of the operation had the axes as an attribute:
        llvm::SmallVector<int64_t> axesAttr;
        if (!binder.s64IntegerArrayAttr(axesAttr, "axes", {})) {
          for (int i = 0, s = axesAttr.size(); i < s; ++i) {
            axesList.push_back(Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(), torchIntTy,
                rewriter.getI64IntegerAttr(axesAttr[i])));
          }
        }

        // Handle cases that axes are explicitly specified.
        // Extract the axes values from the axes operand.
        // This really shouldn't happen but it helps pass weird tests.
        // TODO: Derive the chosen axes from the data type and final result type
        // instead of using the dynamic axes at operand[1].
        if (!binder.tensorOperandAtIndex(axes, 1)) {
          Torch::BaseTensorType axesType =
              cast<Torch::BaseTensorType>(axes.getType());
          auto sizes = axesType.getSizes();
          for (int i = 0; i < sizes[0]; i++) {
            Value selectIndex = Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(i));
            Value extract = Torch::AtenSelectIntOp::create(
                rewriter, binder.getLoc(),
                axesType.getWithSizesAndDtype(llvm::SmallVector<int64_t>{1},
                                              axesType.getOptionalDtype()),
                axes, zero, selectIndex);
            Value dim = Torch::AtenItemOp::create(rewriter, binder.getLoc(),
                                                  torchIntTy, extract);
            axesList.push_back(dim);
          }
        }

        // Handle the noop case:
        // When axes is empty and noop_with_empty_axes is set to true, input
        // tensor will not be reduced, and the output tensor would be
        // equivalent to input tensor.
        if (axesList.empty() && noop_with_empty_axes) {
          rewriter.replaceOp(binder.op, data);
          return success();
        }

        // Handle case when no axes arg is passed but not a noop:
        // Manually set positive axis to all dims.
        if (axesList.empty()) {
          for (int i = 0; i < rank; i++) {
            Value dimValue = Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(i));
            axesList.push_back(dimValue);
          }
        }

        // Handle negative axis:
        Value rankVal = Torch::AtenDimOp::create(rewriter, binder.getLoc(),
                                                 torchIntTy, data);
        for (Value &axes : axesList) {
          Value isNegative =
              Torch::AtenLtIntOp::create(rewriter, binder.getLoc(), axes, zero);
          isNegative = Torch::AtenIntBoolOp::create(rewriter, binder.getLoc(),
                                                    isNegative);
          Value finalOffset = Torch::AtenMulIntOp::create(
              rewriter, binder.getLoc(), isNegative, rankVal);
          axes = Torch::AtenAddIntOp::create(rewriter, binder.getLoc(), axes,
                                             finalOffset);
        }

        // Handle multiple axes case:
        // ReduceProd on each dim, always set keepDimsBool == True to avoid
        // segfault.
        Value trueVal =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), true);
        Value noneVal =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        SmallVector<int64_t> intermediateShape(rank, Torch::kUnknownSize);
        Value dataReduceProd = data;
        for (int i = 0, numAxes = axesList.size(); i < numAxes; i++) {
          auto axis = axesList[i];
          if (keepDims && i == numAxes - 1) {
            dataReduceProd = Torch::AtenProdDimIntOp::create(
                rewriter, binder.getLoc(),
                dataTy.getWithSizesAndDtype(resultType.getSizes(),
                                            dataTy.getOptionalDtype()),
                dataReduceProd, axis, trueVal, noneVal);
            rewriter.replaceOp(binder.op, dataReduceProd);
            return success();
          }
          Type resultTyReduceProd = dataTy.getWithSizesAndDtype(
              ArrayRef(intermediateShape), dataTy.getOptionalDtype());
          dataReduceProd = Torch::AtenProdDimIntOp::create(
              rewriter, binder.getLoc(), resultTyReduceProd, dataReduceProd,
              axis, trueVal, noneVal);
        }

        // keepDims == true returned early from the loop above; here keepDims
        // is false and the reduced dims have been dropped from resultType, so
        // reshape the intermediate directly to the result shape.
        Value shapeList =
            createConstantIntList(binder, rewriter, resultType.getSizes());
        rewriter.replaceOpWithNewOp<Torch::AtenReshapeOp>(
            binder.op, resultType, dataReduceProd, shapeList);
        return success();
      });
  patterns.onOp(
      "Range", 11, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        // ONNX.Range(start, limit, delta) -- limit is exclusive

        Torch::ValueTensorType resultType;
        Value start, limit, delta;
        auto loc = binder.getLoc();
        Value none = Torch::ConstantNoneOp::create(rewriter, loc);
        if (binder.tensorOperandAtIndex(start, 0) ||
            binder.tensorOperandAtIndex(limit, 1) ||
            binder.tensorOperandAtIndex(delta, 2) ||
            binder.tensorResultType(resultType))
          return failure();

        // Convert a 0-dimensional/Scalar Tensor ([]) to Scalar Torch Numeric
        // Value torch.tensor(1.1) equivalent in ONNX to 1.1 as an example
        // type of start, limit, delta can be one of: double, float, int16,
        // int32, int64 Assuming start, limit and delta to be same type (could
        // they be different?)
        Torch::BaseTensorType startTensorType =
            cast<Torch::BaseTensorType>(start.getType());
        bool isFloatDType = startTensorType.getDtype().isF64() ||
                            startTensorType.getDtype().isF32();
        bool isIntDType = startTensorType.getDtype().isInteger(16) ||
                          startTensorType.getDtype().isInteger(32) ||
                          startTensorType.getDtype().isInteger(64);
        if (!isFloatDType && !isIntDType) {
          return rewriter.notifyMatchFailure(
              binder.op, "Expected the start, limit, delta to be one of "
                         "double, float, int16, int32, int64");
        }
        Value scalarStart, scalarLimit, scalarDelta;
        if (isFloatDType) {
          scalarStart = getItemOp<Torch::FloatType>(binder, rewriter, start);
          scalarLimit = getItemOp<Torch::FloatType>(binder, rewriter, limit);
          scalarDelta = getItemOp<Torch::FloatType>(binder, rewriter, delta);
        } else {
          scalarStart = getItemOp<Torch::IntType>(binder, rewriter, start);
          scalarLimit = getItemOp<Torch::IntType>(binder, rewriter, limit);
          scalarDelta = getItemOp<Torch::IntType>(binder, rewriter, delta);
        }
        rewriter.replaceOpWithNewOp<Torch::AtenArangeStartStepOp>(
            binder.op, resultType, scalarStart, scalarLimit, scalarDelta, none,
            none, none, none);
        return success();
      });
  patterns.onOp(
      "Size", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand;
        if (binder.tensorOperand(operand) ||
            binder.tensorResultType(resultType))
          return failure();

        auto loc = binder.getLoc();
        auto &op = binder.op;
        auto operandTy = cast<Torch::BaseTensorType>(operand.getType());

        if (!operandTy.hasSizes())
          return rewriter.notifyMatchFailure(op, "input rank unknown");

        llvm::SmallVector<Value> dims;
        int64_t rank = operandTy.getSizes().size();
        for (int i = 0; i < rank; ++i) {
          auto iv = Torch::ConstantIntOp::create(rewriter, loc,
                                                 rewriter.getI64IntegerAttr(i));
          Value dim = Torch::AtenSizeIntOp::create(
              rewriter, loc, rewriter.getType<Torch::IntType>(), operand, iv);
          dims.push_back(dim);
        }

        Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
        Value none = Torch::ConstantNoneOp::create(rewriter, loc);

        if (dims.empty()) {
          Value one = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(1));
          rewriter.replaceOpWithNewOp<Torch::AtenTensorIntOp>(
              op, resultType, one, none, none, cstFalse);
          return success();
        }

        Value prod = dims[0];
        for (int i = 1, s = dims.size(); i < s; ++i)
          prod = Torch::AtenMulIntOp::create(rewriter, loc, prod, dims[i]);

        rewriter.replaceOpWithNewOp<Torch::AtenTensorIntOp>(
            op, resultType, prod, none, none, cstFalse);
        return success();
      });
  patterns.onOp(
      "Tile", 6, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand;
        Value repeatDims;
        if (binder.tensorOperands(operand, repeatDims) ||
            binder.tensorResultType(resultType))
          return failure();

        // convert repeatDims tensor to list of ints
        auto repeatDimsSizes =
            dyn_cast<Torch::ValueTensorType>(repeatDims.getType()).getSizes();
        SmallVector<Value> dimList;
        SmallVector<int64_t> selectSizes;
        selectSizes.push_back(1);
        Torch::BaseTensorType shapeType =
            cast<Torch::BaseTensorType>(repeatDims.getType());
        Type selectResultType = shapeType.getWithSizesAndDtype(
            llvm::ArrayRef(selectSizes), shapeType.getOptionalDtype());
        Value zero = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            rewriter.getIntegerAttr(rewriter.getIntegerType(64), 0));
        for (int i = 0; i < repeatDimsSizes[0]; i++) {
          Value selectIndex = Torch::ConstantIntOp::create(
              rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
              rewriter.getIntegerAttr(rewriter.getIntegerType(64), i));
          Value extract = Torch::AtenSelectIntOp::create(
              rewriter, binder.getLoc(), selectResultType, repeatDims, zero,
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

        rewriter.replaceOpWithNewOp<Torch::AtenTileOp>(binder.op, resultType,
                                                       operand, dimValueList);
        return success();
      });
  patterns.onOp(
      "TopK", 11, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType Values_type, Indices_type;
        Value input, kValue;
        int64_t axis;
        bool largest, sorted;
        if (binder.tensorOperandAtIndex(input, 0) ||
            binder.tensorOperandAtIndex(kValue, 1) ||
            binder.s64IntegerAttr(axis, "axis", -1) ||
            binder.s64BoolAttr(largest, "largest", true) ||
            binder.s64BoolAttr(sorted, "sorted", true) ||
            binder.tensorResultTypeAtIndex(Values_type, 0) ||
            binder.tensorResultTypeAtIndex(Indices_type, 1))
          return failure();
        std::optional<unsigned> maybeRank = Torch::getTensorRank(input);
        if (!maybeRank)
          return rewriter.notifyMatchFailure(binder.op,
                                             "Unimplemented: unranked tensor");
        unsigned rank = *maybeRank;
        axis = Torch::toPositiveDim(axis, rank);
        Value cstAxis = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(axis));
        Value cstLargest =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), largest);
        Value cstSorted =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), sorted);
        Value kValueInt = Torch::AtenItemOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            kValue);
        rewriter.replaceOpWithNewOp<Torch::AtenTopkOp>(
            binder.op, Values_type, Indices_type, input, kValueInt, cstAxis,
            cstLargest, cstSorted);
        return success();
      });
  patterns.onOp(
      "Sign", 9, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value operand;
        if (binder.tensorOperand(operand) ||
            binder.tensorResultType(resultType))
          return failure();

        if (!isa_and_present<mlir::FloatType>(resultType.getOptionalDtype())) {
          rewriter.replaceOpWithNewOp<Torch::AtenSignOp>(binder.op, resultType,
                                                         operand);
          return success();
        }

        // ONNX Sign returns NaN for a NaN input, while aten.sign returns 0, so
        // pass NaN elements through unchanged.
        Location loc = binder.getLoc();
        auto boolType = rewriter.getType<Torch::ValueTensorType>(
            resultType.getOptionalSizes(), rewriter.getI1Type());
        Value isNan =
            Torch::AtenIsnanOp::create(rewriter, loc, boolType, operand);
        Value sign =
            Torch::AtenSignOp::create(rewriter, loc, resultType, operand);
        rewriter.replaceOpWithNewOp<Torch::AtenWhereSelfOp>(
            binder.op, resultType, isNan, operand, sign);
        return success();
      });
  patterns.onOp(
      "Softplus", 1, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value input;
        if (binder.tensorOperand(input) ||
            binder.tensorResultType(resultType)) {
          return failure();
        }
        rewriter.replaceOp(binder.op, createSoftplus(rewriter, binder.getLoc(),
                                                     resultType, input));
        return success();
      });
  patterns.onOp(
      "Softsign", 22, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value input;
        if (binder.tensorOperand(input) ||
            binder.tensorResultType(resultType)) {
          return failure();
        }

        rewriter.replaceOp(binder.op, createSoftsign(rewriter, binder.getLoc(),
                                                     resultType, input));
        return success();
      });
  patterns.onOp(
      "Trilu", 14, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value input;
        int64_t upper;
        if (binder.tensorOperandAtIndex(input, 0) ||
            binder.s64IntegerAttr(upper, "upper", 1) ||
            binder.tensorResultType(resultType)) {
          return failure();
        }

        Value diagonal;
        if (binder.tensorOperandAtIndex(diagonal, 1)) {
          diagonal = Torch::ConstantIntOp::create(
              rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(0));
        } else {
          diagonal = Torch::AtenItemOp::create(
              rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
              diagonal);
        }

        if (upper) {
          rewriter.replaceOpWithNewOp<Torch::AtenTriuOp>(binder.op, resultType,
                                                         input, diagonal);
          return success();
        }
        rewriter.replaceOpWithNewOp<Torch::AtenTrilOp>(binder.op, resultType,
                                                       input, diagonal);
        return success();
      });
  patterns.onOp(
      "ThresholdedRelu", 10,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value input;
        float alpha;
        if (binder.tensorOperand(input) ||
            binder.f32FloatAttr(alpha, "alpha", kThresholdedReluAlpha) ||
            binder.tensorResultType(resultType)) {
          return failure();
        }
        rewriter.replaceOp(binder.op,
                           createThresholdedRelu(rewriter, binder.getLoc(),
                                                 resultType, input, alpha));
        return success();
      });
  patterns.onOp(
      "RandomNormal", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        SmallString<64> name("torch.onnx.seed");
        auto seedAttr = binder.op->getAttr(name);
        if (seedAttr)
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented: support not present for seed attribute");

        Torch::ValueTensorType resultType;
        int64_t dtypeIntOnnx;
        float mean, scale;
        SmallVector<int64_t> shape;
        if (binder.s64IntegerAttr(dtypeIntOnnx, "dtype", 1) ||
            binder.f32FloatAttr(mean, "mean", 0.0) ||
            binder.f32FloatAttr(scale, "scale", 1.0) ||
            binder.s64IntegerArrayAttr(shape, "shape", {}) ||
            binder.tensorResultType(resultType)) {
          return failure();
        }

        std::optional<int64_t> dtypeIntTorch =
            onnxDtypeIntToTorchDtypeInt(dtypeIntOnnx);
        if (!dtypeIntTorch.has_value()) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented support for the given dtype conversion");
        }
        Value constDtype = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(),
            rewriter.getI64IntegerAttr(dtypeIntTorch.value()));

        Value shapeList = createConstantIntList(binder, rewriter, shape);
        Value cstNone =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());

        Value self = Torch::AtenEmptyMemoryFormatOp::create(
            rewriter, binder.op->getLoc(), resultType, shapeList,
            /*dtype=*/constDtype,
            /*layout=*/cstNone,
            /*device=*/cstNone, /*pinMemory=*/cstNone,
            /*memoryFormat=*/cstNone);

        Value cstMean = Torch::ConstantFloatOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
            rewriter.getFloatAttr(rewriter.getF64Type(), mean));
        Value cstStd = Torch::ConstantFloatOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
            rewriter.getFloatAttr(rewriter.getF64Type(), scale));

        rewriter.replaceOpWithNewOp<Torch::AtenNormalFunctionalOp>(
            binder.op, resultType, self, cstMean, cstStd,
            /*generator=*/cstNone);
        return success();
      });
  patterns.onOp(
      "RandomNormalLike", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        SmallString<64> name("torch.onnx.seed");
        auto seedAttr = binder.op->getAttr(name);
        if (seedAttr)
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented: support not present for seed attribute");

        Torch::ValueTensorType resultType;
        int64_t dtypeIntOnnx;
        float mean, scale;
        SmallVector<int64_t> shape;
        Value input;
        if (binder.tensorOperand(input) ||
            binder.s64IntegerAttr(dtypeIntOnnx, "dtype", 1) ||
            binder.f32FloatAttr(mean, "mean", 0.0) ||
            binder.f32FloatAttr(scale, "scale", 1.0) ||
            binder.tensorResultType(resultType)) {
          return failure();
        }

        std::optional<int64_t> dtypeIntTorch =
            onnxDtypeIntToTorchDtypeInt(dtypeIntOnnx);
        if (!dtypeIntTorch.has_value()) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented support for the given dtype conversion");
        }
        Value constDtype = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(),
            rewriter.getI64IntegerAttr(dtypeIntTorch.value()));

        Value cstNone =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value cstFalse =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), false);
        input = Torch::AtenToDtypeOp::create(
            rewriter, binder.op->getLoc(), resultType, input, constDtype,
            /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
            /*memory_format=*/cstNone);

        Value cstMean = Torch::ConstantFloatOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
            rewriter.getFloatAttr(rewriter.getF64Type(), mean));
        Value cstStd = Torch::ConstantFloatOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
            rewriter.getFloatAttr(rewriter.getF64Type(), scale));

        rewriter.replaceOpWithNewOp<Torch::AtenNormalFunctionalOp>(
            binder.op, resultType, input, cstMean, cstStd,
            /*generator=*/cstNone);
        return success();
      });
  patterns.onOp(
      "RandomUniform", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        SmallString<64> name("torch.onnx.seed");
        auto seedAttr = binder.op->getAttr(name);
        if (seedAttr)
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented: support not present for seed attribute");

        Torch::ValueTensorType resultType;
        int64_t dtypeIntOnnx;
        float high, low;
        SmallVector<int64_t> shape;
        if (binder.s64IntegerAttr(dtypeIntOnnx, "dtype", 1) ||
            binder.f32FloatAttr(high, "high", 1.0) ||
            binder.f32FloatAttr(low, "low", 0.0) ||
            binder.s64IntegerArrayAttr(shape, "shape", {}) ||
            binder.tensorResultType(resultType)) {
          return failure();
        }

        std::optional<int64_t> dtypeIntTorch =
            onnxDtypeIntToTorchDtypeInt(dtypeIntOnnx);
        if (!dtypeIntTorch.has_value()) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented support for the given dtype conversion");
        }
        Value constDtype = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(),
            rewriter.getI64IntegerAttr(dtypeIntTorch.value()));

        Value shapeList = createConstantIntList(binder, rewriter, shape);
        Value cstNone =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());

        Value self = Torch::AtenEmptyMemoryFormatOp::create(
            rewriter, binder.op->getLoc(), resultType, shapeList,
            /*dtype=*/constDtype,
            /*layout=*/cstNone,
            /*device=*/cstNone, /*pinMemory=*/cstNone,
            /*memoryFormat=*/cstNone);

        Value cstHigh = Torch::ConstantFloatOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
            rewriter.getFloatAttr(rewriter.getF64Type(), high));
        Value cstLow = Torch::ConstantFloatOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
            rewriter.getFloatAttr(rewriter.getF64Type(), low));

        rewriter.replaceOpWithNewOp<Torch::AtenUniformOp>(
            binder.op, resultType, self, cstLow, cstHigh,
            /*generator=*/cstNone);
        return success();
      });
  patterns.onOp(
      "RandomUniformLike", 1,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        SmallString<64> name("torch.onnx.seed");
        auto seedAttr = binder.op->getAttr(name);
        if (seedAttr)
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented: support not present for seed attribute");

        Torch::ValueTensorType resultType;
        int64_t dtypeIntOnnx;
        float high, low;
        SmallVector<int64_t> shape;
        Value input;
        if (binder.tensorOperand(input) ||
            binder.s64IntegerAttr(dtypeIntOnnx, "dtype", 1) ||
            binder.f32FloatAttr(high, "high", 1.0) ||
            binder.f32FloatAttr(low, "low", 0.0) ||
            binder.tensorResultType(resultType)) {
          return failure();
        }

        std::optional<int64_t> dtypeIntTorch =
            onnxDtypeIntToTorchDtypeInt(dtypeIntOnnx);
        if (!dtypeIntTorch.has_value()) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented support for the given dtype conversion");
        }
        Value constDtype = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(),
            rewriter.getI64IntegerAttr(dtypeIntTorch.value()));

        Value cstNone =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value cstFalse =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), false);
        input = Torch::AtenToDtypeOp::create(
            rewriter, binder.op->getLoc(), resultType, input, constDtype,
            /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
            /*memory_format=*/cstNone);

        Value cstHigh = Torch::ConstantFloatOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
            rewriter.getFloatAttr(rewriter.getF64Type(), high));
        Value cstLow = Torch::ConstantFloatOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
            rewriter.getFloatAttr(rewriter.getF64Type(), low));

        rewriter.replaceOpWithNewOp<Torch::AtenUniformOp>(
            binder.op, resultType, input, cstLow, cstHigh,
            /*generator=*/cstNone);
        return success();
      });
  patterns.onOp(
      "SoftmaxCrossEntropyLoss", 12,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        int64_t ignoreIndex;
        std::string reduction;
        SmallVector<int64_t> shape;
        Value scores, labels, weight;
        if (binder.tensorOperandAtIndex(scores, 0) ||
            binder.tensorOperandAtIndex(labels, 1) ||
            binder.s64IntegerAttr(ignoreIndex, "ignore_index", -100) ||
            binder.customOpNameStringAttr(reduction, "reduction", "mean") ||
            binder.tensorResultTypeAtIndex(resultType, 0)) {
          return failure();
        }

        if (binder.tensorOperandAtIndex(weight, 2))
          weight = Torch::ConstantNoneOp::create(rewriter, binder.getLoc());

        Value cstIgnoreIndex = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(ignoreIndex));

        int64_t reductionInt = reduction == "none"   ? 0
                               : reduction == "mean" ? 1
                                                     : 2;
        Value cstReductionInt = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(),
            rewriter.getI64IntegerAttr(reductionInt));

        // The default PyTorch value for label smoothing is "0.0".
        // Refer:
        // https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
        Value cstLabelSmoothing = Torch::ConstantFloatOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::FloatType>(),
            rewriter.getFloatAttr(rewriter.getF64Type(), 0.0));

        Value loss = Torch::AtenCrossEntropyLossOp::create(
            rewriter, binder.getLoc(), resultType, scores, labels, weight,
            cstReductionInt, cstIgnoreIndex, cstLabelSmoothing);

        if (binder.op->getNumResults() == 1) {
          rewriter.replaceOp(binder.op, loss);
          return success();
        }

        Torch::ValueTensorType resultTypeLogProb;
        if (binder.tensorResultTypeAtIndex(resultTypeLogProb, 1))
          return failure();

        Value dim = Torch::ConstantIntOp::create(rewriter, binder.getLoc(),
                                                 rewriter.getI64IntegerAttr(1));
        Value cstNone =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value logProb = Torch::AtenLogSoftmaxIntOp::create(
            rewriter, binder.getLoc(), resultTypeLogProb, scores, dim,
            /*dtype=*/cstNone);

        rewriter.replaceOp(binder.op, {loss, logProb});
        return success();
      });
  patterns.onOp(
      "Resize", 11, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType outputTensorType;
        llvm::SmallVector<Value> operands;
        std::string mode, nearest_mode, coordTfMode, keepAspectRatioPolicy;
        int64_t antialias, exclude_outside;
        float extrapolation_value, cubic_coeff_a;

        if (auto attr = binder.op->getAttr("torch.onnx.axes")) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented: support not present for axes attribute");
        }

        if (binder.tensorOperandsList(operands) ||
            binder.tensorResultType(outputTensorType) ||
            binder.customOpNameStringAttr(mode, "mode", "nearest") ||
            binder.customOpNameStringAttr(
                coordTfMode, "coordinate_transformation_mode", "half_pixel") ||
            binder.s64IntegerAttr(antialias, "antialias", 0) ||
            binder.s64IntegerAttr(exclude_outside, "exclude_outside", 0) ||
            binder.f32FloatAttr(extrapolation_value, "extrapolation_value",
                                0.0) ||
            binder.customOpNameStringAttr(nearest_mode, "nearest_mode",
                                          "round_prefer_floor") ||
            binder.customOpNameStringAttr(keepAspectRatioPolicy,
                                          "torch.onnx.keep_aspect_ratio_policy",
                                          "stretch") ||
            binder.f32FloatAttr(cubic_coeff_a, "cubic_coeff_a", -0.75))
          return failure();

        int64_t const /*  */ batchDim = 0;
        int64_t const /**/ channelDim = 1;

        SmallVector<int64_t> nonResizableDims{
            batchDim,
            channelDim,
        };

        if (operands.size() < 3 || operands.size() > 4)
          return rewriter.notifyMatchFailure(binder.op,
                                             "expected 3 or 4 Resize inputs");
        Value inputTensor;
        if (binder.tensorOperandAtIndex(inputTensor, 0))
          return failure();
        auto inputTensorType =
            cast<Torch::BaseTensorType>(inputTensor.getType());
        auto sizesOfInputTensor = inputTensorType.getSizes();
        auto sizesOfOutputTensor = outputTensorType.getSizes();
        auto rankOfInputTensor = sizesOfInputTensor.size();
        if (rankOfInputTensor < 3 ||
            sizesOfOutputTensor.size() != rankOfInputTensor)
          return rewriter.notifyMatchFailure(
              binder.op,
              "expected matching Resize input and output ranks of at least 3");

        auto unknownSize = Torch::kUnknownSize;

        // Compile-time check for dimensions of static size
        for (auto &eachDim : nonResizableDims) {
          auto eachSizeOfInputTensor = sizesOfInputTensor[eachDim];
          auto eachSizeOfOutputTensor = sizesOfOutputTensor[eachDim];

          if (eachSizeOfInputTensor == unknownSize ||
              eachSizeOfOutputTensor == unknownSize)
            continue;
          if (eachSizeOfInputTensor == eachSizeOfOutputTensor)
            continue;

          auto resizingIntentErrorMessage =
              "unsupported: non-trivial intent to resize dimension: " +
              std::to_string(eachDim);

          return rewriter.notifyMatchFailure(binder.op,
                                             resizingIntentErrorMessage);
        };

        if (antialias != 0) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented: support not present for antialias attribute");
        }
        if (exclude_outside != 0) {
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: support not present for "
                         "exclude_outside attribute");
        }
        if (extrapolation_value != 0.0) {
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: support not present for "
                         "extrapolation_value attribute");
        }
        if (coordTfMode == "tf_crop_and_resize")
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: coordinate transformation mode: "
                         "tf_crop_and_resize");

        if (mode == "nearest" && coordTfMode != "asymmetric" &&
            coordTfMode != "half_pixel") {
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: support not present for coord tf mode "
                         "except asymmetric and half_pixel");
        }

        if (mode == "cubic" && cubic_coeff_a != -0.75) {
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: cubic coeff must be -0.75");
        }

        if (keepAspectRatioPolicy != "stretch") {
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: non-default keep_aspect_ratio_policy "
                         "attribute for resize");
        }

        // A trailing sizes input can be omitted or represented by None.
        bool hasSizes = operands.size() == 4 &&
                        !isa<Torch::NoneType>(operands[3].getType());
        bool hasScales = !isa<Torch::NoneType>(operands[2].getType());
        if (!hasSizes && !hasScales)
          return rewriter.notifyMatchFailure(binder.op,
                                             "expected scales or sizes");

        // Opset 11 uses an empty scales tensor with sizes. Its length may
        // be unknown at compile time, so only reject a known non-empty vector.
        if (hasSizes && hasScales) {
          auto type = dyn_cast<Torch::BaseTensorType>(operands[2].getType());
          if (!type || (type.hasSizes() && type.getSizes().size() != 1))
            return rewriter.notifyMatchFailure(binder.op,
                                               "expected a scales vector");
          if (type.hasSizes() && type.getSizes()[0] > 0)
            return rewriter.notifyMatchFailure(
                binder.op, "expected only one of scales and sizes");
        }

        // The selected vector has one element per input dimension, so its
        // length must be known and equal to the input rank.
        Value resizeInput = hasSizes ? operands[3] : operands[2];
        auto vectorType =
            dyn_cast<Torch::BaseTensorType>(resizeInput.getType());
        if (!vectorType || !vectorType.hasSizes() || !vectorType.hasDtype() ||
            vectorType.getSizes().size() != 1 ||
            vectorType.getSizes()[0] != static_cast<int64_t>(rankOfInputTensor))
          return rewriter.notifyMatchFailure(
              binder.op, "expected scales/sizes to be 1-D tensors with one "
                         "element per input dimension");

        auto loc = binder.getLoc();

        Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
        Value cstTrue = Torch::ConstantBoolOp::create(rewriter, loc, true);
        Value modeStrValue;

        Value alignCorners =
            coordTfMode == "align_corners" ? cstTrue : cstFalse;
        if (mode == "cubic") {
          std::string modeStr = "cubic";
          if (coordTfMode != "half_pixel")
            modeStr = modeStr + "_" + coordTfMode;
          modeStrValue = Torch::ConstantStrOp::create(rewriter, loc, modeStr);
        }

        // supported modes:
        // bilinear (half_pixel), bilinear with align_corners,
        // bilinear_pytorch_half_pixel, bilinear_asymmetric nearest
        // (asymmetric), nearest with align_corners, nearest_half_pixel,
        // nearest_pytorch_half_pixel
        if (mode == "linear") {
          std::string modeStr;
          switch (rankOfInputTensor) {
          case 3:
            modeStr = "linear";
            break;
          case 4:
            modeStr = "bilinear";
            break;
          case 5:
            modeStr = "trilinear";
            break;
          default:
            return failure();
          }
          // Confusingly enough, the default coordTfMode for pytorch bilinear
          // mode is apparently half_pixel, NOT pytorch_half_pixel
          if (coordTfMode != "half_pixel" && coordTfMode != "align_corners")
            modeStr = (modeStr + "_") + coordTfMode;
          modeStrValue = Torch::ConstantStrOp::create(rewriter, loc, modeStr);
        }
        if (mode == "nearest") {
          std::string modeStr = "nearest";
          // The default coordTfMode for pytorch with mode = nearest is
          // apparently asymmetric
          if (coordTfMode != "asymmetric" && coordTfMode != "align_corners")
            modeStr = (modeStr + "_") + coordTfMode;
          if (nearest_mode != "floor" && nearest_mode != "")
            modeStr = modeStr + "," + nearest_mode;
          modeStrValue = Torch::ConstantStrOp::create(rewriter, loc, modeStr);
        }

        Type boolType = rewriter.getType<Torch::BoolType>();

        int64_t assumedForemostSpatialDim = 1 + nonResizableDims.back();

        Value supportedScaleFactors;
        Value supportedSizes;

        Value noneVal = Torch::ConstantNoneOp::create(rewriter, loc);

        if (!hasSizes) {
          Value proposedScaleFactors = resizeInput;

          Value scaleIdentity = Torch::ConstantFloatOp::create(
              rewriter, loc, rewriter.getF64FloatAttr(1.0));

          // run-time scale factor check for dynamic sizes
          for (auto &eachDim : nonResizableDims) {
            Value eachProposedScaleFactor = extractTorchScalar(
                loc, eachDim, proposedScaleFactors, rewriter);

            Value eachScaleFactorIsIdentity = Torch::AtenEqFloatOp::create(
                rewriter, loc, boolType, eachProposedScaleFactor,
                scaleIdentity);

            auto errorMessageForEachDim =
                "Unsupported: non-trivial scale factor for dimension " +
                std::to_string(eachDim);

            Torch::RuntimeAssertOp::create(
                rewriter, loc, eachScaleFactorIsIdentity,
                rewriter.getStringAttr(errorMessageForEachDim));
          };

          supportedScaleFactors = createScalarSublist(
              loc, proposedScaleFactors, assumedForemostSpatialDim, rewriter);
          supportedSizes = noneVal;
        } else {
          Value proposedSizes = resizeInput;

          // run-time target size check for dynamic sizes
          for (auto &eachDimAsInt : nonResizableDims) {
            Value eachDimAsValue =
                Torch::ConstantIntOp::create(rewriter, loc, eachDimAsInt);

            Value eachSizeOfInputTensor = Torch::AtenSizeIntOp::create(
                rewriter, loc, inputTensor, eachDimAsValue);

            Value eachProposedSize =
                extractTorchScalar(loc, eachDimAsInt, proposedSizes, rewriter);

            Value eachProposedSizeIsTrivial = Torch::AtenEqIntOp::create(
                rewriter, loc, boolType, eachProposedSize,
                eachSizeOfInputTensor);

            auto errorMessageForEachDim =
                "Unsupported: non-trivial resizing of dimension " +
                std::to_string(eachDimAsInt);

            Torch::RuntimeAssertOp::create(
                rewriter, loc, eachProposedSizeIsTrivial,
                rewriter.getStringAttr(errorMessageForEachDim));
          };

          supportedScaleFactors = noneVal;
          supportedSizes = createScalarSublist(
              loc, proposedSizes, assumedForemostSpatialDim, rewriter);
        }

        rewriter
            .replaceOpWithNewOp<Torch::Aten__InterpolateSizeListScaleListOp>(
                binder.op, outputTensorType, inputTensor, supportedSizes,
                supportedScaleFactors, modeStrValue,
                /* AnyTorchOptionalBoolType:$align_corners */ alignCorners,
                /* AnyTorchOptionalBoolType:$recompute_scale_factor */ noneVal,
                /*Torch_BoolType:$antialias*/ cstFalse);
        return success();
      });
  patterns.onOp(
      "RoiAlign", 16, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        // operands = input, rois, batch_indices
        SmallVector<Value> operands;
        std::string coordTfMode, mode;
        int64_t outHInt, outWInt, samplingRatioInt;
        float spatialScaleFloat;
        Torch::ValueTensorType resultType;
        if (binder.tensorOperands(operands, 3) ||
            binder.customOpNameStringAttr(
                coordTfMode, "coordinate_transformation_mode", "half_pixel") ||
            binder.customOpNameStringAttr(mode, "mode", "avg") ||
            binder.s64IntegerAttr(outHInt, "output_height", 1) ||
            binder.s64IntegerAttr(outWInt, "output_width", 1) ||
            binder.s64IntegerAttr(samplingRatioInt, "sampling_ratio", 0) ||
            binder.f32FloatAttr(spatialScaleFloat, "spatial_scale", 1.0f) ||
            binder.tensorResultType(resultType))
          return failure();
        Value input = operands[0];
        Value rois = operands[1];
        Value batchIndices = operands[2];

        // the torchvision roi_pool op does not support these features:
        if (mode == "max" &&
            (coordTfMode != "half_pixel" || samplingRatioInt != 0))
          return rewriter.notifyMatchFailure(
              binder.op, "unsupported: roi max pooling without default "
                         "coordTfMode and sampling_ratio");

        Location loc = binder.getLoc();
        // concatenate the batchIndices to the rois to get rois as a num_roisx5
        // tensor. The batchIndices tensor is an int64 tensor, and needs to be
        // converted to float before concatenation.
        auto roisType = dyn_cast<Torch::ValueTensorType>(rois.getType());
        if (!roisType || !roisType.hasSizes())
          return failure();
        Value cstDim = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(1));
        FailureOr<Value> unsqueezeIndices =
            Torch::unsqueezeTensor(rewriter, binder.op, batchIndices, cstDim);
        if (failed(unsqueezeIndices))
          return failure();
        batchIndices = unsqueezeIndices.value();
        auto batchIndicesType =
            cast<Torch::ValueTensorType>(batchIndices.getType());
        Value dTypeInt =
            Torch::getDtypeIntValueForType(rewriter, loc, roisType.getDtype());
        Value none = Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value cstFalse =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), false);
        Value newBatchIndices = Torch::AtenToDtypeOp::create(
            rewriter, loc,
            batchIndicesType.getWithSizesAndDtype(
                batchIndicesType.getOptionalSizes(),
                roisType.getOptionalDtype()),
            batchIndices, dTypeInt, cstFalse, cstFalse, none);
        SmallVector<int64_t> roiSizes(roisType.getSizes());
        roiSizes.back() = 5;
        auto catType = rewriter.getType<Torch::ValueTensorType>(
            roiSizes, roisType.getDtype());
        Type listElemType =
            roisType.getWithSizesAndDtype(/*optionalSizes=*/std::nullopt,
                                          /*optionalDtype=*/nullptr);
        Type listType = Torch::ListType::get(listElemType);
        Value tensorList = Torch::PrimListConstructOp::create(
            rewriter, binder.op->getLoc(), listType,
            ValueRange{newBatchIndices, rois});
        Value newRois = Torch::AtenCatOp::create(rewriter, loc, catType,
                                                 tensorList, cstDim);

        // make constants from attributes
        Value cstSpatialScale = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getF64FloatAttr(spatialScaleFloat));
        Value pooledHeight = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(outHInt));
        Value pooledWidth = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(outWInt));
        // this is for consistency with the default pytorch sampling ratio value
        samplingRatioInt = (samplingRatioInt == 0) ? -1 : samplingRatioInt;
        Value samplingRatio = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(samplingRatioInt));
        bool aligned = coordTfMode == "half_pixel";
        Value cstAligned =
            Torch::ConstantBoolOp::create(rewriter, loc, aligned);

        if (mode == "avg") {
          rewriter.replaceOpWithNewOp<Torch::TorchvisionRoiAlignOp>(
              binder.op, resultType, input, newRois, cstSpatialScale,
              pooledHeight, pooledWidth, samplingRatio, cstAligned);
          return success();
        }
        // mode == "max"
        auto indicesType = resultType.getWithSizesAndDtype(
            resultType.getOptionalSizes(), batchIndicesType.getDtype());
        auto roiPool = Torch::TorchvisionRoiPoolOp::create(
            rewriter, loc, TypeRange{resultType, indicesType}, input, newRois,
            cstSpatialScale, pooledHeight, pooledWidth);
        rewriter.replaceOp(binder.op, roiPool.getResult(0));
        return success();
      });
  patterns.onOp(
      "SpaceToDepth", 1,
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
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(),
                                         rewriter.getI64IntegerAttr(0)));
        Value c = Torch::AtenSizeIntOp::create(
            rewriter, binder.getLoc(), input,
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(),
                                         rewriter.getI64IntegerAttr(1)));
        Value h = Torch::AtenSizeIntOp::create(
            rewriter, binder.getLoc(), input,
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(),
                                         rewriter.getI64IntegerAttr(2)));
        Value w = Torch::AtenSizeIntOp::create(
            rewriter, binder.getLoc(), input,
            Torch::ConstantIntOp::create(rewriter, binder.getLoc(),
                                         rewriter.getI64IntegerAttr(3)));
        Value cstBlockSize = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(blockSize));
        Value cstBlockSizeSquare = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(),
            rewriter.getI64IntegerAttr(blockSize * blockSize));
        Value hDivBlockSize = Torch::AtenDivIntOp::create(
            rewriter, binder.getLoc(), h, cstBlockSize);
        Value wDivBlockSize = Torch::AtenDivIntOp::create(
            rewriter, binder.getLoc(), w, cstBlockSize);
        hDivBlockSize = Torch::AtenIntFloatOp::create(rewriter, binder.getLoc(),
                                                      hDivBlockSize);
        wDivBlockSize = Torch::AtenIntFloatOp::create(rewriter, binder.getLoc(),
                                                      wDivBlockSize);

        // The implementation is as follows:
        // tmp = np.reshape(
        //     x, [b, c, h // blocksize, blocksize, w // blocksize, blocksize]
        // )
        // tmp = np.transpose(tmp, [0, 3, 5, 1, 2, 4])
        // y = np.reshape(tmp, [b, c * (blocksize**2), h // blocksize, w //
        // blocksize])
        Value reshapeSizesList = Torch::PrimListConstructOp::create(
            rewriter, binder.getLoc(),
            Torch::ListType::get(Torch::IntType::get(input.getContext())),
            llvm::SmallVector<Value>{b, c, hDivBlockSize, cstBlockSize,
                                     wDivBlockSize, cstBlockSize});
        int64_t hDivBlockSizeInt = inputSizes[2] == Torch::kUnknownSize
                                       ? Torch::kUnknownSize
                                       : inputSizes[2] / blockSize;
        int64_t wDivBlockSizeInt = inputSizes[3] == Torch::kUnknownSize
                                       ? Torch::kUnknownSize
                                       : inputSizes[3] / blockSize;
        SmallVector<int64_t, 6> reshapeSizesInt{inputSizes[0],    inputSizes[1],
                                                hDivBlockSizeInt, blockSize,
                                                wDivBlockSizeInt, blockSize};
        Value reshapedInput = Torch::AtenReshapeOp::create(
            rewriter, binder.getLoc(),
            inputTy.getWithSizesAndDtype(reshapeSizesInt,
                                         inputTy.getOptionalDtype()),
            input, reshapeSizesList);

        SmallVector<int64_t, 6> permuteDimsInt{0, 3, 5, 1, 2, 4};
        Value permutedInput;
        if (failed(createTorchPermuteOp(binder, rewriter, binder.getLoc(),
                                        reshapedInput, permuteDimsInt,
                                        permutedInput)))
          return rewriter.notifyMatchFailure(
              binder.op, "Failed to create Torch Permute op");

        Value cMulBlockSizeSquare = Torch::AtenMulIntOp::create(
            rewriter, binder.getLoc(), c, cstBlockSizeSquare);
        reshapeSizesList = Torch::PrimListConstructOp::create(
            rewriter, binder.getLoc(),
            Torch::ListType::get(Torch::IntType::get(input.getContext())),
            llvm::SmallVector<Value>{b, cMulBlockSizeSquare, hDivBlockSize,
                                     wDivBlockSize});
        rewriter.replaceOpWithNewOp<Torch::AtenReshapeOp>(
            binder.op, resultType, permutedInput, reshapeSizesList);
        return success();
      });
  patterns.onOp(
      "Shrink", 9, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        Torch::ValueTensorType resultType;
        Value input;
        float bias, lambd;
        if (binder.tensorOperand(input) ||
            binder.f32FloatAttr(bias, "bias", 0.0) ||
            binder.f32FloatAttr(lambd, "lambd", 0.5) ||
            binder.tensorResultType(resultType)) {
          return failure();
        }

        Torch::ValueTensorType inputType =
            cast<Torch::ValueTensorType>(input.getType());
        if (!isa<mlir::FloatType>(inputType.getDtype()))
          return rewriter.notifyMatchFailure(
              binder.op, "unimplemented: non-floating point dtype");

        Torch::ValueTensorType comparisonResultType =
            rewriter.getType<Torch::ValueTensorType>(
                ArrayRef<int64_t>(inputType.getSizes()), rewriter.getI1Type());

        // The formula of this operator is: If x < -lambd, y = x + bias; If x >
        // lambd, y = x - bias; Otherwise, y = 0.
        // The implementation is based on the following algorithm:
        // Shrink <bias,lambd>(input) => (output)
        // {
        //    Lambd = Constant <value_float: float = @lambd> ()
        //    LambdCast = CastLike (Lambd, input)
        //    Bias = Constant <value_float: float = @bias> ()
        //    BiasCast = CastLike (Bias, input)
        //    Zero = Constant <value: tensor = float {0}> ()
        //    ZeroCast = CastLike (Zero, input)
        //    NegLmbda = Neg (LambdCast)
        //    InputLessThanNegLambda = Less (input, NegLmbda)
        //    InputAddBias = Add (input, BiasCast)
        //    InputSubBias = Sub (input, BiasCast)
        //    LambdaLessThanInput = Less (LambdCast, input)
        //    InputSubBiasOrZero = Where (LambdaLessThanInput, InputSubBias,
        //    ZeroCast) output = Where (InputLessThanNegLambda, InputAddBias,
        //    InputSubBiasOrZero)
        // }
        Value constLambd = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getFloatAttr(rewriter.getF64Type(), lambd));
        Value constBias = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getFloatAttr(rewriter.getF64Type(), bias));
        Value constZero = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getFloatAttr(rewriter.getF64Type(), 0.0));
        Value constOne = Torch::ConstantFloatOp::create(
            rewriter, loc, rewriter.getFloatAttr(rewriter.getF64Type(), 1.0));
        Value constNegLambd = Torch::ConstantFloatOp::create(
            rewriter, loc,
            rewriter.getFloatAttr(rewriter.getF64Type(), -lambd));

        Value inputLTNegLambd = Torch::AtenLtScalarOp::create(
            rewriter, loc, comparisonResultType, input, constNegLambd);
        Value inputPlusBias = Torch::AtenAddScalarOp::create(
            rewriter, loc, inputType, input, constBias, /*alpha=*/constOne);
        Value inputSubBias = Torch::AtenSubScalarOp::create(
            rewriter, loc, inputType, input, constBias, /*alpha=*/constOne);
        Value inputGTLambd = Torch::AtenGtScalarOp::create(
            rewriter, loc, comparisonResultType, input, constLambd);

        Value inputSubBiasOrZero = Torch::AtenWhereScalarOtherOp::create(
            rewriter, loc, resultType, inputGTLambd, inputSubBias, constZero);
        rewriter.replaceOpWithNewOp<Torch::AtenWhereSelfOp>(
            binder.op, resultType, inputLTNegLambd, inputPlusBias,
            inputSubBiasOrZero);
        return success();
      });
  patterns.onOp("SequenceAt", 11,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ValueTensorType resultType;
                  Value inputSequence, position;
                  if (binder.tensorListOperandAtIndex(inputSequence, 0) ||
                      binder.tensorOperandAtIndex(position, 1) ||
                      binder.tensorResultType(resultType))
                    return failure();

                  Value index = Torch::AtenItemOp::create(
                      rewriter, binder.getLoc(),
                      rewriter.getType<Torch::IntType>(), position);
                  rewriter.replaceOpWithNewOp<Torch::Aten__Getitem__TOp>(
                      binder.op, resultType, inputSequence, index);
                  return success();
                });
  patterns.onOp("SequenceEmpty", 11,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ListType resultType;
                  int64_t dtypeIntOnnx;
                  if (binder.s64IntegerAttr(dtypeIntOnnx, "dtype", 1) ||
                      binder.tensorListResultType(resultType))
                    return failure();

                  std::optional<int64_t> dtypeIntTorch =
                      onnxDtypeIntToTorchDtypeInt(dtypeIntOnnx);
                  if (!dtypeIntTorch.has_value()) {
                    return rewriter.notifyMatchFailure(
                        binder.op,
                        "unimplemented support for the given dtype conversion");
                  }
                  Value constDtype = Torch::ConstantIntOp::create(
                      rewriter, binder.getLoc(),
                      rewriter.getI64IntegerAttr(dtypeIntTorch.value()));

                  Value shapeList = createConstantIntList(binder, rewriter, {});
                  Value cstNone =
                      Torch::ConstantNoneOp::create(rewriter, binder.getLoc());

                  Value self = Torch::AtenEmptyMemoryFormatOp::create(
                      rewriter, binder.op->getLoc(),
                      resultType.getContainedType(), shapeList,
                      /*dtype=*/constDtype,
                      /*layout=*/cstNone,
                      /*device=*/cstNone, /*pinMemory=*/cstNone,
                      /*memoryFormat=*/cstNone);

                  rewriter.replaceOpWithNewOp<Torch::PrimListConstructOp>(
                      binder.op, resultType, llvm::SmallVector<Value>{self});
                  return success();
                });
  patterns.onOp(
      "SequenceErase", 11,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ListType resultType;
        Value inputSequence, position;
        if (binder.tensorListOperandAtIndex(inputSequence, 0) ||
            binder.tensorListResultType(resultType))
          return failure();

        Value length = Torch::AtenLenTOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            inputSequence);

        Value cstNone =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value cstOne = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(1));
        if (binder.op->getNumOperands() == 1) {
          // If True, it means that the `position` arg is missing and
          // the last tensor from the list has to be erased.
          Value lengthMinusOne = Torch::AtenSubIntOp::create(
              rewriter, binder.getLoc(), length, cstOne);
          rewriter.replaceOpWithNewOp<Torch::AtenSliceTOp>(
              binder.op, resultType, inputSequence, /*start=*/cstNone,
              /*end=*/lengthMinusOne, /*step=*/cstOne);
          return success();
        }

        if (binder.tensorOperandAtIndex(position, 1))
          return failure();

        Value positionInt = Torch::AtenItemOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            position);
        // Handling negative position value.
        Value cstZero = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(0));
        Value isPositionNegative = Torch::AtenLtIntOp::create(
            rewriter, binder.getLoc(), positionInt, cstZero);
        isPositionNegative = Torch::AtenIntBoolOp::create(
            rewriter, binder.getLoc(), isPositionNegative);
        Value finalOffset = Torch::AtenMulIntOp::create(
            rewriter, binder.getLoc(), isPositionNegative, length);
        positionInt = Torch::AtenAddIntOp::create(rewriter, binder.getLoc(),
                                                  positionInt, finalOffset);

        Value listBeforePosition =
            Torch::AtenSliceTOp::create(rewriter, binder.getLoc(), resultType,
                                        inputSequence, /*start=*/cstNone,
                                        /*end=*/positionInt, /*step=*/cstOne);
        Value positionPlusOne = Torch::AtenAddIntOp::create(
            rewriter, binder.getLoc(), positionInt, cstOne);
        Value listAfterPosition = Torch::AtenSliceTOp::create(
            rewriter, binder.getLoc(), resultType, inputSequence,
            /*start=*/positionPlusOne,
            /*end=*/length, /*step=*/cstOne);

        rewriter.replaceOpWithNewOp<Torch::AtenAddTOp>(
            binder.op, resultType, listBeforePosition, listAfterPosition);
        return success();
      });
  patterns.onOp("SequenceInsert", 11,
                [](OpBinder binder, ConversionPatternRewriter &rewriter) {
                  Torch::ListType resultType;
                  Value inputSequence, position, insertValue;
                  if (binder.tensorListOperandAtIndex(inputSequence, 0) ||
                      binder.tensorOperandAtIndex(insertValue, 1) ||
                      binder.tensorListResultType(resultType))
                    return failure();

                  if (binder.op->getNumOperands() == 1) {
                    // If True, it means that the `position` arg is missing and
                    // the tensor has to be inserted at the end of the list.
                    Value length = Torch::AtenLenTOp::create(
                        rewriter, binder.getLoc(),
                        rewriter.getType<Torch::IntType>(), inputSequence);
                    rewriter.replaceOpWithNewOp<Torch::AtenInsertTOp>(
                        binder.op, inputSequence, /*idx=*/length,
                        /*el=*/insertValue);
                    return success();
                  }

                  if (binder.tensorOperandAtIndex(position, 2))
                    return failure();

                  Value positionInt = Torch::AtenItemOp::create(
                      rewriter, binder.getLoc(),
                      rewriter.getType<Torch::IntType>(), position);
                  Torch::AtenInsertTOp::create(rewriter, binder.getLoc(),
                                               inputSequence,
                                               /*idx=*/positionInt,
                                               /*el=*/insertValue);
                  rewriter.replaceOp(binder.op, inputSequence);
                  return success();
                });
  patterns.onOp(
      "SequenceMap", 17,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        llvm::SmallVector<Value> operands;
        Torch::ListType resultType;
        if (binder.tensorOperandsList(operands) || operands.size() == 0 ||
            binder.tensorListResultType(resultType)) {
          return failure();
        }

        Region *bodyRegion;
        if (binder.getRegionAtIndex(bodyRegion, 0)) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "Failed getting Body Region");
        }

        // construct an empty list, append results through the loop
        auto resultTensorType =
            dyn_cast<Torch::ValueTensorType>(resultType.getContainedType());
        Value shapeList = createConstantIntList(binder, rewriter,
                                                resultTensorType.getSizes());
        Value cstNone =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value self = Torch::AtenEmptyMemoryFormatOp::create(
            rewriter, binder.op->getLoc(), resultType.getContainedType(),
            shapeList,
            /*dtype=*/cstNone, /*layout=*/cstNone, /*device=*/cstNone,
            /*pinMemory=*/cstNone, /*memoryFormat=*/cstNone);
        Value result = Torch::PrimListConstructOp::create(
            rewriter, binder.getLoc(), resultType,
            llvm::SmallVector<Value>{self});

        // create a for-like primLoopOp
        // with the length of sequence as max iter_num
        Value len = Torch::AtenLenTOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            operands[0]);
        auto cstTrue = Torch::ConstantBoolOp::create(
            rewriter, binder.getLoc(), rewriter.getBoolAttr(true));
        mlir::ImplicitLocOpBuilder b(binder.getLoc(), rewriter);
        auto loop =
            Torch::PrimLoopOp::create(b, resultType, len, cstTrue, result);
        rewriter.cloneRegionBefore(*bodyRegion, loop.getRegion(),
                                   loop.getRegion().begin());

        // primLoopOp loopBody expects torch.int as first arg
        // remove inputs from the region and use it from outside
        loop.getRegion().front().insertArgument(0U, resultType,
                                                binder.getLoc());
        Value sequenceArg = loop.getRegion().front().getArgument(0);
        loop.getRegion().front().insertArgument(
            0U, rewriter.getType<Torch::IntType>(), binder.getLoc());
        Value indexArg = loop.getRegion().front().getArgument(0);

        // get sequence[i] (and addtionalInput[i]) in each iteration
        rewriter.setInsertionPointToStart(&loop.getRegion().front());
        for (size_t i = 0; i < operands.size(); i++) {
          Value argInput = loop.getRegion().front().getArgument(2);
          if (isa<Torch::ListType>(operands[i].getType())) {
            auto tensorType = dyn_cast<Torch::ValueTensorType>(
                dyn_cast<Torch::ListType>(operands[i].getType())
                    .getContainedType());
            Value item = Torch::Aten__Getitem__TOp::create(
                rewriter, binder.getLoc(), tensorType, operands[i], indexArg);
            argInput.replaceAllUsesWith(item);
          } else {
            argInput.replaceAllUsesWith(operands[i]);
          }
          loop.getRegion().eraseArgument(2);
        }

        // replace terminator
        PatternRewriter::InsertionGuard guard(rewriter);
        Operation *terminator = loop.getRegion().front().getTerminator();
        rewriter.setInsertionPoint(terminator);
        // update sequence input
        auto terminatorOperands = terminator->getOperands();
        Value append =
            Torch::AtenAppendTOp::create(rewriter, binder.getLoc(), resultType,
                                         sequenceArg, terminatorOperands[0]);
        rewriter.replaceOpWithNewOp<Torch::PrimLoopConditionOp>(
            terminator, cstTrue, append);

        rewriter.replaceOp(binder.op, loop);
        return success();
      });
  patterns.onOp(
      "Upsample", 9, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        std::string mode;
        Value input, scales;
        if (binder.tensorOperands(input, scales) ||
            binder.customOpNameStringAttr(mode, "mode", "nearest") ||
            binder.tensorResultType(resultType)) {
          return failure();
        }

        if (mode != "nearest" && mode != "linear")
          return rewriter.notifyMatchFailure(
              binder.op,
              R"(Expected valid interpolation mode: "nearest" | "linear")");

        int64_t resultRank = resultType.getSizes().size();
        if (resultRank > 5)
          return rewriter.notifyMatchFailure(
              binder.op, "supports upto 3d upsampling only");

        int64_t assumedForemostSpatialDim = 2;
        Value scalesValueList = createScalarSublist(
            binder.getLoc(), scales, assumedForemostSpatialDim, rewriter);
        if (mode == "linear") {
          if (resultRank == 4)
            mode = "bilinear";
          if (resultRank == 5)
            mode = "trilinear";
        }
        Value modeStrValue =
            Torch::ConstantStrOp::create(rewriter, binder.getLoc(), mode);
        Value cstNone =
            Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value cstFalse = Torch::ConstantBoolOp::create(
            rewriter, binder.getLoc(), rewriter.getBoolAttr(false));

        rewriter
            .replaceOpWithNewOp<Torch::Aten__InterpolateSizeListScaleListOp>(
                binder.op, resultType, input, /*size=*/cstNone, scalesValueList,
                modeStrValue,
                /* AnyTorchOptionalBoolType:$align_corners */ cstNone,
                /* AnyTorchOptionalBoolType:$recompute_scale_factor */ cstNone,
                /*Torch_BoolType:$antialias*/ cstFalse);
        return success();
      });
  patterns.onOp(
      "STFT", 17, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        // operands in order ->(signal, frameStep, window, frameLength*)
        SmallVector<Value> operands;
        int64_t onesided;
        Torch::ValueTensorType resultType;

        if (binder.tensorOperandsList(operands) ||
            binder.s64IntegerAttr(onesided, "onesided", 1) ||
            binder.tensorResultType(resultType))
          return failure();

        Value signal = operands[0];
        Value frameStep = operands[1];
        auto signalTy = cast<Torch::ValueTensorType>(signal.getType());
        if (!signalTy || !signalTy.hasSizes()) {
          return rewriter.notifyMatchFailure(
              binder.op, "Expected signal type having sizes");
        }
        auto signalShape = signalTy.getSizes();
        // The infrastructure of ONNX and onnxruntime supports a rank-2.
        // For reference:
        // https://github.com/onnx/onnx/blob/060589cb81dfb081ed912c9e722b15fe1dbc1a14/onnx/defs/math/defs.cc#L3475-L3477
        if (signalShape.size() != 2 && signalShape.size() != 3) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "signal has invalid shape.");
        }
        if (!resultType || !resultType.hasSizes()) {
          return rewriter.notifyMatchFailure(
              binder.op, "Expected result type having sizes");
        }
        auto resultShape = resultType.getSizes();
        if (resultShape.size() != 4) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "result has invalid shape.");
        }

        // There are two possible cases for optional inputs frameLength and
        // window, which are that either 4 operands will be passed with window
        // being !torch.none, or three operands will be passed, with window
        // present and frameLength absent. In the former case, we simply create
        // a rectangular window consisting of ones, and in the latter, we set
        // frameLength equal to the the inputShape[1] or windowShape[0]
        // depending upon whether window was present or not. Note that it is
        // possible that both window and frameLength can be none, which would
        // mean that either only two operands were passed, or, in case of three
        // operands, window was passed in as none, and frameLength was absent.
        Value window = nullptr, frameLength = nullptr;
        bool windowIsNone = true, frameLengthIsNone = true;
        if (operands.size() == 3) {
          window = operands[2];
          windowIsNone = isa<Torch::NoneType>(window.getType());
        }
        if (operands.size() == 4) {
          window = operands[2];
          frameLength = operands[3];
          windowIsNone = isa<Torch::NoneType>(window.getType());
          frameLengthIsNone = isa<Torch::NoneType>(frameLength.getType());
        }

        ArrayRef<int64_t> windowShape;
        if (!windowIsNone) {
          windowShape =
              cast<Torch::ValueTensorType>(window.getType()).getSizes();
          if (windowShape.size() != 1) {
            return rewriter.notifyMatchFailure(binder.op,
                                               "window has invalid shape.");
          }
        }
        if (frameLengthIsNone) {
          if (windowIsNone) {
            frameLength = Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(),
                rewriter.getI64IntegerAttr(signalShape[1]));
          } else {
            frameLength = Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(),
                rewriter.getI64IntegerAttr(windowShape[0]));
          }
        }

        Value frameLengthItem;
        if (!frameLengthIsNone || windowIsNone) {
          frameLengthItem =
              getItemOp<Torch::IntType>(binder, rewriter, frameLength);
        } else {
          frameLengthItem = frameLength;
        }
        Value frameStepItem =
            getItemOp<Torch::IntType>(binder, rewriter, frameStep);

        if (windowIsNone) {
          auto onesResultTy = rewriter.getType<Torch::ValueTensorType>(
              ArrayRef<int64_t>({-1}), signalTy.getDtype());

          Value none = Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
          Value sizes = Torch::PrimListConstructOp::create(
              rewriter, binder.getLoc(),
              Torch::ListType::get(
                  Torch::IntType::get(binder.op->getContext())),
              SmallVector<Value>{frameLengthItem});
          window =
              Torch::AtenOnesOp::create(rewriter, binder.getLoc(), onesResultTy,
                                        sizes, none, none, none, none);
        }

        FailureOr<Type> complexDtype;
        if (signalTy.getDtype().isBF16()) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "unimplemented: support for bfloat16 type is unimplemented.");
        }
        if (signalTy.getDtype().isF16()) {
          complexDtype = Torch::getTypeForScalarType(
              binder.op->getContext(),
              torch::torch_upstream::ScalarType::ComplexHalf);
        } else if (signalTy.getDtype().isF32()) {
          complexDtype = Torch::getTypeForScalarType(
              binder.op->getContext(),
              torch::torch_upstream::ScalarType::ComplexFloat);
        } else {
          complexDtype = Torch::getTypeForScalarType(
              binder.op->getContext(),
              torch::torch_upstream::ScalarType::ComplexDouble);
        }

        auto complexSignalTy = rewriter.getType<Torch::ValueTensorType>(
            ArrayRef<int64_t>({signalShape[0], signalShape[1]}),
            complexDtype.value());

        // The onnx STFT op always passes in a float input, and if the input
        // is intended to be complex, its shape will be [batch][length][2],
        // where [...][0] is the real component, and [...][1] is the complex
        // component. This complex input has to be made torch compatible before
        // being passed into torch.stft, so it is necessary to call
        // AtenViewAsComplexOp. In case of real input, the shape of the signal
        // will be [batch][length] or [batch][length][1], and therefore it will
        // have to be squeezed at dim=2 in the latter case, before being passed
        // into torch.stft.
        if (signalShape.size() == 3) {
          if (signalShape[2] == 2) {
            signal = Torch::AtenViewAsComplexOp::create(
                rewriter, binder.getLoc(), complexSignalTy, signal);
          } else {
            Value two = Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(2));
            auto newSignalTy = signalTy.getWithSizesAndDtype(
                ArrayRef<int64_t>({signalShape[0], signalShape[1]}),
                signalTy.getDtype());
            signal = Torch::AtenSqueezeDimOp::create(rewriter, binder.getLoc(),
                                                     newSignalTy, signal, two);
          }
        }

        // In case the window is not given, we use frameLength
        // as the length of the window.
        Value windowLen;
        if (!windowIsNone) {
          windowLen = Torch::ConstantIntOp::create(
              rewriter, binder.getLoc(),
              rewriter.getI64IntegerAttr(windowShape[0]));
        } else {
          windowLen = frameLengthItem;
        }

        Value falseVal =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), false);
        Value trueVal =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), true);
        Value padMode =
            Torch::ConstantStrOp::create(rewriter, binder.getLoc(), "reflect");
        auto stftTy = complexSignalTy.getWithSizesAndDtype(
            ArrayRef<int64_t>({resultShape[0], resultShape[2], resultShape[1]}),
            complexSignalTy.getDtype());

        // After torch.stft is called and the result is stored into the value
        // stft, there is one thing to note: The resultType for the onnx op
        // will have shape [batch][num_frames][length][2], while the shape of
        // stft will be [batch][length][num_frames]. Before the value is
        // converted to real through torch.view_as_real, we must permute the
        // shape of stft to match the shape of resultType. Also, it is
        // immaterial whether torch.view_as_real is called after or before the
        // permutation; both outputs will be equivalent.
        Value stft = Torch::AtenStftCenterOp::create(
            rewriter, binder.getLoc(), stftTy, signal, frameLengthItem,
            frameStepItem, windowLen, window, falseVal, padMode, falseVal,
            onesided ? trueVal : falseVal, trueVal, falseVal);

        auto permuteStftTy = complexSignalTy.getWithSizesAndDtype(
            ArrayRef<int64_t>({resultShape[0], resultShape[1], resultShape[2]}),
            complexSignalTy.getDtype());
        Value permuteDims = createConstantIntList(binder, rewriter, {0, 2, 1});
        Value permutedStft = Torch::AtenPermuteOp::create(
            rewriter, binder.getLoc(), permuteStftTy, stft, permuteDims);

        rewriter.replaceOpWithNewOp<Torch::AtenViewAsRealOp>(
            binder.op, resultType, permutedStft);
        return success();
      });
  patterns.onOp(
      "ReverseSequence", 10,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value input, sequenceLens;
        int64_t batchAxis, timeAxis;
        if (binder.tensorOperandAtIndex(input, 0) ||
            binder.tensorOperandAtIndex(sequenceLens, 1) ||
            binder.s64IntegerAttr(batchAxis, "batch_axis", 1) ||
            binder.s64IntegerAttr(timeAxis, "time_axis", 0) ||
            binder.tensorResultType(resultType))
          return failure();

        auto inputTy = cast<Torch::ValueTensorType>(input.getType());
        SmallVector<int64_t> inputShape(inputTy.getSizes());
        auto dtype = resultType.getDtype();

        Value cstZero = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(0));
        Value cstOne = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(1));
        Value batchAxisVal = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(batchAxis));
        Value timeAxisVal = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(timeAxis));

        SmallVector<int64_t> sliceShape(inputShape);
        sliceShape[batchAxis] = 1;
        auto sliceType =
            rewriter.getType<Torch::ValueTensorType>(sliceShape, dtype);
        SmallVector<int64_t> flipShape(sliceShape);
        flipShape[timeAxis] = Torch::kUnknownSize;
        auto flipType =
            rewriter.getType<Torch::ValueTensorType>(flipShape, dtype);
        // iterate over the batch dimension at runtime
        Value batchSize = Torch::AtenSizeIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            input, batchAxisVal);

        Value loopConditionTrue = Torch::ConstantBoolOp::create(
            rewriter, binder.getLoc(), rewriter.getBoolAttr(true));
        Type loopIndexType = rewriter.getType<Torch::IntType>();
        auto sequenceLensTy =
            cast<Torch::ValueTensorType>(sequenceLens.getType());
        auto sequenceLengthTensorType =
            rewriter.getType<Torch::ValueTensorType>(ArrayRef<int64_t>{},
                                                     sequenceLensTy.getDtype());

        auto loop = Torch::PrimLoopOp::create(
            rewriter, binder.getLoc(), TypeRange({resultType}), batchSize,
            loopConditionTrue, ValueRange({input}));
        {
          PatternRewriter::InsertionGuard guard(rewriter);
          Block *loopBody =
              rewriter.createBlock(&loop.getRegion(), loop.getRegion().begin(),
                                   TypeRange({loopIndexType, resultType}),
                                   {binder.getLoc(), binder.getLoc()});

          Value k = loopBody->getArgument(0);
          Value currInput = loopBody->getArgument(1);

          // slice k iterating on batch axis
          Value end =
              Torch::AtenAddIntOp::create(rewriter, binder.getLoc(), k, cstOne);

          Value sliceBatch = Torch::AtenSliceTensorOp::create(
              rewriter, binder.getLoc(), sliceType, currInput, batchAxisVal, k,
              end, cstOne);

          // get sequence length and slice the reversing part
          Value sel = Torch::AtenSelectIntOp::create(rewriter, binder.getLoc(),
                                                     sequenceLengthTensorType,
                                                     sequenceLens, cstZero, k);
          Value len = Torch::AtenItemOp::create(
              rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
              sel);
          Value sliceTime = Torch::AtenSliceTensorOp::create(
              rewriter, binder.getLoc(), flipType, sliceBatch, timeAxisVal,
              cstZero, len, cstOne);

          // flip the sliced reversing tensor
          Value dims = Torch::PrimListConstructOp::create(
              rewriter, binder.getLoc(),
              rewriter.getType<Torch::ListType>(
                  rewriter.getType<Torch::IntType>()),
              SmallVector<Value>{timeAxisVal});
          Value flip = Torch::AtenFlipOp::create(rewriter, binder.getLoc(),
                                                 flipType, sliceTime, dims);

          // embeds the reversed tensor to the input
          Value embedTime = Torch::AtenSliceScatterOp::create(
              rewriter, binder.getLoc(), sliceType, sliceBatch, flip,
              timeAxisVal, /*start=*/cstZero, /*end=*/len, /*step=*/cstOne);
          Value updatedInput = Torch::AtenSliceScatterOp::create(
              rewriter, binder.getLoc(), resultType, currInput, embedTime,
              batchAxisVal, /*start=*/k, /*end=*/end, /*step=*/cstOne);

          Torch::PrimLoopConditionOp::create(rewriter, binder.getLoc(),
                                             loopConditionTrue,
                                             ValueRange({updatedInput}));
        }

        rewriter.replaceOp(binder.op, loop.getResult(0));
        return success();
      });
  patterns.onOp(
      "ScatterND", 11,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Torch::ValueTensorType resultType;
        Value data, indices, updates;
        std::string reduction;
        if (binder.tensorOperandAtIndex(data, 0) ||
            binder.tensorOperandAtIndex(indices, 1) ||
            binder.tensorOperandAtIndex(updates, 2) ||
            binder.tensorResultType(resultType))
          return failure();

        // Previous to version 16 of ScatterND, reduction attribute was not
        // supported. Setting it as "none" for unsupported versions.
        if (binder.customOpNameStringAttr(reduction, "reduction", "none")) {
          reduction = "none";
        }

        // Map onnx reduction type to torch reduction type.
        if (reduction == "add") {
          reduction = "sum";
        } else if (reduction == "mul") {
          reduction = "prod";
        } else if (reduction == "max") {
          reduction = "amax";
        } else if (reduction == "min") {
          reduction = "amin";
        } else if (reduction != "none") {
          return rewriter.notifyMatchFailure(
              binder.op, "expects reduction to be one of add, mul, max, min, "
                         "none(default)");
        }

        Location loc = binder.getLoc();
        auto dataTy = dyn_cast<Torch::ValueTensorType>(data.getType());
        auto indicesTy = dyn_cast<Torch::ValueTensorType>(indices.getType());
        auto updatesTy = dyn_cast<Torch::ValueTensorType>(updates.getType());
        if (!dataTy || !indicesTy || !updatesTy || !dataTy.hasSizes() ||
            !indicesTy.hasSizes() || !updatesTy.hasSizes())
          return failure();

        // step 1. Get shapes and ranks of data, indices and updates.
        // The last dimension of indices is expected to be static.
        ArrayRef<int64_t> dataShape = dataTy.getSizes();
        int64_t dataRank = dataShape.size();
        ArrayRef<int64_t> updatesShape = updatesTy.getSizes();
        int64_t updatesRank = updatesShape.size();
        ArrayRef<int64_t> indicesShape = indicesTy.getSizes();
        int64_t indicesRank = indicesShape.size();
        int64_t indicesLastDim = indicesShape.back();
        // Given data tensor of rank r >= 1, indices tensor of rank q >= 1, and
        // updates tensor of rank q + r - indices_shape[-1] - 1, the output is
        // produced by creating a copy of the input data, and then updating
        // its value to values specified by updates at specific index positions
        // specified by indices. Its output shape is the same as the shape of
        // data.
        // indices_shape[-1] must be static to have deterministic ranks.
        if (dataRank < 1 || indicesRank < 1 || updatesRank < 1)
          return rewriter.notifyMatchFailure(
              binder.op, "expected data, indices and updates rank to be >= 1");
        if (indicesLastDim == Torch::kUnknownSize || indicesLastDim <= 0)
          return rewriter.notifyMatchFailure(
              binder.op, "expected last dimension of indices to be static and "
                         "greater than zero");

        // step 2. Get dimension list of data.
        SmallVector<Value> dataDims;
        for (int64_t i = 0; i < dataRank; ++i) {
          Value k = Torch::ConstantIntOp::create(rewriter, loc, i);
          Value dataDim = Torch::AtenSizeIntOp::create(rewriter, loc, data, k);
          dataDims.push_back(dataDim);
        }

        // step 3. Get dimension list of indices.
        Value constZero = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(0));
        Value constOne = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(1));
        SmallVector<Value> indicesDimsMinusOne;
        Value indicesFlattenDim = constOne;
        for (int64_t i = 0; i < indicesRank - 1; ++i) {
          Value k = Torch::ConstantIntOp::create(rewriter, loc, i);
          Value indicesDim =
              Torch::AtenSizeIntOp::create(rewriter, loc, indices, k);
          indicesDimsMinusOne.push_back(indicesDim);
          indicesFlattenDim = Torch::AtenMulIntOp::create(
              rewriter, loc, indicesFlattenDim, indicesDim);
        }
        ArrayRef<int64_t> indicesShapeMinusOne = indicesShape.drop_back();

        // Algorithm: We can not directly perform torch.scatter as it requires
        // the ranks of data(`r`), indices(`q`) and updates to be same.
        // So we will perform collapse and expand operations to match the
        // ranks of data, indices and updates(making sure the semantic of the
        // onnx.scatter_nd is preserved), then perform torch.scatter operation,
        // later unflatten the scatter result to match onnx.scatter_nd output.
        // For example, assuming
        // indices is of shape (4, 5, 3, 2), data is (4, 10, 11, 7, 4) and
        // updates is (4, 5, 3, 11, 7, 4). Firstly, modify indices to 1-D
        // indexing as the torch.scatter op supports only single dimensional
        // indexing(this algorithm would have been simpler if we can get a
        // torch op that supports indexing at multiple dimensions
        // simultaneously). 1-D indexed indices will be of shape (4, 5, 3, 1),
        // now materialize it to `r-indices_shape[-1]` dimension of data i.e.
        // reshaping it to the shape (4, 5, 3, 1, 1, 1). Next step is to
        // flatten+expand the indices and flatten the data to (60, 11, 7, 4) and
        // (40, 11, 7, 4) shapes respectively and then perform the torch.scatter
        // operation. Post the scatter operation, unflatten the first dimension
        // of result to (4, 10, 11, 7, 4) which is our required result.

        // step 4. Convert indices_shape[-1] dimensional indexing to 1D
        // indexing.
        Value sliceDim = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(indicesRank - 1));
        SmallVector<int64_t> indicesSliceShape(indicesShapeMinusOne);
        indicesSliceShape.push_back(1);
        auto indicesSliceTy = rewriter.getType<Torch::ValueTensorType>(
            indicesSliceShape, indicesTy.getOptionalDtype());

        Value start = constZero;
        Value updatedIndices;
        for (int64_t i = 0; i < indicesLastDim; ++i) {
          Value end = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(i + 1));
          Value indicesSlice = Torch::AtenSliceTensorOp::create(
              rewriter, loc, indicesSliceTy, indices, sliceDim, start, end,
              /*step=*/constOne);
          start = end;
          // Apply bounds checking on the indices slice.
          auto boolTy = rewriter.getType<Torch::ValueTensorType>(
              indicesSliceShape, rewriter.getI1Type());
          Value lt = Torch::AtenLtScalarOp::create(rewriter, loc, boolTy,
                                                   indicesSlice, constZero);
          Value add = Torch::AtenAddScalarOp::create(
              rewriter, loc, indicesSliceTy, indicesSlice, dataDims[i],
              /*alpha=*/constOne);
          indicesSlice = Torch::AtenWhereSelfOp::create(
              rewriter, loc, indicesSliceTy, lt, add, indicesSlice);
          if (i == 0) {
            updatedIndices = indicesSlice;
            continue;
          }
          updatedIndices = Torch::AtenAddTensorOp::create(
              rewriter, loc, indicesSliceTy, indicesSlice, updatedIndices,
              dataDims[i]);
        }

        // step 5. Compute all the required result types here.
        SmallVector<int64_t> reshapeIndicesShape(indicesShapeMinusOne);
        SmallVector<Value> reshapeIndicesDims(indicesDimsMinusOne);
        // Determine the collapsed dim size of indices(index_shape[-1] is not
        // part of collapsing as we already removed it by 1-D indexing).
        SmallVector<int64_t> flattenIndicesShape;
        auto indicesCt = 1;
        for (int64_t i = 0; i < indicesRank - 1; ++i) {
          if (indicesShape[i] == Torch::kUnknownSize) {
            indicesCt = Torch::kUnknownSize;
            break;
          }
          indicesCt *= indicesShape[i];
        }
        flattenIndicesShape.push_back(indicesCt);
        // Compute the shape of expand op.
        SmallVector<Value> expandIndicesDims;
        expandIndicesDims.push_back(indicesFlattenDim);
        SmallVector<int64_t> expandIndicesShape;
        expandIndicesShape.push_back(indicesCt);
        // Determine the collapsed dim size of data.
        SmallVector<int64_t> flattenDataShape;
        auto dataCt = 1;
        for (int64_t i = 0; i < indicesLastDim; ++i) {
          if (dataShape[i] == Torch::kUnknownSize) {
            dataCt = Torch::kUnknownSize;
            break;
          }
          dataCt *= dataShape[i];
        }
        flattenDataShape.push_back(dataCt);
        // Determine the collapsed dim size of updates.
        SmallVector<int64_t> flattenUpdatesShape;
        auto updatesCt = 1;
        for (int64_t i = 0; i < indicesRank - 1; ++i) {
          if (updatesShape[i] == Torch::kUnknownSize) {
            updatesCt = Torch::kUnknownSize;
            break;
          }
          updatesCt *= updatesShape[i];
        }
        flattenUpdatesShape.push_back(updatesCt);
        flattenUpdatesShape.insert(flattenUpdatesShape.end(),
                                   updatesShape.begin() + indicesRank - 1,
                                   updatesShape.end());
        // Append `r-indices_shape[-1]` unit or data dims appropriately to all
        // result types.
        for (int64_t i = indicesLastDim; i < dataRank; ++i) {
          reshapeIndicesShape.push_back(1);
          flattenIndicesShape.push_back(1);
          flattenDataShape.push_back(dataShape[i]);
          expandIndicesShape.push_back(dataShape[i]);
          reshapeIndicesDims.push_back(constOne);
          expandIndicesDims.push_back(dataDims[i]);
        }

        // step 6. Reshape 1-D indexed indices to match the rank of flattened
        // data by inserting unit dimensions.
        auto intListTy = rewriter.getType<Torch::ListType>(
            rewriter.getType<Torch::IntType>());
        Value reshapeIndicesSizeList = Torch::PrimListConstructOp::create(
            rewriter, loc, intListTy, reshapeIndicesDims);
        auto reshapeIndicesTy = rewriter.getType<Torch::ValueTensorType>(
            reshapeIndicesShape, indicesTy.getOptionalDtype());
        Value reshapedIndices =
            Torch::AtenViewOp::create(rewriter, loc, reshapeIndicesTy,
                                      updatedIndices, reshapeIndicesSizeList);

        // step 7. Flatten `q-1` dimensions of the indices and updates.
        auto flattenIndicesTy = rewriter.getType<Torch::ValueTensorType>(
            flattenIndicesShape, indicesTy.getOptionalDtype());
        auto flattenUpdatesTy = rewriter.getType<Torch::ValueTensorType>(
            flattenUpdatesShape, updatesTy.getOptionalDtype());
        Value flattenedIndices = reshapedIndices;
        Value flattenedUpdates = updates;
        if (indicesRank == 1) {
          flattenedIndices = Torch::AtenUnsqueezeOp::create(
              rewriter, loc, flattenIndicesTy, reshapedIndices, constZero);
          flattenedUpdates = Torch::AtenUnsqueezeOp::create(
              rewriter, loc, flattenUpdatesTy, updates, constZero);
        } else if (indicesRank > 1) {
          Value endDim = Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(indicesRank - 2));
          flattenedIndices = Torch::AtenFlattenUsingIntsOp::create(
              rewriter, loc, flattenIndicesTy, reshapedIndices, constZero,
              endDim);
          flattenedUpdates = Torch::AtenFlattenUsingIntsOp::create(
              rewriter, loc, flattenUpdatesTy, updates, constZero, endDim);
        }

        // step 8. Expand `r-indices_shape[-1]` dims of flattened indices.
        auto expandIndicesTy = rewriter.getType<Torch::ValueTensorType>(
            expandIndicesShape, indicesTy.getOptionalDtype());
        Value expandIndicesSizeList = Torch::PrimListConstructOp::create(
            rewriter, loc, intListTy, expandIndicesDims);
        Value constFalse = Torch::ConstantBoolOp::create(
            rewriter, loc, rewriter.getType<Torch::BoolType>(),
            rewriter.getBoolAttr(false));
        Value expandedIndices =
            Torch::AtenExpandOp::create(rewriter, loc, expandIndicesTy,
                                        flattenedIndices, expandIndicesSizeList,
                                        /*implicit=*/constFalse);

        // step 9. Flatten indices_shape[-1] dimensions of data.
        auto flattenDataTy = rewriter.getType<Torch::ValueTensorType>(
            flattenDataShape, dataTy.getOptionalDtype());
        Value endDim = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(indicesLastDim - 1));
        Value flattenedData = Torch::AtenFlattenUsingIntsOp::create(
            rewriter, loc, flattenDataTy, data, constZero, endDim);

        // step 10. Now we have flattenedData, expandedIndices and
        // flattenedUpdates of same rank to perform scatter operation.
        auto scatterTy = rewriter.getType<Torch::ValueTensorType>(
            flattenDataShape, dataTy.getOptionalDtype());

        Value scatter;
        if (reduction == "none") {
          scatter = Torch::AtenScatterSrcOp::create(
              rewriter, loc, scatterTy, flattenedData, /*axis=*/constZero,
              expandedIndices, flattenedUpdates);
        } else {
          Value cstReduction =
              Torch::ConstantStrOp::create(rewriter, loc, reduction);
          Value constTrue = Torch::ConstantBoolOp::create(
              rewriter, loc, rewriter.getType<Torch::BoolType>(),
              rewriter.getBoolAttr(true));
          scatter = Torch::AtenScatterReduceTwoOp::create(
              rewriter, loc, scatterTy, flattenedData, /*axis=*/constZero,
              expandedIndices, flattenedUpdates, cstReduction,
              /*include_self=*/constTrue);
        }

        // step 11. Unflatten the collapsed indexed prefix of the scatter
        // result to restore the original data shape. Step 9 flattened only
        // dims [0 .. indicesLastDim-1] of data into a single leading axis;
        // the trailing dims [indicesLastDim .. dataRank-1] were preserved
        // through scatter and are already in place. The inverse is therefore
        // an unflatten of axis 0 alone, splitting it back into
        // dataDims[0:indicesLastDim].
        if (indicesLastDim == 1) {
          rewriter.replaceOp(binder.op, scatter);
          return success();
        }
        SmallVector<Value> collapsedDataDims(dataDims.begin(),
                                             dataDims.begin() + indicesLastDim);
        Value unflattenSizeList = Torch::PrimListConstructOp::create(
            rewriter, loc, intListTy, collapsedDataDims);
        rewriter.replaceOpWithNewOp<Torch::AtenUnflattenIntOp>(
            binder.op, resultType, scatter, constZero, unflattenSizeList);
        return success();
      });

  // split to sequence
  // Arguments:
  // - input: the tensor to split
  // -Split(optional): Length of each output
  // Attributes:
  // - axis: the axis along which to split the input
  // - keepdims: to keep the split dimension or not. Ignored when 'split' is
  // specified Outputs:
  // - outputs: sequence of tensor
  //

  patterns.onOp(
      "SplitToSequence", 11,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Value self;
        Value split;
        int64_t axis;
        int64_t keepdims;
        Torch::ListType resultType;

        if (binder.op->getNumOperands() == 1)
          return rewriter.notifyMatchFailure(
              binder.op, "No of operands should be two.Keepdims attribute is "
                         "not yet implemented");

        if (binder.tensorOperandAtIndex(self, 0) ||
            binder.tensorListResultType(resultType) ||
            binder.s64IntegerAttr(keepdims, "keepdims", 1) ||
            binder.tensorOperandAtIndex(split, 1) ||
            binder.s64IntegerAttr(axis, "axis", 0))
          return rewriter.notifyMatchFailure(
              binder.op,
              "Not converting to AtenSplitToSequenceOp due to inputs ");

        Value axisValue = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            rewriter.getI64IntegerAttr(axis));
        auto splitTy = cast<Torch::ValueTensorType>(split.getType());

        if (!splitTy || !splitTy.hasSizes())
          return failure();

        auto splitSizes = splitTy.getSizes();
        unsigned splitDim = splitTy.getSizes().size();

        if (splitDim > 1)
          return rewriter.notifyMatchFailure(
              binder.op, "Split should be scalar or 1-D Tensor ");

        if (splitDim == 1) {
          if (splitSizes[0] == Torch::kUnknownSize) {
            return rewriter.notifyMatchFailure(
                binder.op, "Dynamic shapes for Split is not yet supported");
          } else if (splitSizes[0] <=
                     1) { // dealing with 1/0 element in 1-D tensor
            Value splitInt = Torch::AtenItemOp::create(
                rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
                split);
            rewriter.replaceOpWithNewOp<Torch::AtenSplitTensorOp>(
                binder.op, resultType, self, splitInt, axisValue);
            return success();
          } else {
            // Handling multiple elment in split
            Value shapeList =
                createConstantIntList(binder, rewriter, splitSizes);
            rewriter.replaceOpWithNewOp<Torch::AtenSplitSizesOp>(
                binder.op, resultType, self, shapeList, axisValue);
            return success();
          }
        } else if (splitDim == 0) { // Handle 0-D tensor
          Value splitInt = Torch::AtenItemOp::create(
              rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
              split);
          rewriter.replaceOpWithNewOp<Torch::AtenSplitTensorOp>(
              binder.op, resultType, self, splitInt, axisValue);
          return success();
        } else {
          return rewriter.notifyMatchFailure(
              binder.op, "Handling of this kind of inputs is not there");
        }
      });
  patterns.onOp(
      "Unique", 11, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Value input;
        int64_t axis, sorted;
        SmallVector<Type> resultTypes;

        if (binder.tensorOperand(input) ||
            binder.s64IntegerAttr(sorted, "sorted", 1) ||
            binder.tensorResultTypes(resultTypes))
          return failure();

        // ONNX `Unique` exposes up to four outputs (Y, indices,
        // inverse_indices, counts); the trailing ones are optional, so the
        // model may request anywhere from 1 to 4 results.
        unsigned numResults = resultTypes.size();
        if (numResults < 1 || numResults > 4)
          return rewriter.notifyMatchFailure(
              binder.op, "expected between 1 and 4 results for onnx.Unique");

        Value zero = Torch::ConstantIntOp::create(rewriter, binder.getLoc(), 0);

        auto inputTy = cast<Torch::ValueTensorType>(input.getType());
        if (!inputTy.hasSizes()) {
          return rewriter.notifyMatchFailure(
              binder.op, "Expected input type to have sizes");
        }
        auto inputShape = inputTy.getSizes();
        int64_t inputDim = static_cast<int64_t>(inputShape.size());
        if (inputDim < 1)
          return rewriter.notifyMatchFailure(
              binder.op, "Expected input to have a rank of at least one");

        Value axisVal;
        bool axisWasNone;
        if (!binder.optionalS64IntegerAttr(axis, "axis")) {
          if (axis < -1 * inputDim || axis > inputDim - 1)
            return rewriter.notifyMatchFailure(binder.op,
                                               "invalid value for axis");
          axisVal = Torch::ConstantIntOp::create(
              rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(axis));
          axisWasNone = false;
        } else {
          axisVal = zero;
          axisWasNone = true;
        }

        Value sortedVal = Torch::ConstantBoolOp::create(
            rewriter, binder.getLoc(), rewriter.getBoolAttr(sorted));
        Value trueVal =
            Torch::ConstantBoolOp::create(rewriter, binder.getLoc(), true);

        // ONNX flattens the input when `axis` is absent, so the trailing
        // outputs are always indexed along a single dimension. Record which
        // dimension that is, and how long the input is along it, so that the
        // type of any output the model did not request can be synthesized.
        int64_t axisDim = axisWasNone ? 0 : (axis < 0 ? axis + inputDim : axis);
        int64_t axisSize = inputShape[axisDim];

        if (axisWasNone) {
          int64_t inputNumel = 1;
          for (auto elem : inputShape) {
            if (elem == Torch::kUnknownSize) {
              return rewriter.notifyMatchFailure(
                  binder.op,
                  "Expected all sizes in input shape to be statically known");
            }
            inputNumel *= elem;
          }
          auto flattenResultTy = rewriter.getType<Torch::ValueTensorType>(
              ArrayRef({inputNumel}), inputTy.getDtype());
          Value negativeOne =
              Torch::ConstantIntOp::create(rewriter, binder.getLoc(), -1);
          input = Torch::AtenFlattenUsingIntsOp::create(
              rewriter, binder.getLoc(), flattenResultTy, input, zero,
              negativeOne);
          axisSize = inputNumel;
        }

        auto outputTy = cast<Torch::ValueTensorType>(resultTypes[0]);
        if (!outputTy.hasSizes() ||
            static_cast<int64_t>(outputTy.getSizes().size()) <= axisDim)
          return rewriter.notifyMatchFailure(
              binder.op, "Expected first result type to have sizes for axis");

        // `aten.unique_dim` always returns three values (output,
        // inverse_indices, counts), so the type of any output the model did
        // not request has to be synthesized. All three optional ONNX outputs
        // are 1-D si64: `indices` and `counts` are as long as the number of
        // unique entries, which is the extent of the output along `axis`,
        // while `inverse_indices` is as long as the input along `axis`.
        Type i64Dtype =
            IntegerType::get(rewriter.getContext(), 64, IntegerType::Signed);
        Torch::ValueTensorType inverseTy =
            numResults > 2 ? cast<Torch::ValueTensorType>(resultTypes[2])
                           : rewriter.getType<Torch::ValueTensorType>(
                                 ArrayRef<int64_t>{axisSize}, i64Dtype);
        Torch::ValueTensorType countsTy =
            numResults > 3
                ? cast<Torch::ValueTensorType>(resultTypes[3])
                : rewriter.getType<Torch::ValueTensorType>(
                      ArrayRef<int64_t>{outputTy.getSizes()[axisDim]},
                      i64Dtype);

        Torch::AtenUniqueDimOp intermResults = Torch::AtenUniqueDimOp::create(
            rewriter, binder.getLoc(), outputTy, inverseTy, countsTy, input,
            axisVal, sortedVal, trueVal, trueVal);

        SmallVector<Value> uniqueResults = intermResults.getResults();

        SmallVector<Value> finalResults;
        finalResults.push_back(uniqueResults[0]);

        if (numResults > 1) {
          auto indicesTy = cast<Torch::ValueTensorType>(resultTypes[1]);

          // Calculate the indices where each of the unique elements first
          // appeared in the original input tensor. Also, the counts tensor
          // and the indices tensor have the same Dtype, int64, so reuse
          // that here. The indices are taken along `axis` (the flattened
          // input when `axis` is absent), so the arange spans `axisSize`.
          if (axisSize == Torch::kUnknownSize)
            return rewriter.notifyMatchFailure(
                binder.op, "Expected input to have a static size along axis");
          auto arangeResultType = rewriter.getType<Torch::ValueTensorType>(
              ArrayRef<int64_t>({axisSize}), countsTy.getOptionalDtype());

          Value inputDimZero = Torch::ConstantIntOp::create(
              rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(axisSize));
          Value int64Type = Torch::ConstantIntOp::create(
              rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(4));
          Value noneVal =
              Torch::ConstantNoneOp::create(rewriter, binder.getLoc());

          Value perm = Torch::AtenArangeOp::create(
              rewriter, binder.getLoc(), arangeResultType, inputDimZero,
              /*dtype=*/int64Type,
              /*layout=*/noneVal, /*device=*/noneVal, /*pin_memory=*/noneVal);

          // Inverse is 1-D and as long as the input along `axis`.
          Value flipDims = createConstantIntList(binder, rewriter, {0});
          Value inverse = Torch::AtenFlipOp::create(
              rewriter, binder.getLoc(), inverseTy, uniqueResults[1], flipDims);
          perm = Torch::AtenFlipOp::create(
              rewriter, binder.getLoc(),
              cast<Torch::ValueTensorType>(perm.getType()), perm, flipDims);

          auto newInverseTy = rewriter.getType<Torch::ValueTensorType>(
              ArrayRef<int64_t>({outputTy.getSizes()[axisDim]}),
              countsTy.getDtype());
          Value newInverseSize = createConstantIntList(
              binder, rewriter, {outputTy.getSizes()[axisDim]});
          Value newInverse = Torch::AtenNewEmptyOp::create(
              rewriter, binder.getLoc(), newInverseTy, inverse, newInverseSize,
              /*dtype=*/int64Type, /*layout=*/noneVal, /*device=*/noneVal,
              /*pin_memory=*/noneVal);

          Value firstOccurIndices = Torch::AtenScatterSrcOp::create(
              rewriter, binder.getLoc(), indicesTy, newInverse, zero, inverse,
              perm);

          finalResults.push_back(firstOccurIndices);
        }
        if (numResults > 2)
          finalResults.push_back(uniqueResults[1]);
        if (numResults > 3)
          finalResults.push_back(uniqueResults[2]);

        rewriter.replaceOp(binder.op, finalResults);
        return success();
      });
  patterns.onOp(
      "TfIdfVectorizer", 9,
      [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        llvm::SmallVector<int64_t> ngram_counts;
        llvm::SmallVector<int64_t> ngram_indexes;
        llvm::SmallVector<int64_t> pool_int64s;
        llvm::SmallVector<float> weights;
        std::string mode;
        int64_t min_gram_length;
        int64_t max_gram_length;
        int64_t max_skip_count;
        Value input;
        Torch::ValueTensorType resultType;

        if (binder.s64IntegerArrayAttr(ngram_counts, "ngram_counts", {}) ||
            binder.s64IntegerArrayAttr(ngram_indexes, "ngram_indexes", {}) ||
            binder.s64IntegerArrayAttr(pool_int64s, "pool_int64s", {}) ||
            binder.customOpNameStringAttr(mode, "mode", "") ||
            binder.s64IntegerAttr(min_gram_length, "min_gram_length", 0) ||
            binder.s64IntegerAttr(max_gram_length, "max_gram_length", 0) ||
            binder.s64IntegerAttr(max_skip_count, "max_skip_count", 0) ||
            binder.tensorOperand(input) || binder.tensorResultType(resultType))
          return failure();

        llvm::SmallVector<float> defaultWeights(ngram_indexes.size(), 1.0f);
        if (binder.f32FloatArrayAttr(weights, "weights", defaultWeights))
          return failure();

        if (pool_int64s.size() == 0)
          return rewriter.notifyMatchFailure(
              binder.op, "pool_int64s empty, only integers supported");
        auto inputType = dyn_cast<Torch::ValueTensorType>(input.getType());
        auto inputSizes =
            dyn_cast<Torch::ValueTensorType>(input.getType()).getSizes();
        SmallVector<int64_t> inputShape(inputSizes);
        bool is_2d = (inputShape.size() > 1) ? true : false;
        if (is_2d && inputShape[0] == ShapedType::kDynamic)
          return rewriter.notifyMatchFailure(
              binder.op, "input batch dimension cannot be dynamic");
        int batch_size = (is_2d) ? inputShape[0] : 1;

        Value none = Torch::ConstantNoneOp::create(rewriter, binder.getLoc());
        Value zero = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getType<Torch::IntType>(),
            rewriter.getIntegerAttr(rewriter.getIntegerType(64), 0));
        Value one = Torch::ConstantIntOp::create(rewriter, binder.getLoc(),
                                                 rewriter.getI64IntegerAttr(1));
        Value cstFalse = Torch::ConstantBoolOp::create(
            rewriter, binder.getLoc(), rewriter.getBoolAttr(false));

        auto intType = rewriter.getType<Torch::IntType>();
        Value loopConditionTrue = Torch::ConstantBoolOp::create(
            rewriter, binder.getLoc(), rewriter.getBoolAttr(true));
        Type loopIndexType = intType;
        // create a zero tensor for output
        SmallVector<int64_t> resultShape(resultType.getSizes());
        int64_t rank = resultShape.size();
        SmallVector<Value> zerosShapeValues;
        for (int j = 0; j < rank; j++) {
          Value dimSize = Torch::ConstantIntOp::create(
              rewriter, binder.getLoc(),
              rewriter.getI64IntegerAttr(resultShape[j]));
          zerosShapeValues.push_back(dimSize);
        }
        Value zerosShapeList = Torch::PrimListConstructOp::create(
            rewriter, binder.getLoc(),
            rewriter.getType<Torch::ListType>(
                rewriter.getType<Torch::IntType>()),
            zerosShapeValues);
        Value output =
            Torch::AtenZerosOp::create(rewriter, binder.getLoc(), resultType,
                                       zerosShapeList, none, none, none, none);

        Value batchSize = Torch::ConstantIntOp::create(
            rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(batch_size));
        auto batchLoop = Torch::PrimLoopOp::create(
            rewriter, binder.getLoc(), TypeRange({output.getType()}), batchSize,
            loopConditionTrue, ValueRange({output}));
        {
          PatternRewriter::InsertionGuard guard(rewriter);
          Block *batchLoopBody = rewriter.createBlock(
              &batchLoop.getRegion(), batchLoop.getRegion().begin(),
              TypeRange({loopIndexType, output.getType()}),
              {binder.getLoc(), binder.getLoc()});
          Value batchValue = batchLoopBody->getArgument(0);
          Value output = batchLoopBody->getArgument(1);
          Value outputForBatch = output;
          Value inputSequence = input;
          if (is_2d) {
            // get input sequence from input (ex: [[0,1],[2,3]] -> [[0,1]] ->
            // [0,1])
            SmallVector<int64_t> inputSequenceShape;
            inputSequenceShape.push_back(1);
            inputSequenceShape.push_back(inputShape[1]);
            auto inputSequenceType = rewriter.getType<Torch::ValueTensorType>(
                inputSequenceShape, inputType.getOptionalDtype());
            Value batchPlusOne = Torch::AtenAddIntOp::create(
                rewriter, binder.getLoc(), batchValue, one);
            inputSequence = Torch::AtenSliceTensorOp::create(
                rewriter, binder.getLoc(), inputSequenceType, input,
                /*dim=*/zero, batchValue, batchPlusOne, one);
            inputSequence = Torch::AtenSqueezeDimOp::create(
                rewriter, binder.getLoc(),
                Torch::ValueTensorType::get(binder.op->getContext(),
                                            ArrayRef<int64_t>{inputShape[1]},
                                            inputType.getOptionalDtype()),
                inputSequence, zero);

            SmallVector<int64_t> outputForBatchShape;
            outputForBatchShape.push_back(1);
            outputForBatchShape.push_back(resultShape[1]);
            auto outputForBatchType = rewriter.getType<Torch::ValueTensorType>(
                outputForBatchShape, resultType.getOptionalDtype());
            outputForBatch = Torch::AtenSliceTensorOp::create(
                rewriter, binder.getLoc(), outputForBatchType, output,
                /*dim=*/zero, batchValue, batchPlusOne, one);
            outputForBatch = Torch::AtenSqueezeDimOp::create(
                rewriter, binder.getLoc(),
                Torch::ValueTensorType::get(binder.op->getContext(),
                                            ArrayRef<int64_t>{resultShape[1]},
                                            resultType.getOptionalDtype()),
                outputForBatch, zero);
          }
          // ngram_counts[j] records the starting position of ngrams within the
          // pool_int64's of length j+1. The loop below is iterating through the
          // different n-gram sizes
          // ngram_i keeps track of which ngram we are looking at in the pool.
          // The frequency of this ngram will be stored in the output tensor at
          // the position ngram_indexes[ngram_i]
          int ngram_i = 0;
          for (int j = 0; j < (int)ngram_counts.size(); j++) {
            int ngram_length = j + 1;
            int start_idx = ngram_counts[j];
            int end_idx = (j + 1) < (int)ngram_counts.size()
                              ? ngram_counts[j + 1]
                              : pool_int64s.size();
            if (j + 1 < min_gram_length || j + 1 > max_gram_length) {
              // progress the ngram counter for the skipped (j+1)grams
              ngram_i += (end_idx - start_idx) / ngram_length;
              continue;
            }

            Value ngramLength = Torch::ConstantIntOp::create(
                rewriter, binder.getLoc(),
                rewriter.getI64IntegerAttr(ngram_length));
            for (int start = start_idx; start < end_idx;
                 start += ngram_length, ngram_i++) {
              Value count = Torch::ConstantIntOp::create(
                  rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(0));
              // for 1-grams, there is no skipping (skip = gap between
              // consecutive values in the n-gram pulled from the input
              // sequence), so we default to skip_count_bound = 1 in that case
              // to avoid repeating the same count multiple times.
              int skip_count_bound =
                  (ngram_length == 1) ? 1 : (max_skip_count + 1);
              Value skipCountBound = Torch::ConstantIntOp::create(
                  rewriter, binder.getLoc(), intType,
                  rewriter.getI64IntegerAttr(skip_count_bound));
              // given a n-gram to search for, and the input sequence to search
              // in, we need to count how many times that n-gram appears in the
              // input for each skip between 0 and max_skip_count (inclusive).
              auto skipLoop = Torch::PrimLoopOp::create(
                  rewriter, binder.getLoc(), TypeRange({count.getType()}),
                  skipCountBound, loopConditionTrue, ValueRange({count}));
              {
                PatternRewriter::InsertionGuard guard(rewriter);
                Block *skipLoopBody = rewriter.createBlock(
                    &skipLoop.getRegion(), skipLoop.getRegion().begin(),
                    TypeRange({loopIndexType, count.getType()}),
                    {binder.getLoc(), binder.getLoc()});
                Value skipCount = skipLoopBody->getArgument(0);
                Value skipCountPlusOne = Torch::AtenAddIntOp::create(
                    rewriter, binder.getLoc(), skipCount, one);
                count = skipLoopBody->getArgument(1);

                // max_start_index =
                // inputSizes.back() - ((ngram_length - 1) * (skip_count + 1));
                // the index one higher than the last possible start index
                // without the input ngram going out of bounds
                Value seqLen = Torch::ConstantIntOp::create(
                    rewriter, binder.getLoc(), intType,
                    rewriter.getI64IntegerAttr(inputSizes.back()));
                Value ngramLengthMinusOne = Torch::AtenSubIntOp::create(
                    rewriter, binder.getLoc(), ngramLength, one);
                Value ngramSkipLength = Torch::AtenMulIntOp::create(
                    rewriter, binder.getLoc(), ngramLengthMinusOne,
                    skipCountPlusOne);
                Value maxStartIndex = Torch::AtenSubIntOp::create(
                    rewriter, binder.getLoc(), seqLen, ngramSkipLength);
                // This loop will extract each n-gram with the given skip_count
                // from the input sequence from start input index, and increment
                // the count if the n-gram matches the one gotten from the
                // pool_int64s
                auto countLoop = Torch::PrimLoopOp::create(
                    rewriter, binder.getLoc(), TypeRange({count.getType()}),
                    maxStartIndex, loopConditionTrue, ValueRange({count}));
                {
                  PatternRewriter::InsertionGuard guard(rewriter);
                  Block *countLoopBody = rewriter.createBlock(
                      &countLoop.getRegion(), countLoop.getRegion().begin(),
                      TypeRange({loopIndexType, count.getType()}),
                      {binder.getLoc(), binder.getLoc()});

                  Value startInputIdx = countLoopBody->getArgument(0);
                  count = countLoopBody->getArgument(1);

                  // extract input ngram and compare to pool ngram
                  Torch::BaseTensorType inputSequenceType =
                      cast<Torch::BaseTensorType>(inputSequence.getType());
                  SmallVector<int64_t> selectSizes;
                  selectSizes.push_back(1);
                  Type selectResultType =
                      inputSequenceType.getWithSizesAndDtype(
                          llvm::ArrayRef(selectSizes),
                          inputSequenceType.getOptionalDtype());
                  Value foundNgram = Torch::ConstantIntOp::create(
                      rewriter, binder.getLoc(), rewriter.getI64IntegerAttr(1));
                  for (int i = 0; i < ngram_length; i++) {
                    Value selectIndex = Torch::ConstantIntOp::create(
                        rewriter, binder.getLoc(),
                        rewriter.getType<Torch::IntType>(),
                        rewriter.getIntegerAttr(rewriter.getIntegerType(64),
                                                i));
                    selectIndex = Torch::AtenMulIntOp::create(
                        rewriter, binder.getLoc(), selectIndex,
                        skipCountPlusOne);
                    selectIndex = Torch::AtenAddIntOp::create(
                        rewriter, binder.getLoc(), selectIndex, startInputIdx);
                    Value inputExtract = Torch::AtenSelectIntOp::create(
                        rewriter, binder.getLoc(), selectResultType,
                        inputSequence, zero, selectIndex);
                    Value inputNgram_i = Torch::AtenItemOp::create(
                        rewriter, binder.getLoc(),
                        rewriter.getType<Torch::IntType>(), inputExtract);

                    Value poolNgram_i = Torch::ConstantIntOp::create(
                        rewriter, binder.getLoc(),
                        rewriter.getI64IntegerAttr(pool_int64s[start + i]));
                    Value isEqual = Torch::AtenEqIntOp::create(
                        rewriter, binder.getLoc(), inputNgram_i, poolNgram_i);
                    isEqual = Torch::AtenIntBoolOp::create(
                        rewriter, binder.getLoc(), isEqual);
                    foundNgram = Torch::AtenMulIntOp::create(
                        rewriter, binder.getLoc(), isEqual, foundNgram);
                  }

                  count = Torch::AtenAddIntOp::create(rewriter, binder.getLoc(),
                                                      count, foundNgram);
                  Torch::PrimLoopConditionOp::create(rewriter, binder.getLoc(),
                                                     loopConditionTrue,
                                                     ValueRange({count}));
                }
                count = countLoop.getResult(0);
                Torch::PrimLoopConditionOp::create(rewriter, binder.getLoc(),
                                                   loopConditionTrue,
                                                   ValueRange({count}));
              }
              count = skipLoop.getResult(0);
              Value countFloat = Torch::AtenFloatScalarOp::create(
                  rewriter, binder.getLoc(), count);
              if (mode == "IDF" || mode == "TFIDF") {
                // both IDF and TFIDF modes use weights
                float weight = weights[ngram_i];
                Value constWeight = Torch::ConstantFloatOp::create(
                    rewriter, binder.getLoc(),
                    rewriter.getF64FloatAttr(weight));

                // TFIDF
                Value multiplier = countFloat;
                if (mode == "IDF") {
                  // All the counts larger than 1 would be truncated to 1
                  // and the i-th element in weights would be used to scale
                  // (by multiplication) the count of the i-th n-gram in pool.

                  Value intCount = Torch::AtenIntScalarOp::create(
                      rewriter, binder.getLoc(), count);
                  // compare intCount > 0
                  Value gtZeroCount = Torch::AtenGtIntOp::create(
                      rewriter, binder.getLoc(), intCount, zero);
                  gtZeroCount = Torch::AtenIntBoolOp::create(
                      rewriter, binder.getLoc(), gtZeroCount);
                  Value gtZeroCountFloat = Torch::AtenFloatScalarOp::create(
                      rewriter, binder.getLoc(), gtZeroCount);
                  multiplier = gtZeroCountFloat;
                }
                countFloat = Torch::AtenMulFloatOp::create(
                    rewriter, binder.getLoc(), multiplier, constWeight);
              }
              Value dataList = Torch::PrimListConstructOp::create(
                  rewriter, binder.getLoc(),
                  rewriter.getType<Torch::ListType>(
                      rewriter.getType<Torch::FloatType>()),
                  SmallVector<Value>{countFloat});
              Value cstDtype = Torch::ConstantIntOp::create(
                  rewriter, binder.getLoc(),
                  rewriter.getI64IntegerAttr(
                      (int)torch_upstream::ScalarType::Float));
              SmallVector<int64_t> countShape{1};
              auto countType = rewriter.getType<Torch::ValueTensorType>(
                  countShape, resultType.getOptionalDtype());
              Value countTensor = Torch::AtenTensorOp::create(
                  rewriter, binder.getLoc(), countType, dataList,
                  /*dtype=*/cstDtype,
                  /*layout=*/none, /*requires_grad=*/cstFalse);

              Value insertStart = Torch::ConstantIntOp::create(
                  rewriter, binder.getLoc(),
                  rewriter.getI64IntegerAttr(ngram_indexes[ngram_i]));
              Value insertEnd = Torch::AtenAddIntOp::create(
                  rewriter, binder.getLoc(), insertStart, one);
              outputForBatch = Torch::AtenSliceScatterOp::create(
                  rewriter, binder.getLoc(), outputForBatch.getType(),
                  outputForBatch, countTensor,
                  /*dim=*/zero, insertStart, insertEnd, /*step=*/one);
            } // start
          }
          if (is_2d) {
            Value batchPlusOne = Torch::AtenAddIntOp::create(
                rewriter, binder.getLoc(), batchValue, one);
            outputForBatch = Torch::AtenUnsqueezeOp::create(
                rewriter, binder.getLoc(),
                rewriter.getType<Torch::ValueTensorType>(
                    llvm::SmallVector<int64_t>{1, resultShape[1]},
                    resultType.getDtype()),
                outputForBatch, zero);
            output = Torch::AtenSliceScatterOp::create(
                rewriter, binder.getLoc(), resultType, output, outputForBatch,
                /*dim=*/zero, batchValue, batchPlusOne, /*step=*/one);
          } else {
            output = outputForBatch;
          }
          Torch::PrimLoopConditionOp::create(rewriter, binder.getLoc(),
                                             loopConditionTrue,
                                             ValueRange({output}));
        }
        output = batchLoop.getResult(0);
        rewriter.replaceOp(binder.op, output);
        return success();
      });
  patterns.onOp(
      "Scan", 11, [](OpBinder binder, ConversionPatternRewriter &rewriter) {
        Location loc = binder.getLoc();
        SmallVector<Value> operands;
        int64_t numScanInputs;
        if (binder.tensorOperandsList(operands) || operands.size() == 0 ||
            binder.s64IntegerAttr(numScanInputs, "num_scan_inputs")) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "Failed to get required inputs");
        }
        SmallVector<Type> resultTypes;
        if (binder.tensorResultTypes(resultTypes)) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "result type bind failure");
        }
        Region *loopBodyIn;
        if (binder.getRegionAtIndex(loopBodyIn, 0)) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "Failed getting LoopBody Region");
        }

        if (numScanInputs < 1 ||
            numScanInputs > static_cast<int64_t>(operands.size())) {
          return rewriter.notifyMatchFailure(
              binder.op, "num_scan_inputs must be in [1, #operands]");
        }
        int64_t numInits = operands.size() - numScanInputs;
        if (static_cast<int64_t>(resultTypes.size()) < numInits) {
          return rewriter.notifyMatchFailure(
              binder.op, "Expects a result for every state variable");
        }
        if (!loopBodyIn->hasOneBlock() ||
            !loopBodyIn->front().mightHaveTerminator()) {
          return rewriter.notifyMatchFailure(binder.op,
                                             "Expects a one-block Scan body");
        }
        Block &bodyBlock = loopBodyIn->front();
        Operation *bodyYield = bodyBlock.getTerminator();
        if (bodyBlock.getNumArguments() != operands.size() ||
            bodyYield->getNumOperands() != resultTypes.size() ||
            !llvm::all_of(bodyYield->getOperandTypes(),
                          llvm::IsaPred<Torch::ValueTensorType>)) {
          return rewriter.notifyMatchFailure(
              binder.op, "Body signature does not match the Scan op");
        }
        SmallVector<Value> initVals(operands.begin(),
                                    operands.begin() + numInits);
        SmallVector<Value> scanInputs(operands.begin() + numInits,
                                      operands.end());
        SmallVector<Type> scanOutTypes(resultTypes.begin() + numInits,
                                       resultTypes.end());
        FailureOr<ScanAxesAndDirections> scanAttrs =
            getScanAxesAndDirections(binder, scanInputs, scanOutTypes);
        if (failed(scanAttrs)) {
          return rewriter.notifyMatchFailure(
              binder.op,
              "Invalid scan axes or directions, or unbuildable scan output");
        }

        Value constZero = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(0));
        Value constOne = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(1));
        auto getIntConst = [&](int64_t v) -> Value {
          if (v == 0)
            return constZero;
          if (v == 1)
            return constOne;
          return Torch::ConstantIntOp::create(rewriter, loc,
                                              rewriter.getI64IntegerAttr(v));
        };
        // ONNX requires all scan inputs to have the same length on their scan
        // axes, so the first one sets the trip count.
        Value maxTripCount = Torch::AtenSizeIntOp::create(
            rewriter, loc, scanInputs[0], getIntConst(scanAttrs->inAxes[0]));
        // len - 1, needed only to index reversed scan inputs or outputs.
        Value lenMinusOne;
        if (llvm::is_contained(scanAttrs->inDirs, 1) ||
            llvm::is_contained(scanAttrs->outDirs, 1))
          lenMinusOne = Torch::AtenSubIntOp::create(rewriter, loc, maxTripCount,
                                                    constOne);
        for (Type type : scanOutTypes)
          initVals.push_back(createScanOutputInit(rewriter, loc, type,
                                                  maxTripCount, constZero));
        // Create torch.prim.Loop op.
        auto constBoolTrue = Torch::ConstantBoolOp::create(
            rewriter, binder.getLoc(), rewriter.getBoolAttr(true));
        auto primLoop = Torch::PrimLoopOp::create(
            rewriter, loc, resultTypes, maxTripCount, constBoolTrue, initVals);
        rewriter.cloneRegionBefore(*loopBodyIn, primLoop.getRegion(),
                                   primLoop.getRegion().begin());

        // Insert index var as torch.int argument in the loop body, as
        // the primLoopOp loopBody expects torch.int as first argument.
        primLoop.getRegion().insertArgument(
            0u, rewriter.getType<Torch::IntType>(), loc);
        auto loopInd = primLoop.getRegion().getArgument(0);

        // The block arguments of onnx.scan needs to be replaced with
        // slice of scan inputs.
        rewriter.setInsertionPointToStart(&primLoop.getRegion().front());
        for (unsigned i = 0; i < numScanInputs; i++) {
          auto loopBlockArg =
              primLoop.getRegion().getArgument(numInits + 1 + i);
          Value index = getScanIndex(rewriter, loc, loopInd, lenMinusOne,
                                     scanAttrs->inDirs[i] == 1);
          Value extract = Torch::AtenSelectIntOp::create(
              rewriter, loc, loopBlockArg.getType(), scanInputs[i],
              getIntConst(scanAttrs->inAxes[i]), index);
          loopBlockArg.replaceAllUsesWith(extract);
        }
        primLoop.getRegion().front().eraseArguments(numInits + 1,
                                                    /*count=*/numScanInputs);

        // Collect the output slices to form scan outputs and replace the
        // terminator.
        SmallVector<Location> locs(scanOutTypes.size(), loc);
        primLoop.getRegion().front().addArguments(scanOutTypes, locs);

        PatternRewriter::InsertionGuard guard(rewriter);
        Operation *terminator = primLoop.getRegion().front().getTerminator();
        auto terminatorOperands = terminator->getOperands();
        SmallVector<Value> resTerminatorOperands(
            terminatorOperands.begin(), terminatorOperands.begin() + numInits);
        SmallVector<Value> scanOutSlices(terminatorOperands.begin() + numInits,
                                         terminatorOperands.end());
        rewriter.setInsertionPoint(terminator);
        for (unsigned i = 0; i < scanOutSlices.size(); i++) {
          Value self = BlockArgument::Value(
              primLoop.getRegion().getArgument(numInits + 1 + i));
          Value outAxis = getIntConst(scanAttrs->outAxes[i]);
          FailureOr<Value> src = Torch::unsqueezeTensor(
              rewriter, binder.op, scanOutSlices[i], outAxis);
          if (failed(src))
            return failure();
          Value start = getScanIndex(rewriter, loc, loopInd, lenMinusOne,
                                     scanAttrs->outDirs[i] == 1);
          Value end =
              Torch::AtenAddIntOp::create(rewriter, loc, start, constOne);
          Value scanOut = Torch::AtenSliceScatterOp::create(
              rewriter, loc, scanOutTypes[i], self, src.value(), outAxis, start,
              end, constOne);
          resTerminatorOperands.push_back(scanOut);
        }

        Value terminatorCond = constBoolTrue;
        rewriter.replaceOpWithNewOp<Torch::PrimLoopConditionOp>(
            terminator, terminatorCond, resTerminatorOperands);
        rewriter.replaceOp(binder.op, primLoop);
        return success();
      });
}
