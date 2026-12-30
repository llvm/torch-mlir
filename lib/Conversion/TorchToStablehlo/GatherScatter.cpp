//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#include "torch-mlir/Conversion/TorchToStablehlo/TorchToStablehlo.h"

#include "PopulatePatterns.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "torch-mlir/Conversion/TorchToStablehlo/StablehloLegalizeUtils.h"
#include "torch-mlir/Conversion/Utils/Utils.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cmath>

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;
using namespace mlir::torch::torch_to_stablehlo;

namespace {
static Value createInitialValueForGatherScatterOp(Operation *op,
                                                  RankedTensorType constType,
                                                  PatternRewriter &rewriter) {
  if (!constType.hasStaticShape()) {
    return nullptr;
  }
  auto elementTy = constType.getElementType();
  if (isa<AtenEmbeddingBagPaddingIdxOp>(op)) {
    if (isa<mlir::FloatType>(elementTy)) {
      auto constAttr = DenseElementsAttr::get(
          constType, {APFloat::getZero(
                         cast<mlir::FloatType>(elementTy).getFloatSemantics(),
                         /*negative=*/false)});
      return stablehlo::ConstantOp::create(rewriter, op->getLoc(), constType,
                                           constAttr);
    } else if (isa<mlir::IntegerType>(elementTy) &&
               elementTy.getIntOrFloatBitWidth() != 8) {
      auto constAttr = DenseElementsAttr::get(
          constType, {APInt::getZero(elementTy.getIntOrFloatBitWidth())});
      return stablehlo::ConstantOp::create(rewriter, op->getLoc(), constType,
                                           constAttr);
    }
  }

  op->emitError("unimplemented lowering in "
                "createInitialValueForGatherScatterOp");
  return nullptr;
}

Value gatherTensorAlongSingleAxis(PatternRewriter &rewriter, Operation *op,
                                  Value input, Value indices, int64_t axis,
                                  size_t dimSizeIndexBits) {
  auto loc = op->getLoc();

  auto indicesRankTy = dyn_cast<RankedTensorType>(indices.getType());
  auto indicesShape = indicesRankTy.getShape();
  auto inputRankTy = dyn_cast<RankedTensorType>(input.getType());

  // Check if indices tensor is empty (has any dimension with size 0)
  bool isEmpty =
      llvm::any_of(indicesShape, [](int64_t dim) { return dim == 0; });

  if (isEmpty) {
    // Special case: StableHLO doesn't support gather operations on empty
    // tensors. Return an empty tensor with the correct output shape.
    auto inputShape = inputRankTy.getShape();
    SmallVector<int64_t, 4> outputShape(inputShape.begin(),
                                        inputShape.begin() + axis);
    outputShape.insert(outputShape.end(), indicesShape.begin(),
                       indicesShape.end());
    outputShape.insert(outputShape.end(), inputShape.begin() + axis + 1,
                       inputShape.end());

    auto outputTy =
        RankedTensorType::get(outputShape, inputRankTy.getElementType());
    auto emptyAttr = cast<DenseElementsAttr>(rewriter.getZeroAttr(outputTy));
    return stablehlo::ConstantOp::create(rewriter, loc, emptyAttr);
  }

  Type intType = rewriter.getIntegerType(dimSizeIndexBits);
  Value one = arith::ConstantOp::create(rewriter, loc,
                                        rewriter.getIntegerAttr(intType, 1));

  // sliceSizes
  auto inputRank = inputRankTy.getRank();
  SmallVector<Value, 4> sliceSizes;
  sliceSizes.reserve(inputRank);
  for (int64_t r = 0; r < inputRank; ++r) {
    if (r == axis) {
      sliceSizes.push_back(one);
    } else {
      sliceSizes.push_back(arith::IndexCastOp::create(
          rewriter, loc, intType,
          tensor::DimOp::create(rewriter, loc, input, r)));
    }
  }
  auto sliceSizesTensor =
      tensor::FromElementsOp::create(rewriter, loc, sliceSizes);

  // offsetDims
  SmallVector<int64_t, 4> offsetDims;
  offsetDims.reserve(inputRank);
  for (int64_t r = 0; r < axis; ++r) {
    offsetDims.push_back(r);
  }
  auto indicesRank = indicesRankTy.getRank();
  for (int64_t r = axis + 1; r < inputRank; ++r) {
    offsetDims.push_back(r + indicesRank - 1);
  }

  // collapsedSliceDims
  SmallVector<int64_t, 4> collapsedSliceDims(1, axis);
  // startIndexMap
  SmallVector<int64_t, 4> startIndexMap(1, axis);
  // indexVecDim
  int64_t indexVecDim = indicesRank;
  auto dimsAttr = stablehlo::GatherDimensionNumbersAttr::get(
      rewriter.getContext(),
      /*offsetDims=*/offsetDims,
      /*collapsedSliceDims=*/collapsedSliceDims,
      /*operandBatchingDims=*/{},
      /*startIndicesBatchingDims=*/{},
      /*startIndexMap=*/startIndexMap,
      /*indexVecDim=*/indexVecDim);

  // outputShape = input.shape[:axis] + indices.shape +
  //                input.shape[axis + 1:]
  auto inputShape = inputRankTy.getShape();
  SmallVector<int64_t, 4> outputShape(inputShape.begin(),
                                      inputShape.begin() + axis);
  outputShape.insert(outputShape.end(), indicesShape.begin(),
                     indicesShape.end());
  outputShape.insert(outputShape.end(), inputShape.begin() + axis + 1,
                     inputShape.end());

  // create output tensor type
  auto outputTy =
      RankedTensorType::get(outputShape, inputRankTy.getElementType());
  return stablehlo::DynamicGatherOp::create(rewriter, loc, outputTy, input,
                                            indices, sliceSizesTensor, dimsAttr)
      .getResult();
}

template <typename OpTy, typename OpAdaptor>
LogicalResult prepareArgumentsForSlicingOp(OpTy op, OpAdaptor adaptor,
                                           ConversionPatternRewriter &rewriter,
                                           SmallVector<Value> &resultShape,
                                           SmallVector<Value> &offsets,
                                           SmallVector<Value> &strides) {
  Location loc = op.getLoc();
  auto input = adaptor.getSelf();
  RankedTensorType inputType = cast<RankedTensorType>(input.getType());

  Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
  Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);

  int64_t dim;
  if (!matchPattern(op.getDim(), m_TorchConstantInt(&dim)))
    return op->emitError("unimplemented: dim is not constant");

  int64_t inputRank = inputType.getRank();
  dim = toPositiveDim(dim, inputRank);
  if (!isValidDim(dim, inputRank))
    return rewriter.notifyMatchFailure(op, "dim is statically invalid");

  SmallVector<Value> inputShape = getTensorSizes(rewriter, loc, input);
  Value dimSize = inputShape[dim];

  Value torchTypeStart = op.getStart();
  Value torchTypeEnd = op.getEnd();
  Value builtinTypeStart = adaptor.getStart();
  Value builtinTypeEnd = adaptor.getEnd();

  if (isa<OptionalType>(torchTypeStart.getType()) ||
      isa<OptionalType>(torchTypeEnd.getType()))
    return rewriter.notifyMatchFailure(op, "unimplemented optional type arg");

  int64_t step;
  if (!matchPattern(op.getStep(), m_TorchConstantInt(&step))) {
    if (!isa<Torch::NoneType>(op.getStep().getType()))
      return op->emitError("unimplemented: step is not constant");
    step = 1;
  }

  Value start = toPositiveValidDim(rewriter, loc, torchTypeStart,
                                   builtinTypeStart, zero, dimSize);
  Value end = toPositiveValidDim(rewriter, loc, torchTypeEnd, builtinTypeEnd,
                                 dimSize, dimSize);

  // end >= start ? end : start
  Value endSgeStart = arith::CmpIOp::create(
      rewriter, loc, arith::CmpIPredicate::sge, end, start);
  end = arith::SelectOp::create(rewriter, loc, endSgeStart, end, start);
  Value stepIndex = arith::ConstantIndexOp::create(rewriter, loc, step);

  // Slice logic: resultSize = floordiv(end - start + step - 1,  step)
  resultShape = getTensorSizes(rewriter, loc, input);
  Value len = arith::SubIOp::create(rewriter, loc, end, start);
  Value resultSize = arith::AddIOp::create(rewriter, loc, len, stepIndex);
  resultSize = arith::SubIOp::create(rewriter, loc, resultSize, one);
  resultSize =
      arith::FloorDivSIOp::create(rewriter, loc, resultSize, stepIndex);
  resultShape[dim] = resultSize;

  strides.resize(inputType.getRank(), one);
  offsets.resize(inputType.getRank(), zero);

  offsets[dim] = start;
  strides[dim] = arith::MulIOp::create(rewriter, loc, strides[dim], stepIndex);
  return success();
}
} // namespace

namespace {
// A helper function used to generate stablehlo's ScatterIndices or
// GatherIndices from torch's indices, usually appear in torch ops, like
// aten.index.Tensor or aten.input_put A usage example is as follow: Input: [[1,
// 2, 3],
//         [4, 5, 6],
//         [7, 8, 9]]
// Indices[0]: [[0, 0, 0],
//              [2, 2, 0]]
// Indices[1]: [[2],
//              [1]]
// Step 1: broadcast indices tensors
// Indices[0]: [[0, 0, 0],
//              [2, 2, 0]]
// Indices[1]: [[2, 2, 2],
//              [1, 1, 1]]
// Step 2: concat index tensors at a unsqueezed -1 dimension.
// Indices: [[[0, 2], [0, 2], [0, 2]],
//           [[2, 1], [2, 1], [0, 1]]]
FailureOr<Value> broadcastAndConcatIndices(Operation *op,
                                           ConversionPatternRewriter &rewriter,
                                           SmallVector<Value> indexTensors,
                                           size_t dimSizeIndexBits,
                                           int &maxIndexRank) {
  // Step 1: broadcast indices tensors
  bool allIndexStaticShape = true;

  // concat index tensor into to indices tensor for concat
  for (size_t i = 0; i < indexTensors.size(); i++) {
    auto indexTensor = indexTensors[i];
    auto indexTensorType = cast<RankedTensorType>(indexTensor.getType());
    for (int64_t size : makeShapeTorchCompatible(indexTensorType.getShape())) {
      if (size == kUnknownSize)
        allIndexStaticShape = false;
    }
    maxIndexRank = std::max(maxIndexRank, (int)indexTensorType.getRank());
  }

  auto bcastSizeInfo = hlo::getBroadcastResultShape(rewriter, op, indexTensors,
                                                    dimSizeIndexBits);
  if (failed(bcastSizeInfo)) {
    return failure();
  }
  Value bcastSizeTensor = (*bcastSizeInfo).first;
  auto indicesShape = (*bcastSizeInfo).second;
  SmallVector<int64_t> expandShape(indicesShape.begin(), indicesShape.end());
  SmallVector<int64_t> concatShape(indicesShape.begin(), indicesShape.end());
  expandShape.push_back(1);
  concatShape.push_back(indexTensors.size());

  SmallVector<Value> broadcastedIndices;
  Type indexElemTy = rewriter.getI64Type();
  RankedTensorType bcastIndexType =
      RankedTensorType::get(indicesShape, indexElemTy);
  for (auto indexTensor : indexTensors) {
    Value bcastVal;
    RankedTensorType reshapeType =
        RankedTensorType::get(expandShape, indexElemTy);
    if (allIndexStaticShape) {
      bcastVal = hlo::promoteAndBroadcast(rewriter, indexTensor, bcastIndexType,
                                          std::nullopt);
      bcastVal = stablehlo::ReshapeOp::create(rewriter, op->getLoc(),
                                              reshapeType, bcastVal);
    } else {
      bcastVal = hlo::promoteAndBroadcast(rewriter, indexTensor, bcastIndexType,
                                          bcastSizeTensor);
      auto bcastValShapeTensorVec =
          *hlo::getDimSizesOfTensor(rewriter, op, bcastVal, dimSizeIndexBits);
      bcastValShapeTensorVec.push_back(mlir::arith::ConstantOp::create(
          rewriter, op->getLoc(),
          rewriter.getIntegerAttr(rewriter.getIntegerType(dimSizeIndexBits),
                                  1)));
      Value bcastValShapeTensor =
          tensor::FromElementsOp::create(rewriter, op->getLoc(),
                                         bcastValShapeTensorVec)
              .getResult();
      bcastVal = stablehlo::DynamicReshapeOp::create(
          rewriter, op->getLoc(), reshapeType, bcastVal, bcastValShapeTensor);
    }
    broadcastedIndices.push_back(bcastVal);
  }

  // Step 2: concat index tensors at a unsqueezed -1 dimension.
  Value finalIndexTensor = broadcastedIndices[0];
  if (broadcastedIndices.size() > 1) {
    RankedTensorType concatTy = RankedTensorType::get(concatShape, indexElemTy);
    finalIndexTensor = stablehlo::ConcatenateOp::create(
        rewriter, op->getLoc(), concatTy, ValueRange(broadcastedIndices),
        concatShape.size() - 1);
  }
  return finalIndexTensor;
}
} // namespace

// Ref:
// https://pytorch.org/docs/stable/generated/torch.nn.functional.embedding.html
// padding_idx (int, optional)
//  – If specified, the entries at padding_idx do not contribute to the
//  gradient; therefore, the embedding vector at padding_idx is not updated
//  during training, i.e. it remains as a fixed “pad”.
// scale_grad_by_freq (boolean, optional)
//  – If given, this will scale gradients by the inverse of frequency of the
//  words in the mini-batch. Default False.
// sparse (bool, optional)
//  – If True, gradient w.r.t. weight matrix will be a sparse tensor.
template <>
LogicalResult ConvertAtenOp<AtenEmbeddingOp>::matchAndRewrite(
    AtenEmbeddingOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto weight = adaptor.getWeight();
  auto weightTy = cast<RankedTensorType>(weight.getType());
  if (!weightTy)
    return op.emitError("only ranked tensor types are supported");

  int64_t padding_idx;
  if (!matchPattern(op.getPaddingIdx(), m_TorchConstantInt(&padding_idx)))
    return rewriter.notifyMatchFailure(
        op, "only constant padding_idx is currently supported");

  bool scale_grad_by_freq;
  if (!matchPattern(op.getScaleGradByFreq(),
                    m_TorchConstantBool(&scale_grad_by_freq)))
    return rewriter.notifyMatchFailure(
        op, "only constant scale_grad_by_freq is currently supported");
  if (scale_grad_by_freq)
    return rewriter.notifyMatchFailure(
        op, "scale gradients is currently not supported");
  bool sparse;
  if (!matchPattern(op.getSparse(), m_TorchConstantBool(&sparse)))
    return rewriter.notifyMatchFailure(
        op, "only constant sparse is currently supported");
  if (sparse)
    return rewriter.notifyMatchFailure(
        op, "sparse gradients is currently not supported");

  Value output = gatherTensorAlongSingleAxis(
      rewriter, op, weight, adaptor.getIndices(), 0, options.dimSizeIndexBits);
  rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(
      op, getTypeConverter()->convertType(op.getType()), output);

  return success();
}

template <>
LogicalResult ConvertAtenOp<AtenEmbeddingBagPaddingIdxOp>::matchAndRewrite(
    AtenEmbeddingBagPaddingIdxOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op->getLoc();
  Value weight = adaptor.getWeight();
  Value indices = adaptor.getIndices();
  Value offsets = adaptor.getOffsets();

  auto weightTy = cast<RankedTensorType>(weight.getType());
  if (weightTy && weightTy.hasStaticShape() && weightTy.getRank() != 2)
    return rewriter.notifyMatchFailure(
        op, "weight must be rank 2 tensor with static shapes");

  auto indicesTy = cast<RankedTensorType>(indices.getType());
  if (indicesTy && indicesTy.hasStaticShape() && indicesTy.getRank() != 1)
    return rewriter.notifyMatchFailure(
        op, "indices must be a vector with static shapes");

  auto offsetsTy = cast<RankedTensorType>(offsets.getType());
  if (offsetsTy && offsetsTy.getRank() != 1 && offsetsTy.hasStaticShape() &&
      offsetsTy.getShape()[0] == 1)
    return rewriter.notifyMatchFailure(
        op, "offsets must be a vector with static shape equal to 1");

  if (!isa<Torch::NoneType>(op.getPaddingIdx().getType()))
    return rewriter.notifyMatchFailure(
        op, "Unimplemented: padding_idx should be none");

  if (!isa<Torch::NoneType>(op.getPerSampleWeights().getType()))
    return rewriter.notifyMatchFailure(
        op, "Unimplemented: per_sample_weights should be none");

  bool includeLastOffset;
  if (!matchPattern(op.getIncludeLastOffset(),
                    m_TorchConstantBool(&includeLastOffset))) {
    return rewriter.notifyMatchFailure(
        op, "include_last_offset is expected to be a constant boolean value.");
  }
  if (includeLastOffset)
    return rewriter.notifyMatchFailure(
        op, "include_last_offset is currently not supported");

  bool scaleGradByFreq;
  if (!matchPattern(op.getScaleGradByFreq(),
                    m_TorchConstantBool(&scaleGradByFreq)))
    return rewriter.notifyMatchFailure(
        op, "only constant scale_grad_by_freq is currently supported");
  if (scaleGradByFreq)
    return rewriter.notifyMatchFailure(
        op, "scale gradients is currently not supported");

  bool sparse;
  if (!matchPattern(op.getSparse(), m_TorchConstantBool(&sparse)))
    return rewriter.notifyMatchFailure(
        op, "only constant sparse is currently supported");
  if (sparse)
    return rewriter.notifyMatchFailure(
        op, "sparse gradients is currently not supported");

  int64_t modeInt;
  if (!matchPattern(op.getMode(), m_TorchConstantInt(&modeInt))) {
    return rewriter.notifyMatchFailure(
        op, "mode is expected to be a constant integer value.");
  }
  if (modeInt != torch_upstream::EmbeddingBagMode::MODE_SUM) {
    return rewriter.notifyMatchFailure(op,
                                       "Unimplemented: Mean and Max mode are "
                                       "not supported yet for EmbeddingBag.");
  }

  const auto &options =
      ConvertAtenOp<AtenEmbeddingBagPaddingIdxOp>::getOptions();
  auto weightDimSizes =
      *hlo::getDimSizesOfTensor(rewriter, op, weight, options.dimSizeIndexBits);
  auto indicesDimSizes = *hlo::getDimSizesOfTensor(rewriter, op, indices,
                                                   options.dimSizeIndexBits);
  auto offsetsDimSizes = *hlo::getDimSizesOfTensor(rewriter, op, offsets,
                                                   options.dimSizeIndexBits);

  Value gatherOutput = gatherTensorAlongSingleAxis(
      rewriter, op, weight, indices, 0, options.dimSizeIndexBits);

  Type elementTy = weightTy.getElementType();
  auto constType = RankedTensorType::get({}, elementTy);
  Value initValue =
      createInitialValueForGatherScatterOp(op, constType, rewriter);
  if (!initValue)
    return failure();

  auto stablehloReduceOp = stablehlo::ReduceOp::create(
      rewriter, op.getLoc(), gatherOutput, initValue,
      rewriter.getDenseI64ArrayAttr({0}), elementTy);

  Region &region = stablehloReduceOp.getBody();
  Block &block = region.emplaceBlock();
  auto blockArgumentTy = RankedTensorType::get({}, elementTy);

  block.addArgument(blockArgumentTy, op->getLoc());
  block.addArgument(blockArgumentTy, op->getLoc());

  auto *firstArgument = block.args_begin();
  auto secondArgument = block.args_rbegin();

  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&block);
    Value addResult =
        stablehlo::AddOp::create(rewriter, op->getLoc(), blockArgumentTy,
                                 *firstArgument, *secondArgument);
    stablehlo::ReturnOp::create(rewriter, op->getLoc(), addResult);
  }

  auto outShapeInfo = hlo::getDimIndexOfTensor(rewriter, op, weight);
  if (failed(outShapeInfo)) {
    return rewriter.notifyMatchFailure(
        op, "failed to get dimension sizes of the input");
  }
  auto outShapeVec = *outShapeInfo;
  auto one = mlir::arith::ConstantOp::create(
      rewriter, op->getLoc(),
      rewriter.getIntegerAttr(rewriter.getIndexType(), 1));
  outShapeVec[0] = one;
  auto outShapeTensor =
      mlir::tensor::FromElementsOp::create(rewriter, op->getLoc(), outShapeVec);
  auto resultA = stablehlo::DynamicReshapeOp::create(
      rewriter, loc, getTypeConverter()->convertType(op.getType(0)),
      stablehloReduceOp.getResult(0), outShapeTensor);

  RankedTensorType resultType = cast<RankedTensorType>(
      getTypeConverter()->convertType(op->getResult(1).getType()));
  Value resultB =
      createInitialValueForGatherScatterOp(op, resultType, rewriter);
  if (!resultB)
    return failure();

  resultType = cast<RankedTensorType>(
      getTypeConverter()->convertType(op->getResult(2).getType()));
  Value resultC =
      createInitialValueForGatherScatterOp(op, resultType, rewriter);
  if (!resultC)
    return failure();

  resultType = cast<RankedTensorType>(
      getTypeConverter()->convertType(op->getResult(3).getType()));
  Value resultD =
      createInitialValueForGatherScatterOp(op, resultType, rewriter);
  if (!resultD)
    return failure();

  rewriter.replaceOp(op, {resultA, resultB, resultC, resultD});
  return success();
}

template <>
LogicalResult ConvertAtenOp<AtenIndexSelectOp>::matchAndRewrite(
    AtenIndexSelectOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto self = adaptor.getSelf();
  auto selfTy = cast<RankedTensorType>(self.getType());
  if (!selfTy)
    return op.emitError("only ranked tensor types are supported");
  int64_t dim;
  if (!matchPattern(op.getDim(), m_TorchConstantInt(&dim)))
    return rewriter.notifyMatchFailure(
        op, "only constant dim is currently supported");
  int64_t inputRank = selfTy.getRank();
  dim = toPositiveDim(dim, inputRank);
  if (!isValidDim(dim, inputRank))
    return rewriter.notifyMatchFailure(op, "dim is statically invalid");

  Value output = gatherTensorAlongSingleAxis(
      rewriter, op, self, adaptor.getIndex(), dim, options.dimSizeIndexBits);

  rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(
      op, getTypeConverter()->convertType(op.getType()), output);

  return success();
}

// AtenGatherOp
template <>
LogicalResult ConvertAtenOp<AtenGatherOp>::matchAndRewrite(
    AtenGatherOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op->getLoc();
  Value input = adaptor.getSelf();
  Value index = adaptor.getIndex();
  auto inputType = cast<RankedTensorType>(input.getType());
  auto indexType = cast<RankedTensorType>(index.getType());
  auto indexElemType = indexType.getElementType();

  if (indexType.getRank() != inputType.getRank()) {
    return op.emitError("`index` and `input` param should have the same rank");
  }
  int64_t dim;
  if (!matchPattern(op.getDim(), m_TorchConstantInt(&dim))) {
    return rewriter.notifyMatchFailure(
        op, "only constant int `dim` param supported");
  }
  dim = toPositiveDim(dim, inputType.getRank());
  if (!isValidDim(dim, inputType.getRank())) {
    return rewriter.notifyMatchFailure(op, "invalid `dim` param detected");
  }

  bool sparseGrad = false;
  if (!matchPattern(op.getSparseGrad(), m_TorchConstantBool(&sparseGrad))) {
    return rewriter.notifyMatchFailure(
        op, "only constant boolean `sparse_grad` param supported");
  }

  auto indexShapeInfo = hlo::getDimIndexOfTensor(rewriter, op, index);
  if (failed(indexShapeInfo)) {
    return rewriter.notifyMatchFailure(
        op, "failed to get dim sizes of `index` param");
  }
  auto one = arith::ConstantOp::create(
      rewriter, loc, rewriter.getIntegerAttr(rewriter.getIndexType(), 1));
  auto toConcatIndexShapeValueVec = *indexShapeInfo;
  toConcatIndexShapeValueVec.push_back(one);
  auto toConcatIndexShape =
      tensor::FromElementsOp::create(rewriter, loc, toConcatIndexShapeValueVec);

  auto indexShape = indexType.getShape();
  SmallVector<int64_t> toConcatIndexShapeVec(indexShape.begin(),
                                             indexShape.end());
  toConcatIndexShapeVec.push_back(1);
  RankedTensorType toConcatIndexType =
      RankedTensorType::get(toConcatIndexShapeVec, indexElemType);

  SmallVector<Value> toConcat;
  for (int64_t i = 0; i < inputType.getRank(); ++i) {
    if (i == dim) {
      toConcat.push_back(stablehlo::DynamicReshapeOp::create(
          rewriter, loc, toConcatIndexType, index, toConcatIndexShape));
    } else {
      toConcat.push_back(stablehlo::DynamicIotaOp::create(
          rewriter, loc, toConcatIndexType, toConcatIndexShape,
          rewriter.getI64IntegerAttr(i)));
    }
  }
  auto gatherIndicies = stablehlo::ConcatenateOp::create(
      rewriter, loc, toConcat, static_cast<uint64_t>(inputType.getRank()));
  SmallVector<int64_t> sliceSizes(inputType.getRank(), 1);

  int64_t indexVecDim = inputType.getRank();
  SmallVector<int64_t> collapsedDims;
  SmallVector<int64_t> startIndexMap;
  for (int64_t i = 0; i < inputType.getRank(); ++i) {
    collapsedDims.push_back(i);
    startIndexMap.push_back(i);
  }

  auto dimsAttr = stablehlo::GatherDimensionNumbersAttr::get(
      rewriter.getContext(),
      /*offsetDims=*/{},
      /*collapsedSliceDims=*/collapsedDims,
      /*operandBatchingDims=*/{},
      /*startIndicesBatchingDims=*/{},
      /*startIndexMap=*/startIndexMap,
      /*indexVecDim=*/indexVecDim);

  rewriter.replaceOpWithNewOp<stablehlo::GatherOp>(
      op, input, gatherIndicies, dimsAttr,
      rewriter.getDenseI64ArrayAttr(sliceSizes));
  return success();
}

// AtenSliceScatterOp
template <>
LogicalResult ConvertAtenOp<AtenSliceScatterOp>::matchAndRewrite(
    AtenSliceScatterOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {

  if (failed(verifyLinalgCompatibleTypes(op, rewriter)))
    return failure();

  Location loc = op.getLoc();
  const TypeConverter *typeConverter = getTypeConverter();

  auto input = adaptor.getSelf();
  RankedTensorType inputType = cast<RankedTensorType>(input.getType());

  RankedTensorType resultType = cast<RankedTensorType>(
      typeConverter->convertType(op->getResult(0).getType()));

  int64_t dim;
  if (!matchPattern(op.getDim(), m_TorchConstantInt(&dim))) {
    return op->emitError("unimplemented: dim is not constant");
  }

  int64_t inputRank = inputType.getRank();
  dim = toPositiveDim(dim, inputRank);
  if (!isValidDim(dim, inputRank)) {
    return rewriter.notifyMatchFailure(op, "dim is statically invalid");
  }

  int64_t step;
  if (!matchPattern(op.getStep(), m_TorchConstantInt(&step)))
    return op->emitError("unimplemented: step is not constant");
  if (step <= 0)
    return op->emitError("slice_scatter requires a positive step");

  Value src = adaptor.getSrc();
  auto srcType = cast<RankedTensorType>(src.getType());
  if (srcType.getRank() != inputRank)
    return op->emitError(
        "slice_scatter requires self and src to have the same rank");

  int64_t dimSize = inputType.getDimSize(dim);
  int64_t start = 0, end = dimSize;
  if (!isa<Torch::NoneType>(op.getStart().getType()) &&
      !matchPattern(op.getStart(), m_TorchConstantInt(&start)))
    return op->emitError("unimplemented: start is not constant");
  if (!isa<Torch::NoneType>(op.getEnd().getType()) &&
      !matchPattern(op.getEnd(), m_TorchConstantInt(&end)))
    return op->emitError("unimplemented: end is not constant");

  // The source must have exactly the shape of the slice. Use its extent
  // instead of enumerating up to end, which may be INT64_MAX for x[start:].
  int64_t count = srcType.getDimSize(dim);
  if (!ShapedType::isDynamic(dimSize)) {
    auto normalize = [dimSize](int64_t index) {
      return std::clamp<int64_t>(index < 0 ? dimSize + index : index, 0,
                                 dimSize);
    };
    start = normalize(start);
    end = normalize(end);
    int64_t expected =
        llvm::divideCeil(std::max<int64_t>(end - start, 0), step);
    if (!ShapedType::isDynamic(count) && count != expected)
      return op->emitError(
          "slice_scatter source size does not match slice length");
    count = expected;
  }
  if (count == 0) {
    rewriter.replaceOp(op, input);
    return success();
  }

  Value offset;
  if (start < 0) {
    Value size = tensor::DimOp::create(rewriter, loc, input, dim);
    Value startIndex = toPositiveValidDim(
        rewriter, loc, op.getStart(), adaptor.getStart(),
        arith::ConstantIndexOp::create(rewriter, loc, 0), size);
    offset = tensor::FromElementsOp::create(
        rewriter, loc, RankedTensorType::get({}, rewriter.getI64Type()),
        ValueRange{castIndexToInt64(rewriter, loc, startIndex)});
  } else {
    offset = hlo::getConstTensor<int64_t>(rewriter, op, {start}, {}).value();
  }

  // A single update is contiguous regardless of the stride.
  if (step == 1 || count == 1) {
    Value zero = hlo::getConstTensor<int64_t>(rewriter, op, {0}, {}).value();
    SmallVector<Value> starts(inputRank, zero);
    starts[dim] = offset;
    rewriter.replaceOpWithNewOp<stablehlo::DynamicUpdateSliceOp>(
        op, resultType, input, src, starts);
    return success();
  }

  // Generate strided indices as start + step * iota without a host-side loop.
  auto indicesType = RankedTensorType::get({count, 1}, rewriter.getI64Type());
  Value indices;
  if (ShapedType::isDynamic(count)) {
    Value length = tensor::DimOp::create(rewriter, loc, src, dim);
    Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value shape =
        tensor::FromElementsOp::create(rewriter, loc, ValueRange{length, one});
    indices = stablehlo::DynamicIotaOp::create(
        rewriter, loc, indicesType, shape, rewriter.getI64IntegerAttr(0));
  } else {
    indices = stablehlo::IotaOp::create(rewriter, loc, indicesType,
                                        rewriter.getI64IntegerAttr(0));
  }
  Value stride = hlo::getConstantLike(rewriter, loc, step, indices);
  Value scaled = stablehlo::MulOp::create(rewriter, loc, indices, stride);
  Value scatterIndices = chlo::BroadcastAddOp::create(
      rewriter, loc, indicesType, scaled, offset, DenseI64ArrayAttr{});

  SmallVector<int64_t> updateWindowDims;
  for (int64_t i = 0; i < inputType.getRank(); ++i) {
    if (i == dim) {
      continue;
    }
    updateWindowDims.push_back(i);
  }

  auto scatterArgs = stablehlo::ScatterDimensionNumbersAttr::get(
      rewriter.getContext(),
      /*updateWindowDims=*/updateWindowDims,
      /*insertedWindowDims=*/{dim},
      /*inputBatchingDims=*/{},
      /*scatterIndicesBatchingDims=*/{},
      /*scatterDimsToOperandDim=*/{dim},
      /*indexVectorDim=*/1);

  auto scatterOp = stablehlo::ScatterOp::create(rewriter, loc, resultType,
                                                input, scatterIndices, src,
                                                scatterArgs, false, false);

  Block &block = scatterOp.getUpdateComputation().emplaceBlock();
  auto blockArgumentType =
      RankedTensorType::get({}, inputType.getElementType());
  block.addArgument(blockArgumentType, loc);
  block.addArgument(blockArgumentType, loc);

  auto *lhs = block.args_begin();
  auto *rhs = std::next(lhs);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&block);
    stablehlo::ReturnOp::create(rewriter, loc, *rhs);
  }

  rewriter.replaceOp(op, scatterOp.getResults());

  return success();
}

template <typename AtenOpT, int reduceType>
class ConvertAtenScatterOp : public ConvertAtenOp<AtenOpT> {
public:
  using ConvertAtenOp<AtenOpT>::ConvertAtenOp;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult
  matchAndRewrite(AtenOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    Value input = adaptor.getSelf();
    Value index = adaptor.getIndex();
    Value src = adaptor.getSrc();
    auto inputType = cast<RankedTensorType>(input.getType());
    auto indexType = cast<RankedTensorType>(index.getType());
    auto srcType = cast<RankedTensorType>(src.getType());
    auto indexElemType = indexType.getElementType();

    if (indexType.getRank() != inputType.getRank() ||
        inputType.getRank() != srcType.getRank()) {
      return op.emitError(
          "`index`, `input` and `src` param should have the same rank");
    }
    int64_t dim;
    if (!matchPattern(op.getDim(), m_TorchConstantInt(&dim))) {
      return rewriter.notifyMatchFailure(
          op, "only constant int `dim` param supported");
    }
    dim = toPositiveDim(dim, inputType.getRank());
    if (!isValidDim(dim, inputType.getRank())) {
      return rewriter.notifyMatchFailure(op, "invalid `dim` param detected");
    }

    auto indexShapeInfo = hlo::getDimIndexOfTensor(rewriter, op, index);
    if (failed(indexShapeInfo)) {
      return rewriter.notifyMatchFailure(
          op, "failed to get dim sizes of `index` param");
    }

    // slice src tensor to have the same shape bound of index tensor in the
    // leading dimensions. PyTorch has guaranteed that src tensor size will not
    // be smaller than that of index tensor. REF:
    // https://pytorch.org/docs/stable/generated/torch.Tensor.scatter_.html#torch.Tensor.scatter_
    auto zero = arith::ConstantOp::create(
        rewriter, loc, rewriter.getIntegerAttr(rewriter.getIndexType(), 0));
    auto one = arith::ConstantOp::create(
        rewriter, loc, rewriter.getIntegerAttr(rewriter.getIndexType(), 1));
    SmallVector<Value> sliceIndicies(srcType.getRank(), zero);
    SmallVector<Value> sliceStrides(srcType.getRank(), one);

    auto sliceIndiciesValue =
        tensor::FromElementsOp::create(rewriter, loc, sliceIndicies);
    auto sliceStridesValue =
        tensor::FromElementsOp::create(rewriter, loc, sliceStrides);
    auto sliceLimitIndiciesValue =
        tensor::FromElementsOp::create(rewriter, loc, *indexShapeInfo);

    auto newSrcType =
        RankedTensorType::get(indexType.getShape(), srcType.getElementType());
    src = stablehlo::RealDynamicSliceOp::create(
        rewriter, loc, newSrcType, src, sliceIndiciesValue,
        sliceLimitIndiciesValue, sliceStridesValue);

    // generate scatter indicies for stablehlo::Scatter op.
    auto toConcatIndexShapeValueVec = *indexShapeInfo;
    toConcatIndexShapeValueVec.push_back(one);
    auto toConcatIndexShape = tensor::FromElementsOp::create(
        rewriter, loc, toConcatIndexShapeValueVec);

    auto indexShape = indexType.getShape();
    SmallVector<int64_t> toConcatIndexShapeVec(indexShape.begin(),
                                               indexShape.end());
    toConcatIndexShapeVec.push_back(1);
    RankedTensorType toConcatIndexType =
        RankedTensorType::get(toConcatIndexShapeVec, indexElemType);

    SmallVector<Value> toConcat;
    for (int64_t i = 0; i < inputType.getRank(); ++i) {
      if (i == dim) {
        toConcat.push_back(stablehlo::DynamicReshapeOp::create(
            rewriter, loc, toConcatIndexType, index, toConcatIndexShape));
      } else {
        toConcat.push_back(stablehlo::DynamicIotaOp::create(
            rewriter, loc, toConcatIndexType, toConcatIndexShape,
            rewriter.getI64IntegerAttr(i)));
      }
    }

    auto scatterIndicies = stablehlo::ConcatenateOp::create(
        rewriter, loc, toConcat, static_cast<uint64_t>(inputType.getRank()));
    SmallVector<int64_t> sliceSizes(inputType.getRank(), 1);

    // generate ScatterDimensionNumbers for stablehlo::Scatter op.
    int64_t indexVecDim = inputType.getRank();
    SmallVector<int64_t> scatterDimOperandDimMap;
    SmallVector<int64_t> insertedWindowDims;
    for (int64_t i = 0; i < inputType.getRank(); ++i) {
      scatterDimOperandDimMap.push_back(i);
      insertedWindowDims.push_back(i);
    }
    auto scatterDimensionNumbers = stablehlo::ScatterDimensionNumbersAttr::get(
        rewriter.getContext(),
        /*updateWindowDims=*/{},
        /*insertedWindowDims=*/insertedWindowDims,
        /*inputBatchingDims=*/{},
        /*scatterIndicesBatchingDims=*/{},
        /*scatterDimsToOperandDim=*/scatterDimOperandDimMap,
        /*indexVectorDim=*/indexVecDim);

    auto stablehloScatterOp = stablehlo::ScatterOp::create(
        rewriter, loc, inputType, input, scatterIndicies, src,
        scatterDimensionNumbers, false, false);

    // config update computation function: just return the element from src.
    Block &block = stablehloScatterOp.getUpdateComputation().emplaceBlock();
    // add block arguments
    auto blockArgumentType =
        RankedTensorType::get({}, inputType.getElementType());
    block.addArgument(blockArgumentType, loc);
    block.addArgument(blockArgumentType, loc);

    auto *lhsArg = block.args_begin();
    auto *rhsArg = std::next(lhsArg);

    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&block);
      if (reduceType == 0) {
        stablehlo::ReturnOp::create(rewriter, loc, *rhsArg);
      } else if (reduceType == 1) {
        Value res = stablehlo::AddOp::create(rewriter, loc, blockArgumentType,
                                             *lhsArg, *rhsArg);
        stablehlo::ReturnOp::create(rewriter, loc, res);
      }
    }

    rewriter.replaceOp(op, stablehloScatterOp.getResults());
    return success();
  }
};

// AtenIndexTensorOp
// Convert to StableHlo::GatherOp.
template <>
LogicalResult ConvertAtenOp<AtenIndexTensorHackedTwinOp>::matchAndRewrite(
    AtenIndexTensorHackedTwinOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op->getLoc();
  Value input = adaptor.getSelf();
  auto inputTensorType = cast<RankedTensorType>(input.getType());
  auto outType =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  Value indexList = op.getIndices();
  SmallVector<Value> indicesTorchType;
  if (!getListConstructElements(indexList, indicesTorchType))
    return op.emitError(
        "unimplemented: the tensor list is not from list construct");

  auto indexTensors = getTypeConvertedValues(rewriter, loc, getTypeConverter(),
                                             indicesTorchType);

  int maxIndexRank = -1;
  auto gatherIndicesInfo = broadcastAndConcatIndices(
      op, rewriter, indexTensors, options.dimSizeIndexBits, maxIndexRank);
  if (failed(gatherIndicesInfo)) {
    return rewriter.notifyMatchFailure(
        op, "failed to generate broadcasted indices");
  }
  auto gatherIndices = *gatherIndicesInfo;

  int64_t numIndicesDim = indexTensors.size();
  int64_t indexVecDim = maxIndexRank;

  SmallVector<int64_t> offsetDims;
  SmallVector<int64_t> collapsedDims;
  SmallVector<int64_t> startIndexMap;
  for (int64_t i = 0; i < numIndicesDim; ++i) {
    collapsedDims.push_back(i);
    startIndexMap.push_back(i);
  }
  for (int64_t i = numIndicesDim; i < inputTensorType.getRank(); i++) {
    offsetDims.push_back(i + maxIndexRank - numIndicesDim);
  }
  auto dimsAttr = stablehlo::GatherDimensionNumbersAttr::get(
      rewriter.getContext(),
      /*offsetDims=*/offsetDims,
      /*collapsedSliceDims=*/collapsedDims,
      /*operandBatchingDims=*/{},
      /*startIndicesBatchingDims=*/{},
      /*startIndexMap=*/startIndexMap,
      /*indexVecDim=*/indexVecDim);

  SmallVector<int64_t> sliceSizes;
  auto inputShape = makeShapeTorchCompatible(inputTensorType.getShape());
  for (int64_t i = 0; i < inputTensorType.getRank(); ++i) {
    if (i < numIndicesDim) {
      sliceSizes.push_back(1);
    } else {
      sliceSizes.push_back(inputShape[i]);
    }
  }

  rewriter.replaceOpWithNewOp<stablehlo::GatherOp>(
      op, outType, input, gatherIndices, dimsAttr,
      rewriter.getDenseI64ArrayAttr(sliceSizes));
  return success();
}

// AtenIndexPutHackedTwinOP
// Convert to stablehlo::ScatterOp
template <>
LogicalResult ConvertAtenOp<AtenIndexPutHackedTwinOp>::matchAndRewrite(
    AtenIndexPutHackedTwinOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op->getLoc();
  Value input = adaptor.getSelf();
  Value values = adaptor.getValues();
  auto outType =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  auto inputType = cast<RankedTensorType>(input.getType());
  auto inputShape = inputType.getShape();
  auto inputRank = inputType.getRank();
  auto valuesType = cast<RankedTensorType>(values.getType());
  int64_t valueRank = valuesType.getRank();
  auto valuesShape = valuesType.getShape();
  bool accumulate;
  if (!matchPattern(op.getAccumulate(), m_TorchConstantBool(&accumulate))) {
    return rewriter.notifyMatchFailure(op,
                                       "accumulate should be a constant bool");
  }
  Value indexList = op.getIndices();
  SmallVector<Value> indicesTorchType;
  if (!getListConstructElements(indexList, indicesTorchType))
    return op.emitError(
        "unimplemented: the tensor list is not from list construct");
  int64_t indexCnt = indicesTorchType.size();

  auto indexTensors = getTypeConvertedValues(rewriter, loc, getTypeConverter(),
                                             indicesTorchType);

  int maxIndexRank = -1;
  auto scatterIndicesInfo = broadcastAndConcatIndices(
      op, rewriter, indexTensors, options.dimSizeIndexBits, maxIndexRank);
  if (failed(scatterIndicesInfo)) {
    return rewriter.notifyMatchFailure(
        op, "failed to generate broadcasted indices");
  }
  auto scatterIndices = *scatterIndicesInfo;

  // broadcast `values` tensor to match expectedValuesShape.
  SmallVector<int64_t> scatterIndicesDims;
  for (int64_t i = 0; i < maxIndexRank; ++i) {
    scatterIndicesDims.push_back(i);
  }
  auto expectedValuesShapeTensorInfo =
      hlo::getDimSizesOfTensor(rewriter, op, scatterIndices, scatterIndicesDims,
                               options.dimSizeIndexBits);
  if (failed(expectedValuesShapeTensorInfo)) {
    return rewriter.notifyMatchFailure(
        op, "failed to get shape of broadcasted indices");
  }
  auto expectedValuesShapeTensors = *expectedValuesShapeTensorInfo;
  SmallVector<int64_t> trailingInputDims;
  for (int64_t i = indexCnt; i < inputRank; ++i) {
    trailingInputDims.push_back(i);
  }
  auto trailingInputShapeTensorInfo = hlo::getDimSizesOfTensor(
      rewriter, op, input, trailingInputDims, options.dimSizeIndexBits);
  if (failed(trailingInputShapeTensorInfo)) {
    return rewriter.notifyMatchFailure(op, "failed to get shape of input");
  }
  expectedValuesShapeTensors.append((*trailingInputShapeTensorInfo).begin(),
                                    (*trailingInputShapeTensorInfo).end());

  llvm::ArrayRef<int64_t> scatterIndicesShape =
      (cast<RankedTensorType>(scatterIndices.getType())).getShape();
  SmallVector<int64_t> expectedValuesShape(
      scatterIndicesShape.begin(), scatterIndicesShape.begin() + maxIndexRank);
  for (int64_t i = indexCnt; i < inputRank; i++) {
    expectedValuesShape.push_back(inputShape[i]);
  }

  valuesType =
      RankedTensorType::get(expectedValuesShape, valuesType.getElementType());
  values = hlo::promoteAndBroadcast(
      rewriter, values, valuesType,
      tensor::FromElementsOp::create(rewriter, op->getLoc(),
                                     expectedValuesShapeTensors)
          .getResult());
  valueRank = valuesType.getRank();
  valuesShape = valuesType.getShape();

  // create stablehlo::ScatterOp
  int64_t indexVecDim = maxIndexRank;
  SmallVector<int64_t> scatterDimOperandDimMap;
  SmallVector<int64_t> insertedWindowDims;
  SmallVector<int64_t> updateWindowDims;
  for (int64_t i = 0; i < indexCnt; ++i) {
    scatterDimOperandDimMap.push_back(i);
    insertedWindowDims.push_back(i);
  }
  for (int64_t i = maxIndexRank; i < valueRank; ++i) {
    updateWindowDims.push_back(i);
  }
  auto scatterDimensionNumbers = stablehlo::ScatterDimensionNumbersAttr::get(
      rewriter.getContext(),
      /*updateWindowDims=*/updateWindowDims,
      /*insertedWindowDims=*/insertedWindowDims,
      /*inputBatchingDims=*/{},
      /*scatterIndicesBatchingDims=*/{},
      /*scatterDimsToOperandDim=*/scatterDimOperandDimMap,
      /*indexVectorDim=*/indexVecDim);

  auto stablehloScatterOp = stablehlo::ScatterOp::create(
      rewriter, loc, outType, input, scatterIndices, values,
      scatterDimensionNumbers, false, false);

  // configure update computation function.
  Block &block = stablehloScatterOp.getUpdateComputation().emplaceBlock();
  // add block arguments
  auto blockArgumentType =
      RankedTensorType::get({}, inputType.getElementType());
  block.addArgument(blockArgumentType, loc);
  block.addArgument(blockArgumentType, loc);

  auto *lhsArg = block.args_begin();
  auto *rhsArg = std::next(lhsArg);

  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&block);
    if (!accumulate) {
      stablehlo::ReturnOp::create(rewriter, loc, *rhsArg);
    } else {
      Value out = stablehlo::AddOp::create(rewriter, loc, blockArgumentType,
                                           *lhsArg, *rhsArg);
      stablehlo::ReturnOp::create(rewriter, loc, out);
    }
  }

  rewriter.replaceOp(op, stablehloScatterOp.getResults());
  return success();
}

// AtenGridSamplerOp
// See
// https://github.com/pytorch/pytorch/blob/ec58f1f74ebcec744d2ab90ad34abd09c1018e92/torch/_decomp/decompositions.py#L3923-L4086
namespace {
template <typename T>
static Value getConstantLike(OpBuilder &b, Location loc, T constant,
                             Value val) {
  Type ty = getElementTypeOrSelf(val.getType());
  auto getAttr = [&]() -> Attribute {
    if (isa<mlir::IntegerType>(ty))
      return b.getIntegerAttr(ty, constant);
    if (isa<mlir::FloatType>(ty))
      return b.getFloatAttr(ty, constant);
    if (auto complexTy = dyn_cast<mlir::ComplexType>(ty))
      return complex::NumberAttr::get(complexTy, constant, 0);
    llvm_unreachable("unhandled element type");
  };
  return mlir::chlo::ConstantLikeOp::create(b, loc, cast<TypedAttr>(getAttr()),
                                            val);
}

template <typename T>
static Value getConstTensor(ConversionPatternRewriter &rewriter, Operation *op,
                            ArrayRef<T> values, ArrayRef<int64_t> shape,
                            Type ty) {
  Location loc = op->getLoc();
  RankedTensorType valueType = RankedTensorType::get(shape, ty);
  auto valueAttr = DenseElementsAttr::get(valueType, values);
  return stablehlo::ConstantOp::create(rewriter, loc, valueType, valueAttr);
}

template <typename T>
static Value getConstScalarTensor(ConversionPatternRewriter &rewriter,
                                  Operation *op, T value, Type ty) {
  return getConstTensor(rewriter, op, ArrayRef<T>{value}, {}, ty);
}

// Helper function to lower AtenGridSamplerOp.
static Value unnormalize(ConversionPatternRewriter &rewriter, Operation *op,
                         Value coords, int64_t size, Type elemTy,
                         bool alignCorners) {
  Location loc = op->getLoc();
  APFloat pointFive(cast<mlir::FloatType>(elemTy).getFloatSemantics(), "0.5");
  APFloat sizeFloat =
      APFloat(cast<mlir::FloatType>(elemTy).getFloatSemantics(), size);
  APFloat one = APFloat(cast<mlir::FloatType>(elemTy).getFloatSemantics(), 1);
  APFloat zero = APFloat(cast<mlir::FloatType>(elemTy).getFloatSemantics(), 0);

  // double mul = alignCorners ? (size * 0.5 - 0.5) : (size * 0.5);
  // double ofs = size * 0.5 - 0.5;
  APFloat mul =
      alignCorners ? sizeFloat * pointFive - pointFive : sizeFloat * pointFive;
  APFloat ofs = sizeFloat * pointFive - pointFive;
  Value constMul = getConstScalarTensor(rewriter, op, mul, elemTy);
  Value constOfs = getConstScalarTensor(rewriter, op, ofs, elemTy);

  // use chlo::BroadcastMulOp to multiply constMul with coords.
  DenseI64ArrayAttr bcastDimensions;
  Value mulResult = chlo::BroadcastMulOp::create(rewriter, loc, coords,
                                                 constMul, bcastDimensions);
  // use chlo::BroadcastAddOp to add constOfs to mulResult.
  Value result = chlo::BroadcastAddOp::create(rewriter, loc, mulResult,
                                              constOfs, bcastDimensions);
  return result;
}

static Value computeCoordinates(ConversionPatternRewriter &rewriter,
                                Operation *op, Value coords, int64_t size,
                                Type elemTy, int64_t padding_mode) {
  // TODO: add support for padding_mode 1 and 2.
  return coords;
}

static Value computeSourceIndex(ConversionPatternRewriter &rewriter,
                                Operation *op, Value coords, int64_t size,
                                Type elemTy, int64_t padding_mode,
                                bool alignCorners) {
  Value coordsUn =
      unnormalize(rewriter, op, coords, size, elemTy, alignCorners);
  return computeCoordinates(rewriter, op, coordsUn, size, elemTy, padding_mode);
}

// def in_bounds_cond(xs: Tensor, ys: Tensor) -> Tensor:
//     return torch.logical_and(
//         0 <= xs, torch.logical_and(xs < iW, torch.logical_and(0 <= ys, ys
//         < iH))
//     )
static Value inBoundsCond(ConversionPatternRewriter &rewriter, Operation *op,
                          Value xs, Value ys, int64_t ih, int64_t iw,
                          Type elemTy) {
  Location loc = op->getLoc();
  APFloat zeroFloat =
      APFloat(cast<mlir::FloatType>(elemTy).getFloatSemantics(), 0);
  Value zero = getConstScalarTensor(rewriter, op, zeroFloat, elemTy);
  APFloat iwFloat =
      APFloat(cast<mlir::FloatType>(elemTy).getFloatSemantics(), iw);
  APFloat ihFloat =
      APFloat(cast<mlir::FloatType>(elemTy).getFloatSemantics(), ih);

  Value iwFloatValue = getConstScalarTensor(rewriter, op, iwFloat, elemTy);
  Value ihFloatValue = getConstScalarTensor(rewriter, op, ihFloat, elemTy);

  chlo::ComparisonTypeAttr compareTypeAttr = chlo::ComparisonTypeAttr::get(
      rewriter.getContext(), chlo::ComparisonType::FLOAT);
  chlo::ComparisonDirectionAttr compareLTAttr =
      chlo::ComparisonDirectionAttr::get(rewriter.getContext(),
                                         chlo::ComparisonDirection::LT);
  chlo::ComparisonDirectionAttr compareGEAttr =
      chlo::ComparisonDirectionAttr::get(rewriter.getContext(),
                                         chlo::ComparisonDirection::GE);
  DenseI64ArrayAttr bcastDimensions;
  Value cond1 = chlo::BroadcastCompareOp::create(
      rewriter, loc, xs, zero, bcastDimensions, compareGEAttr, compareTypeAttr);
  Value cond2 = chlo::BroadcastCompareOp::create(
      rewriter, loc, xs, iwFloatValue, bcastDimensions, compareLTAttr,
      compareTypeAttr);
  Value cond3 = chlo::BroadcastCompareOp::create(
      rewriter, loc, ys, zero, bcastDimensions, compareGEAttr, compareTypeAttr);
  Value cond4 = chlo::BroadcastCompareOp::create(
      rewriter, loc, ys, ihFloatValue, bcastDimensions, compareLTAttr,
      compareTypeAttr);
  Value cond5 = chlo::BroadcastAndOp::create(rewriter, loc, cond1, cond2,
                                             bcastDimensions);
  Value cond6 = chlo::BroadcastAndOp::create(rewriter, loc, cond3, cond4,
                                             bcastDimensions);
  return chlo::BroadcastAndOp::create(rewriter, loc, cond5, cond6,
                                      bcastDimensions);
}
// def clip(xs: Tensor, ys: Tensor, ws: Tensor) -> TensorSequenceType:
//     cond = in_bounds_cond(xs, ys)
//     # To clip to inside valid coordinates, we map the coordinates
//     # to (x, y) = (0, 0) and also set the weight to 0
//     # We also change the shape of the tensor to the appropriate one for
//     # broadcasting with N_idx, C_idx for the purposes of advanced
//     indexing c = C if _expand_grid else 1
//     return tuple(
//         torch.where(cond, t, 0).view(N, c, oH, oW)
//         for t in (xs.to(dtype=torch.int64), ys.to(dtype=torch.int64), ws)
//     )
SmallVector<Value> clip(ConversionPatternRewriter &rewriter, Operation *op,
                        Value xs, Value ys, Value ws, int64_t N, int64_t oH,
                        int64_t oW, int64_t iH, int64_t iW, Type elemTy) {
  Location loc = op->getLoc();
  auto indexElemTy = rewriter.getI64Type();
  auto indexTy = RankedTensorType::get(mlir::ArrayRef<int64_t>{1}, indexElemTy);

  Value zeroIntValue = stablehlo::ConstantOp::create(
      rewriter, loc, indexTy,
      DenseIntElementsAttr::get(indexTy, ArrayRef<int64_t>{0}));

  APFloat zeroAPFloat =
      APFloat(cast<mlir::FloatType>(elemTy).getFloatSemantics(), 0);
  Value zeroFloatValue =
      getConstScalarTensor(rewriter, op, zeroAPFloat, elemTy);
  Value cond = inBoundsCond(rewriter, op, xs, ys, iH, iW, elemTy);
  Value xsInt = stablehlo::ConvertOp::create(rewriter, loc, xs, indexElemTy);
  Value ysInt = stablehlo::ConvertOp::create(rewriter, loc, ys, indexElemTy);

  Value selectXs = chlo::BroadcastSelectOp::create(
      rewriter, loc, ArrayRef<Value>{cond, xsInt, zeroIntValue});
  Value selectYs = chlo::BroadcastSelectOp::create(
      rewriter, loc, ArrayRef<Value>{cond, ysInt, zeroIntValue});
  Value selectWs = chlo::BroadcastSelectOp::create(
      rewriter, loc, ArrayRef<Value>{cond, ws, zeroFloatValue});

  SmallVector<int64_t> sizes = {N, 1, oH, oW};
  Value reshapedXs = stablehlo::ReshapeOp::create(
      rewriter, loc, RankedTensorType::get(sizes, indexElemTy), selectXs);
  Value reshapedYs = stablehlo::ReshapeOp::create(
      rewriter, loc, RankedTensorType::get(sizes, indexElemTy), selectYs);
  Value reshapedWs = stablehlo::ReshapeOp::create(
      rewriter, loc, RankedTensorType::get(sizes, elemTy), selectWs);
  return SmallVector<Value>{reshapedXs, reshapedYs, reshapedWs};
}

Value getSummand(ConversionPatternRewriter &rewriter, Operation *op,
                 Value input, Value ix, Value iy, Value w, int64_t N,
                 int64_t oH, int64_t oW, int64_t iH, int64_t iW, Value Nidx,
                 Value CIdx, RankedTensorType outType, Type elemTy,
                 size_t dimSizeIndexBits) {
  Location loc = op->getLoc();
  auto inputTensorType = cast<RankedTensorType>(input.getType());
  SmallVector<Value> clipValues =
      clip(rewriter, op, ix, iy, w, N, oH, oW, iH, iW, elemTy);
  Value idxX = clipValues[0];
  Value idxY = clipValues[1];
  Value idxW = clipValues[2];
  SmallVector<Value> indexTensors{Nidx, CIdx, idxY, idxX};

  int maxIndexRank = -1;
  auto gatherIndicesInfo =
      broadcastAndConcatIndices(input.getDefiningOp(), rewriter, indexTensors,
                                dimSizeIndexBits, maxIndexRank);
  auto gatherIndices = *gatherIndicesInfo;
  int64_t numIndicesDim = indexTensors.size();
  int64_t indexVecDim = maxIndexRank;

  SmallVector<int64_t> offsetDims;
  SmallVector<int64_t> collapsedDims;
  SmallVector<int64_t> startIndexMap;
  for (int64_t i = 0; i < numIndicesDim; ++i) {
    collapsedDims.push_back(i);
    startIndexMap.push_back(i);
  }
  for (int64_t i = numIndicesDim; i < inputTensorType.getRank(); i++) {
    offsetDims.push_back(i + maxIndexRank - numIndicesDim);
  }
  auto dimsAttr = stablehlo::GatherDimensionNumbersAttr::get(
      rewriter.getContext(),
      /*offsetDims=*/offsetDims,
      /*collapsedSliceDims=*/collapsedDims,
      /*operandBatchingDims=*/{},
      /*startIndicesBatchingDims=*/{},
      /*startIndexMap=*/startIndexMap,
      /*indexVecDim=*/indexVecDim);

  SmallVector<int64_t> sliceSizes;
  auto inputShape = makeShapeTorchCompatible(inputTensorType.getShape());
  for (int64_t i = 0; i < inputTensorType.getRank(); ++i) {
    if (i < numIndicesDim) {
      sliceSizes.push_back(1);
    } else {
      sliceSizes.push_back(inputShape[i]);
    }
  }

  Value gather =
      stablehlo::GatherOp::create(rewriter, loc, input, gatherIndices, dimsAttr,
                                  rewriter.getDenseI64ArrayAttr(sliceSizes));
  // use chlo::BroadcastMulOp to multiply idxW with gather.
  DenseI64ArrayAttr bcastDimensions;
  return chlo::BroadcastMulOp::create(rewriter, loc, gather, idxW,
                                      bcastDimensions);
}

} // namespace
template <>
LogicalResult ConvertAtenOp<AtenGridSamplerOp>::matchAndRewrite(
    AtenGridSamplerOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op->getLoc();
  Value input = adaptor.getInput();
  Value grid = adaptor.getGrid();

  int64_t interpolationMode;
  if (!matchPattern(op.getInterpolationMode(),
                    m_TorchConstantInt(&interpolationMode)))
    return rewriter.notifyMatchFailure(
        op, "interpolation_mode must be an integer constant");
  int64_t paddingMode;
  if (!matchPattern(op.getPaddingMode(), m_TorchConstantInt(&paddingMode)))
    return rewriter.notifyMatchFailure(
        op, "padding_mode must be an integer constant");

  if (interpolationMode != 0 && interpolationMode != 1)
    return rewriter.notifyMatchFailure(
        op, "only support interpolation_mode = 0 (bilinear) or 1(nearest)");

  if (paddingMode != 0)
    return rewriter.notifyMatchFailure(op,
                                       "only support paddingMode = 0 (Zero)");

  bool alignCorners = false;
  if (!matchPattern(op.getAlignCorners(), m_TorchConstantBool(&alignCorners)))
    return rewriter.notifyMatchFailure(
        op, "alignCorners must be a boolean constant");

  RankedTensorType inputTy = cast<RankedTensorType>(input.getType());
  RankedTensorType gridTy = cast<RankedTensorType>(grid.getType());
  RankedTensorType outTy =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  Type elemTy = inputTy.getElementType();
  if (inputTy.getRank() != 4)
    return rewriter.notifyMatchFailure(op, "input must be a 4D tensor");
  if (gridTy.getRank() != 4)
    return rewriter.notifyMatchFailure(op, "grid must be a 4D tensor");

  auto inputSize = inputTy.getShape();
  auto gridSize = gridTy.getShape();
  int64_t N = inputSize[0];
  int64_t C = inputSize[1];
  int64_t iH = inputSize[2];
  int64_t iW = inputSize[3];
  int64_t oH = gridSize[1];
  int64_t oW = gridSize[2];
  // grid is a 4D tensor with shape (N, oH, oW, 2)

  Type indexElemTy = rewriter.getI64Type();
  RankedTensorType indexTy =
      RankedTensorType::get(mlir::ArrayRef<int64_t>{1}, indexElemTy);
  Value constN = stablehlo::ConstantOp::create(
      rewriter, loc, indexTy, DenseIntElementsAttr::get(indexTy, {N}));
  Value constC = stablehlo::ConstantOp::create(
      rewriter, loc, indexTy, DenseIntElementsAttr::get(indexTy, {C}));
  APFloat one = APFloat(cast<mlir::FloatType>(elemTy).getFloatSemantics(), 1);
  APFloat zero = APFloat(cast<mlir::FloatType>(elemTy).getFloatSemantics(), 0);

  Value constOneFloat = getConstScalarTensor(rewriter, op, one, elemTy);

  auto NidxFlatten = stablehlo::DynamicIotaOp::create(
      rewriter, loc,
      RankedTensorType::get(mlir::ArrayRef<int64_t>{N}, indexElemTy), constN,
      0);
  auto CidxFlatten = stablehlo::DynamicIotaOp::create(
      rewriter, loc,
      RankedTensorType::get(mlir::ArrayRef<int64_t>{C}, indexElemTy), constC,
      0);

  // Reshape NidxFlatten to 4D tensor (N, 1, 1, 1)
  auto NidxSizes = mlir::SmallVector<int64_t>{N, 1, 1, 1};
  auto Nidx = stablehlo::ReshapeOp::create(
      rewriter, loc, RankedTensorType::get(NidxSizes, indexElemTy),
      NidxFlatten);

  // Reshape CidxFlatten to 4D tensor (1, C, 1, 1)
  auto CidxSizes = mlir::SmallVector<int64_t>{1, C, 1, 1};
  auto Cidx = stablehlo::ReshapeOp::create(
      rewriter, loc, RankedTensorType::get(CidxSizes, indexElemTy),
      CidxFlatten);

  llvm::SmallVector<int64_t> stride(4, 1);
  auto gridX = stablehlo::SliceOp::create(
      rewriter, loc,
      RankedTensorType::get(mlir::SmallVector<int64_t>{N, oH, oW, 1},
                            gridTy.getElementType()),
      grid, mlir::SmallVector<int64_t>{0, 0, 0, 0},
      mlir::SmallVector<int64_t>{N, oH, oW, 1}, stride);
  auto gridY = stablehlo::SliceOp::create(
      rewriter, loc,
      RankedTensorType::get(mlir::SmallVector<int64_t>{N, oH, oW, 1},
                            gridTy.getElementType()),
      grid, mlir::SmallVector<int64_t>{0, 0, 0, 1},
      mlir::SmallVector<int64_t>{N, oH, oW, 2}, stride);
  // squeeze last dimension
  auto gridXshape = mlir::SmallVector<int64_t>{N, oH, oW};

  auto gridXReshape = stablehlo::ReshapeOp::create(
      rewriter, loc, RankedTensorType::get(gridXshape, gridTy.getElementType()),
      gridX);
  auto gridYReshape = stablehlo::ReshapeOp::create(
      rewriter, loc, RankedTensorType::get(gridXshape, gridTy.getElementType()),
      gridY);

  if (interpolationMode == 0) {
    Value ix = computeSourceIndex(rewriter, op, gridXReshape, iW, elemTy,
                                  paddingMode, alignCorners);
    Value iy = computeSourceIndex(rewriter, op, gridYReshape, iH, elemTy,
                                  paddingMode, alignCorners);
    Value ix_nw = stablehlo::FloorOp::create(rewriter, loc, ix);
    Value iy_nw = stablehlo::FloorOp::create(rewriter, loc, iy);

    DenseI64ArrayAttr bcastDimensions;
    Value ix_ne = chlo::BroadcastAddOp::create(rewriter, loc, ix_nw,
                                               constOneFloat, bcastDimensions);
    Value iy_ne = iy_nw;
    Value ix_sw = ix_nw;
    Value iy_sw = chlo::BroadcastAddOp::create(rewriter, loc, iy_nw,
                                               constOneFloat, bcastDimensions);
    Value ix_se = ix_ne;
    Value iy_se = iy_sw;

    // w_nw = (ix_se - ix) * (iy_se - iy)
    // w_ne = (ix - ix_sw) * (iy_sw - iy)
    // w_sw = (ix_ne - ix) * (iy - iy_ne)
    // w_se = (ix - ix_nw) * (iy - iy_nw)
    Value w_nw = chlo::BroadcastMulOp::create(
        rewriter, loc,
        chlo::BroadcastSubOp::create(rewriter, loc, ix_se, ix, bcastDimensions),
        chlo::BroadcastSubOp::create(rewriter, loc, iy_se, iy, bcastDimensions),
        bcastDimensions);
    Value w_ne = chlo::BroadcastMulOp::create(
        rewriter, loc,
        chlo::BroadcastSubOp::create(rewriter, loc, ix, ix_sw, bcastDimensions),
        chlo::BroadcastSubOp::create(rewriter, loc, iy_sw, iy, bcastDimensions),
        bcastDimensions);
    Value w_sw = chlo::BroadcastMulOp::create(
        rewriter, loc,
        chlo::BroadcastSubOp::create(rewriter, loc, ix_ne, ix, bcastDimensions),
        chlo::BroadcastSubOp::create(rewriter, loc, iy, iy_ne, bcastDimensions),
        bcastDimensions);
    Value w_se = chlo::BroadcastMulOp::create(
        rewriter, loc,
        chlo::BroadcastSubOp::create(rewriter, loc, ix, ix_nw, bcastDimensions),
        chlo::BroadcastSubOp::create(rewriter, loc, iy, iy_nw, bcastDimensions),
        bcastDimensions);

    Value summand_nw =
        getSummand(rewriter, op, input, ix_nw, iy_nw, w_nw, N, oH, oW, iH, iW,
                   Nidx, Cidx, outTy, elemTy, options.dimSizeIndexBits);
    Value summand_ne =
        getSummand(rewriter, op, input, ix_ne, iy_ne, w_ne, N, oH, oW, iH, iW,
                   Nidx, Cidx, outTy, elemTy, options.dimSizeIndexBits);
    Value summand_sw =
        getSummand(rewriter, op, input, ix_sw, iy_sw, w_sw, N, oH, oW, iH, iW,
                   Nidx, Cidx, outTy, elemTy, options.dimSizeIndexBits);
    Value summand_se =
        getSummand(rewriter, op, input, ix_se, iy_se, w_se, N, oH, oW, iH, iW,
                   Nidx, Cidx, outTy, elemTy, options.dimSizeIndexBits);

    // summand_nw + summand_ne + summand_sw + summand_se
    Value sum = stablehlo::AddOp::create(rewriter, loc, summand_nw, summand_ne);
    sum = stablehlo::AddOp::create(rewriter, loc, sum, summand_sw);
    sum = stablehlo::AddOp::create(rewriter, loc, sum, summand_se);
    rewriter.replaceOp(op, sum);
  } else if (interpolationMode == 1) {
    Value ix = computeSourceIndex(rewriter, op, gridXReshape, iW, elemTy,
                                  paddingMode, alignCorners);
    Value iy = computeSourceIndex(rewriter, op, gridYReshape, iH, elemTy,
                                  paddingMode, alignCorners);
    Value ix_round = stablehlo::RoundOp::create(rewriter, loc, ix);
    Value iy_round = stablehlo::RoundOp::create(rewriter, loc, iy);
    Value oneTensor = getConstantLike(rewriter, loc, 1.0, ix_round);
    Value summand = getSummand(rewriter, op, input, ix_round, iy_round,
                               oneTensor, N, oH, oW, iH, iW, Nidx, Cidx, outTy,
                               elemTy, options.dimSizeIndexBits);
    rewriter.replaceOp(op, summand);
  }
  return success();
}

namespace {
// Returns the constant scale factor in `scale`, or nullopt if `scale` is None.
FailureOr<std::optional<double>> matchOptionalScale(Value scale) {
  if (isa<Torch::NoneType>(scale.getType()))
    return std::optional<double>();

  double factor;
  if (!matchPattern(scale, m_TorchConstantFloat(&factor)))
    return failure();
  return std::optional<double>(factor);
}

// Returns which input index each output index copies along H or W, stepping in
// `StepT` as PyTorch does. Clamped, since `scale` may not match the sizes.
template <typename StepT>
SmallVector<int64_t> computeNearestSourceIndices(int64_t inputSize,
                                                 int64_t outputSize,
                                                 std::optional<double> scale) {
  const bool hasScale = scale && *scale > 0.0;
  const StepT step = hasScale ? static_cast<StepT>(1.0 / *scale)
                              : static_cast<StepT>(inputSize) / outputSize;
  return llvm::map_to_vector(llvm::seq(outputSize), [&](int64_t i) {
    // PyTorch floors in float, even after a double step.
    const float position = static_cast<float>(static_cast<StepT>(i) * step);
    return std::min(static_cast<int64_t>(std::floor(position)), inputSize - 1);
  });
}

// Returns the source indices of an axis as PyTorch's channels-last kernel reads
// them (`nearest_idx` in UpSample.h).
SmallVector<int64_t>
computeChannelsLastSourceIndices(int64_t inputSize, int64_t outputSize,
                                 std::optional<double> scale) {
  const bool isScaleIgnored =
      outputSize == inputSize || outputSize == 2 * inputSize;
  if (!isScaleIgnored)
    return computeNearestSourceIndices<float>(inputSize, outputSize, scale);

  // Divide in integers: a float step rounds indices above 2^24.
  const int64_t ratio = outputSize == inputSize ? 1 : 2;
  return llvm::map_to_vector(llvm::seq(outputSize),
                             [&](int64_t i) { return i / ratio; });
}

// Returns the source indices of H and of W, in that order, computing each axis
// with `computeAxis`.
SmallVector<SmallVector<int64_t>> computeSourceIndicesPerAxis(
    ArrayRef<int64_t> inputSizes, ArrayRef<int64_t> outputSizes,
    ArrayRef<std::optional<double>> scales,
    llvm::function_ref<SmallVector<int64_t>(int64_t, int64_t,
                                            std::optional<double>)>
        computeAxis) {
  SmallVector<SmallVector<int64_t>> spatialSourceIndices;
  for (auto [inputSize, outputSize, scale] :
       llvm::zip_equal(inputSizes, outputSizes, scales)) {
    spatialSourceIndices.push_back(computeAxis(inputSize, outputSize, scale));
  }
  return spatialSourceIndices;
}

// Returns the source indices for H and W of the NCHW `inputTy`, or failure if
// they depend on its memory format, which Torch IR doesn't record.
FailureOr<SmallVector<SmallVector<int64_t>>>
computeSpatialSourceIndices(RankedTensorType inputTy,
                            ArrayRef<int64_t> outputSizes,
                            ArrayRef<std::optional<double>> scales) {
  // PyTorch runs its channels-last kernel for a small output, and for a
  // channels-last input with more than 3 channels (UpSampleKernel.cpp).
  constexpr int64_t kMaxSmallSizeSum = 128;
  constexpr int64_t kMaxGenericChannels = 3;

  ArrayRef<int64_t> inputSizes = inputTy.getShape().drop_front(2);
  const SmallVector<SmallVector<int64_t>> channelsLastIndices =
      computeSourceIndicesPerAxis(inputSizes, outputSizes, scales,
                                  computeChannelsLastSourceIndices);
  if (outputSizes[0] + outputSizes[1] <= kMaxSmallSizeSum)
    return channelsLastIndices;

  // The generic kernel steps in double for f64.
  const SmallVector<SmallVector<int64_t>> genericIndices =
      computeSourceIndicesPerAxis(inputSizes, outputSizes, scales,
                                  inputTy.getElementType().isF64()
                                      ? computeNearestSourceIndices<double>
                                      : computeNearestSourceIndices<float>);
  const bool canBeChannelsLast =
      inputTy.isDynamicDim(1) || inputTy.getDimSize(1) > kMaxGenericChannels;
  if (canBeChannelsLast && genericIndices != channelsLastIndices)
    return failure();
  return genericIndices;
}

// Replaces `op` with gathers along H and W of the NCHW `input`, skipping any
// axis that does not change. `scales` is {H, W}.
LogicalResult convertNearestUpsample2d(Operation *op, Value input,
                                       ArrayRef<std::optional<double>> scales,
                                       Type convertedOutputTy,
                                       size_t dimSizeIndexBits,
                                       ConversionPatternRewriter &rewriter) {
  // 1-D and 3-D inputs follow different PyTorch rules.
  auto inputTy = dyn_cast<RankedTensorType>(input.getType());
  auto outputTy = dyn_cast_if_present<RankedTensorType>(convertedOutputTy);
  const bool areRanked = inputTy && outputTy;
  if (!areRanked)
    return rewriter.notifyMatchFailure(op, "expected ranked tensors");

  const bool is2d =
      inputTy.getRank() == 4 && outputTy.getRank() == 4 && scales.size() == 2;
  if (!is2d)
    return rewriter.notifyMatchFailure(
        op, "expected 4-D tensors and a scale for each of H and W");

  // Skip N and C.
  ArrayRef<int64_t> inputSizes = inputTy.getShape().drop_front(2);
  ArrayRef<int64_t> outputSizes = outputTy.getShape().drop_front(2);
  const bool hasStaticSizes = !ShapedType::isDynamicShape(inputSizes) &&
                              !ShapedType::isDynamicShape(outputSizes);
  if (!hasStaticSizes)
    return rewriter.notifyMatchFailure(op, "H and W must be static");

  const FailureOr<SmallVector<SmallVector<int64_t>>> spatialSourceIndices =
      computeSpatialSourceIndices(inputTy, outputSizes, scales);
  if (failed(spatialSourceIndices))
    return rewriter.notifyMatchFailure(
        op, "source indices depend on the input's memory format");

  Value output = input;
  for (auto [i, inputSize, outputSize, sourceIndices] :
       llvm::enumerate(inputSizes, outputSizes, *spatialSourceIndices)) {
    if (llvm::equal(sourceIndices, llvm::seq(inputSize)))
      continue;

    Value indices = *hlo::getConstTensor<int64_t>(rewriter, op, sourceIndices,
                                                  /*shape=*/{outputSize});
    output = gatherTensorAlongSingleAxis(rewriter, op, output, indices, i + 2,
                                         dimSizeIndexBits);
  }

  rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, outputTy, output);
  return success();
}
} // namespace

// AtenUpsampleNearest2dOp
template <>
LogicalResult ConvertAtenOp<AtenUpsampleNearest2dOp>::matchAndRewrite(
    AtenUpsampleNearest2dOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto scaleH = matchOptionalScale(op.getScalesH());
  auto scaleW = matchOptionalScale(op.getScalesW());
  const bool areScalesKnown = succeeded(scaleH) && succeeded(scaleW);
  if (!areScalesKnown)
    return rewriter.notifyMatchFailure(op, "scales must be constant or None");

  return convertNearestUpsample2d(op, adaptor.getSelf(), {*scaleH, *scaleW},
                                  getTypeConverter()->convertType(op.getType()),
                                  options.dimSizeIndexBits, rewriter);
}

// Aten__InterpolateSizeListScaleListOp
template <>
LogicalResult
ConvertAtenOp<Aten__InterpolateSizeListScaleListOp>::matchAndRewrite(
    Aten__InterpolateSizeListScaleListOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  std::string mode;
  const bool isNearest =
      matchPattern(op.getMode(), m_TorchConstantStr(mode)) && mode == "nearest";
  if (!isNearest)
    return rewriter.notifyMatchFailure(op, "only mode=nearest is supported");

  bool isScaleRecomputed = false;
  Value recompute = op.getRecomputeScaleFactor();
  const bool isRecomputeKnown =
      isa<Torch::NoneType>(recompute.getType()) ||
      matchPattern(recompute, m_TorchConstantBool(&isScaleRecomputed));
  if (!isRecomputeKnown)
    return rewriter.notifyMatchFailure(
        op, "recompute_scale_factor must be constant or None");

  // No scale factor, or a recomputed one, means the sizes set the scale.
  SmallVector<std::optional<double>> scales(2);
  const bool isScaleFromSizes =
      isa<Torch::NoneType>(op.getScaleFactor().getType()) || isScaleRecomputed;
  if (!isScaleFromSizes) {
    SmallVector<double> scaleFactors;
    if (!matchPattern(op.getScaleFactor(),
                      m_TorchListOfConstantFloats(scaleFactors)))
      return rewriter.notifyMatchFailure(op, "scale_factor must be constant");
    scales.assign(scaleFactors.begin(), scaleFactors.end());
  }

  return convertNearestUpsample2d(op, adaptor.getInput(), scales,
                                  getTypeConverter()->convertType(op.getType()),
                                  options.dimSizeIndexBits, rewriter);
}

void mlir::torch::torch_to_stablehlo::
    populateGatherScatterOpPatternsAndLegality(
        TypeConverter &typeConverter, RewritePatternSet &patterns,
        ConversionTarget &target, const TorchToStablehloOptions &options) {
  MLIRContext *context = patterns.getContext();

#define INSERT_ATENOP_PATTERN(AtenOp)                                          \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenOp<AtenOp>>(typeConverter, context, options)
  INSERT_ATENOP_PATTERN(AtenEmbeddingOp);
  INSERT_ATENOP_PATTERN(AtenEmbeddingBagPaddingIdxOp);
  INSERT_ATENOP_PATTERN(AtenIndexSelectOp);
  INSERT_ATENOP_PATTERN(AtenGatherOp);
  INSERT_ATENOP_PATTERN(AtenSliceScatterOp);
  INSERT_ATENOP_PATTERN(AtenIndexTensorHackedTwinOp);
  INSERT_ATENOP_PATTERN(AtenIndexPutHackedTwinOp);
  INSERT_ATENOP_PATTERN(AtenGridSamplerOp);
  INSERT_ATENOP_PATTERN(AtenUpsampleNearest2dOp);
  INSERT_ATENOP_PATTERN(Aten__InterpolateSizeListScaleListOp);
#undef INSERT_ATENOP_PATTERN

#define INSERT_ATEN_SCATTER_PATTERN(AtenOp, reduceType)                        \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenScatterOp<AtenOp, reduceType>>(typeConverter,        \
                                                         context, options)
  INSERT_ATEN_SCATTER_PATTERN(AtenScatterSrcOp, 0); // 0 for None reduce op
  INSERT_ATEN_SCATTER_PATTERN(AtenScatterAddOp, 1); // 1 for Add reduce op
#undef INSERT_ATEN_SCATTER_PATTERN
}
