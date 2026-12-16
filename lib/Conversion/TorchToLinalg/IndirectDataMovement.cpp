//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#include "torch-mlir/Conversion/TorchToLinalg/TorchToLinalg.h"

#include "PopulatePatterns.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"
#include "torch-mlir/Conversion/TorchToLinalg/Utils.h"
#include "torch-mlir/Conversion/Utils/Utils.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/TorchUpstream.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;

static void createLinalgPayloadCalculationForGatherOps(
    OpBuilder &b, Location loc, Value input, int64_t inputRank, Value index,
    int64_t dim, int64_t outputRank) {
  SmallVector<Value> indices;
  for (int i = 0; i < inputRank; i++) {
    if (i == dim) {
      indices.push_back(castIntToIndex(b, loc, index));
    } else {
      // `outputRank` might be larger than `inputRank`. The `linalg::IndexOp`
      // takes in the dimension of the output. Add `inputDimOffset` to
      // related to the correct dimension of the output for dimension larger
      // than the given `dim`.
      int64_t inputDimOffset = i < dim ? 0 : outputRank - inputRank;
      indices.push_back(linalg::IndexOp::create(b, loc, i + inputDimOffset));
    }
  }

  // Assert index < input.sizes[dim]
  Value indexLTInputDim = arith::CmpIOp::create(
      b, loc, arith::CmpIPredicate::slt, castIntToIndex(b, loc, index),
      getDimOp(b, loc, input, dim));
  cf::AssertOp::create(b, loc, indexLTInputDim,
                       b.getStringAttr("index must be smaller than dim size"));

  // Assert index >= 0
  Value cst0 =
      arith::ConstantOp::create(b, loc, b.getZeroAttr(index.getType()));
  Value indexGEThanZero =
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sge, index, cst0);
  cf::AssertOp::create(b, loc, indexGEThanZero,
                       b.getStringAttr("index must be larger or equal to 0"));

  Value extract = tensor::ExtractOp::create(b, loc, input, indices);
  linalg::YieldOp::create(b, loc, extract);
}

namespace {
class ConvertAtenGatherOp : public OpConversionPattern<AtenGatherOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(AtenGatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(verifyLinalgCompatibleTypes(op, rewriter)))
      return failure();
    Location loc = op->getLoc();

    Value dimValue = op.getDim();
    int64_t dim;
    if (!matchPattern(dimValue, m_TorchConstantInt(&dim)))
      return op.emitError("unimplemented: dim is not constant");
    int64_t inputRank =
        cast<RankedTensorType>(adaptor.getSelf().getType()).getRank();
    dim = toPositiveDim(dim, inputRank);
    if (!isValidDim(dim, inputRank))
      return rewriter.notifyMatchFailure(op, "dim is statically invalid");

    Value indices = adaptor.getIndex();
    Value self = adaptor.getSelf();
    RankedTensorType newResultTy =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
    int64_t rank = newResultTy.getRank();

    SmallVector<Value> sizes = getTensorSizes(rewriter, loc, indices);
    Value result = createZeroInitTensor(rewriter, loc, sizes,
                                        newResultTy.getElementType());

    SmallVector<AffineMap, 2> affineMaps(2,
                                         rewriter.getMultiDimIdentityMap(rank));
    SmallVector<utils::IteratorType> iteratorTypes(
        rank, utils::IteratorType::parallel);
    auto genericOp = linalg::GenericOp::create(
                         rewriter, loc, result.getType(), indices, result,
                         affineMaps, iteratorTypes,
                         [&](OpBuilder &b, Location loc, ValueRange args) {
                           auto index = args[0];
                           createLinalgPayloadCalculationForGatherOps(
                               b, loc, self, rank, index, dim, rank);
                         })
                         .getResult(0);
    rewriter.replaceOpWithNewOp<tensor::CastOp>(op, newResultTy, genericOp);
    return success();
  }
};
} // namespace

namespace {
class ConvertAtenEmbeddingOp : public OpConversionPattern<AtenEmbeddingOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(AtenEmbeddingOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(verifyLinalgCompatibleTypes(op, rewriter)))
      return failure();
    Location loc = op->getLoc();
    Value weight = adaptor.getWeight();
    Value indices = adaptor.getIndices();
    RankedTensorType newResultType =
        cast<RankedTensorType>(typeConverter->convertType(op.getType()));

    auto weightTy = cast<RankedTensorType>(weight.getType());
    if (weightTy.getRank() != 2)
      return rewriter.notifyMatchFailure(op, "weight must be rank 2");
    Value embeddingDim = getDimOp(rewriter, loc, weight, 1);
    Type elemTy = weightTy.getElementType();

    SmallVector<Value> sizes = getTensorSizes(rewriter, loc, indices);
    sizes.push_back(embeddingDim);
    int64_t resultRank = sizes.size();

    auto indicesTy = cast<RankedTensorType>(indices.getType());
    int64_t indicesRank = indicesTy.getRank();
    SmallVector<AffineExpr> indicesExprs;
    for (int i = 0; i < indicesRank; i++)
      indicesExprs.push_back(rewriter.getAffineDimExpr(i));
    auto indicesAffineMap = AffineMap::get(
        /*dimCount=*/resultRank,
        /*symbolCount=*/0, indicesExprs, op->getContext());
    SmallVector<AffineMap, 2> indexingMaps = {
        indicesAffineMap,
        rewriter.getMultiDimIdentityMap(resultRank),
    };
    SmallVector<utils::IteratorType> iteratorTypes(
        sizes.size(), utils::IteratorType::parallel);
    Value initTensor = tensor::EmptyOp::create(
        rewriter, loc, getAsOpFoldResult(sizes), elemTy);
    Value embeddingResult =
        linalg::GenericOp::create(
            rewriter, loc, initTensor.getType(), indices, initTensor,
            /*indexingMaps=*/indexingMaps, /*iteratorTypes=*/iteratorTypes,
            [&](OpBuilder &b, Location loc, ValueRange args) {
              Value index = args[0];
              createLinalgPayloadCalculationForGatherOps(
                  b, loc, weight, weightTy.getRank(), index, /*dim=*/0,
                  resultRank);
            })
            .getResult(0);
    rewriter.replaceOpWithNewOp<tensor::CastOp>(op, newResultType,
                                                embeddingResult);
    return success();
  }
};
} // namespace

namespace {
// AtenEmbeddingPaddingIdxOp
// SUM mode == integer 0
// Sums bags of embeddings together from a weight tensor based on an index and
// offset Vector. Example arguments weight = [[1, 3, 5, 3],
//           [3, 4, 2, 1],
//           [2, 2, 3, 2],
//           [0, 4, 2, 1]]
//
// indices = [0, 2, 3, 1, 2, 3, 2, 1, 0, 1]
// offsets = [0, 3, 5]
//
// output_tensor = initZeroTensor(offsets_length, embedding_size)
//
// for i in range(offsets_length):         <- dim0
//     for j in range(indices_length):     <- dim1
//         for k in range(embedding_size): <- dim2
//             if(offsets[i] <= j and j < offsets[i+1] and
//                indices[j] != padding_idx):
//                 output_tensor[i][k] = output_tensor[i][k] +
//                 weight[indices[j]][k] * per_sample_weights[j]
//
// Indexing maps for linalg::Generic ops
//
//
// indices_indexing_map            = (d0, d1, d2) -> (d1)
// offset_indexing_map             = (d0, d1, d2) -> (d0)
// per_sample_weights_indexing_map = (d0, d1, d2) -> (d1)  (if present)
// output_indexing_map             = (d0, d1, d2) -> (d0, d2)
//
// TODO: Find an optimal lowering.
//       current lowering is not optimal for bags of large embeddings.
//       Since it traverses the output tensor multiple times.
//
//

class ConvertAtenEmbeddingBagPaddingIdxOp
    : public OpConversionPattern<AtenEmbeddingBagPaddingIdxOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(AtenEmbeddingBagPaddingIdxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(verifyLinalgCompatibleTypes(op, rewriter)))
      return failure();
    Location loc = op->getLoc();
    auto context = op->getContext();
    Value weight = adaptor.getWeight();
    Value indices = adaptor.getIndices();
    Value offsets = adaptor.getOffsets();
    Value mode = op.getMode();
    Value includeLastOffset = op.getIncludeLastOffset();

    int64_t modeInt;
    if (!matchPattern(mode, m_TorchConstantInt(&modeInt))) {
      return rewriter.notifyMatchFailure(
          op, "mode is expected to be a constant integer value.");
    }

    if (modeInt != torch_upstream::EmbeddingBagMode::MODE_SUM) {
      return rewriter.notifyMatchFailure(op,
                                         "Unimplemented: Mean and Max mode are "
                                         "not supported yet for EmbeddingBag.");
    }

    bool discardLastOffset;
    if (!matchPattern(includeLastOffset,
                      m_TorchConstantBool(&discardLastOffset))) {
      return rewriter.notifyMatchFailure(
          op,
          "include_last_offset is expected to be a constant boolean value.");
    }

    auto weightTy = cast<RankedTensorType>(weight.getType());
    if (weightTy.getRank() != 2)
      return rewriter.notifyMatchFailure(op, "weight must be rank 2");

    auto indicesTy = cast<RankedTensorType>(indices.getType());
    if (indicesTy.getRank() != 1)
      return rewriter.notifyMatchFailure(op, "indices must be a vector");

    auto offsetsTy = cast<RankedTensorType>(offsets.getType());
    if (offsetsTy.getRank() != 1)
      return rewriter.notifyMatchFailure(op, "offsets much be a vector");

    Type weightElemTy = weightTy.getElementType();
    // Accumulate f16 and bf16 bags in f32, as PyTorch does, so that weighted
    // rows and partial sums outside the narrow type's range do not overflow.
    Type accElemTy = weightElemTy;
    if (isa<Float16Type, BFloat16Type>(weightElemTy))
      accElemTy = rewriter.getF32Type();

    int64_t iterationMapDimension = weightTy.getRank() + indicesTy.getRank();
    SmallVector<AffineExpr> indicesExpr;
    indicesExpr.push_back(mlir::getAffineDimExpr(1, context));
    auto indicesIndexingMap =
        AffineMap::get(/*dimCount=*/iterationMapDimension, /*symbolCount=*/0,
                       indicesExpr, context);

    SmallVector<AffineExpr> offsetsExpr;
    offsetsExpr.push_back(mlir::getAffineDimExpr(0, context));

    auto offsetIndexingMap =
        AffineMap::get(/*dimCount=*/iterationMapDimension, /*symbolCount=*/0,
                       offsetsExpr, context);

    SmallVector<AffineExpr> outputExpr;
    outputExpr.push_back(mlir::getAffineDimExpr(0, context));
    outputExpr.push_back(mlir::getAffineDimExpr(2, context));

    auto outputIndexingMap =
        AffineMap::get(/*dimCount=*/iterationMapDimension, /*symbolCount=*/0,
                       outputExpr, context);

    SmallVector<Value> inputs{indices, offsets};
    SmallVector<AffineMap> indexingMaps{indicesIndexingMap, offsetIndexingMap};
    // Each per-sample weight scales the weight row selected by the index at
    // the same position, so it shares the indices map.
    Value perSampleWeights = adaptor.getPerSampleWeights();
    bool hasPerSampleWeights =
        !isa<Torch::NoneType>(perSampleWeights.getType());
    if (hasPerSampleWeights) {
      inputs.push_back(perSampleWeights);
      indexingMaps.push_back(indicesIndexingMap);
    }
    indexingMaps.push_back(outputIndexingMap);

    // Reduce along the indices dim
    SmallVector<utils::IteratorType> iteratorTypes(
        {utils::IteratorType::parallel, utils::IteratorType::reduction,
         utils::IteratorType::parallel});

    Value embeddingDim = getDimOp(rewriter, loc, weight, 1);
    Value initTensor;
    Value offsetsLength;
    Value indicesLength;
    if (!discardLastOffset) {
      SmallVector<Value> sizes{getDimOp(rewriter, loc, offsets, 0),
                               embeddingDim};

      initTensor = createZeroInitTensor(rewriter, loc, sizes, accElemTy);
      offsetsLength = getDimOp(rewriter, loc, offsets, 0);
      indicesLength = getDimOp(rewriter, loc, indices, 0);
    } else {
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: include last offset is not yet "
              "supported for EmbeddingBag.");
    }

    // Indices equal to padding_idx do not contribute to their bag. A negative
    // padding_idx counts from the end of the weight rows.
    Value paddingIdx = adaptor.getPaddingIdx();
    bool hasPaddingIdx = !isa<Torch::NoneType>(paddingIdx.getType());
    if (hasPaddingIdx) {
      Value zero = arith::ConstantOp::create(rewriter, loc,
                                             rewriter.getI64IntegerAttr(0));
      Value isNegative = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::slt, paddingIdx, zero);
      Value numEmbeddings =
          castIndexToInt64(rewriter, loc, getDimOp(rewriter, loc, weight, 0));
      Value wrapped =
          arith::AddIOp::create(rewriter, loc, paddingIdx, numEmbeddings);
      paddingIdx = arith::SelectOp::create(rewriter, loc, isNegative, wrapped,
                                           paddingIdx);
    }

    Value embeddingBagResult =
        linalg::GenericOp::create(
            rewriter, loc, initTensor.getType(), inputs, initTensor,
            /*indexingMaps=*/indexingMaps,
            /*iteratorTypes=*/iteratorTypes,
            [&](OpBuilder &b, Location loc, ValueRange args) {
              Value indexInIndices = args[0];
              Value offsetsI =
                  convertScalarToDtype(b, loc, args[1], b.getI64Type());
              Value initTensorElem = args.back();

              Value indexI = linalg::IndexOp::create(b, loc, /*value=*/0);
              Value indexIToInt = castIndexToInt64(b, loc, indexI);
              Value one =
                  getConstant(b, loc, 1,
                              mlir::IntegerType::get(getContext(), 64,
                                                     IntegerType::Signless));
              Value offsetIndexPlusOneInt =
                  arith::AddIOp::create(b, loc, indexIToInt, one);

              Value offsetIndexPlusOne =
                  castIntToIndex(b, loc, offsetIndexPlusOneInt);
              Value checkLast =
                  arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                        castIndexToInt64(b, loc, offsetsLength),
                                        offsetIndexPlusOneInt);
              // Clamp the index to avoid an unconditional out-of-bounds
              // tensor.extract when i+1 == num_offsets (the last bag). When
              // checkLast is true, the extracted value is discarded by the
              // arith.select below, so any in-bounds index (0) is safe.
              Value zeroIndex = arith::ConstantIndexOp::create(b, loc, 0);
              Value safeOffsetIndexPlusOne = arith::SelectOp::create(
                  b, loc, checkLast, zeroIndex, offsetIndexPlusOne);
              Value nextOffset = arith::SelectOp::create(
                  b, loc, checkLast, castIndexToInt64(b, loc, indicesLength),
                  convertScalarToDtype(
                      b, loc,
                      tensor::ExtractOp::create(b, loc, offsets,
                                                safeOffsetIndexPlusOne),
                      b.getI64Type()));

              Value indicesIndex = castIndexToInt64(
                  b, loc, linalg::IndexOp::create(b, loc, /*value=*/1));

              Value offsetLessThanIndicesIndex = arith::CmpIOp::create(
                  b, loc, arith::CmpIPredicate::slt, offsetsI, indicesIndex);
              Value offsetEqualToIndicesIndex = arith::CmpIOp::create(
                  b, loc, arith::CmpIPredicate::eq, offsetsI, indicesIndex);
              Value offsetLessThanOrEqualToIndicesIndex =
                  arith::OrIOp::create(b, loc, offsetLessThanIndicesIndex,
                                       offsetEqualToIndicesIndex);

              Value indicesIndexLessThanNextOffset = arith::CmpIOp::create(
                  b, loc, arith::CmpIPredicate::slt, indicesIndex, nextOffset);

              Value indicesIndexWithinBounds = arith::AndIOp::create(
                  b, loc, offsetLessThanOrEqualToIndicesIndex,
                  indicesIndexLessThanNextOffset);
              if (hasPaddingIdx) {
                Value notPadding = arith::CmpIOp::create(
                    b, loc, arith::CmpIPredicate::ne,
                    convertScalarToDtype(b, loc, indexInIndices,
                                         b.getI64Type()),
                    paddingIdx);
                indicesIndexWithinBounds = arith::AndIOp::create(
                    b, loc, indicesIndexWithinBounds, notPadding);
              }

              SmallVector<Value> indexIntoWeight;
              indexIntoWeight.push_back(castIntToIndex(b, loc, indexInIndices));
              indexIntoWeight.push_back(
                  linalg::IndexOp::create(b, loc, /*value=*/2));
              Value weightElem = convertScalarToDtype(
                  b, loc,
                  tensor::ExtractOp::create(b, loc, weight, indexIntoWeight),
                  accElemTy);

              if (hasPerSampleWeights)
                weightElem = arith::MulFOp::create(
                    b, loc, weightElem,
                    convertScalarToDtype(b, loc, args[2], accElemTy));

              Value addResult =
                  arith::AddFOp::create(b, loc, weightElem, initTensorElem);
              Value select = arith::SelectOp::create(
                  b, loc, indicesIndexWithinBounds, addResult, initTensorElem);
              linalg::YieldOp::create(b, loc, select);
            })
            .getResult(0);
    if (accElemTy != weightElemTy)
      embeddingBagResult = torch_to_linalg::convertTensorToElementType(
          rewriter, loc, embeddingBagResult, weightElemTy);

    // cast outputType.
    auto restulType0 = typeConverter->convertType(op->getResult(0).getType());
    Value castedEmbeddingBagResult =
        tensor::CastOp::create(rewriter, loc, restulType0, embeddingBagResult);

    // offset2bag maps each index to its bag: the number of offsets at or
    // before the index, minus one. On its sum fast path (f32 or f16 weights,
    // no padding_idx) PyTorch's meta function returns it empty instead; eager
    // also returns it empty for bf16 weights.
    auto resultType1 = cast<RankedTensorType>(
        typeConverter->convertType(op->getResult(1).getType()));
    bool hasOffset2Bag;
    if (resultType1.isDynamicDim(0)) {
      // The result type does not say which form is expected, so apply the
      // same rule as PyTorch's meta function.
      bool onSumFastPath =
          !hasPaddingIdx && isa<Float32Type, Float16Type>(weightElemTy);
      hasOffset2Bag = !onSumFastPath;
    } else {
      // A static result size already says which form is expected.
      hasOffset2Bag = resultType1.getDimSize(0) != 0;
    }
    Type offsetElemTy = offsetsTy.getElementType();
    Value offsetResult;
    if (hasOffset2Bag) {
      Value minusOne = arith::ConstantOp::create(
          rewriter, loc, rewriter.getIntegerAttr(offsetElemTy, -1));
      Value bagInit =
          linalg::FillOp::create(
              rewriter, loc, minusOne,
              tensor::EmptyOp::create(
                  rewriter, loc, getAsOpFoldResult(ValueRange{indicesLength}),
                  offsetElemTy)
                  .getResult())
              .getResult(0);
      AffineMap indexMap = AffineMap::get(
          /*dimCount=*/2, /*symbolCount=*/0, rewriter.getAffineDimExpr(0));
      AffineMap offsetMap = AffineMap::get(
          /*dimCount=*/2, /*symbolCount=*/0, rewriter.getAffineDimExpr(1));
      offsetResult =
          linalg::GenericOp::create(
              rewriter, loc, bagInit.getType(), offsets, bagInit,
              /*indexingMaps=*/ArrayRef<AffineMap>{offsetMap, indexMap},
              /*iteratorTypes=*/
              ArrayRef<utils::IteratorType>{utils::IteratorType::parallel,
                                            utils::IteratorType::reduction},
              [&](OpBuilder &b, Location loc, ValueRange args) {
                Value index = castIndexToInt64(
                    b, loc, linalg::IndexOp::create(b, loc, /*value=*/0));
                Value started = arith::CmpIOp::create(
                    b, loc, arith::CmpIPredicate::sle,
                    convertScalarToDtype(b, loc, args[0], b.getI64Type()),
                    index);
                Value step =
                    arith::ExtUIOp::create(b, loc, offsetElemTy, started);
                linalg::YieldOp::create(
                    b, loc,
                    ValueRange{arith::AddIOp::create(b, loc, args[1], step)});
              })
              .getResult(0);
    } else {
      Value zeroDim =
          arith::ConstantIndexOp::create(rewriter, loc, /*value=*/0);
      offsetResult = tensor::EmptyOp::create(
          rewriter, loc, getAsOpFoldResult(ValueRange{zeroDim}), offsetElemTy);
    }
    Value castedOffsetResult =
        tensor::CastOp::create(rewriter, loc, resultType1, offsetResult);

    SmallVector<Value> offsetSize = getTensorSizes(rewriter, loc, offsets);
    // bagsize, vector of size offset with zeros, I think this is always just
    // a vector of zeros in the sum mode
    Value bagSize =
        createZeroInitTensor(rewriter, loc, offsetSize, offsetElemTy);
    auto resultType2 = typeConverter->convertType(op->getResult(2).getType());
    Value castedBagSizeResult =
        tensor::CastOp::create(rewriter, loc, resultType2, bagSize);

    // max indices, vector of size offset with zeros, this is also always a
    // vector of zeros in the sum mode. Its mainly used in the max mode.
    Value indicesOut =
        createZeroInitTensor(rewriter, loc, offsetSize, offsetElemTy);
    auto resultType3 = typeConverter->convertType(op->getResult(3).getType());
    Value castedMaxIndices =
        tensor::CastOp::create(rewriter, loc, resultType3, indicesOut);

    rewriter.replaceOp(op, {castedEmbeddingBagResult, castedOffsetResult,
                            castedBagSizeResult, castedMaxIndices});

    return success();
  }
};
} // namespace

namespace {
// Let's say we have an input tensor: initialized with some random values of
// size [4, 5, 6]. An index tensor (always 1-d): [0, 2] of size [2], and an
// integer argument dim = 1. The size of the output tensor will be [4, 2, 6].
// The approach is as follows:
//
// for i in range(input.size[0])
//    for j in range(index.size[0])
//       for k in range(input.size[2])
//          indexValue = index[j]
//          output[i,j,k] = input[i,indexValue,k]

class ConvertAtenIndexSelectOp : public OpConversionPattern<AtenIndexSelectOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(AtenIndexSelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(verifyLinalgCompatibleTypes(op, rewriter)))
      return failure();

    Location loc = op.getLoc();
    Value input = adaptor.getSelf();
    Value indices = adaptor.getIndex();
    auto indicesTy = cast<RankedTensorType>(indices.getType());
    RankedTensorType inputType = cast<RankedTensorType>(input.getType());
    RankedTensorType resultType = cast<RankedTensorType>(
        getTypeConverter()->convertType(op->getResult(0).getType()));
    Type elementType = resultType.getElementType();
    unsigned inputRank = inputType.getRank();

    int64_t dimInt;
    if (!matchPattern(op.getDim(), m_TorchConstantInt(&dimInt)))
      return op->emitError("unimplemented: dim is not constant");
    dimInt = toPositiveDim(dimInt, inputRank);
    if (!isValidDim(dimInt, inputRank))
      return rewriter.notifyMatchFailure(op, "dim is statically invalid");

    if (indicesTy.getRank() == 0) {
      llvm::SmallVector<ReassociationIndices> reassociations;
      indicesTy = RankedTensorType::get({1}, indicesTy.getElementType());
      indices = tensor::ExpandShapeOp::create(rewriter, loc, indicesTy, indices,
                                              reassociations);
    }

    SmallVector<Value> resultShape = getTensorSizes(rewriter, loc, input);
    resultShape[dimInt] = getTensorSizes(rewriter, loc, indices)[0];
    Value initTensor = tensor::EmptyOp::create(
        rewriter, loc, getAsOpFoldResult(resultShape), elementType);

    SmallVector<AffineExpr> resultExpr;
    AffineExpr indicesExpr = rewriter.getAffineDimExpr(dimInt);
    SmallVector<utils::IteratorType> iteratorTypes(
        inputRank, utils::IteratorType::parallel);

    for (unsigned i = 0; i < inputRank; i++) {
      resultExpr.push_back(rewriter.getAffineDimExpr(i));
    }

    auto indexingMaps = AffineMap::inferFromExprList({indicesExpr, resultExpr},
                                                     rewriter.getContext());

    Value finalRes =
        linalg::GenericOp::create(
            rewriter, loc, initTensor.getType(), ValueRange{indices},
            initTensor,
            /*indexingMaps=*/indexingMaps,
            /*iteratorTypes=*/iteratorTypes,
            [&](OpBuilder &b, Location loc, ValueRange args) {
              // Asserts 0 <= index < input.sizes[dim]. PyTorch raises
              // IndexError for any other index.
              createLinalgPayloadCalculationForGatherOps(
                  b, loc, input, inputRank, args[0], dimInt, inputRank);
            })
            .getResult(0);

    rewriter.replaceOpWithNewOp<tensor::CastOp>(op, resultType, finalRes);
    return success();
  }
};
} // namespace

/// Sign-extends `index` to i64 and wraps a negative value around the size of
/// `input` along `dim`.
static Value makeIndexValuePositive(OpBuilder &b, Location loc, Value index,
                                    Value input, int64_t dim) {
  index = convertScalarToDtype(b, loc, index, b.getI64Type());
  Value cstZero = arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(0));
  Value isIndexNegative =
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, index, cstZero);
  Value inputShape = castIndexToInt64(b, loc, getDimOp(b, loc, input, dim));
  Value toPositiveIndex = arith::AddIOp::create(b, loc, index, inputShape);
  return arith::SelectOp::create(b, loc, isIndexNegative, toPositiveIndex,
                                 index);
}

// IndexTensor for multiple input tensors broadcasts their shapes to a common
// shape and then replaces the indexed dims with the indices given by the
// indexing tensors:
// x[i_1, i_2, ..., i_M] = result
// result[...] = x[i_1[...], i_2[...], ..., i_M[...]]
//
// where the result shape is computed as follows:
// 1. broadcast i_1, i_2, ..., i_M to a common shape
// 2. if i_1, i_2, ..., i_M is not contiguous, transpose the broadcasted
//    shape to the beginning of the result shape, while removing the
//    unchanged dims (marked by None)
// 3. Otherwise replace the indexed dims with the broadcasted shape
//
// e.g. x: [2, 3]
//      x[[4], [6, 1]] -> x[6, 4]
namespace {
class ConvertAtenIndexTensorHackedTwinOp
    : public OpConversionPattern<AtenIndexTensorHackedTwinOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(AtenIndexTensorHackedTwinOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    if (failed(verifyLinalgCompatibleTypes(op, rewriter)))
      return failure();

    Location loc = op.getLoc();
    Value input = adaptor.getSelf();
    Value indices = op.getIndices();
    SmallVector<Value> indicesTuple;
    if (!getListConstructElements(indices, indicesTuple)) {
      return rewriter.notifyMatchFailure(
          op, "unimplemented: the indices list is not from a list construct");
    }
    // As in PyTorch, the indices cover at most the input dimensions.
    if (static_cast<int64_t>(indicesTuple.size()) >
        cast<RankedTensorType>(input.getType()).getRank())
      return rewriter.notifyMatchFailure(
          op, "expected at most one index per input dimension");

    SmallVector<Value> indicesVal =
        getTypeConvertedValues(rewriter, loc, getTypeConverter(), indicesTuple);

    // Identify the indices with non-None index tensors and determine if they
    // are contiguous within the input list.
    SmallVector<int> indexTensorDims;
    SmallVector<Value> indexTensors;
    bool contiguous = true;
    for (auto i : llvm::seq(0, (int)indicesVal.size())) {
      Value index = indicesVal[i];
      if (!index || failed(checkNotNone(rewriter, op, index)))
        continue;
      // PyTorch indexes with int32 and int64 index tensors and with bool and
      // uint8 masks, which the decomposition expands or rejects.
      Type indexDtype =
          cast<BaseTensorType>(indicesTuple[i].getType()).getDtype();
      if (!indexDtype.isSignedInteger(32) && !indexDtype.isSignedInteger(64))
        return rewriter.notifyMatchFailure(
            op, "unimplemented: index tensors without an si32 or si64 dtype");
      if (!indexTensorDims.empty() && indexTensorDims.back() != i - 1)
        contiguous = false;
      indexTensorDims.push_back(i);
      indexTensors.push_back(index);
    }

    if (indexTensors.empty()) {
      return rewriter.notifyMatchFailure(
          op, "aten.index.Tensor: index tensor must not be None");
    }

    RankedTensorType inputType = cast<RankedTensorType>(input.getType());
    RankedTensorType resultType = cast<RankedTensorType>(
        getTypeConverter()->convertType(op->getResult(0).getType()));
    Type elementType = resultType.getElementType();
    int inputRank = inputType.getRank();
    int resultRank = resultType.getRank();
    int firstIndexDim = indexTensorDims[0];
    int replacedIndexCount = indexTensorDims.size();
    int64_t startIndex = contiguous ? firstIndexDim : 0;

    // Broadcast the index tensors. As in PyTorch, a static size other than 1
    // gives the broadcast size. A dynamic size is assumed not to be 1, so it
    // must equal the broadcast size. The decomposition broadcasts the indices
    // it expands from bool masks itself.
    SmallVector<Value> broadcastedIndexShape;
    if (indexTensors.size() > 1) {
      int maxRank = -1;
      for (auto indexTensor : indexTensors) {
        RankedTensorType indexTensorType =
            cast<RankedTensorType>(indexTensor.getType());
        maxRank = std::max(maxRank, (int)indexTensorType.getRank());
      }

      // For each broadcast dim, the static size other than 1, if any, and the
      // index tensors with a dynamic size there. Two different static sizes
      // other than 1 do not broadcast, which PyTorch rejects.
      SmallVector<int64_t> staticDimSizes;
      SmallVector<SmallVector<std::pair<Value, int64_t>>> dynamicDims;
      for (auto i : llvm::seq(startIndex, startIndex + maxRank)) {
        int64_t staticDimSize = 1;
        SmallVector<std::pair<Value, int64_t>> dimsOfI;
        for (auto indexTensor : indexTensors) {
          RankedTensorType indexTensorType =
              cast<RankedTensorType>(indexTensor.getType());
          int64_t indexTensorRank = indexTensorType.getRank();
          if ((maxRank - indexTensorRank) > (i - startIndex))
            continue;
          int64_t dim = i - startIndex - maxRank + indexTensorRank;
          int64_t size = indexTensorType.getShape()[dim];
          if (ShapedType::isDynamic(size)) {
            dimsOfI.emplace_back(indexTensor, dim);
            continue;
          }
          if (size == 1)
            continue;
          if (staticDimSize != 1 && staticDimSize != size)
            return rewriter.notifyMatchFailure(
                op, "expected index tensors that broadcast");
          staticDimSize = size;
        }
        staticDimSizes.push_back(staticDimSize);
        dynamicDims.push_back(std::move(dimsOfI));
      }

      auto refinedResultShape = resultType.getShape();
      for (auto [k, i] :
           llvm::enumerate(llvm::seq(startIndex, startIndex + maxRank))) {
        // The broadcast size is static when the refined result type or a
        // static index size other than 1 gives it.
        Value broadcastSize;
        if (!ShapedType::isDynamic(refinedResultShape[i]))
          broadcastSize = getConstant(rewriter, loc, refinedResultShape[i],
                                      rewriter.getIndexType());
        else if (dynamicDims[k].empty() || staticDimSizes[k] != 1)
          broadcastSize = getConstant(rewriter, loc, staticDimSizes[k],
                                      rewriter.getIndexType());
        else
          broadcastSize = getDimOp(rewriter, loc, dynamicDims[k].front().first,
                                   dynamicDims[k].front().second);

        if (!isAssumingStrictSymbolicShapes(rewriter)) {
          // The first dynamic size is the broadcast size when nothing static
          // gives it.
          bool isFromFirst = ShapedType::isDynamic(refinedResultShape[i]) &&
                             !dynamicDims[k].empty() && staticDimSizes[k] == 1;
          for (auto [indexTensor, dim] :
               ArrayRef(dynamicDims[k]).drop_front(isFromFirst ? 1 : 0)) {
            Value dynamicDim = getDimOp(rewriter, loc, indexTensor, dim);
            auto isEqual =
                arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::eq,
                                      broadcastSize, dynamicDim);
            cf::AssertOp::create(rewriter, loc, isEqual,
                                 "mismatched size for broadcast");
          }
        }
        broadcastedIndexShape.push_back(broadcastSize);
      }
    } else {
      // For a single indexing tensor we can simply use its (dynamic) sizes
      broadcastedIndexShape =
          getTensorSizes(rewriter, loc, indexTensors.front());
    }

    int broadcastRank = broadcastedIndexShape.size();

    SmallVector<Value> resultShape;
    if (contiguous) {
      for (auto i : llvm::seq(0, firstIndexDim)) {
        resultShape.push_back(getDimOp(rewriter, loc, input, i));
      }
      resultShape.append(broadcastedIndexShape);
      for (auto i : llvm::seq((int)resultShape.size(), resultRank)) {
        resultShape.push_back(getDimOp(rewriter, loc, input,
                                       i - broadcastRank + replacedIndexCount));
      }
    } else {
      resultShape.append(broadcastedIndexShape);
      int j = 0;
      for (auto i : llvm::seq(0, inputRank)) {
        if (j < replacedIndexCount && i == indexTensorDims[j]) {
          j++;
          continue;
        }
        resultShape.push_back(getDimOp(rewriter, loc, input, i));
      }
    }

    Value initTensor = tensor::EmptyOp::create(
        rewriter, loc, getAsOpFoldResult(resultShape), elementType);
    SmallVector<AffineMap> indexingMaps;

    // Static size-1 index dims broadcast and map to 0 in the indexing maps.
    for (auto indexTensor : indexTensors) {
      RankedTensorType indexTensorType =
          cast<RankedTensorType>(indexTensor.getType());
      auto indexTensorShape =
          makeShapeTorchCompatible(indexTensorType.getShape());
      int rank = indexTensorShape.size();
      SmallVector<AffineExpr> indicesExpr;
      for (auto dim : llvm::seq(0, rank)) {
        if (indexTensorShape[dim] == 1) {
          indicesExpr.push_back(rewriter.getAffineConstantExpr(0));
          continue;
        }
        indicesExpr.push_back(
            rewriter.getAffineDimExpr(startIndex + broadcastRank - rank + dim));
      }
      indexingMaps.push_back(
          AffineMap::get(resultRank, 0, indicesExpr, op->getContext()));
    }

    SmallVector<AffineExpr> resultExpr;
    for (auto i : llvm::seq(0, resultRank)) {
      resultExpr.push_back(rewriter.getAffineDimExpr(i));
    }
    SmallVector<utils::IteratorType> iteratorTypes(
        resultRank, utils::IteratorType::parallel);

    indexingMaps.push_back(
        AffineMap::get(resultRank, 0, resultExpr, op->getContext()));

    Value finalRes =
        linalg::GenericOp::create(
            rewriter, loc, initTensor.getType(), indexTensors, initTensor,
            indexingMaps, iteratorTypes,
            [&](OpBuilder &b, Location loc, ValueRange args) {
              SmallVector<Value> extractionIndices;
              if (contiguous) {
                for (auto i : llvm::seq(0, firstIndexDim)) {
                  extractionIndices.push_back(
                      linalg::IndexOp::create(b, loc, i));
                }
                for (auto i : llvm::seq(0, (int)indexTensorDims.size())) {
                  extractionIndices.push_back(castIntToIndex(
                      b, loc,
                      makeIndexValuePositive(b, loc, args[i], input,
                                             extractionIndices.size())));
                }
                for (auto i :
                     llvm::seq((int)extractionIndices.size(), inputRank)) {
                  extractionIndices.push_back(linalg::IndexOp::create(
                      b, loc, i + broadcastRank - replacedIndexCount));
                }
              } else {
                int indexCount = 0, unchanged = 0;
                for (auto i : llvm::seq(0, inputRank)) {
                  if (indexCount < replacedIndexCount &&
                      i == indexTensorDims[indexCount]) {
                    extractionIndices.push_back(castIntToIndex(
                        b, loc,
                        makeIndexValuePositive(b, loc, args[indexCount++],
                                               input,
                                               extractionIndices.size())));
                    continue;
                  }
                  extractionIndices.push_back(linalg::IndexOp::create(
                      b, loc, broadcastRank + unchanged));
                  unchanged++;
                }
              }
              Value extractedElement =
                  tensor::ExtractOp::create(b, loc, input, extractionIndices);
              linalg::YieldOp::create(b, loc, extractedElement);
            })
            .getResult(0);

    rewriter.replaceOpWithNewOp<tensor::CastOp>(op, resultType, finalRes);
    return success();
  }
};
} // namespace

// `getScaleFactor` returns the scale factor from input to output dimension.
// The `dim` and `scaledDim` are assumed to be of index and int64 type
// respectively. scale_factor = (scaled_dim // dim).
static Value getScaleFactor(OpBuilder &builder, Location loc, Value dim,
                            Value scaledDim) {
  Value dimInt = castIndexToInt64(builder, loc, dim);
  Value scaleFactorInt =
      arith::CeilDivSIOp::create(builder, loc, scaledDim, dimInt);
  return scaleFactorInt;
}

// N, C, H, W = input_tensor.shape
// N, C, H_scaled, W_scaled = out_tensor.shape
// H_factor, W_factor = H_scaled/H, W_scaled/W

// for i in range(N):
//    for j in range(C):
//      for k in range(H_scaled):
//          for l in range(W_scaled):
//              out_tensor[i, j, k, l] = input[i, j, k//H_factor, l//W_factor]

namespace {
class ConvertAtenUpsampleNearest2dOp
    : public OpConversionPattern<AtenUpsampleNearest2dOp> {

public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(AtenUpsampleNearest2dOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    Location loc = op->getLoc();
    Value input = adaptor.getSelf();

    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    auto inputType = cast<RankedTensorType>(input.getType());
    auto inputRank = inputType.getRank();
    Type elementType = inputType.getElementType();

    SmallVector<Value> dims = getTensorSizes(rewriter, loc, input);
    SmallVector<Value, 2> scaleFactorsInt;

    // The dimension at which the scaling starts.
    unsigned hDimOffset = 2;

    Value originalHeight = dims[hDimOffset];
    Value originalWidth = dims[hDimOffset + 1];

    SmallVector<Value, 2> outputSizeTorchInt;
    if (!getListConstructElements(op.getOutputSize(), outputSizeTorchInt))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: the output_size is not constructed from "
              "ListConstruct");
    SmallVector<Value, 2> outputSizeIntValues;
    outputSizeIntValues = getTypeConvertedValues(
        rewriter, loc, getTypeConverter(), outputSizeTorchInt);

    if (!isa<Torch::NoneType>(op.getScalesH().getType())) {
      // Convert float values to int values.
      // int_value = (int64_t)ceil(float_value)
      Value ceilVal = math::CeilOp::create(rewriter, loc, adaptor.getScalesH());
      Value intVal = arith::FPToSIOp::create(rewriter, loc,
                                             rewriter.getI64Type(), ceilVal);
      scaleFactorsInt.push_back(intVal);
    } else {
      auto scaleFactorVal =
          getScaleFactor(rewriter, loc, originalHeight, outputSizeIntValues[0]);
      scaleFactorsInt.push_back(scaleFactorVal);
    }

    if (!isa<Torch::NoneType>(op.getScalesW().getType())) {
      // Convert float values to int values.
      // int_value = (int64_t)ceil(float_value)
      Value ceilVal = math::CeilOp::create(rewriter, loc, adaptor.getScalesW());
      Value intVal = arith::FPToSIOp::create(rewriter, loc,
                                             rewriter.getI64Type(), ceilVal);
      scaleFactorsInt.push_back(intVal);
    } else {
      auto scaleFactorVal =
          getScaleFactor(rewriter, loc, originalWidth, outputSizeIntValues[1]);
      scaleFactorsInt.push_back(scaleFactorVal);
    }

    // The output size is always as provided by `output_size`. However, the
    // scaling is determined by the `scales_h` and `scales_w` if provided.
    dims[hDimOffset] = castIntToIndex(rewriter, loc, outputSizeIntValues[0]);
    dims[hDimOffset + 1] =
        castIntToIndex(rewriter, loc, outputSizeIntValues[1]);

    Value outTensor = tensor::EmptyOp::create(
        rewriter, loc, getAsOpFoldResult(dims), elementType);

    AffineMap idMap = rewriter.getMultiDimIdentityMap(inputRank);
    SmallVector<utils::IteratorType> iteratorTypes(
        inputRank, utils::IteratorType::parallel);

    Value finalRes =
        linalg::GenericOp::create(
            rewriter, loc, outTensor.getType(), ValueRange{}, outTensor,
            /*indexingMaps=*/idMap,
            /*iteratorTypes=*/iteratorTypes,
            [&](OpBuilder &b, Location loc, ValueRange args) {
              SmallVector<Value> indices;
              for (unsigned i = 0; i < inputRank; i++)
                indices.push_back(linalg::IndexOp::create(b, loc, i));

              for (unsigned i = 0; i < (inputRank - hDimOffset); i++)
                indices[i + hDimOffset] = arith::FloorDivSIOp::create(
                    b, loc, indices[i + hDimOffset],
                    castIntToIndex(rewriter, loc, scaleFactorsInt[i]));

              Value retVal = tensor::ExtractOp::create(b, loc, input, indices);
              linalg::YieldOp::create(b, loc, retVal);
            })
            .getResult(0);

    rewriter.replaceOpWithNewOp<tensor::CastOp>(op, resultType, finalRes);
    return success();
  }
};
} // namespace

static Value getGradOutputValue(OpBuilder &builder, Location loc,
                                Value gradOutput, Type gradOutputElemType,
                                Value numBatch, Value numChannel,
                                Value inputIndexH, Value inputIndexW,
                                Value kernelIndexH, Value kernelIndexW,
                                SmallVector<Value> &gradOutputSizeIndexValues,
                                SmallVector<Value, 2> &scaleFactorsIntValues) {
  Value constantOne = arith::ConstantIndexOp::create(builder, loc, 1);

  Value outputIndexH = arith::MulIOp::create(
      builder, loc, inputIndexH,
      castIntToIndex(builder, loc, scaleFactorsIntValues[0]));
  outputIndexH =
      arith::AddIOp::create(builder, loc, outputIndexH, kernelIndexH);

  Value outputIndexW = arith::MulIOp::create(
      builder, loc, inputIndexW,
      castIntToIndex(builder, loc, scaleFactorsIntValues[1]));
  outputIndexW =
      arith::AddIOp::create(builder, loc, outputIndexW, kernelIndexW);

  // Handling corner cases.
  Value gradOutputHMinusOne = arith::SubIOp::create(
      builder, loc, gradOutputSizeIndexValues[2], constantOne);
  Value predH = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::sle,
                                      outputIndexH, gradOutputHMinusOne);
  outputIndexH = arith::SelectOp::create(builder, loc, predH, outputIndexH,
                                         gradOutputHMinusOne);

  Value gradOutputWMinusOne = arith::SubIOp::create(
      builder, loc, gradOutputSizeIndexValues[3], constantOne);
  Value predW = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::sle,
                                      outputIndexW, gradOutputWMinusOne);
  outputIndexW = arith::SelectOp::create(builder, loc, predW, outputIndexW,
                                         gradOutputWMinusOne);

  Value gradOutputValue = tensor::ExtractOp::create(
      builder, loc, gradOutput,
      ValueRange{numBatch, numChannel, outputIndexH, outputIndexW});
  Value constantZero =
      arith::ConstantOp::create(builder, loc, builder.getF32FloatAttr(0.0));
  Value pred = arith::AndIOp::create(builder, loc, predH, predW);
  Value result = arith::SelectOp::create(
      builder, loc, pred, gradOutputValue,
      convertScalarToDtype(builder, loc, constantZero, gradOutputElemType));

  return result;
}

// The implementation of the `aten.upsample_nearest2d_backward.vec` op's
// lowering is as follows:
// gradOutput: Tensor of size [n, c, oh, ow]
// outTensor: Tensor of size [n, c, ih, iw], initialized with zero
// kh = ceil(oh/ih), kw = ceil(ow/iw)
//
// for i in range(n):
//   for j in range(c):
//     for p in range(ih):
//       for q in range(iw):
//         for x in range(kh):
//           for y in range(kw):
//             outTensor[i, j, p, q] += gradOutput[i, j, (p*kh)+x, (q*kw)+y]
namespace {
class ConvertAtenUpsampleNearest2dBackwardOp
    : public OpConversionPattern<AtenUpsampleNearest2dBackwardOp> {

public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(AtenUpsampleNearest2dBackwardOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    Location loc = op->getLoc();
    Value gradOutput = adaptor.getGradOutput();

    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    auto gradOutputType = cast<RankedTensorType>(gradOutput.getType());
    auto gradOutputRank = gradOutputType.getRank();
    Type elementType = gradOutputType.getElementType();

    SmallVector<Value> gradOutputSizeIndexValues =
        getTensorSizes(rewriter, loc, gradOutput);
    SmallVector<Value> gradOutputSizeIntValues =
        castIndexVectorToInt64Vector(rewriter, loc, gradOutputSizeIndexValues);

    SmallVector<Value, 4> inputSizeTorchInt;
    if (!getListConstructElements(op.getInputSize(), inputSizeTorchInt))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: the input_size is not constructed from "
              "ListConstruct");
    SmallVector<Value, 4> inputSizeIntValues;
    inputSizeIntValues = getTypeConvertedValues(
        rewriter, loc, getTypeConverter(), inputSizeTorchInt);

    // The dimension at which the scaling starts.
    unsigned hDimOffset = 2;

    SmallVector<Value, 2> scaleFactorsFloatValues;
    if (!isa<Torch::NoneType>(op.getScalesH().getType())) {
      scaleFactorsFloatValues.push_back(adaptor.getScalesH());
    } else {
      auto scaleFactorVal = arith::DivFOp::create(
          rewriter, loc,
          convertScalarToDtype(rewriter, loc,
                               gradOutputSizeIntValues[hDimOffset],
                               mlir::Float32Type::get(op->getContext())),
          convertScalarToDtype(rewriter, loc, inputSizeIntValues[hDimOffset],
                               mlir::Float32Type::get(op->getContext())));
      scaleFactorsFloatValues.push_back(scaleFactorVal);
    }

    if (!isa<Torch::NoneType>(op.getScalesW().getType())) {
      scaleFactorsFloatValues.push_back(adaptor.getScalesW());
    } else {
      auto scaleFactorVal = arith::DivFOp::create(
          rewriter, loc,
          convertScalarToDtype(rewriter, loc,
                               gradOutputSizeIntValues[hDimOffset + 1],
                               mlir::Float32Type::get(op->getContext())),
          convertScalarToDtype(rewriter, loc,
                               inputSizeIntValues[hDimOffset + 1],
                               mlir::Float32Type::get(op->getContext())));
      scaleFactorsFloatValues.push_back(scaleFactorVal);
    }

    SmallVector<Value, 2> scaleFactorsIntValues;
    for (auto v : scaleFactorsFloatValues)
      scaleFactorsIntValues.push_back(convertScalarToDtype(
          rewriter, loc, math::CeilOp::create(rewriter, loc, v),
          mlir::IntegerType::get(op->getContext(), 64)));

    Value outTensor = createZeroInitTensor(
        rewriter, loc,
        castIntVectorToIndexVector(rewriter, loc, inputSizeIntValues),
        elementType);

    Value kernelTensor =
        tensor::EmptyOp::create(rewriter, loc,
                                getAsOpFoldResult(castIntVectorToIndexVector(
                                    rewriter, loc, scaleFactorsIntValues)),
                                elementType);
    unsigned kernelRank = scaleFactorsIntValues.size();

    SmallVector<AffineExpr> affineExprs;
    for (unsigned i = 0; i < gradOutputRank; i++)
      affineExprs.push_back(rewriter.getAffineDimExpr(i));

    AffineMap outputMap =
        AffineMap::get(gradOutputRank + kernelRank,
                       /*symbolCount=*/0, affineExprs, op->getContext());

    affineExprs.clear();
    for (unsigned i = gradOutputRank; i < gradOutputRank + kernelRank; i++)
      affineExprs.push_back(rewriter.getAffineDimExpr(i));

    AffineMap kernelMap =
        AffineMap::get(gradOutputRank + kernelRank,
                       /*symbolCount=*/0, affineExprs, op->getContext());

    SmallVector<AffineMap> indexingMaps{kernelMap, outputMap};
    SmallVector<utils::IteratorType> iteratorTypes(
        gradOutputRank, utils::IteratorType::parallel);
    iteratorTypes.push_back(utils::IteratorType::reduction);
    iteratorTypes.push_back(utils::IteratorType::reduction);

    Value finalRes =
        linalg::GenericOp::create(
            rewriter, loc, outTensor.getType(), ValueRange{kernelTensor},
            ValueRange{outTensor},
            /*indexingMaps=*/indexingMaps,
            /*iteratorTypes=*/iteratorTypes,
            [&](OpBuilder &b, Location loc, ValueRange args) {
              Value n = linalg::IndexOp::create(rewriter, loc, 0);
              Value c = linalg::IndexOp::create(rewriter, loc, 1);
              Value ih = linalg::IndexOp::create(rewriter, loc, 2);
              Value iw = linalg::IndexOp::create(rewriter, loc, 3);
              Value kh = linalg::IndexOp::create(rewriter, loc, 4);
              Value kw = linalg::IndexOp::create(rewriter, loc, 5);
              Value accValue = getGradOutputValue(
                  rewriter, loc, gradOutput, elementType, n, c, ih, iw, kh, kw,
                  gradOutputSizeIndexValues, scaleFactorsIntValues);
              Value outputVal = args[1];
              outputVal =
                  arith::AddFOp::create(rewriter, loc, outputVal, accValue);
              linalg::YieldOp::create(b, loc, outputVal);
            })
            ->getResult(0);

    rewriter.replaceOpWithNewOp<tensor::CastOp>(op, resultType, finalRes);
    return success();
  }
};
} // namespace

void mlir::torch::torch_to_linalg::
    populateIndirectDataMovementPatternsAndLegality(
        TypeConverter &typeConverter, RewritePatternSet &patterns,
        ConversionTarget &target) {
  MLIRContext *context = patterns.getContext();
  target.addIllegalOp<AtenGatherOp>();
  patterns.add<ConvertAtenGatherOp>(typeConverter, context);
  target.addIllegalOp<AtenEmbeddingOp>();
  patterns.add<ConvertAtenEmbeddingOp>(typeConverter, context);
  target.addIllegalOp<AtenIndexSelectOp>();
  patterns.add<ConvertAtenIndexSelectOp>(typeConverter, context);
  target.addIllegalOp<AtenIndexTensorHackedTwinOp>();
  patterns.add<ConvertAtenIndexTensorHackedTwinOp>(typeConverter, context);
  target.addIllegalOp<AtenEmbeddingBagPaddingIdxOp>();
  patterns.add<ConvertAtenEmbeddingBagPaddingIdxOp>(typeConverter, context);
  target.addIllegalOp<AtenUpsampleNearest2dOp>();
  patterns.add<ConvertAtenUpsampleNearest2dOp>(typeConverter, context);
  target.addIllegalOp<AtenUpsampleNearest2dBackwardOp>();
  patterns.add<ConvertAtenUpsampleNearest2dBackwardOp>(typeConverter, context);
}
