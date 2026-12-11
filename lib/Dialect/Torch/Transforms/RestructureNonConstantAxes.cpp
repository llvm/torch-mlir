//===- RestructureNonConstantAxes.cpp --------------------------------*-
// C++-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "torch-mlir/Conversion/Utils/Utils.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Transforms/Passes.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "torch-lower-to-backend-contract"

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;
namespace mlir::torch::Torch {

#define GEN_PASS_DEF_RESTRUCTURENONCONSTANTAXES
#include "torch-mlir/Dialect/Torch/Transforms/Passes.h.inc"

namespace {

template <typename SrcOp>
class ConstantifyDimArgument : public OpRewritePattern<SrcOp> {
public:
  using OpRewritePattern<SrcOp>::OpRewritePattern;

  bool isDimConstant(SrcOp op) const {
    SmallVector<int64_t> dimList;
    int64_t dim;
    return matchPattern(op.getDim(), m_TorchListOfConstantInts(dimList)) ||
           matchPattern(op.getDim(), m_TorchConstantInt(&dim));
  }

  /*
  This function renders the reduction dim constant by reshaping the input tensor
  such that the dim argument is the middle dimension.

  For example, if the input tensor has shape [3,4,5,6,7] and the dim argument is
  -2, the input tensor is reshaped to [3,4,5,6,7] -> [12,5,42], the reduction
  operation is applied, and the result is reshaped back to [3,4,1,6,7].

  Since we don't know the dim argument at compile time, we need to compute the
  arguments to the reshape op at runtime. We do this by computing the new shape
  of the tensor by multiplying the shapes of the tensor before and after the dim
  argument, and then reshaping the tensor to this new shape.
  */
  LogicalResult matchAndRewrite(SrcOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op->getLoc();

    Value self = op.getSelf();
    Value dim = op.getDim();

    if (isDimConstant(op)) {
      return rewriter.notifyMatchFailure(op,
                                         "dim argument is already constant");
    }

    if (isa<Torch::NoneType>(dim.getType())) {
      return rewriter.notifyMatchFailure(
          op, "RestructureNonConstantAxes does not support None dim");
    }

    // keepdim=false drops the reduced axis, so the result rank is one lower
    // than the input rank.
    ValueTensorType selfTy =
        llvm::cast<ValueTensorType>(op.getSelf().getType());
    ValueTensorType resultTy =
        llvm::cast<ValueTensorType>(op.getResult().getType());
    bool keepdimIsFalse =
        selfTy.hasSizes() && resultTy.hasSizes() &&
        selfTy.getSizes().size() != resultTy.getSizes().size();

    Type intType = rewriter.getType<Torch::IntType>();
    Type boolType = rewriter.getType<Torch::BoolType>();
    auto createInt = [&](int value) {
      return Torch::ConstantIntOp::create(
          rewriter, loc, intType,
          rewriter.getIntegerAttr(rewriter.getIntegerType(64), value));
    };
    Value zero = createInt(0);
    Value one = createInt(1);

    // handle when dim is a single element list
    bool oldDimIsList = isa<Torch::ListType>(dim.getType());
    if (oldDimIsList) {
      Value len = Torch::AtenLenTOp::create(rewriter, loc, intType, dim);
      Value dimListIsLengthOne =
          Torch::AtenEqIntOp::create(rewriter, loc, boolType, len, one);
      Torch::RuntimeAssertOp::create(
          rewriter, loc, dimListIsLengthOne,
          rewriter.getStringAttr("RestructureNonConstantAxes does not support "
                                 "dim lists with more than one element"));
      dim =
          Torch::Aten__Getitem__TOp::create(rewriter, loc, intType, dim, zero);
    }

    // Normalize negative dim
    Value rank = Torch::AtenDimOp::create(rewriter, loc, intType, self);
    Value isNegative = Torch::AtenLtIntOp::create(rewriter, loc, dim, zero);
    Value rankOffset = Torch::AtenMulIntOp::create(
        rewriter, loc, intType,
        Torch::AtenIntBoolOp::create(rewriter, loc, intType, isNegative), rank);
    dim = Torch::AtenAddIntOp::create(rewriter, loc, intType, dim, rankOffset);

    auto createConditionalMult = [&](Value self, Value multiplier,
                                     Value condition) {
      // compute:
      // result = codition ? (self * multiplier) : self
      // via
      // result = self * (1 + (multiplier - 1) * condition)
      // which translates to:

      // result = multiplier - 1
      Value result = Torch::AtenSubIntOp::create(rewriter, loc, intType,
                                                 multiplier, createInt(1));
      // result = result * condition
      result = Torch::AtenMulIntOp::create(rewriter, loc, intType, result,
                                           condition);
      // result = result + 1
      result = Torch::AtenAddIntOp::create(rewriter, loc, intType, result,
                                           createInt(1));
      // result = self * result
      result =
          Torch::AtenMulIntOp::create(rewriter, loc, intType, self, result);
      return result;
    };

    // new shape = [beforeDim, dimSize, afterDim]
    Value beforeProd = createInt(1);
    Value afterProd = createInt(1);
    Value dimSize = createInt(1);

    for (size_t i = 0; i < selfTy.getSizes().size(); ++i) {
      Value idx = createInt(i);
      Value size =
          Torch::AtenSizeIntOp::create(rewriter, loc, intType, self, idx);

      Value isBeforeDim =
          Torch::AtenLtIntOp::create(rewriter, loc, boolType, idx, dim);
      isBeforeDim =
          Torch::AtenIntBoolOp::create(rewriter, loc, intType, isBeforeDim);
      Value isAfterDim =
          Torch::AtenGtIntOp::create(rewriter, loc, boolType, idx, dim);
      isAfterDim =
          Torch::AtenIntBoolOp::create(rewriter, loc, intType, isAfterDim);

      Value isEqualToDim =
          Torch::AtenEqIntOp::create(rewriter, loc, boolType, idx, dim);
      isEqualToDim =
          Torch::AtenIntBoolOp::create(rewriter, loc, intType, isEqualToDim);
      dimSize = createConditionalMult(dimSize, size, isEqualToDim);

      beforeProd = createConditionalMult(beforeProd, size, isBeforeDim);
      afterProd = createConditionalMult(afterProd, size, isAfterDim);
    }

    Value newShape = Torch::PrimListConstructOp::create(
        rewriter, loc, rewriter.getType<Torch::ListType>(intType),
        ValueRange{beforeProd, dimSize, afterProd});

    // Reshape input
    auto newSelfTy = selfTy.getWithSizesAndDtype(
        SmallVector<int64_t>{Torch::kUnknownSize, Torch::kUnknownSize,
                             Torch::kUnknownSize},
        selfTy.getDtype());
    Value reshapedSelf =
        Torch::AtenViewOp::create(rewriter, loc, newSelfTy, self, newShape);

    // Force keepdim=true so the rewritten reduction preserves rank; the views
    // below then restore the original lower rank.
    Value forcedKeepdim;
    if (keepdimIsFalse)
      forcedKeepdim = Torch::ConstantBoolOp::create(rewriter, loc, true);

    // construct new operange range where self is replaced with reshapedSelf
    // tensor, and dim is replaced with 1
    Value newDim;
    if (oldDimIsList) {
      newDim = Torch::PrimListConstructOp::create(
          rewriter, loc, rewriter.getType<Torch::ListType>(intType),
          ValueRange{one});
    } else {
      newDim = one;
    }
    ValueRange oldOperands = op->getOperands();
    SmallVector<Value> newOperandsVect;
    for (size_t i = 0; i < oldOperands.size(); ++i) {
      if (oldOperands[i] == op.getSelf()) {
        newOperandsVect.push_back(reshapedSelf);
      } else if (oldOperands[i] == op.getDim()) {
        newOperandsVect.push_back(newDim);
      } else if (keepdimIsFalse && oldOperands[i] == op.getKeepdim()) {
        newOperandsVect.push_back(forcedKeepdim);
      } else {
        newOperandsVect.push_back(oldOperands[i]);
      }
    }
    ValueRange newOperands = ValueRange(newOperandsVect);

    // construct new reduction op result type
    ValueTensorType newResultTy =
        cast<ValueTensorType>(resultTy.getWithSizesAndDtype(
            SmallVector<int64_t>{Torch::kUnknownSize, 1, Torch::kUnknownSize},
            resultTy.getDtype()));

    Value newReductionOp =
        SrcOp::create(rewriter, loc, newResultTy, newOperands, op->getAttrs());

    // Reshape the result back to original shape.
    Type resultListTy = rewriter.getType<Torch::ListType>(intType);
    auto createShape = [&](ArrayRef<Value> values) {
      return Torch::PrimListConstructOp::create(rewriter, loc, resultListTy,
                                                values);
    };

    SmallVector<Value> resultShapeValues;
    for (auto d : resultTy.getSizes())
      resultShapeValues.push_back(createInt(d));
    Value resultShape = createShape(resultShapeValues);

    if (!keepdimIsFalse) {
      // keepdim=true: the reduction result already has the original shape.
      Value result = Torch::AtenViewOp::create(
          rewriter, loc, op.getResult().getType(), newReductionOp, resultShape);
      rewriter.replaceOp(op, result);
      return success();
    }

    // keepdim=false: the reduction result has rank 3, so first reshape it to a
    // statically shaped [result_sizes..., 1] and then drop the trailing 1.
    // Doing the rank reduction from a static source lets the final view be
    // proven valid, whereas collapsing the dynamic rank-3 result directly
    // requires a runtime assert.
    SmallVector<int64_t> keepdimStaticSizes(resultTy.getSizes().begin(),
                                            resultTy.getSizes().end());
    keepdimStaticSizes.push_back(1);
    auto keepdimTy = cast<ValueTensorType>(
        resultTy.getWithSizesAndDtype(keepdimStaticSizes, resultTy.getDtype()));

    SmallVector<Value> keepdimShapeValues(resultShapeValues);
    keepdimShapeValues.push_back(one);
    Value keptResult =
        Torch::AtenViewOp::create(rewriter, loc, keepdimTy, newReductionOp,
                                  createShape(keepdimShapeValues));

    Value result = Torch::AtenViewOp::create(
        rewriter, loc, op.getResult().getType(), keptResult, resultShape);

    rewriter.replaceOp(op, result);
    return success();
  };
};

template <typename... OpTypes>
void addConstantifyDimArgumentPatterns(RewritePatternSet &patterns,
                                       MLIRContext *context) {
  // simple variadic template to sugar up adding the patterns
  (patterns.add<ConstantifyDimArgument<OpTypes>>(context), ...);
}

void populateRestructureNonConstantAxesPattern(RewritePatternSet &patterns,
                                               MLIRContext *context) {
  // these are the reduction ops with a dim argument

  addConstantifyDimArgumentPatterns<
      // not supported because they have multiple results
      // AtenMaxDimOp,
      // AtenMinDimOp,
      AtenSumDimIntListOp, AtenAllDimOp, AtenLinalgVectorNormOp,
      AtenFrobeniusNormDimOp>(patterns, context);
}

class RestructureNonConstantAxesPass
    : public impl::RestructureNonConstantAxesBase<
          RestructureNonConstantAxesPass> {
public:
  RestructureNonConstantAxesPass() = default;

  void runOnOperation() override {
    MLIRContext *context = &getContext();

    RewritePatternSet patterns(context);

    populateRestructureNonConstantAxesPattern(patterns, context);

    // TODO: Debug visitation order to make this more efficient.
    // A single linear scan should suffice.
    wrapPatternsWithForwarding(patterns);
    auto listener = createConversionForwardingListener();
    GreedyRewriteConfig config;
    config.setUseTopDownTraversal(true);
    config.setMaxIterations(GreedyRewriteConfig::kNoLimit);
    config.setListener(listener.get());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      return signalPassFailure();
    }
  }
};
} // namespace

std::unique_ptr<OperationPass<func::FuncOp>>
createRestructureNonConstantAxesPass() {
  return std::make_unique<RestructureNonConstantAxesPass>();
}

} // namespace mlir::torch::Torch
