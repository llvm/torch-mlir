//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Traits.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "torch-mlir/Conversion/Utils/Utils.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/Torch/Transforms/Passes.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include <cstdint>
#include <set>
using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;
namespace mlir::torch::Torch {

#define GEN_PASS_DECL_DECOMPOSECOMPLEXOPS
#define GEN_PASS_DEF_DECOMPOSECOMPLEXOPS
#include "torch-mlir/Dialect/Torch/Transforms/Passes.h.inc"

// Helper function to check whether the `dtype` is None or Float type.
static bool isNoneOrFloatDtype(MLIRContext *context, Value dtype) {
  if (isa<Torch::NoneType>(dtype.getType()))
    return true;
  int64_t dtypeInt;
  if (!matchPattern(dtype, m_TorchConstantInt(&dtypeInt)))
    return false;
  FailureOr<Type> resDtype =
      getTypeForScalarType(context, (torch_upstream::ScalarType)dtypeInt);
  if (failed(resDtype))
    return false;
  return isa<mlir::FloatType>(*resDtype);
}

// Helper function to compute the return type of the reduction function.
// `dim` specifies the dimension to reduce and `keepDim` preserves the rank of
// the input tensor.
static Type computeReductionType(PatternRewriter &rewriter, Operation *op,
                                 BaseTensorType tensorType, Value dim,
                                 bool keepDim) {
  SmallVector<int64_t> sizes;
  int64_t dimInt;
  if (tensorType.hasSizes()) {
    ArrayRef<int64_t> inputShape = tensorType.getSizes();
    int64_t inputRank = inputShape.size();
    if (matchPattern(dim, m_TorchConstantInt(&dimInt))) {
      dimInt = toPositiveDim(dimInt, inputRank);
      if (!isValidDim(dimInt, inputRank)) {
        (void)rewriter.notifyMatchFailure(op, "dim is not a valid dim");
        return nullptr;
      }
      sizes.append(inputShape.begin(), inputShape.end());
      // The dimension to be reduced is set to 1 when `keepDim` is true else it
      // is removed.
      if (keepDim)
        sizes[dimInt] = 1;
      else
        sizes.erase(sizes.begin() + dimInt);
    } else {
      unsigned reducedRank = keepDim ? inputRank : inputRank - 1;
      sizes.resize(reducedRank, kUnknownSize);
    }
  }

  Type resultType = tensorType.getWithSizesAndDtypeAndSparsity(
      !tensorType.hasSizes() ? std::optional<ArrayRef<int64_t>>()
                             : llvm::ArrayRef(sizes),
      tensorType.getOptionalDtype(), tensorType.getOptionalSparsity());
  return resultType;
}

// Reduction function to calculate sum along given `dim`.
static Value createSumAlongDimension(PatternRewriter &rewriter, Location loc,
                                     Operation *op, Value input, Value dim,
                                     bool keepDim) {
  Value dimList = PrimListConstructOp::create(
      rewriter, loc, Torch::ListType::get(dim.getType()), dim);
  Value keepDimCst = ConstantBoolOp::create(rewriter, loc, keepDim);
  Value dtype = ConstantNoneOp::create(rewriter, loc);
  Type resultType = computeReductionType(
      rewriter, op, cast<BaseTensorType>(input.getType()), dim, keepDim);
  if (!resultType)
    return nullptr;
  return AtenSumDimIntListOp::create(rewriter, loc, resultType, input, dimList,
                                     keepDimCst, dtype);
}

// Reduction function to calculate max along given `dim`.
static Value createMaxAlongDimension(PatternRewriter &rewriter, Location loc,
                                     Operation *op, Value input, Value dim,
                                     bool keepDim) {
  Value keepDimCst = ConstantBoolOp::create(rewriter, loc, keepDim);
  BaseTensorType valueType = cast<BaseTensorType>(computeReductionType(
      rewriter, op, cast<BaseTensorType>(input.getType()), dim, keepDim));
  if (!valueType)
    return nullptr;
  BaseTensorType indexType =
      cast<BaseTensorType>(valueType.getWithSizesAndDtype(
          !valueType.hasSizes() ? std::optional<ArrayRef<int64_t>>()
                                : llvm::ArrayRef(valueType.getSizes()),
          IntegerType::get(op->getContext(), 64, IntegerType::Signed)));
  return AtenMaxDimOp::create(rewriter, loc, valueType, indexType, input, dim,
                              keepDimCst)
      .getValues();
}

// Reduction function to calculate min along given `dim`.
static Value createMinAlongDimension(PatternRewriter &rewriter, Location loc,
                                     Operation *op, Value input, Value dim,
                                     bool keepDim) {
  Value keepDimCst = ConstantBoolOp::create(rewriter, loc, keepDim);
  BaseTensorType valueType = cast<BaseTensorType>(computeReductionType(
      rewriter, op, cast<BaseTensorType>(input.getType()), dim, keepDim));
  if (!valueType)
    return nullptr;
  BaseTensorType indexType =
      cast<BaseTensorType>(valueType.getWithSizesAndDtype(
          !valueType.hasSizes() ? std::optional<ArrayRef<int64_t>>()
                                : llvm::ArrayRef(valueType.getSizes()),
          IntegerType::get(op->getContext(), 64, IntegerType::Signed)));
  return AtenMinDimOp::create(rewriter, loc, valueType, indexType, input, dim,
                              keepDimCst)
      .getValues();
}

// Helper for creating `aten::sub_tensor_op`.
static Value createTensorSub(PatternRewriter &rewriter, Location loc,
                             Type tensorType, Value lhs, Value rhs) {
  Value alpha =
      ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1));
  Value sub =
      AtenSubTensorOp::create(rewriter, loc, tensorType, lhs, rhs, alpha);
  return sub;
}

// Share code between `softmax_backward` and `log_softmax_backward` ops.
// Returns x - y * sum(z, dim).
static Value createSoftmaxBackwardCommonKernel(PatternRewriter &rewriter,
                                               Location loc, Operation *op,
                                               Type tensorType, Value x,
                                               Value y, Value z, Value dim) {
  Value sum =
      createSumAlongDimension(rewriter, loc, op, z, dim, /*keepDim=*/true);
  if (!sum)
    return nullptr;
  auto broadcastSizeType =
      Torch::ListType::get(Torch::IntType::get(op->getContext()));
  Value broadcastSize = AtenSizeOp::create(rewriter, loc, broadcastSizeType, z);
  Value sumBroadcast =
      AtenBroadcastToOp::create(rewriter, loc, tensorType, sum, broadcastSize);
  Value temp =
      AtenMulTensorOp::create(rewriter, loc, tensorType, y, sumBroadcast);

  Value sub = createTensorSub(rewriter, loc, tensorType, x, temp);
  return sub;
}

static SmallVector<int64_t> computeDimsOrderForMoveDim(int64_t srcDimInt,
                                                       int64_t dstDimInt,
                                                       unsigned inputRank) {
  llvm::iota_range<int64_t> dimsOrderIR(0, inputRank, /*inclusive=*/false);
  SmallVector<int64_t> dimsOrder(dimsOrderIR.begin(), dimsOrderIR.end());
  dimsOrder.erase(dimsOrder.begin() + srcDimInt);
  dimsOrder.insert(dimsOrder.begin() + dstDimInt, srcDimInt);
  return dimsOrder;
}

static bool
rewriteEquationWithEllipsisSlicing(std::string &equation,
                                   SmallVector<int64_t> &inputRanks) {
  // split equation into input and result
  size_t arrowPos = equation.find("->");
  if (arrowPos == std::string::npos) {
    return false;
  }
  std::string inputStr = equation.substr(0, arrowPos);
  std::string resultStr = equation.substr(arrowPos + 2);

  // split input into tokens
  SmallVector<std::string> inputTokens;
  size_t start = 0;
  size_t end = 0;
  std::set<char> usedTokens;
  while (end < inputStr.size()) {
    end = inputStr.find(",", start);
    if (end == std::string::npos) {
      end = inputStr.size();
    }
    std::string token = inputStr.substr(start, end - start);
    inputTokens.push_back(token);
    start = end + 1;
  }
  if (inputTokens.size() != inputRanks.size()) {
    return false;
  }

  // find the rank which ellipsis represents, and max ellipsis rank because a
  // tensor can be broadcasted
  SmallVector<int64_t> ellipsisRanks;
  int maxEllipsisRank = 0;
  for (const auto &[token, inputRank] : llvm::zip(inputTokens, inputRanks)) {
    int explictRank = 0;
    for (auto c : token) {
      if (std::isalpha(c)) {
        usedTokens.insert(c);
        explictRank++;
      } else if (c == '.' || c == ' ') {
        continue;
      } else {
        return false;
      }
    }
    int ellipsisRank = inputRank - explictRank;
    if (ellipsisRank > maxEllipsisRank) {
      maxEllipsisRank = ellipsisRank;
    }
    if (ellipsisRank < 0) {
      return false;
    }
    ellipsisRanks.push_back(inputRank - explictRank);
  }

  auto isTokenUsed = [&usedTokens](char c) {
    return usedTokens.find(c) != usedTokens.end();
  };
  std::string ellipsisToken;
  int usedCount = 0;
  // Iterate over the alphabet to create a new token for ellipsis
  for (char c = 'a'; c <= 'z'; ++c) {
    if (!isTokenUsed(c)) {
      ellipsisToken.push_back(c);
      usedCount++;
      if (usedCount == maxEllipsisRank) {
        break;
      }
    }
  }

  // replace ellipsis with ellipsisToken
  for (size_t i = 0; i < inputTokens.size(); i++) {
    size_t ellipsisPos = inputTokens[i].find("...");
    if (ellipsisPos == std::string::npos) {
      continue;
    }
    if (ellipsisRanks[i] == maxEllipsisRank) {
      inputTokens[i].replace(ellipsisPos, 3, ellipsisToken);
    } else if (ellipsisRanks[i] == 0) {
      inputTokens[i].replace(ellipsisPos, 3, "");
    } else {
      inputTokens[i].replace(
          ellipsisPos, 3,
          ellipsisToken.substr(ellipsisToken.size() - ellipsisRanks[i]));
    }
  }

  // replace ellipsis in result
  size_t ellipsisPos = resultStr.find("...");
  if (ellipsisPos != std::string::npos) {
    resultStr.replace(ellipsisPos, 3, ellipsisToken);
  }

  // join input and result
  equation = llvm::join(inputTokens, ",") + " -> " + resultStr;
  return true;
}

static bool parseEquation(const std::string &equation,
                          SmallVector<SmallVector<char>> &inputTokens,
                          SmallVector<char> &resultTokens) {
  SmallVector<char> inputToken;
  size_t index = 0;
  enum EquationVariable { kIsInput, kIsResult };
  EquationVariable currentVariable = kIsInput;
  while (index < equation.size()) {
    if (std::isalpha(equation[index])) {
      if (currentVariable == kIsInput) {
        inputToken.push_back(equation[index]);
      } else {
        resultTokens.push_back(equation[index]);
      }
    } else if (equation[index] == ',') {
      inputTokens.push_back(inputToken);
      inputToken.clear();
    } else if ((index < (equation.size() - 1)) &&
               (equation.substr(index, 2).find("->") != std::string::npos)) {
      inputTokens.push_back(std::move(inputToken));
      inputToken.clear();
      currentVariable = kIsResult;
      index++;
    } else if (equation[index] != ' ') {
      return false;
    }
    index++;
  }

  if (!inputToken.empty() && currentVariable == kIsInput) {
    inputTokens.push_back(std::move(inputToken));
  }

  return true;
}

static bool
diagonalizeInputAndRewriteEquation(Location loc, PatternRewriter &rewriter,
                                   std::string &equation,
                                   SmallVector<Value> &inputTensors) {
  SmallVector<char> resultTokens;
  SmallVector<SmallVector<char>> inputTokens;

  if (!parseEquation(equation, inputTokens, resultTokens)) {
    return false;
  }

  for (size_t i = 0, d = inputTokens.size(); i < d; ++i) {
    SmallVector<char> inputStr = inputTokens[i];
    Value input = inputTensors[i];

    for (size_t d0 = 0; d0 < inputStr.size(); ++d0) {
      char id = inputStr[d0];

      size_t d1;
      for (d1 = d0 + 1; d1 < inputStr.size(); d1++) {
        if (id == inputStr[d1])
          break;
      }

      // No duplicate found so we can continue.
      if (d1 == inputStr.size())
        continue;

      // Remove the ID and move to the end:
      for (size_t i = d0 + 1; i < d1; ++i)
        inputStr[i - 1] = inputStr[i];
      for (size_t i = d1 + 1, s = inputStr.size(); i < s; ++i)
        inputStr[i - 2] = inputStr[i];

      inputStr[inputStr.size() - 2] = id;
      inputStr.resize(inputStr.size() - 1);

      auto inputTy = cast<ValueTensorType>(input.getType());
      llvm::SmallVector<int64_t> newShape;
      for (size_t i = 0, s = inputTy.getSizes().size(); i < s; ++i) {
        if (i == d0 || i == d1)
          continue;
        newShape.push_back(inputTy.getSizes()[i]);
      }
      newShape.push_back(inputTy.getSizes()[d0]);

      inputTy = rewriter.getType<ValueTensorType>(newShape, inputTy.getDtype());

      Value zero = Torch::ConstantIntOp::create(rewriter, loc,
                                                rewriter.getI64IntegerAttr(0));

      Value d0Val = Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(d0));
      Value d1Val = Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(d1));

      input = AtenDiagonalOp::create(rewriter, loc, inputTy, /*input=*/input,
                                     /*offset=*/zero, /*dim1=*/d0Val,
                                     /*dim2=*/d1Val);

      // Frontmost token will have changed:
      d0--;
    }

    inputTokens[i] = inputStr;
    inputTensors[i] = input;
  }

  llvm::SmallVector<std::string> inputStrings;
  for (auto inputStr : inputTokens)
    inputStrings.emplace_back(inputStr.begin(), inputStr.end());

  std::string resultString(resultTokens.begin(), resultTokens.end());

  equation = llvm::join(inputStrings, ",");
  if (!resultString.empty())
    equation = equation + "->" + resultString;
  return true;
}

// [*batchingDims, *lhsOtherDims, *lhsReduceDims, *lhsContractingDims] =>
// [batchingDimsProd, lhsOtherDimsProd, lhsContractingDimsProd]
static Value collapseDimForMatmul(PatternRewriter &rewriter, Location loc,
                                  Value input, int64_t batchDimsLength,
                                  int64_t contractingDimsLength,
                                  int64_t otherDimsLength,
                                  int64_t reduceDimsLength, bool isLhs) {
  auto inputType = cast<ValueTensorType>(input.getType());
  auto inputRank = batchDimsLength + contractingDimsLength + otherDimsLength +
                   reduceDimsLength;
  SmallVector<OpFoldResult> inputShapeTensor;
  for (auto i = 0; i < inputRank; ++i) {
    inputShapeTensor.emplace_back(rewriter.createOrFold<AtenSizeIntOp>(
        loc, input,
        Torch::ConstantIntOp::create(rewriter, loc,
                                     rewriter.getI64IntegerAttr(i))));
  }

  SmallVector<Value> outShapeTensor;
  Value constOne = Torch::ConstantIntOp::create(rewriter, loc,
                                                rewriter.getI64IntegerAttr(1));
  auto dimOffset = 0;

  auto materializeIntFold = [&](OpFoldResult thing) {
    if (auto attr = dyn_cast<mlir::Attribute>(thing)) {
      Value result = Torch::ConstantIntOp::create(
          rewriter, loc, cast<mlir::IntegerAttr>(attr));
      return result;
    }
    return cast<mlir::Value>(thing);
  };

  auto appendDims = [&](int64_t dimLength) {
    OpFoldResult prod = getAsOpFoldResult(constOne);
    for (auto i = 0; i < dimLength; ++i) {
      prod = rewriter.createOrFold<AtenMulIntOp>(
          loc, materializeIntFold(prod),
          materializeIntFold(inputShapeTensor[i + dimOffset]));
    }
    outShapeTensor.emplace_back(materializeIntFold(prod));
    dimOffset += dimLength;
  };

  appendDims(batchDimsLength);
  if (!isLhs)
    appendDims(contractingDimsLength);
  appendDims(otherDimsLength + reduceDimsLength);
  if (isLhs)
    appendDims(contractingDimsLength);

  SmallVector<int64_t> resultShape;
  for (auto value : outShapeTensor) {
    int64_t v;
    if (matchPattern(value, m_TorchConstantInt(&v))) {
      resultShape.push_back(v);
      continue;
    }
    resultShape.push_back(Torch::kUnknownSize);
  }

  auto outShapeValue = Torch::PrimListConstructOp::create(
      rewriter, loc,
      Torch::ListType::get(Torch::IntType::get(input.getContext())),
      outShapeTensor);

  auto outType =
      inputType.getWithSizesAndDtype(resultShape, inputType.getOptionalDtype());
  return Torch::AtenReshapeOp::create(rewriter, loc, outType, input,
                                      outShapeValue);
}

// classify every dim token into different categories. Note that although we
// parse out reduce dims, we delay their execution until
// `performLastPermuteAndReduce`.
static void parseDimTokens(
    SmallVector<char> &lhsTokens, SmallVector<char> &rhsTokens,
    SmallVector<char> &finalResultTokens, SmallVector<char> &contractingDims,
    SmallVector<char> &lhsReduceDims, SmallVector<char> &rhsReduceDims,
    SmallVector<char> &batchingDims, SmallVector<char> &lhsOtherDims,
    SmallVector<char> &rhsOtherDims) {
  llvm::SmallDenseSet<char> lhsTokenSet(lhsTokens.begin(), lhsTokens.end());
  llvm::SmallDenseSet<char> rhsTokenSet(rhsTokens.begin(), rhsTokens.end());
  llvm::SmallDenseSet<char> finalResultTokenSet(finalResultTokens.begin(),
                                                finalResultTokens.end());

  for (size_t i = 0; i < lhsTokens.size(); ++i) {
    bool rhsContains = rhsTokenSet.contains(lhsTokens[i]);
    bool finalResultConatins = finalResultTokenSet.contains(lhsTokens[i]);
    // batching dim
    if (rhsContains && finalResultConatins) {
      batchingDims.push_back(lhsTokens[i]);
      // reduce dim of lhs
    } else if (!rhsContains && !finalResultConatins) {
      lhsReduceDims.push_back(lhsTokens[i]);
      // other dim of lhs
    } else if (finalResultConatins) {
      lhsOtherDims.push_back(lhsTokens[i]);
      // contracting dim of lhs
    } else if (rhsContains) {
      contractingDims.push_back(lhsTokens[i]);
    }
  }

  for (size_t i = 0; i < rhsTokens.size(); ++i) {
    bool lhsContains = lhsTokenSet.contains(rhsTokens[i]);
    bool finalResultConatins = finalResultTokenSet.contains(rhsTokens[i]);
    // batching dim
    if (lhsContains && finalResultConatins) {
      // reduce dim of rhs
    } else if (!lhsContains && !finalResultConatins) {
      rhsReduceDims.push_back(rhsTokens[i]);
      // other dim of rhs
    } else if (finalResultConatins) {
      rhsOtherDims.push_back(rhsTokens[i]);
      // contracting dim of rhs
    } else if (lhsContains) {
    }
  }
}

static void generateIdealReusltDimTokens(SmallVector<char> &batchingDims,
                                         SmallVector<char> &lhsOtherDims,
                                         SmallVector<char> &rhsOtherDims,
                                         SmallVector<char> &lhsReduceDims,
                                         SmallVector<char> &rhsReduceDims,
                                         SmallVector<char> &resultTokens) {
  // generate ideal result dims, i.e.,
  // [*batchingDims, *lhsOtherDims, *lhsReduceDims, *rhsOtherDims,
  // *rhsReduceDims]
  resultTokens.insert(resultTokens.end(), batchingDims.begin(),
                      batchingDims.end());
  resultTokens.insert(resultTokens.end(), lhsOtherDims.begin(),
                      lhsOtherDims.end());
  resultTokens.insert(resultTokens.end(), lhsReduceDims.begin(),
                      lhsReduceDims.end());
  resultTokens.insert(resultTokens.end(), rhsOtherDims.begin(),
                      rhsOtherDims.end());
  resultTokens.insert(resultTokens.end(), rhsReduceDims.begin(),
                      rhsReduceDims.end());
}

static Value permuteTensorForMatmul(PatternRewriter &rewriter, Location loc,
                                    Value input, SmallVector<char> &dimTokens,
                                    SmallVector<char> &batchingDims,
                                    SmallVector<char> &contractingDims,
                                    SmallVector<char> &otherDims,
                                    SmallVector<char> &reduceDims, bool isLhs) {
  auto inputType = cast<ValueTensorType>(input.getType());
  llvm::SmallDenseMap<char, int64_t> dimTokenMap;
  for (size_t idx = 0; idx < dimTokens.size(); ++idx) {
    dimTokenMap[dimTokens[idx]] = idx;
  }

  SmallVector<int64_t> permuteShape;
  SmallVector<Value> permuteVec;
  auto appendDims = [&](SmallVector<char> dimTokens) {
    for (auto d : dimTokens) {
      permuteVec.push_back(Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(dimTokenMap[d])));
      permuteShape.push_back(inputType.getSizes()[dimTokenMap[d]]);
    }
  };

  appendDims(batchingDims);
  if (!isLhs)
    appendDims(contractingDims);
  appendDims(otherDims);
  appendDims(reduceDims);
  if (isLhs)
    appendDims(contractingDims);

  Value dstDims = Torch::PrimListConstructOp::create(
      rewriter, loc,
      Torch::ListType::get(Torch::IntType::get(rewriter.getContext())),
      permuteVec);

  auto outType = inputType.getWithSizesAndDtype(permuteShape,
                                                inputType.getOptionalDtype());
  return Torch::AtenPermuteOp::create(rewriter, loc, outType, input, dstDims);
}

static LogicalResult performMatmul(PatternRewriter &rewriter, Location loc,
                                   Value lhs, SmallVector<char> &lhsTokens,
                                   Value rhs, SmallVector<char> &rhsTokens,
                                   Value &result,
                                   SmallVector<char> &resultTokens,
                                   SmallVector<char> &finalResultTokens) {
  auto lhsType = cast<ValueTensorType>(lhs.getType());
  auto rhsType = cast<ValueTensorType>(rhs.getType());

  Type outputDType = lhsType.hasDtype() ? lhsType.getOptionalDtype()
                                        : rhsType.getOptionalDtype();

  auto materializeIntFold = [&](OpFoldResult thing) {
    if (auto attr = dyn_cast<mlir::Attribute>(thing)) {
      Value result = Torch::ConstantIntOp::create(
          rewriter, loc, cast<mlir::IntegerAttr>(attr));
      return result;
    }
    return cast<mlir::Value>(thing);
  };

  llvm::SmallDenseMap<char, Value> lhsDimShapeMap;
  for (size_t idx = 0; idx < lhsTokens.size(); ++idx) {
    char d = lhsTokens[idx];
    OpFoldResult lhsFold = rewriter.createOrFold<AtenSizeIntOp>(
        loc, lhs,
        Torch::ConstantIntOp::create(rewriter, loc,
                                     rewriter.getI64IntegerAttr(idx)));
    lhsDimShapeMap[d] = materializeIntFold(lhsFold);
  }
  llvm::SmallDenseMap<char, Value> rhsDimShapeMap;
  for (size_t idx = 0; idx < rhsTokens.size(); ++idx) {
    char d = rhsTokens[idx];
    OpFoldResult rhsFold = rewriter.createOrFold<AtenSizeIntOp>(
        loc, rhs,
        Torch::ConstantIntOp::create(rewriter, loc,
                                     rewriter.getI64IntegerAttr(idx)));
    rhsDimShapeMap[d] = materializeIntFold(rhsFold);
  }

  // parse batch, contracting, other, reduce dims of lhs and rhs
  SmallVector<char> contractingDims;
  SmallVector<char> lhsReduceDims;
  SmallVector<char> rhsReduceDims;
  SmallVector<char> lhsOtherDims;
  SmallVector<char> rhsOtherDims;
  SmallVector<char> batchingDims;
  parseDimTokens(lhsTokens, rhsTokens, finalResultTokens, contractingDims,
                 lhsReduceDims, rhsReduceDims, batchingDims, lhsOtherDims,
                 rhsOtherDims);

  llvm::SmallDenseMap<char, Value> outDimShapeMap;
  auto generateOutDimShapeMap = [&](SmallVector<char> &dims) {
    for (auto d : dims) {
      bool lhsContains = lhsDimShapeMap.count(d) > 0;
      bool rhsContains = rhsDimShapeMap.count(d) > 0;
      if (lhsContains && rhsContains) {
        OpFoldResult out = rewriter.createOrFold<Torch::PrimMaxIntOp>(
            loc, lhsDimShapeMap[d], rhsDimShapeMap[d]);
        outDimShapeMap[d] = materializeIntFold(out);
      } else if (lhsContains) {
        outDimShapeMap[d] = lhsDimShapeMap[d];
      } else if (rhsContains) {
        outDimShapeMap[d] = rhsDimShapeMap[d];
      }
    }
  };

  generateOutDimShapeMap(contractingDims);
  generateOutDimShapeMap(batchingDims);
  generateOutDimShapeMap(lhsReduceDims);
  generateOutDimShapeMap(rhsReduceDims);
  generateOutDimShapeMap(lhsOtherDims);
  generateOutDimShapeMap(rhsOtherDims);

  // shape: [*batchingDims, *lhsOtherDims, *lhsReduceDims, *lhsContractingDims]
  lhs = permuteTensorForMatmul(rewriter, loc, lhs, lhsTokens, batchingDims,
                               contractingDims, lhsOtherDims, lhsReduceDims,
                               true);
  // shape: [*batchingDims, *rhsContractingDims, *rhsOtherDims, *rhsReduceDims]
  rhs = permuteTensorForMatmul(rewriter, loc, rhs, rhsTokens, batchingDims,
                               contractingDims, rhsOtherDims, rhsReduceDims,
                               false);
  // shape: [batchingDimsProd, lhsOtherDimsProd, lhsContractingDimsProd]
  lhs = collapseDimForMatmul(rewriter, loc, lhs, batchingDims.size(),
                             contractingDims.size(), lhsOtherDims.size(),
                             lhsReduceDims.size(), true);
  // shape: [batchingDimsProd, rhsContractingDimsProd, rhsOtherDimsProd]
  rhs = collapseDimForMatmul(rewriter, loc, rhs, batchingDims.size(),
                             contractingDims.size(), rhsOtherDims.size(),
                             rhsReduceDims.size(), false);

  lhsType = cast<ValueTensorType>(lhs.getType());
  rhsType = cast<ValueTensorType>(rhs.getType());

  SmallVector<int64_t> outShape;
  outShape.push_back(lhsType.getSizes()[0]);
  outShape.push_back(lhsType.getSizes()[1]);
  outShape.push_back(rhsType.getSizes()[2]);

  // perform matmul
  auto outType = lhsType.getWithSizesAndDtype(outShape, outputDType);

  result = Torch::AtenMatmulOp::create(rewriter, loc, outType, lhs, rhs);

  // generate ideal result dims.
  generateIdealReusltDimTokens(batchingDims, lhsOtherDims, rhsOtherDims,
                               lhsReduceDims, rhsReduceDims, resultTokens);

  // reshape matmul result to ideal shape:
  // [batchingDimsProd, lhsOtherDimsProd, rhsOtherDimsProd] =>
  // [*batchingDims, *lhsOtherDims, *lhsReduceDims, *rhsOtherDims,
  // *rhsReduceDims]
  SmallVector<Value> outShapeTensors;
  for (char d : resultTokens) {
    outShapeTensors.emplace_back(outDimShapeMap[d]);
  }

  SmallVector<int64_t> resultShape;
  for (auto value : outShapeTensors) {
    int64_t v;
    if (matchPattern(value, m_TorchConstantInt(&v))) {
      resultShape.push_back(v);
      continue;
    }
    resultShape.push_back(Torch::kUnknownSize);
  }

  auto outResultShape = Torch::PrimListConstructOp::create(
      rewriter, loc,
      Torch::ListType::get(Torch::IntType::get(lhs.getContext())),
      outShapeTensors);
  result = Torch::AtenReshapeOp::create(
      rewriter, loc, lhsType.getWithSizesAndDtype(resultShape, outputDType),
      result, outResultShape);
  return success();
}

static Value performLastReduceAndPermute(PatternRewriter &rewriter,
                                         Location loc, Type outType,
                                         Value input,
                                         SmallVector<char> &inputTokens,
                                         SmallVector<char> &outTokens) {
  auto inputType = cast<BaseTensorType>(input.getType());

  llvm::SmallDenseSet<char> outTokenSet(outTokens.begin(), outTokens.end());
  SmallVector<int64_t> sumDims;
  llvm::SmallDenseMap<char, int64_t> inputDimToIdx;
  int64_t idx = 0;
  for (size_t i = 0; i < inputTokens.size(); ++i) {
    char d = inputTokens[i];
    if (!outTokenSet.contains(d)) {
      sumDims.emplace_back(i);
    } else {
      inputDimToIdx[d] = idx++;
    }
  }

  if (sumDims.size() > 0) {
    SmallVector<Value> sumDimsTensor;
    for (auto d : sumDims) {
      sumDimsTensor.emplace_back(Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(d)));
    }
    auto sumDimsListValue = Torch::PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(rewriter.getContext())),
        sumDimsTensor);
    auto falseValue = Torch::ConstantBoolOp::create(
        rewriter, loc, rewriter.getBoolAttr(false));
    auto noneValue = Torch::ConstantNoneOp::create(rewriter, loc);
    input = Torch::AtenSumDimIntListOp::create(
        rewriter, loc,
        inputType.getWithSizesAndDtype(std::nullopt,
                                       inputType.getOptionalDtype()),
        input, sumDimsListValue, falseValue, noneValue);
  }

  SmallVector<Value> permuteDimsTensor;
  for (auto d : outTokens) {
    permuteDimsTensor.emplace_back(Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(inputDimToIdx[d])));
  }
  auto permuteDimsListValue = Torch::PrimListConstructOp::create(
      rewriter, loc,
      Torch::ListType::get(Torch::IntType::get(input.getContext())),
      permuteDimsTensor);
  auto out = Torch::AtenPermuteOp::create(rewriter, loc, outType, input,
                                          permuteDimsListValue);
  return out;
}

/*
 This function calculates the number of elements in the lower triangle (below
 the main diagonal) of a tensor with dimensions [row, col]. The main diagonal
 can be shifted using the 'offset' parameter. The lower triangle is divided into
 two parts: a trapezoid and a rectangle. The return tuple includes the number of
 elements in the trapezoid, the number of elements in the rectangle, and the
 index of the first row such that the element [mFirstRow, 0] is below the main
 diagonal.
 */
static std::tuple<int64_t, int64_t, int64_t>
getTrilSizes(int64_t row, int64_t col, int64_t offset) {

  // Base case
  if (row == 0 || col == 0) {
    return std::make_tuple(0, 0, 0);
  }

  // Calculate mFirstRow size
  int64_t mFirstRow;
  if (offset > 0)
    mFirstRow = (col < offset + 1) ? col : offset + 1;
  else
    mFirstRow = (row + offset > 0) ? 1 : 0;

  // Calculate mLastRow size
  int64_t minimum = (col < row + offset) ? col : row + offset;
  int64_t mLastRow = (minimum > 0) ? minimum : 0;

  // Calculate nRowAll
  minimum = (row < row + offset) ? row : row + offset;
  int64_t nRowAll = (minimum > 0) ? minimum : 0;

  // Calucltae nRowTrapezoid
  int64_t nRowTrapezoid = mLastRow - mFirstRow + 1;

  // Number of elements in top trapezoid - trapezoidSize
  int64_t trapezoidSize = (mFirstRow + mLastRow) * nRowTrapezoid / 2;

  // Number of elements in bottom rectangle - rectangleSize
  int64_t diffRow = nRowAll - nRowTrapezoid;
  int64_t rectangleSize = (diffRow * col > 0) ? diffRow * col : 0;

  // Create return value
  return std::make_tuple(trapezoidSize, rectangleSize, mFirstRow);
}

/*
 This function calculates the number of elements in the upper triangle (above
 the main diagonal) of a tensor with dimensions [row, col]. The main diagonal
 can be shifted using the 'offset' parameter. The upper triangle is divided into
 two parts: a trapezoid and a rectangle. The return tuple includes the number of
 elements in the trapezoid, the number of elements in the rectangle, and the
 index of the first row such that the element [mFirstRow, 0] is above the main
 diagonal.
 */
static std::tuple<int64_t, int64_t, int64_t>
getTriuSizes(int64_t row, int64_t col, int64_t offset) {

  // Base case
  if (row == 0 || col == 0)
    return std::make_tuple(0, 0, 0);

  // Calculate mFirstRow size
  int64_t maximum = (col - offset > 0) ? col - offset : 0;
  int64_t mFirstRow = (offset > 0) ? maximum : col;

  // Number of elements in top rectangle - calculate rectangle size
  int64_t minimum = (row < -offset) ? row : -offset;
  int64_t rectangleSize = (minimum * col > 0) ? minimum * col : 0;

  // Number of elements in bottom trapezoid - calculte trapezoid size
  std::tuple<int64_t, int64_t, int64_t> trilSizes =
      getTrilSizes(row, col, offset - 1);
  int64_t trapezoidSizeTril = std::get<0>(trilSizes);
  int64_t rectangleSizeTril = std::get<1>(trilSizes);

  int64_t triuSize = row * col - (trapezoidSizeTril + rectangleSizeTril);
  int64_t trapezoidSize = triuSize - rectangleSize;

  // Create return value
  return std::make_tuple(trapezoidSize, rectangleSize, mFirstRow);
}

// decomposition of torch.triu_indices
// https://github.com/pytorch/pytorch/blob/67ef2683d970fc541b6d266d4b3f8ba9d13844ca/torch/_refs/__init__.py#L5829
namespace {
class DecomposeAtenTriuIndicesOp : public OpRewritePattern<AtenTriuIndicesOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenTriuIndicesOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();

    // Required parameters
    Value row = op.getRow();
    Value col = op.getCol();
    Value offset = op.getOffset();

    // Check if row, col and offset are constant ints
    int64_t rowInt;
    if (!matchPattern(row, m_TorchConstantInt(&rowInt)))
      return rewriter.notifyMatchFailure(op,
                                         "Unimplemented: row not constant int");

    int64_t colInt;
    if (!matchPattern(col, m_TorchConstantInt(&colInt)))
      return rewriter.notifyMatchFailure(op,
                                         "Unimplemented: col not constant int");

    int64_t offsetInt;
    if (!matchPattern(offset, m_TorchConstantInt(&offsetInt)))
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: offset not constant int");

    // Optional parameters
    Value dtype = op.getDtype();
    Value layout = op.getLayout();
    Value device = op.getDevice();
    Value pinMemory = op.getPinMemory();

    // Get int value for dtype
    int64_t dtypeInt;
    if (!matchPattern(dtype, m_TorchConstantInt(&dtypeInt)))
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: dtype not constant int");

    FailureOr<Type> dtypeType =
        getTypeForScalarType(context, (torch_upstream::ScalarType)dtypeInt);
    if (failed(dtypeType))
      return rewriter.notifyMatchFailure(op, "dtype is undefined");

    // Constants
    Value cstZero = Torch::ConstantIntOp::create(rewriter, loc, 0);
    Value cstOne = Torch::ConstantIntOp::create(rewriter, loc, 1);
    Value cstTwo = Torch::ConstantIntOp::create(rewriter, loc, 2);
    Value cstFalse = ConstantBoolOp::create(rewriter, loc, false);
    Value cstMinusZeroPointFive = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(-0.5));
    Value cstMinusTwoFloat = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(-2.0));

    // Calculte trapezoidSize, rectangleSize and mFirstRow
    std::tuple<int64_t, int64_t, int64_t> triuSizes =
        getTriuSizes(rowInt, colInt, offsetInt);

    int64_t trapezoidSizeInt = std::get<0>(triuSizes);
    int64_t rectangleSizeInt = std::get<1>(triuSizes);
    int64_t mFirstRowInt = std::get<2>(triuSizes);

    // Create const int Values from ints
    Value trapezoidSize = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(trapezoidSizeInt));
    Value rectangleSize = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(rectangleSizeInt));
    Value mFirstRow = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(mFirstRowInt));

    // Calculte column offset
    Value colOffset = (offsetInt > 0) ? offset : cstZero;

    // Calculate indices for top rectangle
    auto arrangeType =
        getTensorTypeFromShapeValues({rectangleSize}, *dtypeType);
    Value xs2 = AtenArangeOp::create(rewriter, loc, arrangeType, rectangleSize,
                                     /*dtype=*/dtype, /*layout=*/layout,
                                     /*device=*/device,
                                     /*pin_memory=*/pinMemory);

    // Calculate row_indices2 and column_idices 2
    Value rowInds2 =
        AtenFloorDivideScalarOp::create(rewriter, loc, xs2.getType(), xs2, col);
    Value colInds2 =
        AtenRemainderScalarOp::create(rewriter, loc, xs2.getType(), xs2, col);

    // Bottom trapezoid
    auto f64DtypeInt =
        getDtypeIntValueForType(rewriter, loc, rewriter.getF64Type());
    arrangeType =
        getTensorTypeFromShapeValues({trapezoidSize}, rewriter.getF64Type());
    Value xs1 = AtenArangeOp::create(rewriter, loc, arrangeType, trapezoidSize,
                                     /*dtype=*/f64DtypeInt, /*layout=*/layout,
                                     /*device=*/device,
                                     /*pin_memory=*/pinMemory);

    // b = -0.5 - m_first_row
    Value mFirstRowFloat = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(mFirstRowInt));
    Value b = AtenSubFloatOp::create(rewriter, loc, cstMinusZeroPointFive,
                                     mFirstRowFloat);

    // Implements this piece of code: row_inds1 = torch.floor(-b - torch.sqrt(b
    // * b - 2 * xs1))
    Value bSquare = AtenMulFloatOp::create(rewriter, loc, b, b);

    Value twoTimesXs1 = AtenMulScalarOp::create(rewriter, loc, xs1.getType(),
                                                xs1, cstMinusTwoFloat);
    Value sqrtInput = AtenAddScalarOp::create(
        rewriter, loc, twoTimesXs1.getType(), twoTimesXs1, bSquare, cstOne);

    Value sqrt =
        AtenSqrtOp::create(rewriter, loc, sqrtInput.getType(), sqrtInput);
    Value negativeSqrt = AtenNegOp::create(rewriter, loc, sqrt.getType(), sqrt);

    Value rowInds1 = AtenSubScalarOp::create(
        rewriter, loc, negativeSqrt.getType(), negativeSqrt, b, cstOne);
    rowInds1 = AtenFloorOp::create(rewriter, loc, rowInds1.getType(), rowInds1);

    // Implements this piece of code: col_inds1 = torch.floor(xs1 - ((2 *
    // m_first_row - 1 - row_inds1) * row_inds1) * 0.5)
    Value twoTimesMFirstRow =
        AtenMulIntOp::create(rewriter, loc, cstTwo, mFirstRow);
    twoTimesMFirstRow =
        AtenSubIntOp::create(rewriter, loc, twoTimesMFirstRow, cstOne);
    Value negativeRowInds1 =
        AtenNegOp::create(rewriter, loc, rowInds1.getType(), rowInds1);

    negativeRowInds1 =
        AtenAddScalarOp::create(rewriter, loc, negativeRowInds1.getType(),
                                negativeRowInds1, twoTimesMFirstRow, cstOne);
    negativeRowInds1 = AtenMulTensorOp::create(
        rewriter, loc, negativeRowInds1.getType(), negativeRowInds1, rowInds1);
    negativeRowInds1 =
        AtenMulScalarOp::create(rewriter, loc, negativeRowInds1.getType(),
                                negativeRowInds1, cstMinusZeroPointFive);

    Value colInds1 = AtenAddTensorOp::create(rewriter, loc, xs1.getType(), xs1,
                                             negativeRowInds1, cstOne);
    colInds1 = AtenFloorOp::create(rewriter, loc, colInds1.getType(), colInds1);

    // Convert to dtype
    Type int64Type = rewriter.getIntegerType(/*width=*/64, /*isSigned=*/true);

    auto rowInds1Type = cast<BaseTensorType>(rowInds1.getType());
    ArrayRef<int64_t> sizes = rowInds1Type.getSizes();
    Type finalRowType = rowInds1Type.getWithSizesAndDtype(sizes, int64Type);
    rowInds1 =
        AtenToDtypeOp::create(rewriter, loc, finalRowType, rowInds1, dtype,
                              /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
                              /*memory_format=*/cstOne);

    auto colInds1Type = cast<BaseTensorType>(colInds1.getType());
    sizes = colInds1Type.getSizes();
    Type finalColType = colInds1Type.getWithSizesAndDtype(sizes, int64Type);
    colInds1 =
        AtenToDtypeOp::create(rewriter, loc, finalColType, colInds1, dtype,
                              /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
                              /*memory_format=*/cstOne);

    // Final calculation for row and col indices
    if (colInt) {

      Value rectangleSizeDivCol = Torch::ConstantIntOp::create(
          rewriter, loc, rectangleSizeInt / colInt);

      rowInds1 = AtenAddScalarOp::create(rewriter, loc, rowInds1.getType(),
                                         rowInds1, rectangleSizeDivCol, cstOne);
    }

    colInds1 = AtenAddScalarOp::create(rewriter, loc, colInds1.getType(),
                                       colInds1, colOffset, cstOne);

    Type listElemType =
        cast<Torch::BaseTensorType>(rowInds1.getType())
            .getWithSizesAndDtype(/*optionalSizes=*/std::nullopt,
                                  /*optionalDtype=*/nullptr);
    Type listType = Torch::ListType::get(listElemType);

    Value sequenceRow = Torch::PrimListConstructOp::create(
        rewriter, loc, listType, SmallVector<Value>{rowInds2, rowInds1});
    Value sequenceCol = Torch::PrimListConstructOp::create(
        rewriter, loc, listType, SmallVector<Value>{colInds2, colInds1});

    // Concatenate row and col indices
    Type finalCatType = colInds1Type.getWithSizesAndDtype(
        {rectangleSizeInt + trapezoidSizeInt}, int64Type);

    Value catRow = AtenCatOp::create(rewriter, loc, finalCatType, sequenceRow,
                                     /*dim=*/cstZero);
    Value catCol = AtenCatOp::create(rewriter, loc, finalCatType, sequenceCol,
                                     /*dim=*/cstZero);

    // Make return value
    Value sequence = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(context, rowInds1.getType()),
        ValueRange{catRow, catCol});
    Type finalStackType = colInds1Type.getWithSizesAndDtype(
        ArrayRef<int64_t>{2, rectangleSizeInt + trapezoidSizeInt}, int64Type);

    rewriter.replaceOpWithNewOp<AtenStackOp>(op, finalStackType, sequence,
                                             cstZero);

    return success();
  }
};
} // namespace

// decomposition of torch.tril_indices
// https://github.com/pytorch/pytorch/blob/67ef2683d970fc541b6d266d4b3f8ba9d13844ca/torch/_refs/__init__.py#L5797
namespace {
class DecomposeAtenTrilIndicesOp : public OpRewritePattern<AtenTrilIndicesOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenTrilIndicesOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();

    // Required parameters
    Value row = op.getRow();
    Value col = op.getCol();
    Value offset = op.getOffset();

    // Check if row, col and offset are constant ints
    int64_t rowInt;
    if (!matchPattern(row, m_TorchConstantInt(&rowInt)))
      return rewriter.notifyMatchFailure(op,
                                         "Unimplemented: row not constant int");

    int64_t colInt;
    if (!matchPattern(col, m_TorchConstantInt(&colInt)))
      return rewriter.notifyMatchFailure(op,
                                         "Unimplemented: col not constant int");

    int64_t offsetInt;
    if (!matchPattern(offset, m_TorchConstantInt(&offsetInt)))
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: offset not constant int");

    // Optional parameters
    Value dtype = op.getDtype();
    Value layout = op.getLayout();
    Value device = op.getDevice();
    Value pinMemory = op.getPinMemory();

    // Constants
    Value cstZero = Torch::ConstantIntOp::create(rewriter, loc, 0);
    Value cstOne = Torch::ConstantIntOp::create(rewriter, loc, 1);
    Value cstTwo = Torch::ConstantIntOp::create(rewriter, loc, 2);
    Value cstFalse = ConstantBoolOp::create(rewriter, loc, false);
    Value cstZeroPointFive = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(0.5));
    Value cstTwoFloat = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(2.0));

    // Get int value for dtype
    int64_t dtypeInt;
    if (!matchPattern(dtype, m_TorchConstantInt(&dtypeInt)))
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: dtype not constant int");

    FailureOr<Type> dtypeType =
        getTypeForScalarType(context, (torch_upstream::ScalarType)dtypeInt);
    if (failed(dtypeType))
      return rewriter.notifyMatchFailure(op, "dtype is undefined");

    // Calculte trapezoidSize, rectangleSize and mFirstRow
    std::tuple<int64_t, int64_t, int64_t> triuSizes =
        getTrilSizes(rowInt, colInt, offsetInt);

    int64_t trapezoidSizeInt = std::get<0>(triuSizes);
    int64_t rectangleSizeInt = std::get<1>(triuSizes);
    int64_t mFirstRowInt = std::get<2>(triuSizes);

    // Create const int Values from ints
    Value trapezoidSize = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(trapezoidSizeInt));
    Value rectangleSize = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(rectangleSizeInt));
    Value mFirstRow = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(mFirstRowInt));

    // Calculte column offset
    int64_t rowOffsetInt = (-offsetInt > 0) ? (-offsetInt) : 0;
    Value rowOffset = Torch::ConstantIntOp::create(rewriter, loc, rowOffsetInt);

    // First we do the indices for TOP trapezoid
    auto f64DtypeInt =
        getDtypeIntValueForType(rewriter, loc, rewriter.getF64Type());
    auto arrangeType =
        getTensorTypeFromShapeValues({trapezoidSize}, rewriter.getF64Type());
    Value xs1 = AtenArangeOp::create(rewriter, loc, arrangeType, trapezoidSize,
                                     /*dtype=*/f64DtypeInt, /*layout=*/layout,
                                     /*device=*/device,
                                     /*pin_memory=*/pinMemory);

    // b = m_first_row - 0.5
    Value mFirstRowFloat = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(mFirstRowInt));
    Value b =
        AtenSubFloatOp::create(rewriter, loc, mFirstRowFloat, cstZeroPointFive);

    // Implements this piece of code: row_inds1 = torch.floor(-b + torch.sqrt(b
    // * b + 2 * xs1))
    Value bSquare = AtenMulFloatOp::create(rewriter, loc, b, b);

    Value twoTimesXs1 =
        AtenMulScalarOp::create(rewriter, loc, xs1.getType(), xs1, cstTwoFloat);
    Value sqrtInput = AtenAddScalarOp::create(
        rewriter, loc, twoTimesXs1.getType(), twoTimesXs1, bSquare, cstOne);

    Value sqrt =
        AtenSqrtOp::create(rewriter, loc, sqrtInput.getType(), sqrtInput);

    Value rowInds1 =
        AtenSubScalarOp::create(rewriter, loc, sqrt.getType(), sqrt, b, cstOne);
    rowInds1 = AtenFloorOp::create(rewriter, loc, rowInds1.getType(), rowInds1);

    // Implements this piece of code: col_inds1 = torch.floor(xs1 - (2 *
    // m_first_row - 1 + row_inds1) * row_inds1 * 0.5)
    Value twoTimesMFirstRow =
        AtenMulIntOp::create(rewriter, loc, cstTwo, mFirstRow);
    twoTimesMFirstRow =
        AtenSubIntOp::create(rewriter, loc, twoTimesMFirstRow, cstOne);
    twoTimesMFirstRow = AtenAddScalarOp::create(
        rewriter, loc, rowInds1.getType(), rowInds1, twoTimesMFirstRow, cstOne);
    twoTimesMFirstRow =
        AtenMulTensorOp::create(rewriter, loc, twoTimesMFirstRow.getType(),
                                twoTimesMFirstRow, rowInds1);
    twoTimesMFirstRow =
        AtenMulScalarOp::create(rewriter, loc, twoTimesMFirstRow.getType(),
                                twoTimesMFirstRow, cstZeroPointFive);

    Value colInds1 = AtenSubTensorOp::create(rewriter, loc, xs1.getType(), xs1,
                                             twoTimesMFirstRow, cstOne);
    colInds1 = AtenFloorOp::create(rewriter, loc, colInds1.getType(), colInds1);

    // Convert top trapezoid indices to dtype
    Type int64Type = rewriter.getIntegerType(/*width=*/64, /*isSigned=*/true);

    auto rowInds1Type = cast<BaseTensorType>(rowInds1.getType());
    ArrayRef<int64_t> sizes = rowInds1Type.getSizes();
    Type finalRowType = rowInds1Type.getWithSizesAndDtype(sizes, int64Type);
    rowInds1 = AtenAddScalarOp::create(rewriter, loc, rowInds1.getType(),
                                       rowInds1, rowOffset, cstOne);
    rowInds1 =
        AtenToDtypeOp::create(rewriter, loc, finalRowType, rowInds1, dtype,
                              /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
                              /*memory_format=*/cstOne);

    auto colInds1Type = cast<BaseTensorType>(colInds1.getType());
    sizes = colInds1Type.getSizes();
    Type finalColType = colInds1Type.getWithSizesAndDtype(sizes, int64Type);
    colInds1 =
        AtenToDtypeOp::create(rewriter, loc, finalColType, colInds1, dtype,
                              /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
                              /*memory_format=*/cstOne);

    // Calculate indices for BOTTOM rectangle
    arrangeType = getTensorTypeFromShapeValues({rectangleSize}, *dtypeType);
    Value xs2 = AtenArangeOp::create(rewriter, loc, arrangeType, rectangleSize,
                                     /*dtype=*/dtype, /*layout=*/layout,
                                     /*device=*/device,
                                     /*pin_memory=*/pinMemory);

    // Implements this line of code: row_inds2 = xs2 // col + (col - m_first_row
    // + 1 + row_offset)
    Value rowInds2 =
        AtenFloorDivideScalarOp::create(rewriter, loc, xs2.getType(), xs2, col);
    int64_t addInt = colInt - mFirstRowInt + 1 + rowOffsetInt;
    Value cstAdd = Torch::ConstantIntOp::create(rewriter, loc, addInt);
    rowInds2 = AtenAddScalarOp::create(rewriter, loc, rowInds2.getType(),
                                       rowInds2, cstAdd, cstOne);

    // Implements this line of code: col_inds2 = xs2 % col
    Value colInds2 =
        AtenRemainderScalarOp::create(rewriter, loc, xs2.getType(), xs2, col);

    // Prepare tensors for concatenation
    Type listElemType =
        cast<Torch::BaseTensorType>(rowInds1.getType())
            .getWithSizesAndDtype(/*optionalSizes=*/std::nullopt,
                                  /*optionalDtype=*/nullptr);
    Type listType = Torch::ListType::get(listElemType);

    Value sequenceRow = Torch::PrimListConstructOp::create(
        rewriter, loc, listType, SmallVector<Value>{rowInds1, rowInds2});
    Value sequenceCol = Torch::PrimListConstructOp::create(
        rewriter, loc, listType, SmallVector<Value>{colInds1, colInds2});

    // Concatenate row and col indices
    Type finalCatType = colInds1Type.getWithSizesAndDtype(
        {rectangleSizeInt + trapezoidSizeInt}, int64Type);

    Value catRow = AtenCatOp::create(rewriter, loc, finalCatType, sequenceRow,
                                     /*dim=*/cstZero);
    Value catCol = AtenCatOp::create(rewriter, loc, finalCatType, sequenceCol,
                                     /*dim=*/cstZero);

    // Make return value - stack row and col indices
    Value sequence = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(context, rowInds1.getType()),
        ValueRange{catRow, catCol});
    Type finalStackType = colInds1Type.getWithSizesAndDtype(
        ArrayRef<int64_t>{2, rectangleSizeInt + trapezoidSizeInt}, int64Type);

    rewriter.replaceOpWithNewOp<AtenStackOp>(op, finalStackType, sequence,
                                             cstZero);

    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenDeg2radOp : public OpRewritePattern<AtenDeg2radOp> {
public:
  using OpRewritePattern<AtenDeg2radOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenDeg2radOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    auto selfTy = dyn_cast<BaseTensorType>(self.getType());
    if (!selfTy || !selfTy.getDtype()) {
      return rewriter.notifyMatchFailure(op, "requires tensor types input.");
    }

    auto outTy = dyn_cast<BaseTensorType>(op.getType());
    if (!outTy || !outTy.getDtype()) {
      return rewriter.notifyMatchFailure(
          op, "requires output is a tensor with dtype.");
    }

    if (selfTy.getDtype() != outTy.getDtype()) {
      self = convertTensorToDtype(rewriter, loc, self, outTy.getDtype());
    }

    Value pi = ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(llvm::numbers::pi));
    Value basic =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(180.0));
    Value rad =
        AtenDivScalarOp::create(rewriter, loc, op.getType(), self, basic);
    Value result =
        AtenMulScalarOp::create(rewriter, loc, op.getType(), rad, pi);

    rewriter.replaceOp(op, result);

    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenFliplrOp : public OpRewritePattern<AtenFliplrOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFliplrOp op,
                                PatternRewriter &rewriter) const override {
    auto inputTy = dyn_cast<ValueTensorType>(op.getSelf().getType());
    auto maybeSizes = inputTy.getOptionalSizes();
    if (!maybeSizes) {
      return rewriter.notifyMatchFailure(
          op, "Expected input tensor to have known rank.");
    }
    auto inShape = maybeSizes.value();
    auto inRank = inShape.size();

    if (inRank < 2) {
      return rewriter.notifyMatchFailure(op,
                                         "Fliplr expects input rank >= 2D.");
    }

    Location loc = op.getLoc();
    Value constI = Torch::ConstantIntOp::create(rewriter, loc,
                                                rewriter.getI64IntegerAttr(1));

    SmallVector<Value> dims;
    dims.push_back(constI);

    Value flipDimList = Torch::PrimListConstructOp::create(
        rewriter, loc,
        rewriter.getType<Torch::ListType>(rewriter.getType<Torch::IntType>()),
        dims);
    Value flip = AtenFlipOp::create(rewriter, loc, op.getType(), op.getSelf(),
                                    flipDimList);
    rewriter.replaceOp(op, flip);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenFlipudOp : public OpRewritePattern<AtenFlipudOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFlipudOp op,
                                PatternRewriter &rewriter) const override {
    auto inputTy = dyn_cast<ValueTensorType>(op.getSelf().getType());
    auto maybeSizes = inputTy.getOptionalSizes();
    if (!maybeSizes) {
      return rewriter.notifyMatchFailure(
          op, "Expected input tensor to have known rank.");
    }
    auto inShape = maybeSizes.value();
    auto inRank = inShape.size();

    if (inRank < 1) {
      return rewriter.notifyMatchFailure(op,
                                         "Flipud expects input rank >= 1D.");
    }

    Location loc = op.getLoc();
    Value constI = Torch::ConstantIntOp::create(rewriter, loc,
                                                rewriter.getI64IntegerAttr(0));

    SmallVector<Value> dims;
    dims.push_back(constI);

    Value flipDimList = Torch::PrimListConstructOp::create(
        rewriter, loc,
        rewriter.getType<Torch::ListType>(rewriter.getType<Torch::IntType>()),
        dims);
    Value flip = AtenFlipOp::create(rewriter, loc, op.getType(), op.getSelf(),
                                    flipDimList);
    rewriter.replaceOp(op, flip);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenSizeOp : public OpRewritePattern<AtenSizeOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSizeOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    MLIRContext *context = op.getContext();

    std::optional<unsigned> maybeRank = getTensorRank(self);
    if (!maybeRank)
      return rewriter.notifyMatchFailure(op, "Unimplemented: unranked tensor");
    unsigned rank = *maybeRank;
    SmallVector<Value> sizes;
    for (unsigned i = 0; i < rank; i++) {
      Value dim = Torch::ConstantIntOp::create(rewriter, loc,
                                               rewriter.getI64IntegerAttr(i));
      sizes.push_back(AtenSizeIntOp::create(rewriter, loc, self, dim));
    }

    Value sizeList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
        sizes);
    rewriter.replaceOp(op, sizeList);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenGatherOp : public OpRewritePattern<AtenGatherOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenGatherOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = dyn_cast<ValueTensorType>(op.getSelf().getType());
    auto indexType = dyn_cast<ValueTensorType>(op.getIndex().getType());
    if (!inputType || !indexType || !inputType.hasSizes() ||
        !indexType.hasSizes() || !inputType.getSizes().empty() ||
        !indexType.getSizes().empty())
      return rewriter.notifyMatchFailure(op, "expected scalar input and index");
    if (op.getType() != inputType)
      return rewriter.notifyMatchFailure(
          op, "expected matching scalar input and result types");

    int64_t dim;
    if (!matchPattern(op.getDim(), m_TorchConstantInt(&dim)) ||
        (dim != 0 && dim != -1))
      return rewriter.notifyMatchFailure(
          op, "expected scalar gather dimension 0 or -1");

    // Keep the runtime index in a rank-one gather, then restore scalar shape.
    Location loc = op.getLoc();
    Value zero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    SmallVector<int64_t> shape{1};
    Type input1DType =
        inputType.getWithSizesAndDtype(shape, inputType.getOptionalDtype());
    Type index1DType =
        indexType.getWithSizesAndDtype(shape, indexType.getOptionalDtype());
    Value input =
        AtenUnsqueezeOp::create(rewriter, loc, input1DType, op.getSelf(), zero);
    Value index = AtenUnsqueezeOp::create(rewriter, loc, index1DType,
                                          op.getIndex(), zero);
    Value gathered = AtenGatherOp::create(rewriter, loc, input1DType, input,
                                          zero, index, op.getSparseGrad());
    rewriter.replaceOpWithNewOp<AtenSqueezeDimOp>(op, op.getType(), gathered,
                                                  zero);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenSelectIntOp : public OpRewritePattern<AtenSelectIntOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSelectIntOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value start = op.getIndex();
    Value dim = op.getDim();
    Value self = op.getSelf();

    auto resultTy = cast<BaseTensorType>(op.getType());
    if (!resultTy.hasSizes() || !resultTy.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "expected result type to have sizes and dtype");
    }

    // convert `start` to non-negative: start += int(start < 0) * dimSize
    Value zero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value isNegative = AtenLtIntOp::create(rewriter, loc, start, zero);
    isNegative = AtenIntBoolOp::create(rewriter, loc, isNegative);
    Value dimSize = AtenSizeIntOp::create(rewriter, loc, self, dim);
    Value indexOffset =
        AtenMulIntOp::create(rewriter, loc, isNegative, dimSize);
    start = AtenAddIntOp::create(rewriter, loc, start, indexOffset);

    Value one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value startPlusOne =
        AtenAddIntOp::create(rewriter, loc, one.getType(), start, one);
    Value slice = AtenSliceTensorOp::create(
        rewriter, loc,
        computeReductionType(rewriter, op, cast<BaseTensorType>(self.getType()),
                             dim,
                             /*keepDim=*/true),
        op.getSelf(), dim, start, startPlusOne, /*step=*/one);

    auto sliceTy = cast<BaseTensorType>(slice.getType());
    if (sliceTy.getSizes().size() == resultTy.getSizes().size()) {
      rewriter.replaceOp(op, slice);
      return success();
    }

    // `aten.slice.tensor` doesn't squeeze the dim even when it's size 1 after
    // slicing, while `aten.select.int` does.
    rewriter.replaceOpWithNewOp<AtenSqueezeDimOp>(op, op.getResult().getType(),
                                                  slice, op.getDim());
    return success();
  }
};
} // namespace

namespace {
class DecomposePrimTolistOp : public OpRewritePattern<PrimTolistOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(PrimTolistOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto self = op.getOperands()[0];
    auto selfTy = dyn_cast<Torch::BaseTensorType>(self.getType());
    if (!selfTy || !selfTy.hasSizes())
      return rewriter.notifyMatchFailure(op, "Unknown self shape");

    int64_t rank = selfTy.getSizes().size();
    if (rank != 1)
      return rewriter.notifyMatchFailure(op, "Expected rank-1");

    int64_t length = selfTy.getSizes().back();
    if (length == Torch::kUnknownSize)
      return rewriter.notifyMatchFailure(op, "Tolist length is unknown");

    auto resultTy = dyn_cast<Torch::ListType>(op.getType(0));
    if (!resultTy)
      return rewriter.notifyMatchFailure(op, "Result type is not list");

    auto scalarTy = resultTy.getContainedType();
    Value zero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    auto extractTy = rewriter.getType<ValueTensorType>(
        llvm::SmallVector<int64_t>{1}, selfTy.getOptionalDtype());
    llvm::SmallVector<Value> results;
    llvm::SmallVector<int64_t> sizes(selfTy.getSizes());
    for (int64_t i = 0; i < length; ++i) {
      Value iv =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(i));
      Value extract = AtenSelectIntOp::create(rewriter, loc, extractTy, self,
                                              /*dim=*/zero, /*index=*/iv);
      Value scalar = AtenItemOp::create(rewriter, loc, scalarTy, extract);
      results.push_back(scalar);
    }

    rewriter.replaceOpWithNewOp<PrimListConstructOp>(op, resultTy, results);
    return failure();
  }
};
} // namespace

namespace {
class DecomposeAtenSplitWithSizesOp
    : public OpRewritePattern<AtenSplitWithSizesOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSplitWithSizesOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    Value self = op.getSelf();
    SmallVector<Value> splitSizes;
    if (!getListConstructElements(op.getSplitSizes(), splitSizes))
      return rewriter.notifyMatchFailure(op, "Unable to get sizes");

    if (splitSizes.empty())
      return rewriter.notifyMatchFailure(op, "No split sizes");

    for (Value size : splitSizes) {
      int64_t sizeInt;
      if (matchPattern(size, m_TorchConstantInt(&sizeInt)) && sizeInt < 0)
        return rewriter.notifyMatchFailure(op, "Negative split size");
    }

    auto selfTy = dyn_cast<BaseTensorType>(self.getType());
    if (!selfTy || !selfTy.hasSizes())
      return rewriter.notifyMatchFailure(op, "Self shape unknown");

    int64_t rank = selfTy.getSizes().size();
    auto resultTy = dyn_cast<Torch::ListType>(op.getResult().getType());
    if (!resultTy)
      return rewriter.notifyMatchFailure(op, "Result type not a list");

    int64_t dimInt = 0;
    bool hasDim = matchPattern(op.getDim(), m_TorchConstantInt(&dimInt));
    if (hasDim) {
      dimInt = toPositiveDim(dimInt, rank);
      if (!isValidDim(dimInt, rank))
        return rewriter.notifyMatchFailure(op, "Invalid dim");
    }

    // Derive the slice type from `self` when the list element type has no
    // sizes, as in the `!torch.list<vtensor>` of the FX importer.
    auto sliceTy =
        dyn_cast_or_null<Torch::BaseTensorType>(resultTy.getContainedType());
    if (!sliceTy || !sliceTy.hasSizes()) {
      if (!hasDim)
        return rewriter.notifyMatchFailure(op, "Slice type is unknown");
      SmallVector<int64_t> sliceSizesFromSelf(selfTy.getSizes());
      sliceSizesFromSelf[dimInt] = Torch::kUnknownSize;
      sliceTy = cast<BaseTensorType>(selfTy.getWithSizesAndDtype(
          sliceSizesFromSelf, selfTy.getOptionalDtype()));
    }

    auto intTy = rewriter.getType<Torch::IntType>();
    Value one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value begin =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));

    llvm::SmallVector<Value> slices;
    llvm::SmallVector<int64_t> sliceSizes(sliceTy.getSizes());
    int64_t defaultLength = !hasDim ? Torch::kUnknownSize : sliceSizes[dimInt];
    for (auto size : splitSizes) {
      Value end = AtenAddIntOp::create(rewriter, loc, intTy, begin, size);

      int64_t sizeInt;
      if (hasDim && matchPattern(size, m_TorchConstantInt(&sizeInt))) {
        sliceSizes[dimInt] = sizeInt;
      } else if (hasDim) {
        sliceSizes[dimInt] = defaultLength;
      }

      sliceTy = rewriter.getType<ValueTensorType>(sliceSizes,
                                                  sliceTy.getOptionalDtype());
      Value slice = AtenSliceTensorOp::create(
          rewriter, loc, sliceTy, op.getSelf(),
          /*dim=*/op.getDim(), /*start=*/begin, /*end=*/end, /*step=*/one);
      slices.push_back(slice);
      begin = end;
    }

    // Keep the split's check that the sizes add up to the size of `dim`.
    // `begin` is now the end of the last slice.
    Value dimSize = AtenSizeIntOp::create(rewriter, loc, self, op.getDim());
    Value sizesMatch = AtenEqIntOp::create(rewriter, loc, begin, dimSize);
    RuntimeAssertOp::create(
        rewriter, loc, sizesMatch,
        rewriter.getStringAttr("split dim must be sum of split_sizes"));

    rewriter.replaceOpWithNewOp<PrimListConstructOp>(op, resultTy, slices);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenNarrowOp : public OpRewritePattern<AtenNarrowOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNarrowOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    Value start = op.getStart();
    Value dim = op.getDim();
    Value length = op.getLength();

    Value one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value startPlusLength =
        AtenAddIntOp::create(rewriter, loc, one.getType(), start, length);

    rewriter.replaceOpWithNewOp<AtenSliceTensorOp>(
        op, op.getResult().getType(), op.getSelf(), /*dim=*/dim,
        /*start=*/start,
        /*end=*/startPlusLength, /*step=*/one);

    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.narrow.Tensor` to `aten.narrow` op
class DecomposeAtenNarrowTensorOp
    : public OpRewritePattern<AtenNarrowTensorOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNarrowTensorOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto *context = op.getContext();
    // PyTorch makes sure that `start` param is an 0-dim integral tensor.
    // REF: https://pytorch.org/docs/stable/generated/torch.narrow.html.
    auto start = Torch::AtenScalarImplicitOp::create(
        rewriter, loc, Torch::IntType::get(context), op.getStart());
    rewriter.replaceOpWithNewOp<Torch::AtenNarrowOp>(
        op, op.getType(), op.getSelf(), op.getDim(), start, op.getLength());
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenGluOp : public OpRewritePattern<AtenGluOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenGluOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value dim = op.getDim();

    auto outputTy = dyn_cast<Torch::ValueTensorType>(op.getType());
    if (!outputTy || !outputTy.hasSizes() || !outputTy.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "Expected output type having sizes and dtype");
    }

    Value zero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value dimSize = AtenSizeIntOp::create(rewriter, loc, self, dim);
    Value two =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(2));

    Value remainder = AtenRemainderIntOp::create(rewriter, loc, dimSize, two);
    Value eqOrNot = AtenEqIntOp::create(rewriter, loc, remainder, zero);

    RuntimeAssertOp::create(
        rewriter, loc, eqOrNot,
        rewriter.getStringAttr("AtenGluOp's dim size must be multiple of 2"));

    Value splitLength = AtenFloordivIntOp::create(rewriter, loc, dimSize, two);
    Value a = AtenNarrowOp::create(rewriter, loc, outputTy, self, dim, zero,
                                   splitLength);
    Value b = AtenNarrowOp::create(rewriter, loc, outputTy, self, dim,
                                   splitLength, splitLength);
    // a⊗σ(b)
    Value sigmoidB = AtenSigmoidOp::create(rewriter, loc, outputTy, b);
    Value result =
        AtenMulTensorOp::create(rewriter, loc, outputTy, a, sigmoidB);
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenZeroOp : public OpRewritePattern<AtenZeroOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenZeroOp op,
                                PatternRewriter &rewriter) const override {
    Value zero = ConstantIntOp::create(rewriter, op.getLoc(),
                                       rewriter.getI64IntegerAttr(0));
    rewriter.replaceOpWithNewOp<AtenFillScalarOp>(op, op.getType(),
                                                  op.getSelf(), zero);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenEyeOp : public OpRewritePattern<AtenEyeOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenEyeOp op,
                                PatternRewriter &rewriter) const override {
    Value n = op.getN();
    Value m = op.getN();
    rewriter.replaceOpWithNewOp<AtenEyeMOp>(op, op.getType(), n, m,
                                            op.getDtype(), op.getLayout(),
                                            op.getDevice(), op.getPinMemory());
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenEyeMOp : public OpRewritePattern<AtenEyeMOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenEyeMOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto outType = dyn_cast<BaseTensorType>(op.getType());
    if (!outType)
      return rewriter.notifyMatchFailure(
          op, "Only tensor types input are currently supported");
    if (!outType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }
    Value none = ConstantNoneOp::create(rewriter, loc);
    auto context = op.getContext();
    auto int64Dtype = getDtypeIntValueForType(
        rewriter, loc,
        rewriter.getIntegerType(/*width=*/64, /*isSigned=*/true));
    auto si64Type = IntegerType::get(context, 64, IntegerType::Signed);

    int64_t n = kUnknownSize;
    int64_t m = kUnknownSize;
    // prioritize getting shape from output shape
    if (outType.hasSizes() && outType.getSizes().size() == 2) {
      n = outType.getSizes().front();
      m = outType.getSizes().back();
    }
    // if output shape is not available, try to get shape from input
    if (n == kUnknownSize)
      matchPattern(op.getN(), m_TorchConstantInt(&n));
    if (m == kUnknownSize)
      matchPattern(op.getM(), m_TorchConstantInt(&m));

    // prepare two unsqueezed ranges that are equal on and only on the diagonal
    auto rangeNSize = llvm::SmallVector<int64_t, 1>({n});
    Type rangeNType = outType.getWithSizesAndDtype(rangeNSize, si64Type);
    Value rangeN =
        AtenArangeOp::create(rewriter, loc, rangeNType, op.getN(),
                             /*dtype=*/int64Dtype, /*layout=*/none,
                             /*device=*/op.getDevice(), /*pin_memory=*/none);

    auto rangeMSize = llvm::SmallVector<int64_t, 1>({m});
    Type rangeMType = outType.getWithSizesAndDtype(rangeMSize, si64Type);
    Value rangeM = AtenArangeOp::create(rewriter, loc, rangeMType, op.getM(),
                                        /*dtype=*/int64Dtype, /*layout=*/none,
                                        /*device=*/none, /*pin_memory=*/none);

    Value constMinusOne = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(-1));
    auto unsqzTensorInfo =
        unsqueezeTensor(rewriter, op, rangeN, /*dim=*/constMinusOne);
    if (failed(unsqzTensorInfo)) {
      return rewriter.notifyMatchFailure(op,
                                         "cannot generate unsqueeze tensor");
    }
    Value unsqzRangeN = *unsqzTensorInfo;

    auto eqType = ValueTensorType::get(
        context, cast<BaseTensorType>(op.getType()).getSizes(),
        IntegerType::get(context, 1));
    Value eqTensor =
        AtenEqTensorOp::create(rewriter, loc, eqType, unsqzRangeN, rangeM);

    Value dtype = op.getDtype();
    if (isa<Torch::BoolType>(dtype.getType())) {
      rewriter.replaceOp(op, eqTensor);
      return success();
    } else {
      auto zero =
          ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));
      auto one =
          ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
      Value outTensor = AtenWhereScalarOp::create(rewriter, loc, outType,
                                                  eqTensor, one, zero);
      rewriter.replaceOp(op, outTensor);
      return success();
    }
  }
};
} // namespace

namespace {
class DecomposeAtenIsnanOp : public OpRewritePattern<AtenIsnanOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenIsnanOp op,
                                PatternRewriter &rewriter) const override {
    Value input = op.getSelf();
    // Create a new aten.ne operation with the same type and input value.
    rewriter.replaceOpWithNewOp<AtenNeTensorOp>(op, op.getType(), input, input);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenIsinfOp : public OpRewritePattern<AtenIsinfOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenIsinfOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();

    mlir::FloatType f64Type = rewriter.getF64Type();
    Value inf = ConstantFloatOp::create(
        rewriter, loc,
        rewriter.getFloatAttr(f64Type,
                              APFloat::getInf(f64Type.getFloatSemantics())));
    Value abs = AtenAbsOp::create(rewriter, loc, self.getType(), self);
    rewriter.replaceOpWithNewOp<AtenEqScalarOp>(op, op.getType(), abs, inf);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenIsneginfOp : public OpRewritePattern<AtenIsneginfOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenIsneginfOp op,
                                PatternRewriter &rewriter) const override {
    mlir::FloatType f64Type = rewriter.getF64Type();
    Value inf = ConstantFloatOp::create(
        rewriter, op.getLoc(),
        rewriter.getFloatAttr(
            f64Type, APFloat::getInf(f64Type.getFloatSemantics(), true)));
    rewriter.replaceOpWithNewOp<AtenEqScalarOp>(op, op.getType(), op.getSelf(),
                                                inf);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenIsposinfOp : public OpRewritePattern<AtenIsposinfOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenIsposinfOp op,
                                PatternRewriter &rewriter) const override {
    mlir::FloatType f64Type = rewriter.getF64Type();
    Value inf = ConstantFloatOp::create(
        rewriter, op.getLoc(),
        rewriter.getFloatAttr(f64Type,
                              APFloat::getInf(f64Type.getFloatSemantics())));
    rewriter.replaceOpWithNewOp<AtenEqScalarOp>(op, op.getType(), op.getSelf(),
                                                inf);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenReshapeOp : public OpRewritePattern<AtenReshapeOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenReshapeOp op,
                                PatternRewriter &rewriter) const override {
    Value input = op.getSelf();
    // TODO: Handle non value tensor type operands.
    if (!isa<ValueTensorType>(input.getType())) {
      return rewriter.notifyMatchFailure(
          op, "unimplemented: only value tensor type operands are supported");
    }
    rewriter.replaceOpWithNewOp<AtenViewOp>(op, op.getType(), input,
                                            op.getShape());
    return success();
  }
};
} // namespace

namespace {
// Decompose aten.atleast_1d into: aten.reshape. See
// https://github.com/pytorch/pytorch/blob/9a8ab778d34bd24c5caceb340837483decc4c311/torch/_refs/__init__.py#L2591
// def atleast_1d(
//     arg: Union[TensorLikeType, Sequence[TensorLikeType]], *args:
//     TensorLikeType
// ) -> Union[TensorLikeType, Tuple[TensorLikeType, ...]]:
//     """Refrence implementation of :func:`torch.atleast_1d`."""
//     if not args and isinstance(arg, collections.abc.Sequence):
//         args_ = arg
//     else:
//         assert not isinstance(arg, collections.abc.Sequence)
//         args_ = (arg,) + args
//     res = tuple(a if a.ndim >= 1 else unsqueeze(a, 0) for a in args_)
//     return res if len(res) > 1 else res[0]
class DecomposeAtenAtleast1dOp : public OpRewritePattern<AtenAtleast1dOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenAtleast1dOp op,
                                PatternRewriter &rewriter) const override {
    Value input = op.getSelf();
    Location loc = op.getLoc();
    Type opType = op.getType();
    auto inpType = cast<BaseTensorType>(input.getType());
    SmallVector<int64_t> inputShape(inpType.getSizes());
    if (inputShape.empty()) {
      Value zero = Torch::ConstantIntOp::create(rewriter, loc,
                                                rewriter.getI64IntegerAttr(0));
      rewriter.replaceOpWithNewOp<AtenUnsqueezeOp>(op, opType, input, zero);
      return success();
    }

    rewriter.replaceOp(op, input);
    return success();
  }
};
} // namespace

namespace {
// Decompose aten.atleast_2d into: aten.reshape. See
// https://github.com/pytorch/pytorch/blob/9a8ab778d34bd24c5caceb340837483decc4c311/torch/_refs/__init__.py#L2604
// def atleast_2d(
//     arg: Union[TensorLikeType, Sequence[TensorLikeType]], *args:
//     TensorLikeType
// ) -> Union[TensorLikeType, Tuple[TensorLikeType, ...]]:
//     """Reference implementation of :func:`torch.atleast_2d`."""
//     if not args and isinstance(arg, collections.abc.Sequence):
//         args_ = arg
//     else:
//         assert not isinstance(arg, collections.abc.Sequence)
//         args_ = (arg,) + args
//     unsqueeze_atleast_1d = partial(_unsqueeze_atleast, atleast_1d, 0)
//     res = tuple(a if a.ndim >= 2 else unsqueeze_atleast_1d(a) for a in args_)
//     return res if len(res) > 1 else res[0]
class DecomposeAtenAtleast2dOp : public OpRewritePattern<AtenAtleast2dOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenAtleast2dOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Type opType = op.getType();

    auto inputType = cast<BaseTensorType>(input.getType());
    SmallVector<int64_t> inputShape(inputType.getSizes());

    if (inputShape.size() >= 2) {
      rewriter.replaceOp(op, input);
      return success();
    }
    auto atleast1dResShape =
        inputShape.empty() ? SmallVector<int64_t, 1>{1} : inputShape;
    auto atleast1dResType = rewriter.getType<ValueTensorType>(
        atleast1dResShape, inputType.getOptionalDtype());
    auto atleast1dRes =
        AtenAtleast1dOp::create(rewriter, loc, atleast1dResType, input);
    Value zero = Torch::ConstantIntOp::create(rewriter, loc,
                                              rewriter.getI64IntegerAttr(0));
    rewriter.replaceOpWithNewOp<AtenUnsqueezeOp>(op, opType, atleast1dRes,
                                                 zero);
    return success();
  }
};
} // namespace

namespace {
// Decompose AtenEinsumOp to AtenMatmulOp, and supports possible reduce
// operation and permute operation. Currently, this pass doesn't support
// Hadamard product. The basic idea is that:
//  Step 1: split the string equation to input/result tokens and find
//    batchingDims, contractingDims, otherDims and reduceDims.
//  Step 2: permute and reshape input tensors suitable
//    for matmul operations.
//  Step 3: use AtenMatmulOp to get the result.
//  Step 4: iteratively execute step 2 & 3 until we get the final result.
//  Step 5: perform remaining permute and reduce operations.
// notice: support static shape only

class DecomposeAtenEinsumOp : public OpRewritePattern<AtenEinsumOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenEinsumOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    SmallVector<Value> inputTensors;
    if (!getListConstructElements(op.getTensors(), inputTensors)) {
      return rewriter.notifyMatchFailure(
          op, "input should comes from a PrimListConstructOp");
    }

    auto allTensorHasSizes = [](Value tensor) {
      auto type = dyn_cast<BaseTensorType>(tensor.getType());
      if (!type || !type.hasSizes())
        return false;
      return true;
    };

    if (!llvm::all_of(inputTensors, allTensorHasSizes)) {
      return rewriter.notifyMatchFailure(op,
                                         "all input tensors should have sizes");
    }

    std::string equation;
    if (!matchPattern(op.getEquation(), m_TorchConstantStr(equation))) {
      return rewriter.notifyMatchFailure(op, "Unsupported value of equation");
    }
    // if "..." in equation, modify it
    if (equation.find("...") != std::string::npos) {
      SmallVector<int64_t> inputRanks;
      for (Value tensor : inputTensors) {
        auto type = cast<BaseTensorType>(tensor.getType());
        inputRanks.push_back(type.getSizes().size());
      }

      if (!rewriteEquationWithEllipsisSlicing(equation, inputRanks)) {
        return rewriter.notifyMatchFailure(
            op, "Unexpected character in equations encountered");
      }
    }

    if (!diagonalizeInputAndRewriteEquation(op.getLoc(), rewriter, equation,
                                            inputTensors)) {
      return rewriter.notifyMatchFailure(op,
                                         "Failed to handle diagonalization");
    }

    SmallVector<char> resultTokens;
    SmallVector<SmallVector<char>> inputTokens;
    if (!parseEquation(equation, inputTokens, resultTokens)) {
      return rewriter.notifyMatchFailure(
          op, "Unexpected character in equations encountered");
    }

    SmallVector<char> lhsTokens = inputTokens[0];
    Value lhs = inputTensors[0];
    Value result;

    for (size_t i = 1; i < inputTensors.size(); ++i) {
      auto rhs = inputTensors[i];
      auto rhsTokens = inputTokens[i];
      SmallVector<char> outTokens;
      if (failed(performMatmul(rewriter, loc, lhs, lhsTokens, rhs, rhsTokens,
                               result, outTokens, resultTokens))) {
        return failure();
      }
      lhs = result;
      lhsTokens = outTokens;
    }

    result = performLastReduceAndPermute(rewriter, loc, op.getType(), lhs,
                                         lhsTokens, resultTokens);
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

namespace {
// Trilinear einstein sum, decomposed to:
// (i1.unsqueeze(expand1) * i2.unsqueeze(expand2) * i3.unsqueeze(expand3))
//    .sum(sumdim)
// The unrollDim operand does not impact the output of the operation, so
// it is ignored.

class DecomposeAten_TrilinearOp : public OpRewritePattern<Aten_TrilinearOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(Aten_TrilinearOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();

    Value input1 = op.getI1();
    Value input2 = op.getI2();
    Value input3 = op.getI3();

    // Expansions
    SmallVector<int64_t> expand1;
    SmallVector<int64_t> expand2;
    SmallVector<int64_t> expand3;
    if (!matchPattern(op.getExpand1(), m_TorchListOfConstantInts(expand1))) {
      return rewriter.notifyMatchFailure(op, "expand1 should be constant");
    }
    if (!matchPattern(op.getExpand2(), m_TorchListOfConstantInts(expand2))) {
      return rewriter.notifyMatchFailure(op, "expand2 should be constant");
    }
    if (!matchPattern(op.getExpand3(), m_TorchListOfConstantInts(expand3))) {
      return rewriter.notifyMatchFailure(op, "expand3 should be constant");
    }

    SmallVector<int64_t> sumDim;
    if (!matchPattern(op.getSumdim(), m_TorchListOfConstantInts(sumDim))) {
      return rewriter.notifyMatchFailure(op, "sumDim should be constant");
    }

    // Check if there are any dimensions that intersect between expand1,
    // expand2, and expand3.
    int64_t totalDims =
        cast<BaseTensorType>(input1.getType()).getSizes().size() +
        expand1.size();
    if (sharedExpandDims(totalDims, expand1, expand2, expand3, sumDim)) {
      // pytorch issue filed: https://github.com/pytorch/pytorch/issues/138353
      // TODO: Remove warning when issue gets resolved.
      op->emitWarning("aten::_trilinear implementation in this case is "
                      "non-functional (returns an empty dimension). We will "
                      "intentionally deviate from this behavior.");
    }

    // Apply unsqueeze to respective input tensors at the specified dimensions
    SmallVector<int64_t> sortedExpand1 = expand1;
    std::sort(sortedExpand1.begin(), sortedExpand1.end());
    for (auto expand : sortedExpand1) {
      Value expandDim = Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(expand));
      input1 = *unsqueezeTensor(rewriter, op, input1, expandDim);
    }
    SmallVector<int64_t> sortedExpand2 = expand2;
    std::sort(sortedExpand2.begin(), sortedExpand2.end());
    for (auto expand : sortedExpand2) {
      Value expandDim = Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(expand));
      input2 = *unsqueezeTensor(rewriter, op, input2, expandDim);
    }
    SmallVector<int64_t> sortedExpand3 = expand3;
    std::sort(sortedExpand3.begin(), sortedExpand3.end());
    for (auto expand : sortedExpand3) {
      Value expandDim = Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(expand));
      input3 = *unsqueezeTensor(rewriter, op, input3, expandDim);
    }

    // Given `result = input1 * input2`, infer the result type from
    // the types of input1 and input2.
    auto inferMulType = [&](BaseTensorType opType, Value input1,
                            Value input2) -> Type {
      // Return unranked tensor type if the trilinear op has unranked tensor
      // type.
      if (!opType.hasSizes())
        return opType;

      SmallVector<int64_t> resultShape;
      SmallVector<Value> resultShapeValue;
      computeBroadcastShape(rewriter, loc, {input1, input2}, resultShape,
                            resultShapeValue);
      BaseTensorType inputType1 = cast<BaseTensorType>(input1.getType());
      return inputType1.getWithSizesAndDtype(resultShape,
                                             inputType1.getOptionalDtype());
    };

    // Apply multiplication operation.
    // The intermediate multiply results have higher rank than the op's result
    // type, because the subsequent sum operations in this decomposition reduce
    // dimensions.
    BaseTensorType opType = cast<BaseTensorType>(op.getType());
    Type type = inferMulType(opType, input1, input2);
    auto mul1 = AtenMulTensorOp::create(rewriter, loc, type, input1, input2);
    type = inferMulType(opType, mul1, input3);
    auto mul2 = AtenMulTensorOp::create(rewriter, loc, type, mul1, input3);

    // Apply sum operation.
    // Parse sumDim in descending order to avoid any issues with the
    // dimensions being removed.
    Value result = mul2;
    SmallVector<int64_t> sortedSumDims = sumDim;
    std::sort(sortedSumDims.rbegin(), sortedSumDims.rend());
    for (int64_t dim : sortedSumDims) {
      Value dimValue = Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(dim));
      result =
          createSumAlongDimension(rewriter, loc, op, result, dimValue, false);
    }

    // The broadcast sizes can be more static than the declared type.
    if (result.getType() != op.getType())
      result =
          TensorStaticInfoCastOp::create(rewriter, loc, op.getType(), result);
    rewriter.replaceOp(op, result);
    return success();
  }

private:
  // Determine if there are any dimensions that intersect between expand1,
  // expand2, and expand3.
  bool sharedExpandDims(const int64_t &totalDims,
                        const SmallVector<int64_t> &expand1,
                        const SmallVector<int64_t> &expand2,
                        const SmallVector<int64_t> &expand3,
                        const SmallVector<int64_t> &sumDim) const {
    for (int64_t i = 0; i < totalDims; ++i) {
      if (!contains(sumDim, i) && contains(expand1, i) &&
          contains(expand2, i) && contains(expand3, i)) {
        return true;
      }
    }
    return false;
  }
  bool contains(const SmallVector<int64_t> &vec, int64_t value) const {
    return std::find(vec.begin(), vec.end(), value) != vec.end();
  }
};
} // namespace

namespace {
// Decompose `aten.diag` into `aten.diagonal` (2D input) or
// `aten.diag_embed` (1D input).
//
// For 1D input: creates a 2D matrix with the input on the diagonal.
// For 2D input: extracts the diagonal of the matrix.
class DecomposeAtenDiagOp : public OpRewritePattern<AtenDiagOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenDiagOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value diagonal = op.getDiagonal();

    std::optional<unsigned> inRank = getTensorRank(self);
    if (!inRank)
      return rewriter.notifyMatchFailure(op, "Expected input to have a rank.");

    if (*inRank == 1) {
      // 1D -> 2D: use diag_embed with default dim1=-2, dim2=-1
      Value minusTwo =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(-2));
      Value minusOne =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(-1));
      rewriter.replaceOpWithNewOp<AtenDiagEmbedOp>(
          op, op.getType(), self, /*offset=*/diagonal, /*dim1=*/minusTwo,
          /*dim2=*/minusOne);
    } else if (*inRank == 2) {
      // 2D -> 1D: use diagonal with dim1=0, dim2=1
      Value zero =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
      Value one =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
      rewriter.replaceOpWithNewOp<AtenDiagonalOp>(
          op, op.getType(), self, /*offset=*/diagonal, /*dim1=*/zero,
          /*dim2=*/one);
    } else {
      return rewriter.notifyMatchFailure(
          op, "Expected input tensor to have rank 1 or 2.");
    }
    return success();
  }
};
} // namespace

namespace {
// Calculate the trace of the input tensor as the sum over its diagonal
// elements. This computation is performed as:
//
// Step1: Obtain the diagonal using AtenDiagonalOp
// Step2: Compute the trace using AtenSumOp.
//
// It is verified that the input tensor has rank two.
class DecomposeAtenTraceOp : public OpRewritePattern<AtenTraceOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenTraceOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    std::optional<unsigned> inRank = getTensorRank(self);
    if (inRank != 2)
      return rewriter.notifyMatchFailure(
          op, "Expected input tensor to have rank 2.");

    Value none = ConstantNoneOp::create(rewriter, loc);
    Value zero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    BaseTensorType inputType = cast<BaseTensorType>(self.getType());

    Value output = op.getResult();
    BaseTensorType outputType = cast<BaseTensorType>(output.getType());

    ArrayRef<int64_t> inputShape = inputType.getSizes();
    int64_t diagonalSize = std::min(inputShape[0], inputShape[1]);
    SmallVector<int64_t> diagonalShape{diagonalSize};
    Type elementType = inputType.getOptionalDtype();
    Type diagonalType = inputType.getWithSizesAndDtype(
        llvm::ArrayRef(diagonalShape), elementType);

    Value diagonal =
        AtenDiagonalOp::create(rewriter, loc, diagonalType, /*input=*/self,
                               /*offset=*/zero, /*dim1=*/zero,
                               /*dim2=*/one);
    Value sum = AtenSumOp::create(rewriter, loc, outputType, /*self=*/diagonal,
                                  /*dtype=*/none);
    rewriter.replaceOp(op, sum);
    return success();
  }
};
} // namespace

static Value getSoftmaxResult(Operation *op, Value self, Value dim,
                              Type resultType, Type accumulatorType,
                              PatternRewriter &rewriter);

namespace {
// Decompose scaled dot product attention into matmul/softmax pipeline when
// there is no masking, dropout, causal, or GQA behaviour.
class DecomposeAtenScaledDotProductAttentionOp
    : public OpRewritePattern<AtenScaledDotProductAttentionOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenScaledDotProductAttentionOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    if (!isa<Torch::NoneType>(op.getAttnMask().getType()))
      return rewriter.notifyMatchFailure(
          op, "attention mask decomposition not implemented");

    double dropoutP;
    if (!matchPattern(op.getDropoutP(), m_TorchConstantFloat(&dropoutP)) ||
        dropoutP != 0.0)
      return rewriter.notifyMatchFailure(
          op, "expected dropout_p to be the constant 0.0");

    bool isCausal;
    if (!matchPattern(op.getIsCausal(), m_TorchConstantBool(&isCausal)) ||
        isCausal)
      return rewriter.notifyMatchFailure(op,
                                         "causal attention not supported yet");

    bool enableGqa;
    if (!matchPattern(op.getEnableGqa(), m_TorchConstantBool(&enableGqa)) ||
        enableGqa)
      return rewriter.notifyMatchFailure(op,
                                         "grouped-query attention unsupported");

    Value query = op.getQuery();
    Value key = op.getKey();
    Value value = op.getValue();

    auto queryValueTensorType = dyn_cast<ValueTensorType>(query.getType());
    auto keyValueTensorType = dyn_cast<ValueTensorType>(key.getType());
    auto valueValueTensorType = dyn_cast<ValueTensorType>(value.getType());
    if (!queryValueTensorType || !keyValueTensorType || !valueValueTensorType)
      return rewriter.notifyMatchFailure(op, "expected value tensor semantics");
    if (!queryValueTensorType.hasSizes() || !keyValueTensorType.hasSizes() ||
        !valueValueTensorType.hasSizes())
      return rewriter.notifyMatchFailure(
          op, "expected tensor inputs to have known shapes");
    if (!queryValueTensorType.hasDtype() || !keyValueTensorType.hasDtype() ||
        !valueValueTensorType.hasDtype())
      return rewriter.notifyMatchFailure(
          op, "expected tensor inputs to have dtypes");
    Type queryDtype = queryValueTensorType.getDtype();
    Type keyDtype = keyValueTensorType.getDtype();
    Type valueDtype = valueValueTensorType.getDtype();
    if (queryDtype != keyDtype || queryDtype != valueDtype)
      return rewriter.notifyMatchFailure(
          op, "expected query, key, and value to share dtype");

    ArrayRef<int64_t> querySizes = queryValueTensorType.getSizes();
    int64_t queryRank = querySizes.size();
    if (queryRank < 3 || queryRank > 4)
      return rewriter.notifyMatchFailure(
          op, "expected query tensor rank to be 3 or 4");
    ArrayRef<int64_t> keySizes = keyValueTensorType.getSizes();
    ArrayRef<int64_t> valueSizes = valueValueTensorType.getSizes();
    if (static_cast<int64_t>(keySizes.size()) != queryRank ||
        static_cast<int64_t>(valueSizes.size()) != queryRank)
      return rewriter.notifyMatchFailure(
          op, "expected query, key, and value to share rank");
    bool hasExplicitHeadDim = queryRank == 4;
    Value oneInt =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value zeroInt =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value rank = AtenDimOp::create(rewriter, loc, query);
    Value lastDim = AtenSubIntOp::create(rewriter, loc, rank, oneInt);
    Value headDim = AtenSizeIntOp::create(rewriter, loc, query, lastDim);
    Value seqDimIndex = AtenSubIntOp::create(rewriter, loc, lastDim, oneInt);
    Value seqLen = AtenSizeIntOp::create(rewriter, loc, query, seqDimIndex);
    Value keySeqLen = AtenSizeIntOp::create(rewriter, loc, key, seqDimIndex);
    Value numHeadsSize =
        hasExplicitHeadDim
            ? (Value)AtenSizeIntOp::create(rewriter, loc, query, oneInt)
            : oneInt;
    Value batchSize = AtenSizeIntOp::create(rewriter, loc, query, zeroInt);
    auto listIntType =
        Torch::ListType::get(Torch::IntType::get(rewriter.getContext()));

    auto getDimValue = [&](int64_t staticDim, Value fallback) -> Value {
      if (staticDim != Torch::kUnknownSize)
        return ConstantIntOp::create(rewriter, loc,
                                     rewriter.getI64IntegerAttr(staticDim));
      return fallback;
    };

    Value scaleFloat;
    if (isa<Torch::NoneType>(op.getScale().getType())) {
      Value sqrtHeadDim = AtenSqrtIntOp::create(rewriter, loc, headDim);
      Value oneFloat =
          ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
      scaleFloat = AtenDivFloatOp::create(rewriter, loc, oneFloat, sqrtHeadDim);
    } else {
      scaleFloat = op.getScale();
    }

    Value negTwo =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(-2));
    Value negOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(-1));

    SmallVector<int64_t> keyTransposedSizes(keySizes.begin(), keySizes.end());
    std::swap(keyTransposedSizes[keyTransposedSizes.size() - 1],
              keyTransposedSizes[keyTransposedSizes.size() - 2]);
    ArrayRef<int64_t> keyTransposedRef(keyTransposedSizes);
    std::optional<ArrayRef<int64_t>> keyTransposedOpt(keyTransposedRef);
    Type keyTransposedType = keyValueTensorType.getWithSizesAndDtypeAndSparsity(
        keyTransposedSizes, keyValueTensorType.getOptionalDtype(),
        keyValueTensorType.getOptionalSparsity());
    Value keyTransposed = AtenTransposeIntOp::create(
        rewriter, loc, keyTransposedType, key, negTwo, negOne);
    SmallVector<Value> keyDims;
    auto getOrFallback = [&](ArrayRef<int64_t> staticDims, unsigned idx,
                             Value fallback) -> Value {
      return getDimValue(idx < staticDims.size() ? staticDims[idx]
                                                 : Torch::kUnknownSize,
                         fallback);
    };
    keyDims.push_back(getOrFallback(keyTransposedSizes, 0, batchSize));
    if (hasExplicitHeadDim) {
      keyDims.push_back(getOrFallback(keyTransposedSizes, 1, numHeadsSize));
      keyDims.push_back(getOrFallback(keyTransposedSizes, 2, headDim));
      keyDims.push_back(getOrFallback(keyTransposedSizes, 3, keySeqLen));
    } else {
      keyDims.push_back(getOrFallback(keyTransposedSizes, 1, headDim));
      keyDims.push_back(getOrFallback(keyTransposedSizes, 2, keySeqLen));
    }
    Value keyTransposeShapeList =
        PrimListConstructOp::create(rewriter, loc, listIntType, keyDims);
    keyTransposed = AtenViewOp::create(rewriter, loc, keyTransposedType,
                                       keyTransposed, keyTransposeShapeList);

    auto getStaticDim = [](ArrayRef<int64_t> sizes, int64_t index) {
      if (index < 0)
        index += sizes.size();
      if (index < 0 || index >= static_cast<int64_t>(sizes.size()))
        return Torch::kUnknownSize;
      return sizes[index];
    };
    int64_t queryBatchStatic = getStaticDim(querySizes, 0);
    int64_t querySeqStatic = getStaticDim(querySizes, -2);
    int64_t keySeqStatic = getStaticDim(keySizes, -2);
    int64_t queryHeadsStatic =
        hasExplicitHeadDim ? getStaticDim(querySizes, 1) : 1;
    SmallVector<int64_t, 4> scoresSizes;
    if (hasExplicitHeadDim)
      scoresSizes.assign(
          {queryBatchStatic, queryHeadsStatic, querySeqStatic, keySeqStatic});
    else
      scoresSizes.assign({queryBatchStatic, querySeqStatic, keySeqStatic});
    Type scoresType = ValueTensorType::get(
        op->getContext(),
        ArrayRef<int64_t>(scoresSizes.begin(), scoresSizes.end()),
        queryValueTensorType.getOptionalDtype(),
        queryValueTensorType.getOptionalSparsity());
    Value scores =
        AtenMatmulOp::create(rewriter, loc, scoresType, query, keyTransposed);
    SmallVector<Value> scoresDims;
    scoresDims.push_back(getDimValue(scoresSizes[0], batchSize));
    unsigned seqIndex = 1;
    if (hasExplicitHeadDim) {
      scoresDims.push_back(getDimValue(scoresSizes[1], numHeadsSize));
      seqIndex = 2;
    }
    scoresDims.push_back(getDimValue(scoresSizes[seqIndex], seqLen));
    scoresDims.push_back(getDimValue(scoresSizes.back(), keySeqLen));
    Value scoresShapeList =
        PrimListConstructOp::create(rewriter, loc, listIntType, scoresDims);
    scores =
        AtenViewOp::create(rewriter, loc, scoresType, scores, scoresShapeList);
    Value scaledScores =
        AtenMulScalarOp::create(rewriter, loc, scoresType, scores, scaleFloat);

    Value softmax = getSoftmaxResult(op.getOperation(), scaledScores, negOne,
                                     scoresType, scoresType, rewriter);
    if (!softmax)
      return rewriter.notifyMatchFailure(op,
                                         "failed to compute softmax scores");

    Value output =
        AtenMatmulOp::create(rewriter, loc, op.getType(), softmax, value);

    rewriter.replaceOp(op, output);
    return success();
  }
};
} // namespace

// Calculates the softmax function on the given `input` tensor. Softmax(x) =
// exp(x)/sum(exp(x)).
// To avoid overflow we use the following decomposition rule:
//     x_max = max(input, dim, keepdim = True)
//     unnorm = aten.exp(input - x_max)
//     softmax = unnorm / sum(unnorm, dim, keepdim = True)
static Value getSoftmaxResult(Operation *op, Value self, Value dim,
                              Type resultType, Type accumulatorType,
                              PatternRewriter &rewriter) {
  Location loc = op->getLoc();
  if (resultType != accumulatorType)
    self = convertTensorToDtype(rewriter, loc, self, accumulatorType);
  Value xMax =
      createMaxAlongDimension(rewriter, loc, op, self, dim, /*keepDim=*/true);

  if (!xMax)
    return nullptr;
  Value unNormalized =
      createTensorSub(rewriter, loc, self.getType(), self, xMax);
  Value unNormalizedExp =
      AtenExpOp::create(rewriter, loc, self.getType(), unNormalized);
  Value sum = createSumAlongDimension(rewriter, loc, op, unNormalizedExp, dim,
                                      /*keepDim=*/true);
  if (!sum)
    return nullptr;

  Value result = AtenDivTensorOp::create(rewriter, loc, self.getType(),
                                         unNormalizedExp, sum);
  if (resultType != accumulatorType)
    result = convertTensorToDtype(rewriter, loc, result,
                                  cast<BaseTensorType>(resultType).getDtype());

  return result;
}

// Decompose softmax into: exp(x) / sum(exp(x))
namespace {
class DecomposeAtenSoftmaxIntOp : public OpRewritePattern<AtenSoftmaxIntOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSoftmaxIntOp op,
                                PatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    BaseTensorType resultTensorType = cast<BaseTensorType>(op.getType());
    if (!resultTensorType.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "expected result type to have a dtype");
    }
    Type resultTensorDtype = resultTensorType.getDtype();
    if (!isa<mlir::FloatType>(resultTensorDtype))
      return rewriter.notifyMatchFailure(op,
                                         "Only support floating-point type");

    // If `dtype` arg is non-none then convert the input to `dtype`.
    if (!isa<Torch::NoneType>(op.getDtype().getType())) {
      Location loc = op.getLoc();
      Value none = ConstantNoneOp::create(rewriter, loc);
      Value cstFalse = ConstantBoolOp::create(rewriter, loc, false);
      self = AtenToDtypeOp::create(
          rewriter, loc, resultTensorType, self,
          getDtypeIntValueForType(rewriter, loc, resultTensorDtype),
          /*non_blocking=*/cstFalse, /*copy=*/cstFalse, /*memory_format=*/none);
    }

    Type accumulatorTensorType = getDefaultAccType(rewriter, resultTensorDtype);

    Value result =
        getSoftmaxResult(op.getOperation(), self, op.getDim(), resultTensorType,
                         accumulatorTensorType, rewriter);
    if (!result)
      return failure();
    rewriter.replaceOpWithNewOp<TensorStaticInfoCastOp>(op, op.getType(),
                                                        result);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAten_SoftmaxOp : public OpRewritePattern<Aten_SoftmaxOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(Aten_SoftmaxOp op,
                                PatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    BaseTensorType tensorType = cast<BaseTensorType>(self.getType());
    if (!tensorType.hasDtype() || !isa<mlir::FloatType>(tensorType.getDtype()))
      return rewriter.notifyMatchFailure(op, "Only support floating type");
    bool halfToFloat;
    if (!matchPattern(op.getHalfToFloat(), m_TorchConstantBool(&halfToFloat)))
      return rewriter.notifyMatchFailure(
          op, "Expected a boolean value for half_to_float");

    BaseTensorType resultTensorType = cast<BaseTensorType>(op.getType());
    if (!resultTensorType.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "expected result type to have a dtype");
    }
    Type resultTensorDtype = resultTensorType.getDtype();
    // `torch.ops.aten._softmax`'s softmax with half to float conversion is not
    // supported on CPU, but we go ahead with the decomposing.
    // TODO: Add an e2e test once upstream support is added.
    // If `half_to_float` is set, we convert the input's elemental type to match
    // that of output's.
    if (halfToFloat) {
      Location loc = op.getLoc();
      Value none = ConstantNoneOp::create(rewriter, loc);
      Value cstFalse = ConstantBoolOp::create(rewriter, loc, false);
      self = AtenToDtypeOp::create(
          rewriter, loc, resultTensorType, self,
          getDtypeIntValueForType(rewriter, loc, resultTensorDtype),
          /*non_blocking=*/cstFalse, /*copy=*/cstFalse, /*memory_format=*/none);
    }

    Type accumulatorTensorType = getDefaultAccType(rewriter, resultTensorDtype);

    Value result =
        getSoftmaxResult(op.getOperation(), self, op.getDim(), resultTensorType,
                         accumulatorTensorType, rewriter);
    if (!result)
      return op.emitError("failed to get softmax result");
    rewriter.replaceOpWithNewOp<TensorStaticInfoCastOp>(op, resultTensorType,
                                                        result);
    return success();
  }
};
} // namespace

// Ref:
// https://github.com/pytorch/pytorch/blob/5314ae2660a778b87987030182f787bb6cb092c0/aten/src/ATen/native/transformers/attention.cpp#L663-L673
namespace {
class DecomposeAten_SafeSoftmaxOp
    : public OpRewritePattern<Aten_SafeSoftmaxOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(Aten_SafeSoftmaxOp op,
                                PatternRewriter &rewriter) const override {
    BaseTensorType resultTensorType = cast<BaseTensorType>(op.getType());
    if (!resultTensorType.hasDtype() || !resultTensorType.hasSizes()) {
      return rewriter.notifyMatchFailure(
          op, "expected result type to have sizes and dtype");
    }
    SmallVector<int64_t> sizes(resultTensorType.getSizes());

    int64_t dimInt;
    if (!matchPattern(op.getDim(), m_TorchConstantInt(&dimInt)))
      return rewriter.notifyMatchFailure(op, "Unsupported: non-constant dim");

    dimInt = toPositiveDim(dimInt, sizes.size());
    if (!isValidDim(dimInt, sizes.size()))
      return rewriter.notifyMatchFailure(op, "dim int is not valid");

    Location loc = op.getLoc();
    Value softmax = AtenSoftmaxIntOp::create(
        rewriter, loc, op.getType(), op.getSelf(), op.getDim(), op.getDtype());

    Type resultTensorDtype = resultTensorType.getDtype();

    Value negInfinity = getConstantWithGivenDtypeAndValue(
        rewriter, loc, -std::numeric_limits<double>::infinity(),
        resultTensorDtype);

    auto boolDtype = rewriter.getI1Type();
    auto boolTensorType =
        resultTensorType.getWithSizesAndDtype(sizes, boolDtype);
    Value masked = AtenEqScalarOp::create(rewriter, loc, boolTensorType,
                                          op.getSelf(), negInfinity);

    sizes[dimInt] = 1;
    auto maskedRowsType =
        resultTensorType.getWithSizesAndDtype(sizes, boolDtype);
    Value cstTrue = Torch::ConstantBoolOp::create(rewriter, loc,
                                                  rewriter.getBoolAttr(true));
    Value maskedRows = AtenAllDimOp::create(rewriter, loc, maskedRowsType,
                                            masked, op.getDim(), cstTrue);
    Value cstZero = getConstantWithGivenDtypeAndValue(rewriter, loc, 0.0,
                                                      resultTensorDtype);
    rewriter.replaceOpWithNewOp<AtenWhereScalarSelfOp>(
        op, resultTensorType, maskedRows, cstZero, softmax);
    return success();
  }
};
} // namespace

// Aten_SoftmaxBackwardDataOp(gradOutput, output, dim) =>
//    newGrad = gradOutput * output
//    result = newGrad - output * sum(newGrad, dim))
//
// Refer to
// https://github.com/pytorch/pytorch/blob/15fecc4c830a3907fde4b44c9962dc4144da50a4/torch/csrc/jit/codegen/cuda/ops/normalization.cpp#L31
namespace {
class DecomposeAten_SoftmaxBackwardDataOp
    : public OpRewritePattern<Aten_SoftmaxBackwardDataOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(Aten_SoftmaxBackwardDataOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value gradOutput = op.getGradOutput();
    Value output = op.getOutput();
    Value dim = op.getDim();

    BaseTensorType tensorType = cast<BaseTensorType>(gradOutput.getType());
    if (!tensorType.hasDtype() || !isa<mlir::FloatType>(tensorType.getDtype()))
      return rewriter.notifyMatchFailure(op, "Only support floating type");

    Value newGrad =
        AtenMulTensorOp::create(rewriter, loc, tensorType, gradOutput, output);
    Value result = createSoftmaxBackwardCommonKernel(
        rewriter, loc, op, tensorType, newGrad, output, newGrad, dim);
    if (!result)
      return rewriter.notifyMatchFailure(
          op,
          "nullptr returned by createSoftmaxBackwardCommonKernel function.");
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

// AtenTanhBackwardOp(gradOutput, output) =>
//    result = gradOutput * (1 - output^2)
// To get away from broadcasts the above formula is expanded i.e.,
// result = gradOutput - (gradOutput * output^2)
namespace {
class DecomposeAtenTanhBackwardOp
    : public OpRewritePattern<AtenTanhBackwardOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenTanhBackwardOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value gradOutput = op.getGradOutput();

    // `output` is the value flowing out from tanh. Hence, tanh(x) = output.
    //  Since, dTanh(x) = (1 - tanh(x)^2) hence, dOutput = (1 - output^2).
    Value output = op.getOutput();

    BaseTensorType tensorType = cast<BaseTensorType>(gradOutput.getType());
    if (!tensorType.hasDtype() || !isa<mlir::FloatType>(tensorType.getDtype()))
      return rewriter.notifyMatchFailure(op, "Only support floating type");

    Value tanhSquare =
        AtenMulTensorOp::create(rewriter, loc, tensorType, output, output);
    Value gradMulTanhSquare = AtenMulTensorOp::create(rewriter, loc, tensorType,
                                                      tanhSquare, gradOutput);

    Value newGrad = createTensorSub(rewriter, loc, tensorType, gradOutput,
                                    gradMulTanhSquare);
    rewriter.replaceOp(op, newGrad);
    return success();
  }
};
} // namespace

// Aten_LogSoftmaxBackwardDataOp(gradOutput, output, dim) =>
//    result = gradOutput - (exp(output) * sum(gradOutput, dim))
namespace {
class DecomposeAten_LogSoftmaxBackwardDataOp
    : public OpRewritePattern<Aten_LogSoftmaxBackwardDataOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(Aten_LogSoftmaxBackwardDataOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value gradOutput = op.getGradOutput();
    Value output = op.getOutput();
    Value dim = op.getDim();

    BaseTensorType tensorType = cast<BaseTensorType>(gradOutput.getType());
    if (!tensorType.hasDtype() || !isa<mlir::FloatType>(tensorType.getDtype()))
      return rewriter.notifyMatchFailure(op, "Only support floating type");

    Value expOut = AtenExpOp::create(rewriter, loc, tensorType, output);
    Value result = createSoftmaxBackwardCommonKernel(
        rewriter, loc, op, tensorType, gradOutput, expOut, gradOutput, dim);
    if (!result)
      return rewriter.notifyMatchFailure(
          op,
          "nullptr returned by createSoftmaxBackwardCommonKernel function.");
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

namespace {
/// We decompose aten.amax into a set of aten.max.dim op(s) depending on the
/// number of dimensions across which the max needs to be computed.
/// Eg:
///   INPUT:
///      final_output = aten.amax(initial_input, dim=(0, 2, 1), keepdim=False)
///
///   OUTPUT:
///      input_1 = aten.max.dim(initial_input, 2, keepdim)  #1
///      input_2 = aten.max.dim(input_1, 1, keepdim)   #2
///      final_output = aten.max.dim(input_2, 0, keepdim) #3
///
/// NOTE: We iterate over, in reverse order, every dimension included in `dim`
///       of the `aten.amax` op and create an `aten.amax.dim` op.
///       Input tensor to the next `aten.amax.dim` op is thus the output of the
///       previous `aten.amax.dim` op.
template <typename OpTy, typename DecompOpTy>
class DecomposeAtenAminAmaxOp : public OpRewritePattern<OpTy> {
public:
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    bool keepDim;
    if (!matchPattern(op.getKeepdim(), m_TorchConstantBool(&keepDim)))
      return rewriter.notifyMatchFailure(
          op, "Expected a constant boolean value for keepDim");

    Value input = op.getSelf();
    auto inputTy = dyn_cast<Torch::ValueTensorType>(input.getType());
    if (!inputTy || !inputTy.hasSizes()) {
      return rewriter.notifyMatchFailure(op,
                                         "Expected input type having sizes");
    }

    SmallVector<int64_t, 4> dims;
    if (!matchPattern(op.getDim(), m_TorchListOfConstantInts(dims)))
      return rewriter.notifyMatchFailure(op,
                                         "non-const dim parameter unsupported");
    if (dims.size() == 0) {
      dims = llvm::to_vector(llvm::seq<int64_t>(0, inputTy.getSizes().size()));
    }

    int64_t inputRank = inputTy.getSizes().size();
    if (inputRank == 0) {
      // Scalar reductions accept dimension 0 or -1 without changing shape.
      if (dims.size() > 1 || (!dims.empty() && dims[0] != 0 && dims[0] != -1))
        return rewriter.notifyMatchFailure(
            op, "invalid scalar reduction dimensions");
      if (input.getType() != op.getType())
        return rewriter.notifyMatchFailure(
            op, "scalar reduction requires matching input and result types");
      rewriter.replaceOp(op, input);
      return success();
    }

    llvm::for_each(dims, [&](int64_t &d) { d = toPositiveDim(d, inputRank); });

    // For every dimension included in `dim` of the op, iterated over in
    // reverse order, we create a call to aten.max.dim.
    std::sort(dims.rbegin(), dims.rend());
    for (int64_t dimInt : dims) {
      if (!isValidDim(dimInt, inputRank))
        return rewriter.notifyMatchFailure(op, "dim is statically invalid");
      Value dim = Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(dimInt));
      // The input to the next invocation of aten.max.dim is the output of the
      // previous aten.max.dim op.
      static_assert(std::is_same_v<OpTy, AtenAmaxOp> ||
                    std::is_same_v<OpTy, AtenAminOp>);
      if (std::is_same_v<OpTy, AtenAmaxOp>) {
        input = createMaxAlongDimension(rewriter, loc, op, input, dim, keepDim);
      } else if (std::is_same_v<OpTy, AtenAminOp>) {
        input = createMinAlongDimension(rewriter, loc, op, input, dim, keepDim);
      }
    }
    rewriter.replaceOp(op, input);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenMaxDimOp : public OpRewritePattern<AtenMaxDimOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenMaxDimOp op,
                                PatternRewriter &rewriter) const override {
    auto inputType = dyn_cast<ValueTensorType>(op.getSelf().getType());
    auto indicesType = dyn_cast<ValueTensorType>(op.getIndices().getType());
    if (!inputType || !inputType.hasSizes() || !inputType.getSizes().empty() ||
        inputType.getOptionalSparsity() ||
        !isa_and_nonnull<mlir::FloatType, IntegerType>(
            inputType.getOptionalDtype()) ||
        op.getValues().getType() != inputType || !indicesType ||
        !indicesType.hasSizes() || !indicesType.getSizes().empty() ||
        indicesType.getOptionalSparsity() || !indicesType.hasDtype() ||
        !indicesType.getDtype().isSignedInteger(64))
      return rewriter.notifyMatchFailure(op, "expected a scalar maximum");

    int64_t dim;
    bool keepDim;
    if (!matchPattern(op.getDim(), m_TorchConstantInt(&dim)) ||
        (dim != 0 && dim != -1) ||
        !matchPattern(op.getKeepdim(), m_TorchConstantBool(&keepDim)))
      return rewriter.notifyMatchFailure(op,
                                         "expected a valid constant dimension");

    // Scalar max accepts dim 0 and -1. Both results stay scalar even with
    // keepdim; forwarding the input also preserves NaNs and signed zero.
    Value index = ValueTensorLiteralOp::create(
        rewriter, op.getLoc(), indicesType,
        DenseIntElementsAttr::get(indicesType.toBuiltinTensor(),
                                  ArrayRef<int64_t>{0}));
    rewriter.replaceOp(op, {op.getSelf(), index});
    return success();
  }
};
} // namespace

// Decompose `AtenArgMaxOp` into `AtenMaxDimOp` as well as `AtenArgMinOp` into
// `AtenMinDimOp`
namespace {
template <typename OpTy, typename DecompOpTy>
class DecomposeAtenArgMinMaxOp : public OpRewritePattern<OpTy> {
public:
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Value dim = op.getDim();
    Value result = op.getResult();

    bool keepDim;
    if (!matchPattern(op.getKeepdim(), m_TorchConstantBool(&keepDim))) {
      return rewriter.notifyMatchFailure(
          op, "expected keepdim to be a constant bool");
    }
    BaseTensorType inputType = cast<BaseTensorType>(input.getType());
    BaseTensorType indicesTensorType = cast<BaseTensorType>(result.getType());
    std::optional<unsigned> maybeInputRank = getTensorRank(input);
    if (!maybeInputRank || *maybeInputRank == 0) {
      return rewriter.notifyMatchFailure(
          op, "expected input tensor to have a rank > 0");
    }
    unsigned inputRank = *maybeInputRank;
    if (!indicesTensorType.hasSizes())
      return failure();
    BaseTensorType valueTensorType = cast<BaseTensorType>(
        inputType.getWithSizesAndDtype(indicesTensorType.getOptionalSizes(),
                                       inputType.getOptionalDtype()));

    // If the dim type is `NoneType` i.e. reduce along all the dimensions.
    // `AtenMaxDimOp` and `AtenMinDimOp` do not support dim as `NoneType` so
    // first the input tensor is flattened to 1d tensor and then the reduction
    // happens on the 0th dimension.
    if (isa<Torch::NoneType>(dim.getType())) {
      Value zero = ConstantIntOp::create(rewriter, loc, 0);
      Value falseValue = ConstantBoolOp::create(rewriter, loc, false);
      if (inputType.getSizes().size() > 1) {
        int64_t flattenSize = Torch::kUnknownSize;
        if (inputType.areAllSizesKnown()) {
          flattenSize = 1;
          for (int64_t sze : inputType.getSizes())
            flattenSize *= sze;
        }
        auto flattenType = cast<BaseTensorType>(inputType.getWithSizesAndDtype(
            {flattenSize}, inputType.getOptionalDtype()));
        Value end = ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(inputRank - 1));
        input = AtenFlattenUsingIntsOp::create(rewriter, loc, flattenType,
                                               input, zero, end);
      }
      Value resultIndices =
          DecompOpTy::create(
              rewriter, loc,
              valueTensorType.getWithSizesAndDtype(
                  ArrayRef<int64_t>{}, valueTensorType.getOptionalDtype()),
              indicesTensorType.getWithSizesAndDtype(
                  ArrayRef<int64_t>{}, indicesTensorType.getOptionalDtype()),
              input, /*dim=*/zero, /*keepdim=*/falseValue)
              .getIndices();
      if (keepDim) {
        Value one =
            ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
        Value dimList = PrimListConstructOp::create(
            rewriter, loc,
            Torch::ListType::get(Torch::IntType::get(rewriter.getContext())),
            SmallVector<Value>(inputRank, one));
        resultIndices =
            AtenReshapeOp::create(rewriter, loc,
                                  indicesTensorType.getWithSizesAndDtype(
                                      SmallVector<int64_t>(inputRank, 1),
                                      indicesTensorType.getOptionalDtype()),
                                  resultIndices, dimList);
      }
      rewriter.replaceOp(op, resultIndices);
      return success();
    } else {
      Value resultIndices =
          DecompOpTy::create(rewriter, loc, valueTensorType, indicesTensorType,
                             input, dim, op.getKeepdim())
              .getIndices();
      rewriter.replaceOp(op, resultIndices);
      return success();
    }
  }
};
} // namespace

// Decompose `AtenAminmaxOp` to `AtenAminOp` + `AtenAmaxOp`
namespace {
class DecomposeAtenAminmaxOp : public OpRewritePattern<AtenAminmaxOp> {
public:
  using OpRewritePattern<AtenAminmaxOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenAminmaxOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Torch::ListType listType =
        rewriter.getType<Torch::ListType>(rewriter.getType<Torch::IntType>());
    Value dimList;
    if (isa<Torch::NoneType>(op.getDim().getType())) {
      dimList = Torch::PrimListConstructOp::create(rewriter, loc, listType,
                                                   ArrayRef<Value>{});
    } else {
      dimList = Torch::PrimListConstructOp::create(
          rewriter, loc, listType, ArrayRef<Value>{op.getDim()});
    }

    auto amin = AtenAminOp::create(rewriter, loc, op.getMin().getType(),
                                   op.getSelf(), dimList, op.getKeepdim());
    auto amax = AtenAmaxOp::create(rewriter, loc, op.getMax().getType(),
                                   op.getSelf(), dimList, op.getKeepdim());
    rewriter.replaceOp(op, {amin, amax});
    return success();
  }
};
} // namespace

// Decompose `aten.bucketize` into the following op sequence:
//
// def aten_bucketize(input, boundaries, out_int32, right):
//     unsqz_input = input.unsqueeze(-1)
//     if not right:
//         comparison = unsqz_input <= boundaries
//     else:
//         comparison = unsqz_input < boundaries
//     indices = torch.argmax(comparison.float(), dim=-1)
//     within_bound = comparison[..., -1]
//     result = torch.where(within_bound, indices, boundaries.shape[0])
//     if out_int32:
//         result = result.int()
//     return result
//
namespace {
class DecomposeAtenBucketizeTensorOp
    : public OpRewritePattern<AtenBucketizeTensorOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenBucketizeTensorOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value input = op.getSelf();
    auto inputType = cast<BaseTensorType>(input.getType());
    if (!inputType.hasSizes()) {
      return rewriter.notifyMatchFailure(
          op, "unimplemented: input must have known sizes");
    }
    ArrayRef<int64_t> inputShape = inputType.getSizes();

    Value boundaries = op.getBoundaries();
    auto boundariesType = cast<BaseTensorType>(boundaries.getType());
    if (!boundariesType.hasSizes() || boundariesType.getSizes().size() != 1) {
      return rewriter.notifyMatchFailure(op,
                                         "unimplemented: boundaries must have "
                                         "known sizes and must be a 1D array");
    }
    int64_t boundariesSize = boundariesType.getSizes()[0];

    bool outInt32;
    if (!matchPattern(op.getOutInt32(), m_TorchConstantBool(&outInt32))) {
      return rewriter.notifyMatchFailure(
          op, "unimplemented: out_int32 must be a constant bool");
    }

    bool right;
    if (!matchPattern(op.getRight(), m_TorchConstantBool(&right))) {
      return rewriter.notifyMatchFailure(
          op, "unimplemented: right must be a constant bool");
    }

    // unsqueeze input at the last dim to make it broadcastable with boundaries
    Value constMinusOne = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(-1));
    auto unsqzTensorInfo =
        unsqueezeTensor(rewriter, op, input, /*dim=*/constMinusOne);
    if (failed(unsqzTensorInfo)) {
      return rewriter.notifyMatchFailure(op,
                                         "cannot generate unsqueeze tensor");
    }
    Value unsqzInput = *unsqzTensorInfo;

    // compare unsqueezed input with boundaries
    SmallVector<int64_t> compareShape(inputShape);
    compareShape.push_back(boundariesSize);
    Type compareType =
        inputType.getWithSizesAndDtype(compareShape, rewriter.getI1Type());
    Value compare;
    if (!right) {
      compare = AtenLeTensorOp::create(rewriter, loc, compareType, unsqzInput,
                                       boundaries);
    } else {
      compare = AtenLtTensorOp::create(rewriter, loc, compareType, unsqzInput,
                                       boundaries);
    }

    // convert the comparison results to float32 as the argmax op input,
    // which does not support integer dtype in LINALG backend
    Value compareF32 =
        convertTensorToDtype(rewriter, loc, compare, rewriter.getF32Type());

    // get the first boundary index where the input element is less than (or
    // equal to) the boundary value
    Type indicesType = inputType.getWithSizesAndDtype(
        inputShape, rewriter.getIntegerType(64, IntegerType::Signed));
    Value constFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
    Value indices = AtenArgmaxOp::create(rewriter, loc, indicesType, compareF32,
                                         /*dim=*/constMinusOne,
                                         /*keepdim=*/constFalse);

    // get the comparison results between each input element and the rightmost
    // boundary value
    Type withinUpperBoundType =
        inputType.getWithSizesAndDtype(inputShape, rewriter.getI1Type());
    Value withinUpperBound = AtenSelectIntOp::create(
        rewriter, loc, withinUpperBoundType, compare, /*dim=*/constMinusOne,
        /*index=*/constMinusOne);

    // If the input element is less than (or equal to) the rightmost boundary,
    // take the max index as result. Otherwise, the element is beyond the
    // rightmost boundary, so take the boundary size.
    Value constZero = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value upperBound =
        AtenSizeIntOp::create(rewriter, loc, boundaries, /*dim=*/constZero);
    Value result = AtenWhereScalarOtherOp::create(
        rewriter, loc, indicesType, withinUpperBound, indices, upperBound);

    if (outInt32) {
      result = convertTensorToDtype(
          rewriter, loc, result,
          rewriter.getIntegerType(32, IntegerType::Signed));
    }

    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

// To avoid overflow we use the following decomposition rule:
//  x_max = aten.max(x, dim, keepdim=True)[0]
//  shifted = x - x_max
//  shifted_logsumexp = aten.log(aten.sum(aten.exp(shifted), dim, keepdim=True))
//  log_softmax = shifted - shifted_logsumexp
template <typename OpTy>
static Value getLogSoftmaxResult(OpTy op, PatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value dim = op.getDim();
  Value self = op.getSelf();
  BaseTensorType tensorType = cast<BaseTensorType>(self.getType());
  Value xMax =
      createMaxAlongDimension(rewriter, loc, op, self, dim, /*keepDim=*/true);
  if (!xMax)
    return nullptr;

  Value shifted = createTensorSub(rewriter, loc, tensorType, self, xMax);
  Value shiftedExp = AtenExpOp::create(rewriter, loc, tensorType, shifted);
  Value shiftedSumExp =
      createSumAlongDimension(rewriter, loc, op, shiftedExp, dim,
                              /*keepDim=*/true);
  if (!shiftedSumExp)
    return nullptr;

  Value shiftedLogSumExp =
      AtenLogOp::create(rewriter, loc, shiftedSumExp.getType(), shiftedSumExp);
  Value result =
      createTensorSub(rewriter, loc, op.getType(), shifted, shiftedLogSumExp);
  return result;
}

namespace {
class DecomposeAtenLogSoftmaxIntOp
    : public OpRewritePattern<AtenLogSoftmaxIntOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLogSoftmaxIntOp op,
                                PatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    if (!isa<Torch::NoneType>(op.getDtype().getType()))
      return rewriter.notifyMatchFailure(
          op, "Unimplemented non-None dtype for log_softmax");

    BaseTensorType tensorType = cast<BaseTensorType>(self.getType());
    if (!tensorType.hasDtype() || !isa<mlir::FloatType>(tensorType.getDtype()))
      return rewriter.notifyMatchFailure(op, "Only support floating type");

    Value logSoftmax = getLogSoftmaxResult(op, rewriter);
    if (!logSoftmax)
      return rewriter.notifyMatchFailure(
          op, "getLogSoftmaxResult function returned nullptr");
    rewriter.replaceOp(op, logSoftmax);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAten_LogSoftmaxOp : public OpRewritePattern<Aten_LogSoftmaxOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(Aten_LogSoftmaxOp op,
                                PatternRewriter &rewriter) const override {
    bool halfToFloat;
    if (!matchPattern(op.getHalfToFloat(), m_TorchConstantBool(&halfToFloat)))
      return rewriter.notifyMatchFailure(
          op, "Expected a boolean value for half_to_float");

    // Currently, setting `halfToFloat` is not supported as the E2E testing for
    // the same is not present on CPU.
    if (halfToFloat)
      return rewriter.notifyMatchFailure(
          op, "halfToFloat is currently not supported.");
    Value _logSoftmax = getLogSoftmaxResult(op, rewriter);
    if (!_logSoftmax)
      return rewriter.notifyMatchFailure(
          op, "getLogSoftmaxResult function returned nullptr");
    rewriter.replaceOp(op, _logSoftmax);
    return success();
  }
};
} // namespace

// Decompose AtenLogCumsumExpOp into: AtenExpOp,
// AtenCumsumOp and AtenLogOp
// logcumsumexp(x)[i][j] = log(sum_{k=0}^{j} exp(x[i][k]))
namespace {
class DecomposeAtenLogCumsumExpOp
    : public OpRewritePattern<AtenLogcumsumexpOp> {
public:
  using OpRewritePattern<AtenLogcumsumexpOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLogcumsumexpOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();

    auto inputType = dyn_cast<BaseTensorType>(input.getType());
    auto resultType = dyn_cast<BaseTensorType>(op.getType());

    if (!inputType || !inputType.hasDtype())
      return rewriter.notifyMatchFailure(op, "input should have dtype.");

    if (isa<mlir::IntegerType>(inputType.getDtype()))
      return rewriter.notifyMatchFailure(op, "integer dtype is not allowed.");

    // TODO: support complex type in future.
    if (isa<mlir::ComplexType>(inputType.getDtype()))
      return rewriter.notifyMatchFailure(op,
                                         "doesn't support complex type now");

    if (!inputType.hasSizes())
      return rewriter.notifyMatchFailure(op, "input should have known size.");

    int64_t inputRank = inputType.getSizes().size();
    int64_t dim;
    if (!matchPattern(op.getDim(), m_TorchConstantInt(&dim)))
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: Only constant dim value is supported.");
    dim = toPositiveDim(dim, inputRank);
    if (!isValidDim(dim, inputRank))
      return rewriter.notifyMatchFailure(op, "invalid dim.");

    Value dtypeVal =
        getDtypeIntValueForType(rewriter, loc, inputType.getDtype());
    Value expInput = AtenExpOp::create(rewriter, loc, resultType, input);
    Value cumsum = AtenCumsumOp::create(rewriter, loc, resultType, expInput,
                                        op.getDim(), dtypeVal);
    rewriter.replaceOpWithNewOp<AtenLogOp>(op, resultType, cumsum);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenLogSigmoidOp : public OpRewritePattern<AtenLogSigmoidOp> {
public:
  using OpRewritePattern<AtenLogSigmoidOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLogSigmoidOp op,
                                PatternRewriter &rewriter) const override {
    Value sigmoid = AtenSigmoidOp::create(rewriter, op.getLoc(), op.getType(),
                                          op.getSelf());
    rewriter.replaceOpWithNewOp<AtenLogOp>(op, op.getType(), sigmoid);
    return success();
  }
};
} // namespace

// Numerically stable decomposition of logaddexp / logaddexp2.
//   logaddexp(a, b)  = log (exp (a) + exp (b))  = m + log1p(exp (-|a - b|))
//   logaddexp2(a, b) = log2(exp2(a) + exp2(b))  = m + log2(1 + exp2(-|a - b|))
// where m = max(a, b). Carrying `m` outside the exponential and only ever
// exponentiating the non-positive value -|a - b| avoids the +inf overflow of
// the naive `log(exp(a) + exp(b))` form when a or b exceeds ~88 in float32.
// `useBase2` selects the base-2 variant (exp2/log2); base-e uses log1p
// directly.
template <typename OpTy>
static LogicalResult decomposeLogAddExp(OpTy op, PatternRewriter &rewriter,
                                        bool useBase2) {
  Location loc = op.getLoc();
  Value self = op.getSelf();
  Value other = op.getOther();
  auto outTy = cast<BaseTensorType>(op.getType());

  // diff = a - b; |diff|; -|diff|  (broadcast to the result type).
  Value diff = createTensorSub(rewriter, loc, outTy, self, other);
  Value absDiff = AtenAbsOp::create(rewriter, loc, outTy, diff);
  Value negAbsDiff = AtenNegOp::create(rewriter, loc, outTy, absDiff);

  // m = max(a, b).
  Value maxAB = AtenMaximumOp::create(rewriter, loc, outTy, self, other);

  Value logTerm;
  if (useBase2) {
    // log2(1 + exp2(-|a - b|)) -- no log2p1 op, so form 1 + ... explicitly.
    Value expTerm = AtenExp2Op::create(rewriter, loc, outTy, negAbsDiff);
    Value one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value onePlus = AtenAddScalarOp::create(rewriter, loc, outTy, expTerm,
                                            /*other=*/one, /*alpha=*/one);
    logTerm = AtenLog2Op::create(rewriter, loc, outTy, onePlus);
  } else {
    // log1p(exp(-|a - b|)).
    Value expTerm = AtenExpOp::create(rewriter, loc, outTy, negAbsDiff);
    logTerm = AtenLog1pOp::create(rewriter, loc, outTy, expTerm);
  }

  Value alpha =
      ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1));
  Value stable =
      AtenAddTensorOp::create(rewriter, loc, outTy, maxAB, logTerm, alpha);

  // When both inputs are the same infinity (a == b == +/-inf) the diff a - b
  // is NaN, which poisons `stable` into NaN. PyTorch instead returns that
  // shared infinity. Guard on the already-computed max: whenever m = max(a, b)
  // is infinite, m is itself the correct answer, so select it over `stable`:
  //   result = where(isinf(m), m, stable)
  Type boolTy = outTy.getWithSizesAndDtype(outTy.getOptionalSizes(),
                                           rewriter.getI1Type());
  Value maxIsInf = AtenIsinfOp::create(rewriter, loc, boolTy, maxAB);
  rewriter.replaceOpWithNewOp<AtenWhereSelfOp>(op, outTy, maxIsInf, maxAB,
                                               stable);
  return success();
}

namespace {
class DecomposeAtenLogAddExpOp : public OpRewritePattern<AtenLogaddexpOp> {
public:
  using OpRewritePattern<AtenLogaddexpOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLogaddexpOp op,
                                PatternRewriter &rewriter) const override {
    return decomposeLogAddExp(op, rewriter, /*useBase2=*/false);
  }
};
} // namespace

namespace {
class DecomposeAtenLogAddExp2Op : public OpRewritePattern<AtenLogaddexp2Op> {
public:
  using OpRewritePattern<AtenLogaddexp2Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLogaddexp2Op op,
                                PatternRewriter &rewriter) const override {
    return decomposeLogAddExp(op, rewriter, /*useBase2=*/true);
  }
};
} // namespace

// SoftShrink(x, lambda) function:
// Applies a shrinkage function where:
// - If x > lambda, returns x - lambda
// - If x < -lambda, returns x + lambda
// - Otherwise, returns 0
namespace {
class DecomposeAtenSoftshrinkOp : public OpRewritePattern<AtenSoftshrinkOp> {
public:
  using OpRewritePattern<AtenSoftshrinkOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSoftshrinkOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value lambdValue = op.getLambd();

    auto resTy = dyn_cast<ValueTensorType>(op.getType());
    if (!resTy || !resTy.hasDtype() || !resTy.hasSizes()) {
      return rewriter.notifyMatchFailure(op,
                                         "result should have dtype and size");
    }

    double lambd;
    if (!matchPattern(lambdValue, m_TorchConstantFloat(&lambd))) {
      return rewriter.notifyMatchFailure(
          op, "expected lambd to be a constant float");
    }

    Value zero =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));
    Value neglambd = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(-lambd));
    Value poslambd = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(lambd));

    Value constOneFloat =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));

    auto boolResType =
        resTy.getWithSizesAndDtype(resTy.getSizes(), rewriter.getI1Type());

    Value posMask =
        AtenGtScalarOp::create(rewriter, loc, boolResType, self, poslambd);
    Value negMask =
        AtenLtScalarOp::create(rewriter, loc, boolResType, self, neglambd);

    Value posValue = AtenSubScalarOp::create(rewriter, loc, resTy, self,
                                             poslambd, constOneFloat);
    Value negValue = AtenAddScalarOp::create(rewriter, loc, resTy, self,
                                             neglambd, constOneFloat);

    Value result = AtenWhereScalarOtherOp::create(rewriter, loc, resTy, posMask,
                                                  posValue, zero);
    result = AtenWhereSelfOp::create(rewriter, loc, resTy, negMask, negValue,
                                     result);

    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

// HardShrink(x, lambda) function:
// Applies a shrinkage function where:
// - If x > lambda, returns x
// - If x < -lambda, returns x
// - Otherwise, returns 0
namespace {
class DecomposeAtenHardshrinkOp : public OpRewritePattern<AtenHardshrinkOp> {
public:
  using OpRewritePattern<AtenHardshrinkOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenHardshrinkOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value lambdValue = op.getLambd();

    auto resTy = dyn_cast<ValueTensorType>(op.getType());
    if (!resTy || !resTy.hasDtype() || !resTy.hasSizes()) {
      return rewriter.notifyMatchFailure(op,
                                         "result should have dtype and size");
    }

    double lambd;
    if (!matchPattern(lambdValue, m_TorchConstantFloat(&lambd))) {
      return rewriter.notifyMatchFailure(
          op, "expected lambd to be a constant float");
    }

    Value zero =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));
    Value neglambd = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(-lambd));
    Value poslambd = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(lambd));

    auto boolResType =
        resTy.getWithSizesAndDtype(resTy.getSizes(), rewriter.getI1Type());

    Value posMask =
        AtenGtScalarOp::create(rewriter, loc, boolResType, self, poslambd);
    Value negMask =
        AtenLtScalarOp::create(rewriter, loc, boolResType, self, neglambd);

    Value result = AtenWhereScalarOtherOp::create(rewriter, loc, resTy, posMask,
                                                  self, zero);
    result =
        AtenWhereSelfOp::create(rewriter, loc, resTy, negMask, self, result);

    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

// Decompose aten.matmul into: aten.mm and aten.bmm according to ranks.
namespace {
class DecomposeAtenMatmulOp : public OpRewritePattern<AtenMatmulOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenMatmulOp op,
                                PatternRewriter &rewriter) const override {
    Value lhs = op.getSelf();
    Value rhs = op.getOther();

    std::optional<unsigned> maybeLhsRank = getTensorRank(lhs);
    std::optional<unsigned> maybeRhsRank = getTensorRank(rhs);
    if (!maybeLhsRank || !maybeRhsRank) {
      return rewriter.notifyMatchFailure(
          op, "expected input tensors to have a rank");
    }
    unsigned lhsRank = *maybeLhsRank;
    unsigned rhsRank = *maybeRhsRank;

    if (lhsRank == 2 && rhsRank == 2) {
      // If both lhs and rhs ranks are 2 then map it to `aten.mm` op.
      rewriter.replaceOpWithNewOp<AtenMmOp>(op, op.getType(), lhs, rhs);
    } else if (lhsRank == 3 && rhsRank == 3) {
      // If both lhs and rhs ranks are 3, we can only map it to `aten.bmm` op
      // if the batch dimensions are equal (since bmm doesn't support
      // broadcasting).
      auto lhsType = cast<BaseTensorType>(lhs.getType());
      auto rhsType = cast<BaseTensorType>(rhs.getType());

      if (!lhsType.hasSizes() || !rhsType.hasSizes())
        return failure();

      ArrayRef<int64_t> lhsShape = lhsType.getSizes();
      ArrayRef<int64_t> rhsShape = rhsType.getSizes();
      int64_t lhsBatchDim = lhsShape[0];
      int64_t rhsBatchDim = rhsShape[0];

      // Batch dimensions must be statically known and equal for bmm.
      // Dynamic dimensions (kUnknownSize) or unequal dimensions require the
      // general matmul lowering which handles broadcasting.
      if (lhsBatchDim == kUnknownSize || rhsBatchDim == kUnknownSize ||
          lhsBatchDim != rhsBatchDim)
        return failure();

      rewriter.replaceOpWithNewOp<AtenBmmOp>(op, op.getType(), lhs, rhs);
    } else {
      return failure();
    }

    return success();
  }
};
} // namespace

// Decompose aten.mv into: aten.matmul.
namespace {
class DecomposeAtenMvOp : public OpRewritePattern<AtenMvOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenMvOp op,
                                PatternRewriter &rewriter) const override {
    Value lhs = op.getSelf();
    Value rhs = op.getVec();
    rewriter.replaceOpWithNewOp<AtenMatmulOp>(op, op.getType(), lhs, rhs);
    return success();
  }
};
} // namespace

// https://github.com/pytorch/pytorch/blob/9dec41b684a4284c4e052e295314c23f0f942fec/torch/_refs/__init__.py#L3229
// Decompose aten.renorm into: linalg_vector_norm
namespace {
class DecomposeAtenRenormOp : public OpRewritePattern<AtenRenormOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRenormOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value dim = op.getDim();
    Value p = op.getP();
    Value maxnorm = op.getMaxnorm();

    // Prepare all necessary variables
    auto ndim = getTensorRank(self);
    auto resType = cast<BaseTensorType>(self.getType());

    if (!resType.hasDtype() || !resType.hasSizes()) {
      return rewriter.notifyMatchFailure(op,
                                         "result should have dtype and sizes");
    }

    Type dtype = resType.getDtype();
    if (isa<mlir::ComplexType>(dtype)) {
      return rewriter.notifyMatchFailure(
          op, "lowering of aten.renorm for complex inputs dtype is "
              "currently unimplemented");
    }

    SmallVector<int64_t> inputSize(resType.getSizes());

    // Convert dim from Value to int
    int64_t dimInt;
    if (!matchPattern(dim, m_TorchConstantInt(&dimInt)))
      return rewriter.notifyMatchFailure(op,
                                         "Unimplemented: dim not constant int");

    // Define all constants
    Value cstTrue = ConstantBoolOp::create(rewriter, loc, true);
    Value cstZero = Torch::ConstantIntOp::create(rewriter, loc, 0);
    Value cstOne = Torch::ConstantIntOp::create(rewriter, loc, 1);
    Value cstNone = ConstantNoneOp::create(rewriter, loc);

    // Arragne reduce_dims tensor (vector), [0, 1, ... , dim-1, dim+1, ... ,
    // ndim-1]
    llvm::SmallVector<Value> reduceDimsVector;
    for (uint64_t i = 0; i < ndim; i++) {
      if (i == (uint64_t)dimInt)
        continue;

      Value constI = Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(i));

      reduceDimsVector.push_back(constI);
    }

    Value reduceDimsList = Torch::PrimListConstructOp::create(
        rewriter, loc,
        rewriter.getType<Torch::ListType>(rewriter.getType<Torch::IntType>()),
        reduceDimsVector);

    // Make output shape for linalg.vector_norm operation
    SmallVector<Value> inputSizeValue;
    for (uint64_t i = 0; i < inputSize.size(); i++) {
      if (i != (uint64_t)dimInt)
        inputSize[i] = 1;

      inputSizeValue.push_back(
          Torch::ConstantIntOp::create(rewriter, loc, inputSize[i]));
    }

    // Prepare arguments for linalg.vector_norm
    Value dtypeValue;
    Type vectorNormOutType;

    if (isa<mlir::Float16Type, mlir::BFloat16Type>(dtype)) {
      dtype = cast<Type>(rewriter.getF32Type());
      dtypeValue = getDtypeIntValueForType(rewriter, loc, dtype);
      vectorNormOutType = resType.getWithSizesAndDtype(inputSize, dtype);
    } else {
      dtypeValue = cstNone;
      vectorNormOutType = resType.getWithSizesAndDtype(inputSize, dtype);
    }

    auto norm =
        AtenLinalgVectorNormOp::create(rewriter, loc, vectorNormOutType, self,
                                       p, reduceDimsList, cstTrue, dtypeValue);

    // Define epsiolon constant 10^-7
    mlir::FloatType f64Type = rewriter.getF64Type();
    Value epsValue = ConstantFloatOp::create(
        rewriter, loc, rewriter.getFloatAttr(f64Type, 1e-7));

    Value normPlusEps = AtenAddScalarOp::create(
        rewriter, loc, vectorNormOutType, norm, epsValue, cstOne);

    Value maxnormTensorValue = AtenFullLikeOp::create(
        rewriter, loc, normPlusEps.getType(), normPlusEps, maxnorm, cstNone,
        cstNone, cstNone, cstNone, cstNone);

    // Divide maxnorm and normPlusEps
    auto divideMaxnormAndNorm = AtenDivTensorOp::create(
        rewriter, loc, vectorNormOutType, maxnormTensorValue, normPlusEps);

    // Next few lines corespond to this pythorch code: norm_factor =
    // torch.where(norm > maxnorm, maxnorm / (norm + eps), 1.0)
    auto boolTensorType = rewriter.getType<ValueTensorType>(
        cast<BaseTensorType>(vectorNormOutType).getOptionalSizes(),
        rewriter.getI1Type());

    Value greaterThanMaxnorm =
        AtenGtScalarOp::create(rewriter, loc, boolTensorType, norm, maxnorm);

    Value cstOnetensor = AtenFullLikeOp::create(
        rewriter, loc, normPlusEps.getType(), normPlusEps, cstOne, cstNone,
        cstNone, cstNone, cstNone, cstNone);

    auto normFactor = AtenWhereSelfOp::create(
        rewriter, loc, vectorNormOutType, greaterThanMaxnorm,
        divideMaxnormAndNorm, cstOnetensor);

    // Converte norm_factor to input dtype
    Value normFactorFinal = PrimsConvertElementTypeOp::create(
        rewriter, loc,
        resType.getWithSizesAndDtype(inputSize, resType.getDtype()), normFactor,
        getDtypeIntValueForType(rewriter, loc, resType.getDtype()));

    // Multiply input tensor with norm factor
    auto output = AtenMulTensorOp::create(rewriter, loc, self.getType(), self,
                                          normFactorFinal);

    rewriter.replaceOpWithNewOp<AtenContiguousOp>(op, self.getType(), output,
                                                  /*memory_format*/ cstZero);

    return success();
  }
};
} // namespace

// Decompose aten.linalg_cross into: aten.broadcast_to, aten.index_select,
// aten.add.Tensor and aten.mull.Tensor. See
// https://github.com/pytorch/pytorch/blob/ed3c256b61f05720843454a9282aa7c903da2c81/torch/_refs/linalg/__init__.py#L70.
// def linalg_cross(self: Tensor, other: Tensor, dim: int = -1):
//     broadcast_shape = compute_broadcast_shape(self, other)
//     a = torch.broadcast_to(self, broadcast_shape)
//     b = torch.broadcast_to(other, broadcast_shape)
//     idx = torch.arange(3)
//     return a.index_select(dim, (idx + 1) % 3) *
//            b.index_select(dim, (idx + 2) % 3) -
//            a.index_select(dim, (idx + 2) % 3) *
//            b.index_select(dim, (idx + 1) % 3)
namespace {
class DecomposeAtenLinalgCrossOp : public OpRewritePattern<AtenLinalgCrossOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLinalgCrossOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value other = op.getOther();
    Type opType = op.getType();
    Value dim = op.getDim();

    auto resType = cast<BaseTensorType>(self.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }

    Type dtype = resType.getDtype();
    if (isa<mlir::ComplexType>(dtype)) {
      return rewriter.notifyMatchFailure(
          op, "lowering of aten.linalg_cross for complex inputs dtype is "
              "currently unimplemented");
    }

    // calculate common shape for broadcast
    SmallVector<int64_t> broadcastShape;
    SmallVector<Value> broadcastShapeValue;
    computeBroadcastShape(rewriter, loc, {self, other}, broadcastShape,
                          broadcastShapeValue);

    Type broadcastType = ValueTensorType::get(
        op.getContext(), llvm::ArrayRef(broadcastShape), dtype);

    Value indexBroadcastShapeTorchList = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        broadcastShapeValue);

    // broadcast tensors to common shape
    auto a = AtenBroadcastToOp::create(rewriter, loc, broadcastType, self,
                                       indexBroadcastShapeTorchList);
    auto b = AtenBroadcastToOp::create(rewriter, loc, broadcastType, other,
                                       indexBroadcastShapeTorchList);

    // create constants
    Value constOne = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value constTwo = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(2));
    Value constThree = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(3));
    Value none = ConstantNoneOp::create(rewriter, loc);

    // idx = torch.arange(3)
    auto outType = dyn_cast<BaseTensorType>(opType);
    auto arangeType = outType.getWithSizesAndDtype(
        llvm::ArrayRef<int64_t>(3),
        IntegerType::get(op.getContext(), 64, IntegerType::Signed));
    auto idx = AtenArangeOp::create(rewriter, loc, arangeType, constThree,
                                    /*dtype=*/none, /*layout=*/none,
                                    /*device=*/none, /*pin_memory=*/none);

    // (idx + 1) and (idx + 2)
    auto idxPlusOne = AtenAddScalarOp::create(rewriter, loc, arangeType, idx,
                                              constOne, constOne);
    auto idxPlusTwo = AtenAddScalarOp::create(rewriter, loc, arangeType, idx,
                                              constTwo, constOne);

    // (idx + 1) % 3 and (idx + 2) % 3
    auto idxPlusOneRemainderThree = AtenRemainderScalarOp::create(
        rewriter, loc, arangeType, idxPlusOne, constThree);
    auto idxPlusTwoRemainderThree = AtenRemainderScalarOp::create(
        rewriter, loc, arangeType, idxPlusTwo, constThree);

    // a.index_select(dim, (idx + 1) % 3) * b.index_select(dim, (idx + 2) % 3)
    auto idxSelectAPlusOne = AtenIndexSelectOp::create(
        rewriter, loc, opType, a, dim, idxPlusOneRemainderThree);
    auto idxSelectBPlusTwo = AtenIndexSelectOp::create(
        rewriter, loc, opType, b, dim, idxPlusTwoRemainderThree);
    auto firstMul = AtenMulTensorOp::create(
        rewriter, loc, opType, idxSelectAPlusOne, idxSelectBPlusTwo);

    // a.index_select(dim, (idx + 2) % 3) * b.index_select(dim, (idx + 1) % 3)
    auto idxSelectAPlusTwo = AtenIndexSelectOp::create(
        rewriter, loc, opType, a, dim, idxPlusTwoRemainderThree);
    auto idxSelectBPlusOne = AtenIndexSelectOp::create(
        rewriter, loc, opType, b, dim, idxPlusOneRemainderThree);
    auto secondMul = AtenMulTensorOp::create(
        rewriter, loc, opType, idxSelectAPlusTwo, idxSelectBPlusOne);

    // subtract the results of the two multiplications from above
    rewriter.replaceOpWithNewOp<AtenSubTensorOp>(op, opType, firstMul,
                                                 secondMul, constOne);

    return success();
  }
};
} // namespace

// decompose aten.linalg_slogdet into: aten.sgn, aten.log, aten.abs
// aten.linalg_det
namespace {

class DecomposeAtenLinalgSlogdetOp
    : public OpRewritePattern<AtenLinalgSlogdetOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLinalgSlogdetOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value, 2> results = op.getResults();
    Location loc = op.getLoc();
    Value input = op.getA();
    Value determinant = Torch::AtenLinalgDetOp::create(
        rewriter, loc, results[0].getType(), input);
    Value sign =
        AtenSgnOp::create(rewriter, loc, determinant.getType(), determinant);
    Value abs_det =
        AtenAbsOp::create(rewriter, loc, determinant.getType(), determinant);
    Value ln_abs_det =
        AtenLogOp::create(rewriter, loc, abs_det.getType(), abs_det);
    rewriter.replaceAllUsesWith(results[0], sign);
    rewriter.replaceAllUsesWith(results[1], ln_abs_det);
    rewriter.eraseOp(op);
    return success();
  }
};
} // namespace

namespace {

class DecomposeAten_LinalgDetOp : public OpRewritePattern<Aten_LinalgDetOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(Aten_LinalgDetOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value, 3> results = op.getResults();
    if (!results[1].use_empty() || !results[2].use_empty())
      return rewriter.notifyMatchFailure(
          op, "unsupported: _linalg_det results: LU and pivot");
    Location loc = op.getLoc();
    Value input = op.getA();
    Value determinant = Torch::AtenLinalgDetOp::create(
        rewriter, loc, results[0].getType(), input);
    rewriter.replaceAllUsesWith(results[0], determinant);
    rewriter.eraseOp(op);
    return success();
  }
};
} // namespace

// Decompose aten.pixel_shuffle into: prims.split_dim, aten.permute, and
// prims.collapse operations.
//
// If input is a tensor of shape
//     (*leading_dims, C*r*r, H, W),
//
// where leading_dims is of size N, then
//    X = pixel_shuffle(input, upscale_factor)
//
// gets replaced with
//    X = input.split_dim(...)  # shape (*leading_dims, C, r*r, H, W)
//    X = X.split_dim(...)      # shape (*leading_dims, C, r, r, H, W)
//    X = X.permute(0, ..., N, N+3, N+1, N+4, N+2)
//                              # shape (*leading_dims, C, H, r, W, r)
//    X = X.collapse(...)       # shape (*leading_dims, C, r, H, r*W)
//    X = X.collapse(...)       # shape (*leading_dims, C, r*H, r*W)
//
// 'r' above is referred to as the 'upscale factor' or just 'factor' below.
namespace {
class DecomposeAtenPixelShuffleOp
    : public OpRewritePattern<AtenPixelShuffleOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenPixelShuffleOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value inValue = op.getSelf();
    auto inType = cast<BaseTensorType>(inValue.getType());
    auto maybeSizes = inType.getOptionalSizes();
    if (!maybeSizes) {
      return rewriter.notifyMatchFailure(
          op, "Expected input tensor to have known rank.");
    }
    auto inShape = maybeSizes.value();
    auto inRank = inShape.size();

    // The input tensor must have at least 3 dimensions: (1) the channel
    // dimension which gets smaller by 'factor*factor', (2) the H channel which
    // gets larger by 'factor' and (3) the W channel which get larger by
    // 'factor'. The total number of dimensions is 3 + N, where N is the number
    // of leading dimensions, and N >= 0 so the input must have rank at least 3.
    if (inRank < 3)
      return rewriter.notifyMatchFailure(
          op, "Expected input tensor to have rank greater than 2.");

    const auto inOptionalDType = inType.getOptionalDtype();

    auto nLeadingDims = inRank - 3;

    auto inC = getTensorDimSize(rewriter, inValue, inRank - 3);
    auto inH = getTensorDimSize(rewriter, inValue, inRank - 2);
    auto inW = getTensorDimSize(rewriter, inValue, inRank - 1);

    auto factor = op.getUpscaleFactor();

    Value factorSquared =
        rewriter.createOrFold<AtenMulIntOp>(loc, factor, factor);

    Value outC =
        rewriter.createOrFold<AtenFloordivIntOp>(loc, inC, factorSquared);

    Value outH = rewriter.createOrFold<AtenMulIntOp>(loc, inH, factor);
    Value outW = rewriter.createOrFold<AtenMulIntOp>(loc, inW, factor);

    SmallVector<Value> dimensionConstants;
    dimensionConstants.reserve(inRank + 2);
    for (unsigned i = 0; i < inRank + 2; ++i) {
      dimensionConstants.push_back(
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(i)));
    }

    SmallVector<Value> leadingDims;
    leadingDims.reserve(nLeadingDims);
    for (unsigned i = 0; i < nLeadingDims; ++i) {
      Value leadingDimSize = rewriter.createOrFold<AtenSizeIntOp>(
          loc, inValue, dimensionConstants[i]);
      leadingDims.push_back(leadingDimSize);
    }

    SmallVector<Value> partiallyExpandedShape = leadingDims;
    partiallyExpandedShape.append({outC, factorSquared, inH, inW});

    SmallVector<Value> prePermuteShape = leadingDims;
    prePermuteShape.append({outC, factor, factor, inH, inW});

    SmallVector<Value> postPermuteShape = leadingDims;
    postPermuteShape.append({outC, inH, factor, inW, factor});

    SmallVector<Value> partiallyCollapsedShape = leadingDims;
    partiallyCollapsedShape.append({outC, inH, factor, outW});

    SmallVector<Value> outShape = leadingDims;
    outShape.append({outC, outH, outW});

    SmallVector<Value> permutation{dimensionConstants.begin(),
                                   dimensionConstants.begin() + nLeadingDims};
    SmallVector<uint64_t> permutationTail{0, 3, 1, 4, 2};
    for (uint64_t d : permutationTail) {
      permutation.push_back(dimensionConstants[nLeadingDims + d]);
    }

    Value permuteDimsOrder = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op->getContext())),
        permutation);

    // Split input channel inC -> (inC, factorSquared)
    auto partiallyExpanded =
        PrimsSplitDimOp::create(rewriter, loc,
                                getTensorTypeFromShapeValues(
                                    partiallyExpandedShape, inOptionalDType),
                                inValue, dimensionConstants[nLeadingDims], outC)
            .getResult();

    // Split new dimension factorSquared -> (factor, factor)
    auto fullyExpanded = PrimsSplitDimOp::create(
        rewriter, loc,
        getTensorTypeFromShapeValues(prePermuteShape, inOptionalDType),
        partiallyExpanded, dimensionConstants[nLeadingDims + 1], factor);

    // Perform the permutation
    auto permuted = AtenPermuteOp::create(
        rewriter, loc,
        getTensorTypeFromShapeValues(postPermuteShape, inOptionalDType),
        fullyExpanded, permuteDimsOrder);

    // Collapse final 2 dimension
    auto partiallyCollapsed = PrimsCollapseOp::create(
        rewriter, loc,
        getTensorTypeFromShapeValues(partiallyCollapsedShape, inOptionalDType),
        permuted, dimensionConstants[nLeadingDims + 3],
        dimensionConstants[nLeadingDims + 4]);

    // Collapse back to original rank
    rewriter.replaceOpWithNewOp<PrimsCollapseOp>(
        op, op.getType(), partiallyCollapsed,
        dimensionConstants[nLeadingDims + 1],
        dimensionConstants[nLeadingDims + 2]);

    return success();
  }
};
} // namespace

// Decompose aten.pixel_unshuffle into: prims.split_dim, aten.permute, and
// prims.collapse operations.
//
// We want to do the exact opposite of aten.pixel_shuffle
//
// 'r' is referred to as the 'downscale factor' or just 'factor' below.
//
// If input is a tensor of shape
//     (*leading_dims, C, H*r, W*r),
//
// where leading_dims is of size N, then
//    X = pixel_unshuffle(input, downscale_factor)
//
// gets replaced with
//    X = input.split_dim(...)  # shape (*leading_dims, C, H, r, W*r)
//    X = X.split_dim(...)      # shape (*leading_dims, C, H, r, W, r)
//    X = X.permute(0, ..., N, N+2, N+4, N+1, N+3)
//                              # shape (*leading_dims, C, r, r, H, W)
//    X = X.collapse(...)       # shape (*leading_dims, C*r*r, H, W)
//
namespace {
class DecomposeAtenPixelUnshuffleOp
    : public OpRewritePattern<AtenPixelUnshuffleOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenPixelUnshuffleOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    Value inValue = op.getSelf();
    auto inType = cast<BaseTensorType>(inValue.getType());
    auto maybeSizes = inType.getOptionalSizes();
    if (!maybeSizes) {
      return rewriter.notifyMatchFailure(
          op, "Expected input tensor to have known rank.");
    }
    auto inShape = maybeSizes.value();
    auto inRank = inShape.size();

    // The input tensor must have at least 3 dimensions: (1) the channel
    // dimension which gets bigger by 'factor*factor', (2) the H channel which
    // gets smaller by 'factor' and (3) the W channel which get smaller by
    // 'factor'. The total number of dimensions is 3 + N, where N is the number
    // of leading dimensions, and N >= 0 so the input must have rank at least 3.
    if (inRank < 3)
      return rewriter.notifyMatchFailure(
          op, "Expected input tensor to have rank greater than 2.");

    const auto inOptionalDType = inType.getOptionalDtype();

    auto nLeadingDims = inRank - 3;

    auto inC = getTensorDimSize(rewriter, inValue, inRank - 3);
    auto inH = getTensorDimSize(rewriter, inValue, inRank - 2);
    auto inW = getTensorDimSize(rewriter, inValue, inRank - 1);

    auto factor = op.getDownscaleFactor();

    Value factorSquared =
        rewriter.createOrFold<AtenMulIntOp>(loc, factor, factor);

    Value outC = rewriter.createOrFold<AtenMulIntOp>(loc, inC, factorSquared);

    Value outH = rewriter.createOrFold<AtenFloordivIntOp>(loc, inH, factor);
    Value outW = rewriter.createOrFold<AtenFloordivIntOp>(loc, inW, factor);

    SmallVector<Value> dimensionConstants;
    dimensionConstants.reserve(inRank + 2);
    for (unsigned i = 0; i < inRank + 2; ++i) {
      dimensionConstants.push_back(
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(i)));
    }

    SmallVector<Value> leadingDims;
    leadingDims.reserve(nLeadingDims);
    for (unsigned i = 0; i < nLeadingDims; ++i) {
      Value leadingDimSize = rewriter.createOrFold<AtenSizeIntOp>(
          loc, inValue, dimensionConstants[i]);
      leadingDims.push_back(leadingDimSize);
    }

    SmallVector<Value> prePermuteShape = leadingDims;
    prePermuteShape.append({inC, outH, factor, outW, factor});

    SmallVector<Value> postPermuteShape = leadingDims;
    postPermuteShape.append({inC, factor, factor, outH, outW});

    SmallVector<Value> partiallyCollapsedShape = leadingDims;
    partiallyCollapsedShape.append({inC, factorSquared, outH, outW});

    SmallVector<Value> outShape = leadingDims;
    outShape.append({outC, outH, outW});

    SmallVector<Value> permutation{dimensionConstants.begin(),
                                   dimensionConstants.begin() + nLeadingDims};
    SmallVector<uint64_t> permutationTail{0, 2, 4, 1, 3};
    for (uint64_t d : permutationTail) {
      permutation.push_back(dimensionConstants[nLeadingDims + d]);
    }

    Value permuteDimsOrder = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op->getContext())),
        permutation);

    SmallVector<Value> heightSplitShape = leadingDims;
    heightSplitShape.append({inC, outH, factor, inW});

    // Split input channel inH -> (outH, factor)
    auto partiallyExpanded =
        PrimsSplitDimOp::create(
            rewriter, loc,
            getTensorTypeFromShapeValues(heightSplitShape, inOptionalDType),
            inValue, dimensionConstants[nLeadingDims + 1], outH)
            .getResult();

    // Split new dimension inW -> (outW, factor)
    auto fullyExpanded = PrimsSplitDimOp::create(
        rewriter, loc,
        getTensorTypeFromShapeValues(prePermuteShape, inOptionalDType),
        partiallyExpanded, dimensionConstants[nLeadingDims + 3], outW);

    // Perform the permutation
    auto permuted = AtenPermuteOp::create(
        rewriter, loc,
        getTensorTypeFromShapeValues(postPermuteShape, inOptionalDType),
        fullyExpanded, permuteDimsOrder);

    // Collapse final 2 dimensions back to original rank
    rewriter.replaceOpWithNewOp<PrimsCollapseOp>(
        op, op.getType(), permuted, dimensionConstants[nLeadingDims],
        dimensionConstants[nLeadingDims + 2]);

    return success();
  }
};
} // namespace

// Decompose aten.channel_shuffle into: prims.split_dim, aten.permute, and
// prims.collapse operations.
//
// If input is a tensor of shape
//     (N, g*C, H, W),
//
// then
//    X = channel_shuffle(input, groups)
//
// gets replaced with
//    X = input.split_dim(...)      # shape (N, g, C, *)
//    X = X.permute(0, 2, 1, ...)   # shape (N, C, g, *)
//    X = X.collapse(...)           # shape (N, C*g, *)
//
// 'g' above is referred to as the number of 'groups'. N is the batch
// dimension, and can't be omitted. In PyTorch's ChannelShuffle operator
// if the batch dimension is ommitted, the first spatial dimenion is seen
// as the channel. PyTorch errors out for the code below indicating that
// 4 is not divisible by 3:
// input_tensor = torch.arange(1, 37, dtype=torch.float32).view(3, 4, 3)
// channel_shuffle_layer = nn.ChannelShuffle(groups=3)
// output_tensor = channel_shuffle_layer(input_tensor)
//
// The decomposition is based on this specification:
// https://pytorch.org/docs/stable/generated/torch.nn.ChannelShuffle.html
// and PyTorch implementation: aten/src/ATen/native/ChanelShuffle.cpp
// (yes, the filename is misspelled "Chanel" in upstream PyTorch)
//
namespace {
class DecomposeAtenChannelShuffleOp
    : public OpRewritePattern<AtenChannelShuffleOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenChannelShuffleOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value inValue = op.getSelf();
    auto inType = cast<BaseTensorType>(inValue.getType());
    auto maybeSizes = inType.getOptionalSizes();
    if (!maybeSizes) {
      return rewriter.notifyMatchFailure(
          op, "Expected input tensor to have known rank.");
    }
    auto inShape = maybeSizes.value();
    auto inRank = inShape.size();

    // The input tensor must have at least 3 dimensions: batch size,
    // channel size, and at least one spatial dimension.
    if (inRank < 3)
      return rewriter.notifyMatchFailure(
          op, "Expected input tensor to have rank greater than or equal to 3.");

    auto numOfSpatialDims = inRank - 2;

    // The channel dimension is always the second dimension. PyTorch errors out
    // if the batch dimension (first dimension) is not present. See comment at
    // the top of this class for details.
    auto inC = getTensorDimSize(rewriter, inValue, 1);
    SmallVector<Value> inSpatialDims;
    inSpatialDims.reserve(numOfSpatialDims);
    for (unsigned i = 2; i < (2 + numOfSpatialDims); ++i) {
      inSpatialDims.push_back(getTensorDimSize(rewriter, inValue, i));
    }

    auto groups = op.getGroups();

    // Temporary channel dimension size: tempC = inC / groups
    // Assumes input has been validated: `inC % groups == 0`
    // This is enforced by PyTorch's runtime and is required for correctness.
    Value tempC = rewriter.createOrFold<AtenFloordivIntOp>(loc, inC, groups);

    // Create constants for split/permute/collapse operations. Note that we
    // need an extra constant for the channel dimension split.
    SmallVector<Value> dimensionConstants;
    dimensionConstants.reserve(inRank + 1);
    for (unsigned i = 0; i < inRank + 1; ++i) {
      dimensionConstants.push_back(
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(i)));
    }

    Value batchDimSize = rewriter.createOrFold<AtenSizeIntOp>(
        loc, inValue, dimensionConstants[0]);

    SmallVector<Value> splitShape;
    splitShape.reserve(inRank + 1);
    splitShape.append({batchDimSize, groups, tempC});
    splitShape.append(inSpatialDims); // Appends all spatial dimensions

    SmallVector<Value> permuteShape;
    permuteShape.reserve(inRank + 1);
    permuteShape.append({batchDimSize, tempC, groups});
    permuteShape.append(inSpatialDims); // Appends all spatial dimensions

    // Permute (N, groups, tempC, *) -> (N, tempC, groups, *)
    SmallVector<Value> permutation{dimensionConstants[0],  // batch dimension
                                   dimensionConstants[2],  // tempC
                                   dimensionConstants[1]}; // groups
    for (unsigned i = 3; i < inRank + 1; ++i) {
      permutation.push_back(dimensionConstants[i]);
    }

    Value permuteDimsOrder = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op->getContext())),
        permutation);

    const auto inOptionalDType = inType.getOptionalDtype();

    Value dimC = dimensionConstants[1];
    Value dimG = dimensionConstants[2];

    // Split input channel inC -> (groups, inC/groups)
    auto expandedTensor =
        PrimsSplitDimOp::create(
            rewriter, loc,
            getTensorTypeFromShapeValues(splitShape, inOptionalDType), inValue,
            dimC, tempC)
            .getResult();

    // Perform the permutation
    auto permuted = AtenPermuteOp::create(
        rewriter, loc,
        getTensorTypeFromShapeValues(permuteShape, inOptionalDType),
        expandedTensor, permuteDimsOrder);

    // Collapse (C, groups) back into a single channel dimension
    rewriter.replaceOpWithNewOp<PrimsCollapseOp>(op, op.getType(), permuted,
                                                 dimC, dimG);

    return success();
  }
};
} // namespace

// ReLU6(x) = min(max(0, x), 6) = min(Relu(x), 6)
static Value getRelu6Results(PatternRewriter &rewriter, Location loc,
                             Value input) {
  BaseTensorType inputType = cast<BaseTensorType>(input.getType());

  Value relu = AtenReluOp::create(rewriter, loc, inputType, input);
  Value cst6 = Torch::ConstantIntOp::create(rewriter, loc,
                                            rewriter.getI64IntegerAttr(6));
  Value sixTensor = createRank0Tensor(rewriter, loc, inputType, cst6);
  Value relu6Out =
      AtenMinimumOp::create(rewriter, loc, inputType, relu, sixTensor);
  return relu6Out;
}

namespace {
class DecomposeAtenRelu6Op : public OpRewritePattern<AtenRelu6Op> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRelu6Op op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }
    Value relu6 = getRelu6Results(rewriter, loc, op.getSelf());
    rewriter.replaceOp(op, relu6);
    return success();
  }
};
} // namespace

// Hardswish(x) = x * Relu6(x+3)/6
namespace {
class DecomposeAtenHardswishOp : public OpRewritePattern<AtenHardswishOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenHardswishOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Type inputType = input.getType();

    Value constantOne = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value constantThree = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(3));
    Value constantSix = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(6));
    Value inputPlusThree = AtenAddScalarOp::create(
        rewriter, loc, inputType, input, constantThree, /*alpha=*/constantOne);
    Value relu6 = getRelu6Results(rewriter, loc, inputPlusThree);
    Value divTensor =
        AtenDivScalarOp::create(rewriter, loc, inputType, relu6, constantSix);
    Value mulTensor =
        AtenMulTensorOp::create(rewriter, loc, inputType, divTensor, input);

    rewriter.replaceOp(op, mulTensor);
    return success();
  }
};
} // namespace

// LeakyRelu = max(0,x) + negative_slope * min(0,x)
namespace {
class DecomposeAtenLeakyReluOp : public OpRewritePattern<AtenLeakyReluOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLeakyReluOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Value negativeSlope = op.getNegativeSlope();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }

    Value constantZero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value constantOne =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
    Value zeroTensor = createRank0Tensor(rewriter, loc, resType, constantZero);
    Value positiveOutput =
        AtenMaximumOp::create(rewriter, loc, resType, zeroTensor, input);
    Value negativeOutput =
        AtenMinimumOp::create(rewriter, loc, resType, zeroTensor, input);
    Value scaledNegativeOutput = AtenMulScalarOp::create(
        rewriter, loc, resType, negativeOutput, negativeSlope);
    Value leakyReluOutput =
        AtenAddTensorOp::create(rewriter, loc, resType, positiveOutput,
                                scaledNegativeOutput, constantOne);

    rewriter.replaceOp(op, leakyReluOutput);
    return success();
  }
};
} // namespace

// LeakyReluBackward = max(0,grad) + negative_slope * min(0,x)
namespace {
class DecomposeAtenLeakyReluBackwardOp
    : public OpRewritePattern<AtenLeakyReluBackwardOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLeakyReluBackwardOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value gradOutput = op.getGradOutput();
    Value input = op.getSelf();
    Value negativeSlope = op.getNegativeSlope();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }

    bool selfIsResult = false;
    if (!matchPattern(op.getSelfIsResult(),
                      m_TorchConstantBool(&selfIsResult)) ||
        selfIsResult)
      return rewriter.notifyMatchFailure(
          op, "unimplemented: self_is_result should be false");

    Value constantZero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value constantOne =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
    Value zeroTensor = createRank0Tensor(rewriter, loc, resType, constantZero);
    Value positiveOutput =
        AtenMaximumOp::create(rewriter, loc, resType, zeroTensor, gradOutput);
    Value negativeOutput =
        AtenMinimumOp::create(rewriter, loc, resType, zeroTensor, input);
    Value scaledNegativeOutput = AtenMulScalarOp::create(
        rewriter, loc, resType, negativeOutput, negativeSlope);
    Value leakyReluBackwardOutput =
        AtenAddTensorOp::create(rewriter, loc, resType, positiveOutput,
                                scaledNegativeOutput, constantOne);

    rewriter.replaceOp(op, leakyReluBackwardOutput);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenRreluWithNoiseBackwardOp
    : public OpRewritePattern<AtenRreluWithNoiseBackwardOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRreluWithNoiseBackwardOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value gradOutput = op.getGradOutput();
    Value self = op.getSelf();
    Value noise = op.getNoise();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }

    bool training;
    if (!matchPattern(op.getTraining(), m_TorchConstantBool(&training))) {
      return rewriter.notifyMatchFailure(op,
                                         "training should be a bool constant");
    }

    bool selfIsResult = false;
    if (!matchPattern(op.getSelfIsResult(),
                      m_TorchConstantBool(&selfIsResult)) ||
        selfIsResult)
      return rewriter.notifyMatchFailure(
          op, "unimplemented: self_is_result should be false");

    double lower, upper;
    if (!matchPattern(op.getLower(), m_TorchConstantFloat(&lower)) ||
        !matchPattern(op.getUpper(), m_TorchConstantFloat(&upper))) {
      return rewriter.notifyMatchFailure(
          op, "lower and upper should be float constants");
    }

    if (training && (upper - lower > 0.000001)) {
      Value rreluWithNoiseBackwardOutput =
          AtenMulTensorOp::create(rewriter, loc, resType, gradOutput, noise);
      rewriter.replaceOp(op, rreluWithNoiseBackwardOutput);
    } else {
      double negative_slope = (upper + lower) / 2;
      Value cstNegativeSlope = ConstantFloatOp::create(
          rewriter, loc, rewriter.getF64FloatAttr(negative_slope));
      rewriter.replaceOpWithNewOp<AtenLeakyReluBackwardOp>(
          op, resType, gradOutput, self, cstNegativeSlope,
          op.getSelfIsResult());
    }
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenPreluOp : public OpRewritePattern<AtenPreluOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenPreluOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Value weight = op.getWeight();
    auto resType = cast<ValueTensorType>(op.getType());
    auto boolTensorType = rewriter.getType<ValueTensorType>(
        resType.getOptionalSizes(), rewriter.getI1Type());
    Value zero =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));
    Value inputMulWeight =
        AtenMulTensorOp::create(rewriter, loc, resType, input, weight);
    Value lessThanZero =
        AtenLtScalarOp::create(rewriter, loc, boolTensorType, input, zero);
    Value preluOutput = AtenWhereSelfOp::create(
        rewriter, loc, resType, lessThanZero, inputMulWeight, input);

    rewriter.replaceOp(op, preluOutput);
    return success();
  }
};

} // namespace

// rrelu = max(0, x) + min(0, alpha * x)
// if in training mode, the alpha is sampled from uniform distribution (lower,
// upper) if in testing mode, the alpha is (lower + upper) / 2
namespace {
class DecomposeAtenRreluOp : public OpRewritePattern<AtenRreluOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRreluOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value lower = op.getLower();
    Value upper = op.getUpper();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }

    bool training;
    if (!matchPattern(op.getTraining(), m_TorchConstantBool(&training))) {
      return rewriter.notifyMatchFailure(op, "training should be a constant");
    }

    Value constantZeroFloat =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));
    Value constantOneFloat =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
    Value constantTwoFloat =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(2.0));

    Value alpha;
    if (training) {
      // Create a uniform random op with low and high set to `lower` and
      // `upper`, respectively.
      Value none = ConstantNoneOp::create(rewriter, loc);
      alpha = AtenUniformOp::create(rewriter, loc, resType, self,
                                    /*from=*/lower, /*to=*/upper,
                                    /*generator=*/none);
    } else {
      Value half = AtenAddOp::create(rewriter, loc, constantTwoFloat.getType(),
                                     lower, upper);
      alpha = AtenDivOp::create(rewriter, loc, constantTwoFloat.getType(), half,
                                constantTwoFloat);
    }

    Value zeroTensor =
        createRank0Tensor(rewriter, loc, resType, constantZeroFloat);
    Value positiveOutput =
        AtenMaximumOp::create(rewriter, loc, resType, zeroTensor, self);

    Value scaledSelf;
    if (training) {
      scaledSelf = AtenMulTensorOp::create(rewriter, loc, resType, self, alpha);
    } else {
      scaledSelf = AtenMulScalarOp::create(rewriter, loc, resType, self, alpha);
    }

    Value negativeOutput =
        AtenMinimumOp::create(rewriter, loc, resType, zeroTensor, scaledSelf);
    Value rreluOutput =
        AtenAddTensorOp::create(rewriter, loc, resType, positiveOutput,
                                negativeOutput, constantOneFloat);
    rewriter.replaceOp(op, rreluOutput);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenRreluWithNoiseOp
    : public OpRewritePattern<AtenRreluWithNoiseOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRreluWithNoiseOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value noise = op.getNoise();
    Value lower = op.getLower();
    Value upper = op.getUpper();
    auto resType = cast<BaseTensorType>(op.getType());
    Value cstNone = ConstantNoneOp::create(rewriter, loc);
    Value cstFalse =
        ConstantBoolOp::create(rewriter, loc, rewriter.getBoolAttr(false));
    Value result = AtenRreluWithNoiseFunctionalOp::create(
                       rewriter, loc, resType, self, noise, lower, upper,
                       cstFalse, cstNone)
                       ->getResult(0);
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenRreluWithNoiseFunctionalOp
    : public OpRewritePattern<AtenRreluWithNoiseFunctionalOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRreluWithNoiseFunctionalOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value noise = op.getNoise();
    Value lower = op.getLower();
    Value upper = op.getUpper();
    auto resType = cast<BaseTensorType>(op.getResultTypes()[0]);
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }

    bool training;
    if (!matchPattern(op.getTraining(), m_TorchConstantBool(&training))) {
      return rewriter.notifyMatchFailure(op, "training should be a constant");
    }

    Value constantZeroFloat =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));
    Value constantOneFloat =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
    Value constantTwoFloat =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(2.0));

    Value alpha;
    if (training) {
      Value none = ConstantNoneOp::create(rewriter, loc);
      Value emptyTensor = AtenFullLikeOp::create(
          rewriter, loc, resType, self, constantZeroFloat, /*dtype=*/none,
          /*layout=*/none,
          /*device=*/none, /*pin_memoty=*/none, /*memory_format=*/none);
      alpha = AtenUniformOp::create(rewriter, loc, resType, emptyTensor,
                                    /*from=*/lower, /*to=*/upper,
                                    /*generator=*/none);
    } else {
      Value half = AtenAddOp::create(rewriter, loc, constantTwoFloat.getType(),
                                     lower, upper);
      alpha = AtenDivOp::create(rewriter, loc, constantTwoFloat.getType(), half,
                                constantTwoFloat);
    }

    Value zeroTensor =
        createRank0Tensor(rewriter, loc, resType, constantZeroFloat);
    Value positiveOutput =
        AtenMaximumOp::create(rewriter, loc, resType, zeroTensor, self);

    Value scaledSelf;
    if (training) {
      scaledSelf = AtenMulTensorOp::create(rewriter, loc, resType, self, alpha);
      auto boolResType = resType.getWithSizesAndDtype(resType.getSizes(),
                                                      rewriter.getI1Type());
      Value oneTensor =
          createRank0Tensor(rewriter, loc, resType, constantOneFloat);
      Value not_positive = AtenLeScalarOp::create(rewriter, loc, boolResType,
                                                  self, constantZeroFloat);
      noise = AtenWhereSelfOp::create(rewriter, loc, resType, not_positive,
                                      alpha, oneTensor);
    } else {
      scaledSelf = AtenMulScalarOp::create(rewriter, loc, resType, self, alpha);
    }

    Value negativeOutput =
        AtenMinimumOp::create(rewriter, loc, resType, zeroTensor, scaledSelf);
    Value rreluOutput =
        AtenAddTensorOp::create(rewriter, loc, resType, positiveOutput,
                                negativeOutput, constantOneFloat);
    rewriter.replaceOp(op, {rreluOutput, noise});
    return success();
  }
};
} // namespace

// CELU(x)=max(0,x)+min(0,alpha∗(exp(x/alpha)−1))
namespace {
class DecomposeAtenCeluOp : public OpRewritePattern<AtenCeluOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenCeluOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Value alpha = op.getAlpha();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }

    Value constantZero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value constantOne =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));

    // positiveOutput = max(0,x)
    Value zeroTensor = createRank0Tensor(rewriter, loc, resType, constantZero);
    Value positiveOutput =
        AtenMaximumOp::create(rewriter, loc, resType, zeroTensor, input);

    // negativeOutput = min(0,alpha∗(exp(x/alpha)−1))
    Value scaledInput =
        AtenDivScalarOp::create(rewriter, loc, resType, input, alpha);
    Value expX = AtenExpOp::create(rewriter, loc, resType, scaledInput);
    Value expXM1 = AtenSubScalarOp::create(rewriter, loc, resType, expX,
                                           constantOne, constantOne);
    Value scaledExpXM1 =
        AtenMulScalarOp::create(rewriter, loc, resType, expXM1, alpha);
    Value negativeOutput =
        AtenMinimumOp::create(rewriter, loc, resType, zeroTensor, scaledExpXM1);
    Value celuOutput = AtenAddTensorOp::create(
        rewriter, loc, resType, positiveOutput, negativeOutput, constantOne);

    rewriter.replaceOp(op, celuOutput);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenLerpScalarOp : public OpRewritePattern<AtenLerpScalarOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLerpScalarOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }
    Value cstOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    auto start = op.getSelf();
    auto inputType = cast<BaseTensorType>(start.getType());

    auto delta = AtenSubTensorOp::create(rewriter, loc, inputType, op.getEnd(),
                                         start, cstOne);

    auto weightedDelta = AtenMulScalarOp::create(rewriter, loc, inputType,
                                                 delta, op.getWeight());
    auto lerp = AtenAddTensorOp::create(rewriter, loc, resType, start,
                                        weightedDelta, cstOne);
    rewriter.replaceOp(op, lerp);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenLerpTensorOp : public OpRewritePattern<AtenLerpTensorOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLerpTensorOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }
    Value cstOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    auto start = op.getSelf();
    auto inputType = cast<BaseTensorType>(start.getType());

    auto delta = AtenSubTensorOp::create(rewriter, loc, inputType, op.getEnd(),
                                         start, cstOne);

    auto weightedDelta = AtenMulTensorOp::create(rewriter, loc, inputType,
                                                 delta, op.getWeight());
    auto lerp = AtenAddTensorOp::create(rewriter, loc, resType, start,
                                        weightedDelta, cstOne);
    rewriter.replaceOp(op, lerp);
    return success();
  }
};
} // namespace

// Elu = scale * max(0,x) + alpha * scale * (exp(min(0,x) * input_scale) - 1)
namespace {
class DecomposeAtenEluOp : public OpRewritePattern<AtenEluOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenEluOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Value alpha = op.getAlpha();
    Value scale = op.getScale();
    Value inputScale = op.getInputScale();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }

    Value constantZero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value constantOne =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
    Value zeroTensor = createRank0Tensor(rewriter, loc, resType, constantZero);
    Value maxZeroX =
        AtenMaximumOp::create(rewriter, loc, resType, zeroTensor, input);
    Value positiveOutput =
        AtenMulScalarOp::create(rewriter, loc, resType, maxZeroX, scale);
    Value minZeroX =
        AtenMinimumOp::create(rewriter, loc, resType, zeroTensor, input);
    Value scaledMinZeroX =
        AtenMulScalarOp::create(rewriter, loc, resType, minZeroX, inputScale);
    Value expX = AtenExpOp::create(rewriter, loc, resType, scaledMinZeroX);
    Value expXM1 = AtenSubScalarOp::create(rewriter, loc, resType, expX,
                                           constantOne, constantOne);
    Value scaledExpXM1 =
        AtenMulScalarOp::create(rewriter, loc, resType, expXM1, scale);
    Value negativeOutput =
        AtenMulScalarOp::create(rewriter, loc, resType, scaledExpXM1, alpha);

    Value eluOutput = AtenAddTensorOp::create(
        rewriter, loc, resType, positiveOutput, negativeOutput, constantOne);

    rewriter.replaceOp(op, eluOutput);
    return success();
  }
};
} // namespace

// Selu = scale * (max(0,x) + min(0,alpha * (exp(x) − 1)))
namespace {
class DecomposeAtenSeluOp : public OpRewritePattern<AtenSeluOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSeluOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }

    // Define λ and α
    double scale = 1.0507009873554804934193349852946;
    double alpha = 1.6732632423543772848170429916717;

    // Create constants for λ and α
    Value scaleVal = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(scale));
    Value alphaVal = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(alpha));

    // Create zero tensor for comparison
    Value constantZero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value zeroTensor = createRank0Tensor(rewriter, loc, resType, constantZero);

    // Calculate positive and negative parts
    Value constantOne =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
    Value positiveOutput =
        AtenMaximumOp::create(rewriter, loc, resType, zeroTensor, input);
    Value minZeroX =
        AtenMinimumOp::create(rewriter, loc, resType, zeroTensor, input);
    Value expInput = AtenExpOp::create(rewriter, loc, resType, minZeroX);
    Value expInputMinusOne = AtenSubScalarOp::create(
        rewriter, loc, resType, expInput, constantOne, constantOne);
    Value negativeOutput = AtenMulScalarOp::create(rewriter, loc, resType,
                                                   expInputMinusOne, alphaVal);

    // Multiply the result by λ
    Value seluOutput = AtenAddTensorOp::create(
        rewriter, loc, resType, positiveOutput, negativeOutput, constantOne);
    seluOutput =
        AtenMulScalarOp::create(rewriter, loc, resType, seluOutput, scaleVal);

    // Replace the original operation
    rewriter.replaceOp(op, seluOutput);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenTOp : public OpRewritePattern<AtenTOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenTOp op,
                                PatternRewriter &rewriter) const override {
    Value lhs = op.getSelf();
    std::optional<unsigned> lhsRank = getTensorRank(lhs);
    auto loc = op.getLoc();

    if (!lhsRank) {
      return rewriter.notifyMatchFailure(op, "expected input to have a rank");
    } else if (*lhsRank > 2) {
      std::string errorMessage =
          "t() expects a tensor with <=2 dimensions, but self is " +
          std::to_string(*lhsRank) + "D";
      return rewriter.notifyMatchFailure(op, errorMessage.c_str());
    } else if (*lhsRank < 2)
      rewriter.replaceOp(op, lhs);
    else {
      Value zero =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
      Value one =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
      rewriter.replaceOpWithNewOp<AtenTransposeIntOp>(op, op.getType(), lhs,
                                                      zero, one);
    }
    return success();
  }
};
} // namespace

// Decompose `aten.stack` into `aten.unsqueeze` and `aten.cat`.
namespace {
class DecomposeAtenStackOp : public OpRewritePattern<AtenStackOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenStackOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> tensors;
    if (!getListConstructElements(op.getTensors(), tensors)) {
      return rewriter.notifyMatchFailure(
          op, "unimplemented: the tensor list is not from list construct");
    }
    // Ensure all tensors have known sizes
    for (Value tensor : tensors) {
      BaseTensorType tensorType = cast<BaseTensorType>(tensor.getType());
      if (!tensorType.hasSizes()) {
        return rewriter.notifyMatchFailure(
            op, "unimplemented: one tensor does not have known sizes");
      }
    }

    SmallVector<Value> unsqueezedTensors;
    for (Value tensor : tensors) {
      auto unsqueezedInfo = unsqueezeTensor(rewriter, op, tensor, op.getDim());
      if (failed(unsqueezedInfo)) {
        return rewriter.notifyMatchFailure(
            op, "cannot generate unsqueeze tensor op");
      }
      unsqueezedTensors.push_back(*unsqueezedInfo);
    }

    Type listElemType =
        cast<BaseTensorType>(op.getType())
            .getWithSizesAndDtype(
                /*optionalSizes=*/std::nullopt, /*optionalDtype=*/nullptr);
    Type listType = Torch::ListType::get(listElemType);
    Value unsqueezedTensorList = PrimListConstructOp::create(
        rewriter, op.getLoc(), listType, unsqueezedTensors);
    rewriter.replaceOpWithNewOp<AtenCatOp>(op, op.getType(),
                                           unsqueezedTensorList, op.getDim());
    return success();
  }
};
} // namespace

// Decompose `aten.hstack` into `aten.at_least1d` and `aten.cat`.
// https://github.com/pytorch/pytorch/blob/207564bab1c4fe42750931765734ee604032fb69/torch/_refs/__init__.py#L3908
namespace {
class DecomposeAtenHstackOp : public OpRewritePattern<AtenHstackOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenHstackOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    // Get SmallVector<Value> from Value.
    SmallVector<Value> tensors;
    if (!getListConstructElements(op.getTensors(), tensors))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: the tensor list is not from list construct");

    // Execute AtenAtleast1dOp on every tensor inside tensors.
    SmallVector<Value> atleast1dTensors;
    for (auto tensor : tensors) {
      std::optional<unsigned> tensorRank = getTensorRank(tensor);

      // Check if the tensor is already of rank >= 1.
      if (*tensorRank < 1) {
        auto atleast1dTensor =
            AtenAtleast1dOp::create(rewriter, loc, tensor.getType(), tensor);
        atleast1dTensors.push_back(atleast1dTensor);
      } else {
        atleast1dTensors.push_back(tensor);
      }
    }

    // Make Value list from atleast1dTensors variable.
    auto elemType = cast<BaseTensorType>(atleast1dTensors[0].getType())
                        .getWithSizesAndDtype(std::nullopt, nullptr);
    Value atleast1dTensorList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(elemType), atleast1dTensors);

    // Replace hstack with cat operator.
    if (getTensorRank(atleast1dTensors[0]) == 1)
      rewriter.replaceOpWithNewOp<AtenCatOp>(
          op, op.getType(), atleast1dTensorList,
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0)));
    else
      rewriter.replaceOpWithNewOp<AtenCatOp>(
          op, op.getType(), atleast1dTensorList,
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1)));

    return success();
  }
};
} // namespace

// Decompose `aten.column_stack` into `aten.reshape` and `aten.cat`.
// https://github.com/pytorch/pytorch/blob/207564bab1c4fe42750931765734ee604032fb69/torch/_refs/__init__.py#L2822
namespace {
class DecomposeAtenColumnStackOp : public OpRewritePattern<AtenColumnStackOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenColumnStackOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    SmallVector<Value> tensors;
    if (!getListConstructElements(op.getTensors(), tensors))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: the tensor list is not from list construct");

    for (auto tensor : tensors) {
      auto tTy = dyn_cast<BaseTensorType>(tensor.getType());
      if (!tTy || !tTy.hasSizes())
        return rewriter.notifyMatchFailure(
            op, "unimplemented: one tensor does not have known sizes");
    }

    SmallVector<Value> tensors2d;
    for (auto tensor : tensors) {
      auto tTy = dyn_cast<BaseTensorType>(tensor.getType());
      SmallVector<int64_t> tSizes(tTy.getSizes());
      if (tSizes.size() <= 1) {
        if (tSizes.size() == 0) {
          tSizes.push_back(1);
        }
        tSizes.push_back(1);
        auto newTy = tTy.getWithSizesAndDtype(tSizes, tTy.getDtype());
        SmallVector<Value> newShapeList;
        for (auto tSize : tSizes) {
          newShapeList.push_back(ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(tSize)));
        }
        auto newShape = PrimListConstructOp::create(
            rewriter, loc, Torch::ListType::get(rewriter.getType<IntType>()),
            newShapeList);
        Value tensor2d =
            AtenReshapeOp::create(rewriter, loc, newTy, tensor, newShape);
        tensors2d.push_back(tensor2d);
      } else {
        tensors2d.push_back(tensor);
      }
    }

    auto elemType = cast<BaseTensorType>(tensors2d[0].getType())
                        .getWithSizesAndDtype(std::nullopt, nullptr);
    Value newTensors = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(elemType), tensors2d);

    rewriter.replaceOpWithNewOp<AtenCatOp>(
        op, op.getType(), newTensors,
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1)));

    return success();
  }
};
} // namespace

// Decompose aten.roll into aten.slice and aten.cat ops.
// https://pytorch.org/docs/stable/generated/torch.roll.html
namespace {
class DecomposeAtenRollOp : public OpRewritePattern<AtenRollOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRollOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> shifts;
    if (!getListConstructElements(op.getShifts(), shifts))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: shifts not list of Scalar");
    SmallVector<Value> dims;
    if (!getListConstructElements(op.getDims(), dims))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: dims not list of Scalar");

    if (shifts.size() != dims.size())
      return op.emitError("list sizes of shifts and dims are not the same");

    auto loc = op.getLoc();
    Value constNone = ConstantNoneOp::create(rewriter, loc);
    Value constZero = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value constOne = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(1));
    auto self = op.getSelf();
    auto selfTy = cast<BaseTensorType>(self.getType());
    // roll(input, shift, dim) = cat({
    //   slice(input, dim, -shift, none),
    //   slice(input, dim, 0, -shift)}, dim)
    auto imitateRoll = [&](Value input, Value shift, Value dim,
                           int64_t cstDim) {
      Value negShift = AtenNegIntOp::create(rewriter, loc, shift);
      ArrayRef<int64_t> inputShape = selfTy.getSizes();
      SmallVector<int64_t> sizes;
      sizes.append(inputShape.begin(), inputShape.end());
      sizes[cstDim] = kUnknownSize;
      Type sliceTy = selfTy.getWithSizesAndDtype(llvm::ArrayRef(sizes),
                                                 selfTy.getOptionalDtype());
      Value slice0 = AtenSliceTensorOp::create(
          rewriter, loc, sliceTy, input, dim, negShift, constNone, constOne);
      Value slice1 = AtenSliceTensorOp::create(
          rewriter, loc, sliceTy, input, dim, constZero, negShift, constOne);

      Type listType = Torch::ListType::get(sliceTy);
      Value slices = PrimListConstructOp::create(
          rewriter, loc, listType, llvm::ArrayRef<Value>{slice0, slice1});
      return AtenCatOp::create(rewriter, loc, self.getType(), slices, dim);
    };
    std::optional<unsigned> maybeRank = getTensorRank(self);
    if (!maybeRank)
      return rewriter.notifyMatchFailure(op, "Unimplemented: unranked tensor");
    unsigned rank = *maybeRank;
    Value output = self;
    auto nShifts = shifts.size();
    for (size_t k = 0; k < nShifts; ++k) {
      auto dim = dims[k];
      int64_t cstDim = -1;
      if (!matchPattern(dim, m_TorchConstantInt(&cstDim)))
        return rewriter.notifyMatchFailure(
            op, "unimplemented: dim must be constant");

      cstDim = toPositiveDim(cstDim, rank);
      output = imitateRoll(output, shifts[k], dim, cstDim);
    }
    rewriter.replaceOp(op, output);
    return success();
  }
};
} // namespace

// Decompose aten.repeat into aten.squeeze, aten.unsqueeze, and aten.broadcast.
//
// Ref: https://pytorch.org/docs/stable/generated/torch.Tensor.repeat.html
namespace {
class DecomposeAtenRepeatOp : public OpRewritePattern<AtenRepeatOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRepeatOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    auto selfTy = cast<BaseTensorType>(self.getType());
    if (!selfTy.hasSizes())
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: no implementation for rankless tensor");

    SmallVector<Value> repeats;
    if (!getListConstructElements(op.getRepeats(), repeats))
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: repeats not list of Scalar");

    int64_t rank = selfTy.getSizes().size();
    if (rank > static_cast<int64_t>(repeats.size())) {
      return rewriter.notifyMatchFailure(
          op, "repeats are not matched with self's rank");
    }

    int64_t repeatSz = repeats.size();
    int64_t batch = repeatSz - rank;

    if (!selfTy.hasSizes())
      return rewriter.notifyMatchFailure(op, "input sizes unknown");

    // Fold the constant values so that we know which we materialize:
    llvm::SmallVector<int64_t> repeatInts;
    for (int i = 0, s = repeats.size(); i < s; ++i) {
      int64_t repeat;
      if (!matchPattern(repeats[i], m_TorchConstantInt(&repeat)))
        repeat = Torch::kUnknownSize;

      repeatInts.push_back(repeat);
    }

    // Track repeated singleton dims that can be materialized with broadcast.
    llvm::SmallVector<int64_t> selfSizes(selfTy.getSizes().begin(),
                                         selfTy.getSizes().end());
    llvm::SmallVector<bool> broadcastRepeatedSingletonDims(repeats.size(),
                                                           false);
    for (int i = batch, s = repeats.size(); i < s; ++i) {
      int64_t inputDim = i - batch;
      broadcastRepeatedSingletonDims[i] =
          selfSizes[inputDim] == 1 && repeatInts[i] > 1;
    }

    // Unsqueeze all newly created dims
    llvm::SmallVector<int> unsqueezeDims;
    for (int i = 0; i < batch; ++i) {
      Value iv =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(i));
      self = *unsqueezeTensor(rewriter, op, self, iv);
      selfTy = cast<ValueTensorType>(self.getType());
      unsqueezeDims.push_back(i);
    }

    // Unsqueeze non-unary repeats, except singleton dims handled by broadcast.
    for (int i = batch, s = repeats.size(); i < s; ++i) {
      if (repeatInts[i] == 1 || broadcastRepeatedSingletonDims[i])
        continue;
      int64_t dim = i + unsqueezeDims.size() - batch;
      Value iv =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(dim));
      self = *unsqueezeTensor(rewriter, op, self, iv);
      selfTy = cast<ValueTensorType>(self.getType());
      unsqueezeDims.push_back(dim);
    }

    // Materialize the expansion sizes for each dim:
    llvm::SmallVector<Value> lengths;
    llvm::SmallVector<int64_t> expandShape;
    for (int i = 0; i < batch; ++i) {
      lengths.push_back(repeats[i]);
      expandShape.push_back(repeatInts[i]);
    }

    for (int i = batch, s = repeats.size(); i < s; ++i) {
      if (broadcastRepeatedSingletonDims[i]) {
        lengths.push_back(repeats[i]);
        expandShape.push_back(repeatInts[i]);
        continue;
      }

      if (repeatInts[i] != 1) {
        lengths.push_back(repeats[i]);
        expandShape.push_back(repeatInts[i]);
      }

      int dim = lengths.size();
      Value iv =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(dim));
      Value dimV = AtenSizeIntOp::create(rewriter, loc, self, /*dim=*/iv);
      lengths.push_back(dimV);
      expandShape.push_back(selfTy.getSizes()[dim]);
    }

    // Materialize the broadcast:
    Value lengthv = PrimListConstructOp::create(
        rewriter, loc, ListType::get(rewriter.getType<IntType>()), lengths);
    selfTy = rewriter.getType<ValueTensorType>(expandShape,
                                               selfTy.getOptionalDtype());
    self = AtenBroadcastToOp::create(rewriter, loc, selfTy, self, lengthv);

    auto outShape = cast<ValueTensorType>(op.getResult().getType()).getSizes();
    for (int i = batch, s = repeats.size(); i < s; ++i) {
      if (repeatInts[i] == 1 || broadcastRepeatedSingletonDims[i])
        continue;

      auto selfShape = selfTy.getSizes();
      llvm::SmallVector<int64_t> flattenShape;
      for (int j = 0; j <= i; ++j)
        flattenShape.push_back(outShape[j]);

      for (int j = i + 2, s = selfShape.size(); j < s; ++j)
        flattenShape.push_back(selfShape[j]);

      selfTy = rewriter.getType<ValueTensorType>(flattenShape,
                                                 selfTy.getOptionalDtype());
      Value start =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(i));
      Value end = ConstantIntOp::create(rewriter, loc,
                                        rewriter.getI64IntegerAttr(i + 1));

      self = AtenFlattenUsingIntsOp::create(rewriter, loc, selfTy, self, start,
                                            end);
    }

    rewriter.replaceOp(op, self);
    return success();
  }
};
} // namespace

// decompose aten.repeat_interleave.self_int into following ops:
// aten.flatten.using_ints, aten.unsqueeze, aten.tile, aten.reshape
namespace {

class DecomposeAtenRepeatInterleaveSelfIntOp
    : public OpRewritePattern<AtenRepeatInterleaveSelfIntOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRepeatInterleaveSelfIntOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto context = op.getContext();
    Value self = op.getSelf();
    auto selfTy = cast<BaseTensorType>(self.getType());
    if (!selfTy.hasSizes())
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: no implementation for rankless tensor");
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasSizes())
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: no implementation for rankless tensor");

    int64_t inputRank = selfTy.getSizes().size();
    int64_t repeats;
    if (!matchPattern(op.getRepeats(), m_TorchConstantInt(&repeats)))
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: repeats not constant int");

    bool dimIsNone = false;
    int64_t dim;
    Value dimValue = op.getDim();
    if (isa<Torch::NoneType>(dimValue.getType())) {
      dimIsNone = true;
      dim = inputRank - 1;
    } else {
      if (!matchPattern(dimValue, m_TorchConstantInt(&dim)))
        return rewriter.notifyMatchFailure(
            op, "Unimplemented: dim not constant int");
      dim = toPositiveDim(dim, inputRank);
    }

    dimValue =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(dim));
    Value dimValuePlusOne = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(dim + 1));

    auto unsqueezedInfo = unsqueezeTensor(rewriter, op, self, dimValuePlusOne);
    if (failed(unsqueezedInfo))
      return rewriter.notifyMatchFailure(op,
                                         "cannot generate unsqueeze tensor op");
    self = *unsqueezedInfo;

    Value constMinusOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(-1));
    SmallVector<Value> expandShapeValueList(inputRank + 1, constMinusOne);
    expandShapeValueList[dim + 1] = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(repeats));
    Value expandShapeList = PrimListConstructOp::create(
        rewriter, loc, ListType::get(IntType::get(context)),
        expandShapeValueList);
    Value constFalse =
        ConstantBoolOp::create(rewriter, loc, rewriter.getBoolAttr(false));

    SmallVector<int64_t> expandShape(inputRank + 1);
    for (int64_t i = 0; i <= dim; i++) {
      expandShape[i] = selfTy.getSizes()[i];
    }
    expandShape[dim + 1] = repeats;
    for (int64_t i = dim + 1; i < inputRank; i++) {
      expandShape[i + 1] = selfTy.getSizes()[i];
    }

    BaseTensorType expandTy = rewriter.getType<ValueTensorType>(
        expandShape, selfTy.getOptionalDtype());

    Value expandSelf = AtenExpandOp::create(rewriter, loc, expandTy, self,
                                            expandShapeList, constFalse);

    Value result;
    if (dimIsNone) {
      Value constZero =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
      result = AtenFlattenUsingIntsOp::create(
          rewriter, loc, resType, expandSelf, constZero, constMinusOne);
    } else {
      result = PrimsCollapseOp::create(rewriter, loc, resType, expandSelf,
                                       dimValue, dimValuePlusOne);
    }

    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

// Decompose aten.repeat_interleave.Tensor into an index tensor. For example,
// repeats [0, 1, 2, 3] produces indices [1, 2, 2, 3, 3, 3]. This decomposition
// assumes that repeats are nonnegative and output_size equals sum(repeats),
// which are input preconditions of this operation.
namespace {
class DecomposeAtenRepeatInterleaveTensorOp
    : public OpRewritePattern<AtenRepeatInterleaveTensorOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRepeatInterleaveTensorOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();
    auto repeatsType = cast<BaseTensorType>(op.getRepeats().getType());
    auto resultType = cast<BaseTensorType>(op.getType());
    if (!repeatsType.hasSizes() || repeatsType.getSizes().size() != 1 ||
        !repeatsType.hasDtype() || !resultType.hasSizes() ||
        resultType.getSizes().size() != 1 || !resultType.hasDtype())
      return rewriter.notifyMatchFailure(
          op, "expected ranked one-dimensional tensors with known dtypes");
    Type repeatsDtype = repeatsType.getDtype();
    if (!repeatsDtype.isSignedInteger(32) && !repeatsDtype.isSignedInteger(64))
      return rewriter.notifyMatchFailure(
          op, "expected repeats to have int32 or int64 dtype");

    int64_t outputSize;
    if (!matchPattern(op.getOutputSize(), m_TorchConstantInt(&outputSize)))
      return rewriter.notifyMatchFailure(
          op, "expected output_size to be a constant int");

    int64_t repeatsLength = repeatsType.getSizes()[0];
    int64_t outputLength = resultType.getSizes()[0];
    if (repeatsLength == kUnknownSize || outputLength == kUnknownSize ||
        outputSize < 0 || outputSize != outputLength)
      return rewriter.notifyMatchFailure(
          op, "expected static sizes consistent with output_size");

    // This decomposition constructs an intermediate of shape
    // [repeatsLength, outputLength]. Keep its size bounded.
    constexpr int64_t maxIntermediateElements = 1 << 20;
    if (outputLength != 0 &&
        repeatsLength > maxIntermediateElements / outputLength)
      return rewriter.notifyMatchFailure(
          op, "repeat_interleave intermediate exceeds the size limit");

    Value zero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value none = ConstantNoneOp::create(rewriter, loc);
    Value falseValue = ConstantBoolOp::create(rewriter, loc, false);
    Type int64Dtype = IntegerType::get(context, 64, IntegerType::Signed);
    Value int64DtypeValue = getDtypeIntValueForType(rewriter, loc, int64Dtype);
    Value repeats = op.getRepeats();
    if (!repeatsDtype.isSignedInteger(64))
      repeats = convertTensorToDtype(rewriter, loc, repeats, int64Dtype);
    auto repeatsInt64Type = cast<BaseTensorType>(repeats.getType());

    Value cumulative = AtenCumsumOp::create(rewriter, loc, repeatsInt64Type,
                                            repeats, zero, int64DtypeValue);
    auto resultInt64Type = cast<BaseTensorType>(
        resultType.getWithSizesAndDtype(resultType.getSizes(), int64Dtype));
    Value positions =
        AtenArangeOp::create(rewriter, loc, resultInt64Type, op.getOutputSize(),
                             int64DtypeValue, none, none, none);

    auto cumulativeColumnType = repeatsInt64Type.getWithSizesAndDtype(
        SmallVector<int64_t>{repeatsLength, 1}, int64Dtype);
    auto positionsRowType = resultInt64Type.getWithSizesAndDtype(
        SmallVector<int64_t>{1, outputLength}, int64Dtype);
    Value cumulativeColumn = AtenUnsqueezeOp::create(
        rewriter, loc, cumulativeColumnType, cumulative, one);
    Value positionsRow = AtenUnsqueezeOp::create(
        rewriter, loc, positionsRowType, positions, zero);

    SmallVector<int64_t> comparisonShape{repeatsLength, outputLength};
    auto comparisonType = repeatsInt64Type.getWithSizesAndDtype(
        comparisonShape, rewriter.getI1Type());
    Value comparison = AtenGeTensorOp::create(rewriter, loc, comparisonType,
                                              positionsRow, cumulativeColumn);
    auto comparisonInt64Type =
        repeatsInt64Type.getWithSizesAndDtype(comparisonShape, int64Dtype);
    Value comparisonInt64 =
        AtenToDtypeOp::create(rewriter, loc, comparisonInt64Type, comparison,
                              int64DtypeValue, falseValue, falseValue, none);

    Value dims = PrimListConstructOp::create(
        rewriter, loc, ListType::get(IntType::get(context)), zero);
    Value result = AtenSumDimIntListOp::create(rewriter, loc, resultInt64Type,
                                               comparisonInt64, dims,
                                               falseValue, int64DtypeValue);
    if (!resultType.getDtype().isSignedInteger(64))
      result =
          convertTensorToDtype(rewriter, loc, result, resultType.getDtype());
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

// Decompose aten.flatten.using_ints into aten.view op.
namespace {
class DecomposeAtenFlattenUsingIntsOp
    : public OpRewritePattern<AtenFlattenUsingIntsOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFlattenUsingIntsOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    MLIRContext *context = op.getContext();
    std::optional<unsigned> maybeRank = getTensorRank(self);
    if (!maybeRank)
      return rewriter.notifyMatchFailure(op, "unimplemented: unranked tensor");
    unsigned rank = *maybeRank;

    int64_t start, end;
    if (!matchPattern(op.getStartDim(), m_TorchConstantInt(&start)) ||
        !matchPattern(op.getEndDim(), m_TorchConstantInt(&end))) {
      return rewriter.notifyMatchFailure(
          op, "unimplemented: requires start and end dims to be constants");
    }

    SmallVector<Value, 4> newSizes;
    if (rank == 0) {
      Value one =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
      newSizes.push_back(one);
    } else {
      start = toPositiveDim(start, rank);
      end = toPositiveDim(end, rank);

      if (start > end) {
        return rewriter.notifyMatchFailure(
            op, "expected end dim larger than start dim");
      }

      newSizes.reserve(rank - end + start);
      for (int64_t k = 0; k < start; ++k) {
        Value dim =
            ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(k));
        newSizes.push_back(
            AtenSizeIntOp::create(rewriter, loc, self, /*dim=*/dim));
      }
      Value flattenDimSize =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(-1));
      newSizes.push_back(flattenDimSize);
      for (int64_t k = end + 1; k < rank; ++k) {
        Value dim =
            ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(k));
        newSizes.push_back(
            AtenSizeIntOp::create(rewriter, loc, self, /*dim=*/dim));
      }
    }
    Value newSizeList = PrimListConstructOp::create(
        rewriter, loc, ListType::get(IntType::get(context)), newSizes);
    rewriter.replaceOpWithNewOp<AtenViewOp>(op, op.getType(), op.getSelf(),
                                            newSizeList);
    return success();
  }
};
} // namespace

// Decompose aten.unflatten.int into aten.view op.
namespace {
class DecomposeAtenUnflattenIntOp
    : public OpRewritePattern<AtenUnflattenIntOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenUnflattenIntOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    MLIRContext *context = op.getContext();
    BaseTensorType outputTensorType = cast<BaseTensorType>(op.getType());
    if (!outputTensorType.hasSizes())
      return rewriter.notifyMatchFailure(
          op, "unimplemented: output must have known sizes");

    std::optional<unsigned> maybeRank = getTensorRank(self);
    if (!maybeRank)
      return rewriter.notifyMatchFailure(op, "unimplemented: unranked tensor");
    unsigned inputRank = *maybeRank;
    auto inputTensorType = cast<Torch::ValueTensorType>(self.getType());
    if (!inputTensorType || !inputTensorType.hasSizes()) {
      return rewriter.notifyMatchFailure(op,
                                         "Expected input type having sizes");
    }
    ArrayRef<int64_t> inputShape = inputTensorType.getSizes();

    SmallVector<int64_t> sizesInts;
    if (!matchPattern(op.getSizes(), m_TorchListOfConstantInts(sizesInts)))
      return rewriter.notifyMatchFailure(
          op, "sizes must be a list of constant ints");

    bool inferred = false;
    if (llvm::count(sizesInts, -1) > 1)
      return rewriter.notifyMatchFailure(
          op, "only one of sizes' elements can be -1");

    int64_t dimInt;
    if (!matchPattern(op.getDim(), m_TorchConstantInt(&dimInt)))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: requires dim to be constants");

    dimInt = toPositiveDim(dimInt, inputRank);
    if (!isValidDim(dimInt, inputRank))
      return rewriter.notifyMatchFailure(op, "dim is not a valid dim");

    if (inputShape[dimInt] == Torch::kUnknownSize &&
        llvm::count(sizesInts, -1) > 0)
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: dynamic unflatten dim with an inferred size.");

    SmallVector<Value> sizesTorchInt;
    if (!getListConstructElements(op.getSizes(), sizesTorchInt))
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: sizes not list of Scalar");

    // Create new sizes based on the unflattened dimension.
    SmallVector<Value> newSizes;
    for (int64_t i = 0; i < inputRank; ++i) {
      Value dimValue =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(i));
      Value dimSize =
          AtenSizeIntOp::create(rewriter, loc, self, /*dim=*/dimValue);
      if (i == dimInt) {
        int64_t inferredSizeInt = inputShape[i];
        int64_t inferredDim;
        for (unsigned j = 0; j < sizesInts.size(); ++j) {
          if (sizesInts[j] == -1) {
            inferred = true;
            inferredDim = j;
          } else {
            Value sizeValue = ConstantIntOp::create(
                rewriter, loc, rewriter.getI64IntegerAttr(sizesInts[j]));
            newSizes.push_back(sizeValue);
            inferredSizeInt = inferredSizeInt / sizesInts[j];
          }
        }
        if (inferred) {
          Value inferredSize = ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(inferredSizeInt));
          newSizes.insert(newSizes.begin() + inferredDim + i, inferredSize);
        }
      } else {
        newSizes.push_back(dimSize);
      }
    }

    // Create the AtenViewOp to replace the original op.
    Value newSizeList = PrimListConstructOp::create(
        rewriter, loc, ListType::get(IntType::get(context)), newSizes);
    rewriter.replaceOpWithNewOp<AtenViewOp>(op, op.getType(), op.getSelf(),
                                            newSizeList);
    return success();
  }
};
} // namespace

namespace {
template <typename UpsampleVecOp>
class DecomposeAtenUpsampleNearestVecOp
    : public OpRewritePattern<UpsampleVecOp> {
public:
  using OpRewritePattern<UpsampleVecOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(UpsampleVecOp op,
                                PatternRewriter &rewriter) const override {
    static_assert(std::is_same_v<UpsampleVecOp, AtenUpsampleNearest1dVecOp> ||
                  std::is_same_v<UpsampleVecOp, AtenUpsampleNearest2dVecOp>);
    Value cstMode = Torch::ConstantStrOp::create(
        rewriter, op.getLoc(), rewriter.getStringAttr("nearest"));
    Value cstNone = Torch::ConstantNoneOp::create(rewriter, op.getLoc());
    Value cstAntialias =
        Torch::ConstantBoolOp::create(rewriter, op.getLoc(), false);
    rewriter.replaceOpWithNewOp<Aten__InterpolateSizeListScaleListOp>(
        op, op.getType(), op.getInput(), op.getOutputSize(),
        op.getScaleFactors(), cstMode, cstNone, cstNone, cstAntialias);
    return success();
  }
};
} // namespace

// Decompose aten.expand into aten.broadcast_to op.
namespace {
class DecomposeAtenExpandOp : public OpRewritePattern<AtenExpandOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenExpandOp op,
                                PatternRewriter &rewriter) const override {
    bool implicit = false;
    if (!matchPattern(op.getImplicit(), m_TorchConstantBool(&implicit)) ||
        implicit) {
      return rewriter.notifyMatchFailure(
          op, "unimplemented: requires implicit to be false");
    }
    rewriter.replaceOpWithNewOp<AtenBroadcastToOp>(op, op.getType(),
                                                   op.getSelf(), op.getSize());
    return success();
  }
};
} // namespace

// Decompose aten.where.Scalar into aten.where.self op.
namespace {
class DecomposeAtenWhereScalarOp : public OpRewritePattern<AtenWhereScalarOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenWhereScalarOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }
    Value selfTensor = createRank0Tensor(rewriter, loc, resType, op.getSelf());
    Value otherTensor =
        createRank0Tensor(rewriter, loc, resType, op.getOther());
    rewriter.replaceOpWithNewOp<AtenWhereSelfOp>(op, resType, op.getCondition(),
                                                 selfTensor, otherTensor);
    return success();
  }
};
} // namespace

// Decompose aten.where.ScalarOther into aten.where.self op.
namespace {
class DecomposeAtenWhereScalarOtherOp
    : public OpRewritePattern<AtenWhereScalarOtherOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenWhereScalarOtherOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }
    Value otherTensor =
        createRank0Tensor(rewriter, loc, resType, op.getOther());
    rewriter.replaceOpWithNewOp<AtenWhereSelfOp>(op, resType, op.getCondition(),
                                                 op.getSelf(), otherTensor);
    return success();
  }
};
} // namespace

// Decompose aten.where.ScalarSelf into aten.where.self op.
namespace {
class DecomposeAtenWhereScalarSelfOp
    : public OpRewritePattern<AtenWhereScalarSelfOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenWhereScalarSelfOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }
    Value selfTensor = createRank0Tensor(rewriter, loc, resType, op.getSelf());
    rewriter.replaceOpWithNewOp<AtenWhereSelfOp>(op, resType, op.getCondition(),
                                                 selfTensor, op.getOther());
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenNanToNumOp : public OpRewritePattern<AtenNanToNumOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNanToNumOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value nan = op.getNan();
    Value posinf = op.getPosinf();
    Value neginf = op.getNeginf();
    auto outputType = cast<BaseTensorType>(op.getResult().getType());
    if (!outputType.hasDtype() ||
        !isa<mlir::FloatType>(outputType.getDtype())) {
      return rewriter.notifyMatchFailure(
          op, "expect output type to have float dtype");
    }
    mlir::FloatType outputElementType =
        cast<mlir::FloatType>(outputType.getDtype());

    if (isa<Torch::NoneType>(nan.getType())) {
      nan =
          ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));
    }
    if (isa<Torch::NoneType>(posinf.getType())) {
      posinf = ConstantFloatOp::create(
          rewriter, loc,
          rewriter.getF64FloatAttr(
              APFloat::getLargest(outputElementType.getFloatSemantics())
                  .convertToDouble()));
    }
    if (isa<Torch::NoneType>(neginf.getType())) {
      neginf = ConstantFloatOp::create(
          rewriter, loc,
          rewriter.getF64FloatAttr(
              APFloat::getLargest(outputElementType.getFloatSemantics(),
                                  /*Negative=*/true)
                  .convertToDouble()));
    }

    auto compareType = outputType.getWithSizesAndDtype(
        outputType.getOptionalSizes(), rewriter.getI1Type());
    Value isNan =
        Torch::AtenIsnanOp::create(rewriter, loc, compareType, op.getSelf());
    Value where = Torch::AtenWhereScalarSelfOp::create(
        rewriter, loc, outputType, isNan, nan, op.getSelf());
    Value isposinf =
        Torch::AtenIsposinfOp::create(rewriter, loc, compareType, where);
    where = Torch::AtenWhereScalarSelfOp::create(rewriter, loc, outputType,
                                                 isposinf, posinf, where);
    Value isneginf =
        Torch::AtenIsneginfOp::create(rewriter, loc, compareType, where);
    rewriter.replaceOpWithNewOp<Torch::AtenWhereScalarSelfOp>(
        op, outputType, isneginf, neginf, where);
    return success();
  }
};
} // namespace

// Decompose aten.masked_fill.Scalar into aten.where.self op.
namespace {
class DecomposeAtenMaskedFillScalarOp
    : public OpRewritePattern<AtenMaskedFillScalarOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenMaskedFillScalarOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }
    Value mask = op.getMask();
    Value value = createRank0Tensor(rewriter, loc, resType, op.getValue());
    rewriter.replaceOpWithNewOp<AtenWhereSelfOp>(op, resType, mask, value,
                                                 op.getSelf());
    return success();
  }
};
} // namespace

// Decompose aten.masked_fill.Tensor into aten.where.self op.
namespace {
class DecomposeAtenMaskedFillTensorOp
    : public OpRewritePattern<AtenMaskedFillTensorOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenMaskedFillTensorOp op,
                                PatternRewriter &rewriter) const override {
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }
    rewriter.replaceOpWithNewOp<AtenWhereSelfOp>(op, resType, op.getMask(),
                                                 op.getValue(), op.getSelf());

    return success();
  }
};
} // namespace

namespace {
/// Decomposes `aten.masked_scatter` into a gather from the flattened source:
///   index = clamp(cumsum(flatten(mask + zeros_like(self))) - 1, min=0)
///   result = where(mask, flatten(source)[index].view(shape), self)
/// where `shape` is the broadcast shape of self and mask. An empty source
/// yields `self` broadcast to that shape, and a source of unknown size is
/// padded by one element before the gather.
class DecomposeAtenMaskedScatterOp
    : public OpRewritePattern<AtenMaskedScatterOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenMaskedScatterOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();
    Value mask = op.getMask();
    Value source = op.getSource();
    Value self = op.getSelf();

    auto selfTy = cast<BaseTensorType>(self.getType());
    auto maskTy = cast<BaseTensorType>(mask.getType());
    auto resTy = cast<BaseTensorType>(op.getType());
    auto sourceTy = cast<BaseTensorType>(source.getType());

    if (!resTy.hasDtype())
      return rewriter.notifyMatchFailure(op,
                                         "expected result with known dtype");
    if (!selfTy.hasSizes() || !maskTy.hasSizes())
      return rewriter.notifyMatchFailure(
          op, "expected self and mask with known rank");
    if (!sourceTy.hasSizes() || !sourceTy.hasDtype())
      return rewriter.notifyMatchFailure(
          op, "expected source with known rank and dtype");

    SmallVector<int64_t> broadcastShape;
    if (!mlir::OpTrait::util::getBroadcastedShape(
            makeShapeLLVMCompatible(selfTy.getSizes()),
            makeShapeLLVMCompatible(maskTy.getSizes()), broadcastShape))
      return rewriter.notifyMatchFailure(
          op, "expected self and mask with broadcast-compatible shapes");
    broadcastShape = makeShapeTorchCompatible(broadcastShape);
    Type broadcastTy =
        selfTy.getWithSizesAndDtype(broadcastShape, selfTy.getOptionalDtype());
    int64_t sourceNumel = *getTensorNumel(source);

    Value constZero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value constOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value constNone = ConstantNoneOp::create(rewriter, loc);

    auto si64Type = IntegerType::get(context, 64, IntegerType::Signed);
    Type intListType = ListType::get(IntType::get(context));
    Value int64Dtype = getDtypeIntValueForType(rewriter, loc, si64Type);
    Type selfIntType = selfTy.getWithSizesAndDtype(selfTy.getSizes(), si64Type);

    Value zerosLike =
        AtenZerosLikeOp::create(rewriter, loc, selfIntType, self, int64Dtype,
                                constNone, constNone, constNone, constNone);
    Type maskIntType = selfTy.getWithSizesAndDtype(broadcastShape, si64Type);
    Value maskInt = AtenAddTensorOp::create(rewriter, loc, maskIntType, mask,
                                            zerosLike, constOne);
    Value broadcastSizes =
        AtenSizeOp::create(rewriter, loc, intListType, maskInt);

    if (sourceNumel == 0) {
      rewriter.replaceOpWithNewOp<AtenBroadcastToOp>(op, resTy, self,
                                                     broadcastSizes);
      return success();
    }

    int64_t broadcastNumel = *getTensorNumel(maskInt);
    int64_t broadcastRank = broadcastShape.size();
    int64_t sourceRank = sourceTy.getSizes().size();
    Value broadcastLastDim = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(broadcastRank - 1));
    Value sourceLastDim = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(sourceRank - 1));

    Type flattenMaskedType = selfTy.getWithSizesAndDtype(
        /*optionalSizes=*/{broadcastNumel}, si64Type);
    Value maskIntFlatten = AtenFlattenUsingIntsOp::create(
        rewriter, loc, flattenMaskedType, maskInt, constZero, broadcastLastDim);
    Value prefixSum =
        AtenCumsumOp::create(rewriter, loc, flattenMaskedType, maskIntFlatten,
                             /*dim=*/constZero, constNone);
    Value prefixSumMinusOne = AtenSubScalarOp::create(
        rewriter, loc, flattenMaskedType, prefixSum, constOne, constOne);
    Value maskPrefix = AtenClampOp::create(rewriter, loc, flattenMaskedType,
                                           prefixSumMinusOne, /*min=*/constZero,
                                           /*max=*/constNone);

    Type sourceFlattenType = sourceTy.getWithSizesAndDtype(
        /*optionalSizes=*/{sourceNumel}, sourceTy.getDtype());
    Value sourceFlatten = AtenFlattenUsingIntsOp::create(
        rewriter, loc, sourceFlattenType, source, constZero, sourceLastDim);

    // A source of unknown size may be empty at runtime, where even the clamped
    // index 0 is out of bounds. Pad it by one element, which `where` never
    // selects, so that the gather stays in bounds.
    if (sourceNumel == kUnknownSize) {
      Value padding = PrimListConstructOp::create(
          rewriter, loc, intListType, ValueRange{constZero, constOne});
      sourceFlatten = AtenConstantPadNdOp::create(
          rewriter, loc, sourceFlattenType, sourceFlatten, padding, constZero);
    }

    Type selectSourceType = sourceTy.getWithSizesAndDtype(
        /*optionalSizes=*/{broadcastNumel}, sourceTy.getDtype());
    Value selectSource = AtenIndexSelectOp::create(
        rewriter, loc, selectSourceType, sourceFlatten, constZero, maskPrefix);

    Value sourceReshape = AtenViewOp::create(rewriter, loc, broadcastTy,
                                             selectSource, broadcastSizes);
    rewriter.replaceOpWithNewOp<AtenWhereSelfOp>(op, resTy, mask, sourceReshape,
                                                 self);
    return success();
  }
};
} // namespace

// Decompose aten._convolution-like to aten.convolution
namespace {
template <typename ConvolutionLikeOp>
class DecomposeAten_ConvolutionLikeOp
    : public OpRewritePattern<ConvolutionLikeOp> {
public:
  using OpRewritePattern<ConvolutionLikeOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(ConvolutionLikeOp op,
                                PatternRewriter &rewriter) const override {

    rewriter.replaceOpWithNewOp<AtenConvolutionOp>(
        op, op->getResultTypes(), op.getInput(), op.getWeight(), op.getBias(),
        op.getStride(), op.getPadding(), op.getDilation(), op.getTransposed(),
        op.getOutputPadding(), op.getGroups());

    return success();
  }
};
} // namespace

namespace {

static LogicalResult createTorchTransposeOpForConvTbc(PatternRewriter &rewriter,
                                                      Location loc, Value input,
                                                      int64_t dimA,
                                                      int64_t dimB,
                                                      Value &transposed) {
  Type transposedType;
  if (failed(getTransposedType(cast<Torch::BaseTensorType>(input.getType()),
                               dimA, dimB, transposedType)))
    return failure();
  Value cstDimA = Torch::ConstantIntOp::create(
      rewriter, loc, rewriter.getI64IntegerAttr(dimA));
  Value cstDimB = Torch::ConstantIntOp::create(
      rewriter, loc, rewriter.getI64IntegerAttr(dimB));
  transposed = Torch::AtenTransposeIntOp::create(rewriter, loc, transposedType,
                                                 input, cstDimA, cstDimB);
  return success();
}

class DecomposeAtenConvTbcOp : public OpRewritePattern<AtenConvTbcOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenConvTbcOp op,
                                PatternRewriter &rewriter) const override {
    Value emptyList = PrimListConstructOp::create(
        rewriter, op.getLoc(),
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        SmallVector<Value>());
    Value cstFalse =
        Torch::ConstantBoolOp::create(rewriter, op.getLoc(), false);
    Value oneList = PrimListConstructOp::create(
        rewriter, op.getLoc(),
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        SmallVector<Value>{Torch::ConstantIntOp::create(
            rewriter, op.getLoc(), rewriter.getI64IntegerAttr(1))});
    Value padding = PrimListConstructOp::create(
        rewriter, op.getLoc(),
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        SmallVector<Value>{op.getPad()});
    Value groups = Torch::ConstantIntOp::create(rewriter, op.getLoc(),
                                                rewriter.getI64IntegerAttr(1));

    // convtbc has WNC layout for input and output
    // and WCF layout for weight
    // whereas Convolution is going to use Conv1DNcwFcwOp for 1d
    // which means we need the inputs in NCW and the weight in FCW
    Value selfWnc = op.getSelf();
    Value selfNwc;
    Value selfNcw;
    if (failed(createTorchTransposeOpForConvTbc(rewriter, op.getLoc(), selfWnc,
                                                0, 1, selfNwc)))
      return rewriter.notifyMatchFailure(op,
                                         "failed to transpose input to Nwc");
    if (failed(createTorchTransposeOpForConvTbc(rewriter, op.getLoc(), selfNwc,
                                                1, 2, selfNcw)))
      return rewriter.notifyMatchFailure(op,
                                         "failed to transpose input to Ncw");

    Value weightWcf = op.getWeight();
    Value weightFcw;
    if (failed(createTorchTransposeOpForConvTbc(rewriter, op.getLoc(),
                                                weightWcf, 0, 2, weightFcw)))
      return rewriter.notifyMatchFailure(op,
                                         "failed to transpose weight to Fcw");

    Value outputNcw = AtenConvolutionOp::create(
        rewriter, op.getLoc(), op->getResultTypes(), selfNcw, weightFcw,
        op.getBias(),
        /*stride*/ oneList,
        /*padding*/ padding, /*dilation*/ oneList,
        /*transpose*/ cstFalse, /*output_padding*/ emptyList, groups);

    // convert output from Ncw to Wnc
    Value outputNwc;
    Value outputWnc;
    if (failed(createTorchTransposeOpForConvTbc(rewriter, op.getLoc(),
                                                outputNcw, 1, 2, outputNwc)))
      return rewriter.notifyMatchFailure(op,
                                         "failed to transpose output to Nwc");
    if (failed(createTorchTransposeOpForConvTbc(rewriter, op.getLoc(),
                                                outputNwc, 0, 1, outputWnc)))
      return rewriter.notifyMatchFailure(op,
                                         "failed to transpose output to Wnc");
    rewriter.replaceOp(op, outputWnc);

    return success();
  }
};
} // namespace

// Decompose aten.conv1d to aten.convolution
namespace {
class DecomposeAtenConv1dOp : public OpRewritePattern<AtenConv1dOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenConv1dOp op,
                                PatternRewriter &rewriter) const override {

    Value emptyList = PrimListConstructOp::create(
        rewriter, op.getLoc(),
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        SmallVector<Value>());
    Value cstFalse =
        Torch::ConstantBoolOp::create(rewriter, op.getLoc(), false);
    rewriter.replaceOpWithNewOp<AtenConvolutionOp>(
        op, op->getResultTypes(), op.getInput(), op.getWeight(), op.getBias(),
        op.getStride(), op.getPadding(), op.getDilation(), cstFalse, emptyList,
        op.getGroups());

    return success();
  }
};
} // namespace

// Decompose aten.conv2d to aten.convolution
namespace {
class DecomposeAtenConv2dOp : public OpRewritePattern<AtenConv2dOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenConv2dOp op,
                                PatternRewriter &rewriter) const override {

    Value emptyList = PrimListConstructOp::create(
        rewriter, op.getLoc(),
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        SmallVector<Value>());
    Value cstFalse =
        Torch::ConstantBoolOp::create(rewriter, op.getLoc(), false);
    rewriter.replaceOpWithNewOp<AtenConvolutionOp>(
        op, op->getResultTypes(), op.getInput(), op.getWeight(), op.getBias(),
        op.getStride(), op.getPadding(), op.getDilation(), cstFalse, emptyList,
        op.getGroups());

    return success();
  }
};
} // namespace

// Decompose aten.conv(1/2/3)d.padding to aten.convolution
namespace {
template <typename ConvPaddingOp>
class DecomposeAtenConvPaddingOp : public OpRewritePattern<ConvPaddingOp> {
public:
  using OpRewritePattern<ConvPaddingOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(ConvPaddingOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();

    Value weight = op.getWeight();
    std::optional<unsigned> maybeRank = getTensorRank(weight);
    if (!maybeRank) {
      return rewriter.notifyMatchFailure(op, "expected weight to have a rank");
    }
    unsigned rank = *maybeRank;
    // first 2 dimensions of weight are out_channels and in_channels / groups
    if (rank < 3)
      return rewriter.notifyMatchFailure(
          op, "ConvPaddingOp weight must be at least 3 dimensional.");

    std::string padding_str;
    if (!matchPattern(op.getPadding(), m_TorchConstantStr(padding_str)))
      return rewriter.notifyMatchFailure(op,
                                         "padding must be a constant string");

    Value zero = Torch::ConstantIntOp::create(rewriter, loc,
                                              rewriter.getI64IntegerAttr(0));

    SmallVector<Value> paddingValues;
    if (padding_str == "valid") {
      // valid means no padding
      for (unsigned iRank = 2; iRank < rank; iRank++) {
        paddingValues.push_back(zero);
      }
    } else {

      SmallVector<Value> dilation;
      getListConstructElements(op.getDilation(), dilation);

      Value one =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
      Value two =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(2));
      for (unsigned iRank = 2; iRank < rank; iRank++) {
        Value dim = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(iRank));
        Value kernelSize =
            Torch::AtenSizeIntOp::create(rewriter, loc, weight, dim);
        Value kernelSizeMinusOne =
            Torch::AtenSubIntOp::create(rewriter, loc, kernelSize, one);
        Value padding = Torch::AtenMulIntOp::create(
            rewriter, loc, dilation[iRank - 2], kernelSizeMinusOne);
        padding = AtenFloordivIntOp::create(rewriter, loc, padding, two);
        paddingValues.push_back(padding);
      }
    }

    Value emptyList = PrimListConstructOp::create(
        rewriter, op.getLoc(),
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        SmallVector<Value>());
    Value cstFalse =
        Torch::ConstantBoolOp::create(rewriter, op.getLoc(), false);
    Value padding = PrimListConstructOp::create(
        rewriter, op.getLoc(),
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        paddingValues);
    rewriter.replaceOpWithNewOp<AtenConvolutionOp>(
        op, op->getResultTypes(), op.getInput(), op.getWeight(), op.getBias(),
        op.getStride(), padding, op.getDilation(), cstFalse, emptyList,
        op.getGroups());

    return success();
  }
};
} // namespace

// Decompose aten.conv3d to aten.convolution
namespace {
class DecomposeAtenConv3dOp : public OpRewritePattern<AtenConv3dOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenConv3dOp op,
                                PatternRewriter &rewriter) const override {

    Value emptyList = PrimListConstructOp::create(
        rewriter, op.getLoc(),
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        SmallVector<Value>());
    Value cstFalse =
        Torch::ConstantBoolOp::create(rewriter, op.getLoc(), false);
    rewriter.replaceOpWithNewOp<AtenConvolutionOp>(
        op, op->getResultTypes(), op.getInput(), op.getWeight(), op.getBias(),
        op.getStride(), op.getPadding(), op.getDilation(), cstFalse, emptyList,
        op.getGroups());

    return success();
  }
};
} // namespace

// Decompose aten.conv_transpose1d to aten.convolution
namespace {
class DecomposeAtenConvTranspose1dOp
    : public OpRewritePattern<AtenConvTranspose1dOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenConvTranspose1dOp op,
                                PatternRewriter &rewriter) const override {

    Value cstTrue = Torch::ConstantBoolOp::create(rewriter, op.getLoc(), true);
    rewriter.replaceOpWithNewOp<AtenConvolutionOp>(
        op, op->getResultTypes(), op.getInput(), op.getWeight(), op.getBias(),
        op.getStride(), op.getPadding(), op.getDilation(),
        /*transposed=*/cstTrue, op.getOutputPadding(), op.getGroups());
    return success();
  }
};
} // namespace

// Decompose aten.conv_transpose2d to aten.convolution
namespace {
class DecomposeAtenConvTranspose2dOp
    : public OpRewritePattern<AtenConvTranspose2dInputOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenConvTranspose2dInputOp op,
                                PatternRewriter &rewriter) const override {

    Value cstTrue = Torch::ConstantBoolOp::create(rewriter, op.getLoc(), true);
    rewriter.replaceOpWithNewOp<AtenConvolutionOp>(
        op, op->getResultTypes(), op.getInput(), op.getWeight(), op.getBias(),
        op.getStride(), op.getPadding(), op.getDilation(),
        /*transposed=*/cstTrue, op.getOutputPadding(), op.getGroups());
    return success();
  }
};
} // namespace

// Decompose aten.conv_transpose3d to aten.convolution
namespace {
class DecomposeAtenConvTranspose3dOp
    : public OpRewritePattern<AtenConvTranspose3dInputOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenConvTranspose3dInputOp op,
                                PatternRewriter &rewriter) const override {

    Value cstTrue = Torch::ConstantBoolOp::create(rewriter, op.getLoc(), true);
    rewriter.replaceOpWithNewOp<AtenConvolutionOp>(
        op, op->getResultTypes(), op.getInput(), op.getWeight(), op.getBias(),
        op.getStride(), op.getPadding(), op.getDilation(),
        /*transposed=*/cstTrue, op.getOutputPadding(), op.getGroups());
    return success();
  }
};
} // namespace

// The convolution backward op is decomposed as follows:
// inputH, inputW = input.shape[2:]
// output_padding_ = [
//     inputH
//     - 1
//     + 2 * padding_[0]
//     - dilation_[0] * (weight.shape[2] - 1)
//     - (grad_output.shape[2] - 1) * stride_[0],
//     inputW
//     - 1
//     + 2 * padding_[1]
//     - dilation_[1] * (weight.shape[3] - 1)
//     - (grad_output.shape[3] - 1) * stride_[1],
// ]
//
// decomp_grad_input = torch.nn.functional.conv_transpose2d(
//     grad_output,
//     weight,
//     None,
//     stride_,
//     padding_,
//     output_padding_,
//     groups_,
//     dilation_,
// )
//
// input_transposed = torch.ops.aten.transpose(input, 0, 1)
// grad_output_transposed = grad_output.view(
//     grad_output.shape[0] * grad_output.shape[1], 1, *grad_output.shape[2:]
// )
// decomp_grad_weight = torch.ops.aten.convolution(
//     input_transposed,
//     grad_output_transposed,
//     bias=None,
//     stride=dilation_,
//     padding=padding_,
//     dilation=stride_,
//     transposed=False,
//     output_padding=[0, 0],
//     groups=input.shape[0],
// )
// decomp_grad_weight = torch.narrow(decomp_grad_weight, 2, 0, weight.shape[2])
// decomp_grad_weight = torch.narrow(decomp_grad_weight, 3, 0, weight.shape[3])
// decomp_grad_weight = decomp_grad_weight.view(
//     input_transposed.shape[0],
//     input_transposed.shape[1],
//     grad_output.shape[1],
//     *decomp_grad_weight.shape[2:]
// )
// decomp_grad_weight = decomp_grad_weight.movedim(0, 2)
// decomp_grad_weight = decomp_grad_weight.sum(dim=0)
//
// decomp_grad_bias = torch.sum(grad_output, dim=[0, 2, 3])
namespace {
class DecomposeAtenConvolutionBackwardOp
    : public OpRewritePattern<AtenConvolutionBackwardOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenConvolutionBackwardOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();
    Value input = op.getInput();
    Value weight = op.getWeight();
    Value gradOutput = op.getGradOutput();
    std::optional<unsigned> maybeGradRank = getTensorRank(gradOutput);
    if (!maybeGradRank) {
      return rewriter.notifyMatchFailure(op,
                                         "expected grad output to have a rank");
    }
    unsigned gradRank = *maybeGradRank;
    if (gradRank != 4)
      return rewriter.notifyMatchFailure(
          op, "unimplemented: only 2D convolutions supported.");

    SmallVector<Value> padding, dilation, stride;
    SmallVector<int64_t, 2> paddingInt, dilationInt, strideInt,
        outputPaddingInt;

    if (!matchPattern(op.getPadding(), m_TorchListOfConstantInts(paddingInt)))
      return rewriter.notifyMatchFailure(
          op, "padding must be a list of constant ints");

    if (!matchPattern(op.getStride(), m_TorchListOfConstantInts(strideInt)))
      return rewriter.notifyMatchFailure(
          op, "stride must be a list of constant ints");

    if (!matchPattern(op.getDilation(), m_TorchListOfConstantInts(dilationInt)))
      return rewriter.notifyMatchFailure(
          op, "dilation must be a list of constant ints");
    if (!llvm::all_of(dilationInt,
                      [](int64_t dilationVal) { return dilationVal == 1; }))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: only dilations of 1 supported.");

    if (!matchPattern(op.getOutputPadding(),
                      m_TorchListOfConstantInts(outputPaddingInt)))
      return rewriter.notifyMatchFailure(
          op, "output padding must be a list of constant ints");
    if (!llvm::all_of(outputPaddingInt,
                      [](int64_t outPad) { return outPad == 0; }))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: only output padding of 0 supported.");

    // The `outMask` contains 3 boolean values for the results `grad_input`,
    // `grad_weight`, and `grad_bias` respectively. The value being `false`
    // means that the corresponding result will be none.
    SmallVector<bool> outMask;
    if (!matchPattern(op.getOutputMask(),
                      m_TorchListOfConstantBools(outMask)) ||
        outMask.size() != 3)
      return rewriter.notifyMatchFailure(
          op, "only constant bool output_mask list of size 3 is supported.");
    for (unsigned i = 0; i < outMask.size(); i++) {
      if (outMask[i] == false) {
        Value result = op->getResults()[i];
        if (!result.getUsers().empty())
          return rewriter.notifyMatchFailure(
              op, "unimplemented: false value supported for output_mask only "
                  "when the result tensor corresponding to that has no users.");
      }
    }

    bool transposed;
    if (!matchPattern(op.getTransposed(), m_TorchConstantBool(&transposed)))
      return rewriter.notifyMatchFailure(
          op, "transposed arg should be a constant bool.");
    if (transposed)
      return rewriter.notifyMatchFailure(
          op, "unimplemented: transposed convolutions are not supported.");

    Value cstZero = Torch::ConstantIntOp::create(rewriter, loc,
                                                 rewriter.getI64IntegerAttr(0));
    Value cstOne = Torch::ConstantIntOp::create(rewriter, loc,
                                                rewriter.getI64IntegerAttr(1));
    Value cstTwo = Torch::ConstantIntOp::create(rewriter, loc,
                                                rewriter.getI64IntegerAttr(2));
    Value cstNone = Torch::ConstantNoneOp::create(rewriter, loc);
    Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc,
                                                   rewriter.getBoolAttr(false));

    Value gradInput = cstNone;
    if (outMask[0]) {
      // Computing Grad Input.
      getListConstructElements(op.getPadding(), padding);
      getListConstructElements(op.getStride(), stride);
      getListConstructElements(op.getDilation(), dilation);

      // Calculate output padding for first convolution.
      // output_padding_ = [
      //     inputH - 1 + (2 * padding_[0]) - (dilation_[0] * (weight.size()[2]
      //     - 1)) - ((grad_out.size()[2] - 1) * stride_[0]), inputW - 1 + (2 *
      //     padding_[1]) - (dilation_[1] * (weight.size()[3] - 1)) -
      //     ((grad_out.size()[3] - 1) * stride_[1]),
      // ]
      SmallVector<Value> outputPaddingValues;
      for (unsigned i = 2; i < gradRank; i++) {
        Value dim = Torch::ConstantIntOp::create(rewriter, loc,
                                                 rewriter.getI64IntegerAttr(i));
        Value inputVecDim =
            Torch::AtenSizeIntOp::create(rewriter, loc, input, dim);
        Value gradOutDim =
            Torch::AtenSizeIntOp::create(rewriter, loc, gradOutput, dim);
        Value weightDim =
            Torch::AtenSizeIntOp::create(rewriter, loc, weight, dim);
        Value inputVecDimMinusOne =
            Torch::AtenSubIntOp::create(rewriter, loc, inputVecDim, cstOne);
        Value gradOutDimMinusOne =
            Torch::AtenSubIntOp::create(rewriter, loc, gradOutDim, cstOne);
        Value weightDimMinusOne =
            Torch::AtenSubIntOp::create(rewriter, loc, weightDim, cstOne);
        Value twoTimesPadding =
            Torch::AtenMulIntOp::create(rewriter, loc, padding[i - 2], cstTwo);
        Value tmpA = Torch::AtenMulIntOp::create(
            rewriter, loc, weightDimMinusOne, dilation[i - 2]);
        Value tmpB = Torch::AtenMulIntOp::create(
            rewriter, loc, gradOutDimMinusOne, stride[i - 2]);
        Value outputPaddingVal = AtenAddIntOp::create(
            rewriter, loc, inputVecDimMinusOne, twoTimesPadding);
        outputPaddingVal =
            AtenSubIntOp::create(rewriter, loc, outputPaddingVal, tmpA);
        outputPaddingVal =
            AtenSubIntOp::create(rewriter, loc, outputPaddingVal, tmpB);
        outputPaddingValues.push_back(outputPaddingVal);
      }
      Value outputPaddingForGradInput = Torch::PrimListConstructOp::create(
          rewriter, loc, ListType::get(IntType::get(context)),
          outputPaddingValues);
      gradInput = Torch::AtenConvTranspose2dInputOp::create(
          rewriter, loc, op.getResultTypes()[0], gradOutput, weight, cstNone,
          op.getStride(), op.getPadding(), outputPaddingForGradInput,
          op.getGroups(), op.getDilation());
    }

    Value gradWeight = cstNone;
    if (outMask[1]) {
      // Computing Grad Weight.
      Type transposedType;
      if (failed(getTransposedType(cast<BaseTensorType>(input.getType()), 0, 1,
                                   transposedType)))
        return failure();
      Value inputTransposed = Torch::AtenTransposeIntOp::create(
          rewriter, loc, transposedType, input, cstZero, cstOne);

      // For the cases where the stride is non-unit, we compute the `GradWeight`
      // through this implementation.
      if (!llvm::all_of(strideInt,
                        [](int64_t stride) { return stride == 1; })) {
        SmallVector<Value, 4> gradOutputSize;
        for (unsigned i = 0; i < gradRank; i++) {
          gradOutputSize.push_back(Torch::AtenSizeIntOp::create(
              rewriter, loc, gradOutput,
              Torch::ConstantIntOp::create(rewriter, loc,
                                           rewriter.getI64IntegerAttr(i))));
        }

        Value gradOutputViewDimZero = Torch::AtenMulIntOp::create(
            rewriter, loc, gradOutputSize[0], gradOutputSize[1]);
        Value gradOutputViewShapeList = Torch::PrimListConstructOp::create(
            rewriter, loc,
            Torch::ListType::get(Torch::IntType::get(op.getContext())),
            ValueRange{gradOutputViewDimZero, cstOne, gradOutputSize[2],
                       gradOutputSize[3]});

        BaseTensorType gradOutputTy =
            cast<BaseTensorType>(gradOutput.getType());
        if (!gradOutputTy.hasSizes())
          return failure();
        SmallVector<int64_t> gradOutputSizesInt(gradOutputTy.getSizes());
        SmallVector<int64_t> gradOutputViewSizesInt(gradOutputSizesInt);
        if (gradOutputViewSizesInt[0] != kUnknownSize &&
            gradOutputViewSizesInt[1] != kUnknownSize)
          gradOutputViewSizesInt[0] *= gradOutputViewSizesInt[1];
        else
          gradOutputViewSizesInt[0] = kUnknownSize;
        gradOutputViewSizesInt[1] = 1;
        BaseTensorType gradOutputTypeForView =
            cast<BaseTensorType>(gradOutputTy.getWithSizesAndDtype(
                llvm::ArrayRef(gradOutputViewSizesInt),
                gradOutputTy.getOptionalDtype()));
        Value gradOutputView =
            Torch::AtenViewOp::create(rewriter, loc, gradOutputTypeForView,
                                      gradOutput, gradOutputViewShapeList);

        BaseTensorType inputTransposedTy =
            cast<BaseTensorType>(inputTransposed.getType());
        if (!inputTransposedTy.hasSizes())
          return failure();
        SmallVector<int64_t> inputTransposedSizesInt(
            inputTransposedTy.getSizes());
        SmallVector<int64_t> gradWeightSizesInt{inputTransposedSizesInt[0],
                                                gradOutputViewSizesInt[0]};
        for (unsigned i = 2; i < gradRank; i++) {
          if (inputTransposedSizesInt[i] != kUnknownSize &&
              gradOutputViewSizesInt[i] != kUnknownSize) {
            int64_t kernelSizeInt =
                strideInt[i - 2] * (gradOutputViewSizesInt[i] - 1) + 1;
            gradWeightSizesInt.push_back(
                ((inputTransposedSizesInt[i] + (paddingInt[i - 2] * 2) -
                  kernelSizeInt) /
                 dilationInt[i - 2]) +
                1);
          } else {
            gradWeightSizesInt.push_back(kUnknownSize);
          }
        }

        BaseTensorType gradWeightTy =
            cast<BaseTensorType>(inputTransposedTy.getWithSizesAndDtype(
                llvm::ArrayRef(gradWeightSizesInt),
                inputTransposedTy.getOptionalDtype()));

        Value numGroup = AtenSizeIntOp::create(rewriter, loc, input, cstZero);
        gradWeight = Torch::AtenConvolutionOp::create(
            rewriter, loc, gradWeightTy, inputTransposed, gradOutputView,
            cstNone,
            /*stride=*/op.getDilation(), op.getPadding(),
            /*dilation=*/op.getStride(), op.getTransposed(),
            op.getOutputPadding(), numGroup);

        BaseTensorType weightTy = cast<BaseTensorType>(weight.getType());
        if (!weightTy.hasSizes())
          return failure();
        SmallVector<int64_t> weightSizes(weightTy.getSizes());
        for (unsigned i = 0; i < gradWeightTy.getSizes().size() - 2; i++) {
          gradWeightSizesInt[i + 2] = weightSizes[i + 2];
          BaseTensorType gradWeightNarrowTy =
              cast<BaseTensorType>(gradWeightTy.getWithSizesAndDtype(
                  llvm::ArrayRef(gradWeightSizesInt),
                  gradWeightTy.getOptionalDtype()));

          Value dim = ConstantIntOp::create(rewriter, loc,
                                            rewriter.getI64IntegerAttr(i + 2));
          Value length =
              Torch::AtenSizeIntOp::create(rewriter, loc, weight, dim);
          gradWeight = Torch::AtenNarrowOp::create(
              rewriter, loc, gradWeightNarrowTy, gradWeight, dim,
              /*start=*/cstZero, length);
        }

        SmallVector<int64_t, 5> gradWeightViewShapeInt{
            inputTransposedSizesInt[0], inputTransposedSizesInt[1]};
        gradWeightViewShapeInt.push_back(gradOutputSizesInt[1]);
        gradWeightViewShapeInt.insert(
            gradWeightViewShapeInt.end(),
            {gradWeightSizesInt[2], gradWeightSizesInt[3]});

        SmallVector<Value> gradWeightViewShapeValue;
        for (unsigned i = 0; i < gradWeightViewShapeInt.size(); i++) {
          gradWeightViewShapeValue.push_back(Torch::ConstantIntOp::create(
              rewriter, loc,
              rewriter.getI64IntegerAttr(gradWeightViewShapeInt[i])));
        }

        Value gradWeightViewShapeList = Torch::PrimListConstructOp::create(
            rewriter, loc,
            Torch::ListType::get(Torch::IntType::get(op.getContext())),
            gradWeightViewShapeValue);

        BaseTensorType gradWeightTypeForView =
            cast<BaseTensorType>(gradWeightTy.getWithSizesAndDtype(
                llvm::ArrayRef(gradWeightViewShapeInt),
                gradWeightTy.getOptionalDtype()));
        gradWeight =
            Torch::AtenViewOp::create(rewriter, loc, gradWeightTypeForView,
                                      gradWeight, gradWeightViewShapeList);

        gradWeightTy = cast<BaseTensorType>(gradWeight.getType());
        SmallVector<int64_t, 5> gradWeightDimsOrder =
            computeDimsOrderForMoveDim(0, 2, gradWeightViewShapeInt.size());
        SmallVector<int64_t, 5> gradWeightMoveDimShape;
        for (unsigned i = 0; i < gradWeightDimsOrder.size(); i++) {
          gradWeightMoveDimShape.push_back(
              gradWeightViewShapeInt[gradWeightDimsOrder[i]]);
        }
        BaseTensorType gradWeightTypeForMoveDim =
            cast<BaseTensorType>(gradWeightTy.getWithSizesAndDtype(
                llvm::ArrayRef(gradWeightMoveDimShape),
                gradWeightTy.getOptionalDtype()));

        gradWeight =
            AtenMovedimIntOp::create(rewriter, loc, gradWeightTypeForMoveDim,
                                     gradWeight, /*source=*/cstZero,
                                     /*destination=*/cstTwo);

        Value gradIntList = Torch::PrimListConstructOp::create(
            rewriter, loc,
            Torch::ListType::get(Torch::IntType::get(op.getContext())),
            llvm::ArrayRef{cstZero});
        gradWeight = Torch::AtenSumDimIntListOp::create(
            rewriter, loc, op.getResultTypes()[1], /*self=*/gradWeight,
            /*dim=*/gradIntList,
            /*keepdim=*/cstFalse,
            /*dtype=*/cstNone);
      } else {
        if (failed(getTransposedType(cast<BaseTensorType>(gradOutput.getType()),
                                     0, 1, transposedType)))
          return failure();
        Value gradOutputTransposed = Torch::AtenTransposeIntOp::create(
            rewriter, loc, transposedType, gradOutput, cstZero, cstOne);
        // Convolve input with grad_output.
        if (failed(
                getTransposedType(cast<BaseTensorType>(op.getResultTypes()[1]),
                                  0, 1, transposedType)))
          return failure();
        gradWeight = Torch::AtenConvolutionOp::create(
            rewriter, loc, transposedType, inputTransposed,
            gradOutputTransposed, cstNone, op.getStride(), op.getPadding(),
            op.getDilation(), op.getTransposed(), op.getOutputPadding(),
            op.getGroups());
        gradWeight = Torch::AtenTransposeIntOp::create(
            rewriter, loc, op.getResultTypes()[1], gradWeight, cstZero, cstOne);
      }
    }

    Value gradBias = cstNone;
    if (outMask[2]) {
      // Computing Grad Bias.
      SmallVector<Value> dimIntList{cstZero};
      for (unsigned i = 2; i < gradRank; i++)
        dimIntList.push_back(Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(i)));
      Value gradIntList = Torch::PrimListConstructOp::create(
          rewriter, loc,
          Torch::ListType::get(Torch::IntType::get(op.getContext())),
          dimIntList);

      // Sum grad_output along dim 1.
      gradBias = Torch::AtenSumDimIntListOp::create(
          rewriter, loc, op.getResultTypes()[2], gradOutput, gradIntList,
          cstFalse, cstNone);
    }

    rewriter.replaceOp(op, {gradInput, gradWeight, gradBias});
    return success();
  }
};
} // namespace

/**
 * # one dim input
 * t = torch.tensor([0, 0, 1, 1, 0, 0]
 * # t_flat:[0, 0, 1, 1, 0, 0]
 * t_flat = t.flatten(0, 0)
 * nonzero_mask = t_flat != 0
 * # nonzero_mask:[0, 0, 1, 1, 0, 0]
 * nonzero_mask = nonzero_mask.long()
 * # destination_indices:[-1, -1,  0,  1,  1,  1]
 * destination_indices = torch.cumsum(nonzero_mask, 0) - 1
 * # destination_indices_clamp:[0, 0, 0, 1, 1, 1]
 * destination_indices_clamp = torch.clamp(destination_indices, min=0)
 * # iota:[0, 0, 2, 3, 0, 0]
 * iota = torch.arange(t_flat.size(0)) * nonzero_mask
 * # scatter_self:[0, 0, 0, 0, 0, 0]
 * scatter_self = torch.zeros_like(t_flat, dtype=torch.int64)
 * # compacted:[2, 3, 0, 0, 0, 0]
 * compacted = torch.scatter_add(
 *     scatter_self, dim=0, index=destination_indices_clamp, src=iota
 * )
 * # result_flat:[2, 3]
 * result_flat = compacted[: torch.sum(nonzero_mask)]
 *
 * # multi dim support
 * original_shape = t.shape
 * # input_shape_tensor:[6]
 * input_shape_tensor = torch.tensor(original_shape)
 * strides = torch.cumprod(torch.flip(input_shape_tensor, [0]), 0).flip(0)
 *
 * one = torch.tensor([1])
 * if(t.dim() > 1):
 *    slicedStrides = strides[1:-1]
 *    strides = torch.cat([slicedStrides, one])
 * else:
 *    strides = one
 * # a: tensor([[2], [3]]) torch.Size([2, 1])
 * a = result_flat.unsqueeze(1)  # tensor([[2], [3]]) torch.Size([2, 1])
 * # b: tensor([[1]])  torch.Size([1, 1])
 * b = strides.unsqueeze(0)
 * # c: tensor([[2], [3]])  torch.Size([2, 1])
 * c = a // b
 * # result: tensor([[2], [3]]) torch.Size([2, 1])
 * result = c % input_shape_tensor
 */
class DecomposeAtenNonzeroOp : public OpRewritePattern<AtenNonzeroOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNonzeroOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resultType = cast<BaseTensorType>(op.getType());
    auto intType = resultType.getDtype();
    Value intTypeValue = getDtypeIntValueForType(rewriter, loc, intType);
    auto constantZero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    auto constantOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    std::function<Value(Value)> makeOneElementList = [&](Value element) {
      auto listType = Torch::ListType::get(element.getType());
      return PrimListConstructOp::create(rewriter, loc, listType,
                                         ArrayRef<Value>{element});
    };

    Value input = op.getSelf();
    auto inputType = dyn_cast<BaseTensorType>(input.getType());
    int64_t inputRank = inputType.getSizes().size();

    // t_flat = t.flatten() # torch.flatten(t, 0, 0)
    int64_t flattenedSize = 1;
    if (inputType.hasSizes()) {
      for (auto size : inputType.getSizes()) {
        // Any dynamic input dimension makes the flattened size dynamic.
        if (size == kUnknownSize) {
          flattenedSize = kUnknownSize;
          break;
        }
        flattenedSize *= size;
      }
    } else {
      flattenedSize = kUnknownSize;
    }

    auto flattenedInputShape = SmallVector<int64_t>{flattenedSize};
    auto flattenedInputType = rewriter.getType<Torch::ValueTensorType>(
        flattenedInputShape, inputType.getOptionalDtype());

    // %1 = torch.aten.flatten.using_ints %arg0, %int0, %int0_0 :
    auto inputDimsEnd = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(inputRank - 1));
    Value flattenedInput = AtenFlattenUsingIntsOp::create(
        rewriter, loc, flattenedInputType, input,
        constantZero /*inputDimsStart*/, inputDimsEnd /*inputDimsEnd*/);

    // nonzero_mask = (t_flat != 0)
    auto boolMaskType = inputType.getWithSizesAndDtype(
        flattenedInputType.getOptionalSizes(), rewriter.getI1Type());
    Value boolMask = AtenNeScalarOp::create(rewriter, loc, boolMaskType,
                                            flattenedInput, constantZero);

    // nonzero_mask = nonzero_mask.int()
    Value falseCst = ConstantBoolOp::create(rewriter, loc, false);
    Value noneCst = ConstantNoneOp::create(rewriter, loc);
    auto intMaskType = flattenedInputType.getWithSizesAndDtype(
        flattenedInputType.getOptionalSizes(), intType);
    Value intMask =
        AtenToDtypeOp::create(rewriter, loc, intMaskType, boolMask,
                              intTypeValue, falseCst, falseCst, noneCst);

    // destination_indices = torch.cumsum(nonzero_mask, 0) - 1
    Value cumulativeSum = AtenCumsumOp::create(rewriter, loc, intMaskType,
                                               intMask, constantZero, noneCst);
    Value subtracted =
        AtenSubScalarOp::create(rewriter, loc, intMaskType, cumulativeSum,
                                constantOne, /*alpha=*/constantOne);

    // destination_indices = torch.clamp(destination_indices, min=0)
    Value indices = AtenClampMinOp::create(rewriter, loc, intMaskType,
                                           subtracted, constantZero);

    // iota = torch.arange(len(t_flat)) * nonzero_mask
    Value end = AtenSizeIntOp::create(rewriter, loc, flattenedInput,
                                      /*dim=*/constantZero);
    Value rangeTensor = AtenArangeStartStepOp::create(
        rewriter, loc, intMaskType, /*start*/ constantZero, /*end*/ end,
        /*step*/ constantOne, noneCst, noneCst, noneCst, noneCst);
    Value multiplied = AtenMulTensorOp::create(rewriter, loc, intMaskType,
                                               rangeTensor, intMask);

    // scatter_self = torch.zeros_like(t, dtype=torch.int64)
    // AtenFullLike doesn't support index type so we have to use int.
    Value zerosTensor = AtenZerosLikeOp::create(
        rewriter, loc, intMaskType, flattenedInput, intTypeValue, noneCst,
        noneCst, noneCst, noneCst);

    // compacted = torch.scatter_add(
    //  scatter_self, dim=0, index=destination_indices_clamp, src=iota)
    Value scatteredTensor = AtenScatterAddOp::create(
        rewriter, loc, intMaskType, /*self*/ zerosTensor, /*dim=*/constantZero,
        /*index=*/indices, /*src=*/multiplied);

    // result_flat = compacted[:torch.sum(nonzero_mask)]
    auto scalarType = ValueTensorType::get(rewriter.getContext(),
                                           ArrayRef<int64_t>{}, intType);
    Value sumMask =
        AtenSumOp::create(rewriter, loc, scalarType, intMask, noneCst);
    Value numNonzero = AtenIntTensorOp::create(rewriter, loc, sumMask);

    auto slicedResultType = Torch::ValueTensorType::get(
        rewriter.getContext(), SmallVector<int64_t>{kUnknownSize}, intType);
    Value slicedResult =
        AtenSliceTensorOp::create(rewriter, loc, slicedResultType,
                                  /*self=*/scatteredTensor,
                                  /*dim=*/constantZero,
                                  /*start=*/noneCst,
                                  /*end=*/numNonzero,
                                  /*step=*/constantOne);

    // Convert flattened indices back to multi-dimensional indices using the
    // input shape queried at runtime.
    auto shapeType = Torch::ValueTensorType::get(
        rewriter.getContext(), SmallVector<int64_t>{inputRank}, intType);
    SmallVector<Value> shapeValues;
    for (int i = 0; i < inputRank; i++) {
      auto constantI =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(i));
      Value shape = AtenSizeIntOp::create(rewriter, loc, input,
                                          /*dim=*/constantI);
      shapeValues.push_back(shape);
    }
    Value shapeTensorList = Torch::PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(shapeValues[0].getType()),
        shapeValues);
    Value inputShapeTensor = Torch::AtenTensorOp::create(
        rewriter, loc, shapeType, shapeTensorList, noneCst, noneCst, falseCst);

    // strides = torch.cumprod(torch.flip(input_shape_tensor,[0]),0).flip(0)
    Value flippedShape =
        AtenFlipOp::create(rewriter, loc, shapeType, inputShapeTensor,
                           makeOneElementList(constantZero));
    Value cumulativeProduct = AtenCumprodOp::create(
        rewriter, loc, shapeType, flippedShape, constantZero, noneCst);
    Value flippedCumulativeProduct =
        AtenFlipOp::create(rewriter, loc, shapeType, cumulativeProduct,
                           makeOneElementList(constantZero));

    // strides = torch.cat([strides[1:-1], torch.tensor([1])])
    auto oneTensorType = ValueTensorType::get(rewriter.getContext(),
                                              SmallVector<int64_t>{1}, intType);
    Value oneTensor =
        AtenScalarTensorOp::create(rewriter, loc, oneTensorType, constantOne,
                                   intTypeValue, noneCst, noneCst, noneCst);

    Value strides;
    if (inputRank > 1) {
      // strides[1:-1]
      auto slicedStrideType = Torch::ValueTensorType::get(
          rewriter.getContext(), SmallVector<int64_t>{inputRank - 1}, // sizes
          intType);
      Value strideSliceEnd = ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(inputRank));
      Value slicedStrides = AtenSliceTensorOp::create(
          rewriter, loc, slicedStrideType, /*self*/ flippedCumulativeProduct,
          /*dim*/ constantZero,
          /*start=*/constantOne, /*end=*/strideSliceEnd, /*step=*/constantOne);
      // torch.cat
      auto tensorListElementType = Torch::ValueTensorType::get(
          rewriter.getContext(), SmallVector<int64_t>{kUnknownSize}, intType);
      Value tensorList = Torch::PrimListConstructOp::create(
          rewriter, loc, Torch::ListType::get(tensorListElementType),
          SmallVector<Value>{slicedStrides, oneTensor});
      strides = Torch::AtenCatOp::create(rewriter, loc, shapeType, tensorList,
                                         constantZero);
    } else {
      // strides[1:-1] is empty
      strides = oneTensor;
    }

    // multi_indices = (result_flat.unsqueeze(1) // strides.unsqueeze(0)) %
    // input_shape_tensor
    auto unsqueezedResultType = ValueTensorType::get(
        rewriter.getContext(), SmallVector<int64_t>{kUnknownSize, 1}, intType);
    Value unsqueezedResult = AtenUnsqueezeOp::create(
        rewriter, loc, unsqueezedResultType, slicedResult, constantOne);

    auto unsqueezedStridesType = ValueTensorType::get(
        rewriter.getContext(), SmallVector<int64_t>{1, inputRank}, intType);
    Value unsqueezedStrides = AtenUnsqueezeOp::create(
        rewriter, loc, unsqueezedStridesType, strides, constantZero);

    auto dividedBroadcastType = ValueTensorType::get(
        rewriter.getContext(), SmallVector<int64_t>{kUnknownSize, inputRank},
        intType);
    Value divided =
        AtenFloorDivideOp::create(rewriter, loc, dividedBroadcastType,
                                  unsqueezedResult, unsqueezedStrides);

    Value modded = AtenRemainderTensorOp::create(rewriter, loc, resultType,
                                                 divided, inputShapeTensor);

    rewriter.replaceOp(op, modded);
    return success();
  }
};

// Decompose aten.addmm into aten.mm and aten.add.Tensor op.
namespace {
class DecomposeAtenAddmmOp : public OpRewritePattern<AtenAddmmOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenAddmmOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Value mat1 = op.getMat1();
    Value mat2 = op.getMat2();
    std::optional<unsigned> mat1Rank = getTensorRank(mat1);
    std::optional<unsigned> mat2Rank = getTensorRank(mat2);

    // The operands `mat1`, `mat2` to aten.addmm must be of rank 2.
    if (!mat1Rank || !mat2Rank || *mat1Rank != 2 || *mat2Rank != 2) {
      return rewriter.notifyMatchFailure(
          op, "expected mat1, mat2 operands to aten.addmm to be rank 2");
    }

    // TODO: Handle integer type operands.
    auto inputType = cast<BaseTensorType>(input.getType());
    if (!inputType.hasDtype() || !isa<mlir::FloatType>(inputType.getDtype())) {
      return rewriter.notifyMatchFailure(
          op, "unimplemented: non-floating point dtype");
    }

    // matrix multiplication: matmul = mat1 @ mat2
    Value matmul = AtenMmOp::create(rewriter, loc, op.getType(), mat1, mat2);
    // scaledInput = self * beta
    Value scaledInput = AtenMulScalarOp::create(rewriter, loc, input.getType(),
                                                input, op.getBeta());
    // result = scaledInput + alpha * matmul
    rewriter.replaceOpWithNewOp<AtenAddTensorOp>(op, op.getType(), scaledInput,
                                                 matmul, op.getAlpha());
    return success();
  }
};
} // namespace

// Decompose aten.mean into: sum(x)/div(numTensorElements).
namespace {
class DecomposeAtenMeanOp : public OpRewritePattern<AtenMeanOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenMeanOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Value output = op.getResult();
    BaseTensorType outputTensorType = cast<BaseTensorType>(output.getType());
    Value sum = AtenSumOp::create(rewriter, loc, outputTensorType, input,
                                  op.getDtype());
    Value numTensorElements = AtenNumelOp::create(rewriter, loc, input);
    rewriter.replaceOpWithNewOp<AtenDivScalarOp>(op, outputTensorType, sum,
                                                 numTensorElements);
    return success();
  }
};
} // namespace

// productDimSize = product(size(dim) for dim in dims)
// aten.mean(x, dims) = aten.sum(x, dims) / productDimSize.
namespace {
class DecomposeAtenMeanDimOp : public OpRewritePattern<AtenMeanDimOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenMeanDimOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    std::optional<unsigned> maybeInputRank = getTensorRank(input);
    if (!maybeInputRank) {
      return rewriter.notifyMatchFailure(op, "expected input to have a rank");
    }
    unsigned inputRank = *maybeInputRank;

    Value dimList = op.getDim();
    Value keepDim = op.getKeepdim();
    Value dtype = op.getDtype();
    Type outputType = op.getType();
    MLIRContext *context = op.getContext();

    BaseTensorType inputType = cast<BaseTensorType>(input.getType());
    if (!inputType.hasDtype() || !isa<mlir::FloatType>(inputType.getDtype()) ||
        !isNoneOrFloatDtype(context, dtype)) {
      return rewriter.notifyMatchFailure(
          op, "only floating-point type is supported");
    }

    SmallVector<Value> dimListElements;
    if (!getListConstructElements(dimList, dimListElements) &&
        !isa<Torch::NoneType>(dimList.getType())) {
      return rewriter.notifyMatchFailure(
          op, "expected `dim` to be `None` or constructed from list construct");
    }

    // Compute sum along dimensions specified in `dimList`.
    Value sumAlongDims = AtenSumDimIntListOp::create(
        rewriter, loc, outputType, input, dimList, keepDim, dtype);

    // `productDimSize` is product of sizes of dimensions to be reduced.
    Value productDimSize;
    // Case: Reduce along all dims.
    if (dimListElements.empty() && inputRank != 0) {
      productDimSize = AtenNumelOp::create(rewriter, loc, input);
    } else {
      productDimSize = Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(1));
      if (inputRank > 0) {
        for (Value dim : dimListElements) {
          Value dimSize = AtenSizeIntOp::create(rewriter, loc, input, dim);
          productDimSize =
              AtenMulIntOp::create(rewriter, loc, productDimSize, dimSize);
        }
      }
    }
    rewriter.replaceOpWithNewOp<AtenDivScalarOp>(op, outputType, sumAlongDims,
                                                 productDimSize);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenStftCenterOp : public OpRewritePattern<AtenStftCenterOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenStftCenterOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();

    Value self = op.getSelf();
    BaseTensorType selfType = cast<BaseTensorType>(self.getType());
    if (!selfType.hasDtype() || !selfType.hasSizes()) {
      return rewriter.notifyMatchFailure(op,
                                         "self should have dtype and sizes");
    }

    BaseTensorType resultType = cast<BaseTensorType>(op.getType());
    if (!resultType.hasDtype() || !resultType.hasSizes()) {
      return rewriter.notifyMatchFailure(
          op, "op result should have dtype and sizes");
    }
    ArrayRef<int64_t> resultSizes(resultType.getSizes());

    Value n_fft = op.getNFft();
    int64_t n_fftInt;
    // TODO: add support for non-constant n_fft
    if (!matchPattern(n_fft, m_TorchConstantInt(&n_fftInt)))
      return rewriter.notifyMatchFailure(op, "Unsupported: non-constant n_fft");

    Value hopLength = op.getHopLength();
    if (isa<Torch::NoneType>(hopLength.getType())) {
      hopLength = AtenFloordivIntOp::create(
          rewriter, loc, n_fft, ConstantIntOp::create(rewriter, loc, 4));
    }

    int64_t winLengthInt;
    // TODO: add support for non-constant win_length
    if (isa<Torch::NoneType>(op.getWinLength().getType())) {
      winLengthInt = n_fftInt;
    } else if (!matchPattern(op.getWinLength(),
                             m_TorchConstantInt(&winLengthInt)))
      return rewriter.notifyMatchFailure(
          op, "Unsupported: non-constant win_length");

    Value center = op.getCenter();
    bool centerBool;
    // TODO: add support for non-constant center and center=True
    if (!matchPattern(center, m_TorchConstantBool(&centerBool)))
      return rewriter.notifyMatchFailure(op,
                                         "Unsupported: non-constant center");
    if (centerBool)
      return rewriter.notifyMatchFailure(op, "Unsupported: center=True");

    Value normalized = op.getNormalized();
    bool normalizedBool;
    // TODO: add support for non-constant normalized and normalized=True
    if (!matchPattern(normalized, m_TorchConstantBool(&normalizedBool)))
      return rewriter.notifyMatchFailure(
          op, "Unsupported: non-constant normalized");
    if (normalizedBool)
      return rewriter.notifyMatchFailure(op, "Unsupported: normalized=True");

    bool onesidedBool;
    // Default: True for real input and window, False otherwise.
    // TODO: add support for non-constant onesided
    if (isa<Torch::NoneType>(op.getOnesided().getType())) {
      Type dtype = selfType.getDtype();
      onesidedBool = !isa<mlir::ComplexType>(dtype);
    } else if (!matchPattern(op.getOnesided(),
                             m_TorchConstantBool(&onesidedBool)))
      return rewriter.notifyMatchFailure(op,
                                         "Unsupported: non-constant onesided");

    Value returnComplex = op.getReturnComplex();
    bool returnComplexBool;
    // TODO: add support for non-constant return_complex and return_complex=True
    if (!matchPattern(returnComplex, m_TorchConstantBool(&returnComplexBool)))
      return rewriter.notifyMatchFailure(
          op, "Unsupported: non-constant return_complex");
    if (!returnComplex)
      return rewriter.notifyMatchFailure(op,
                                         "Unsupported: return_complex=False");

    Value window = op.getWindow();
    ValueTensorType windowTensorType;
    Type windowDType;
    const bool hasWindow = !isa<Torch::NoneType>(window.getType());

    if (hasWindow) {
      windowTensorType = cast<ValueTensorType>(window.getType());
      windowDType = windowTensorType.getOptionalDtype();
      if (!windowTensorType.hasDtype() || !windowTensorType.hasSizes()) {
        return rewriter.notifyMatchFailure(
            op, "window should have dtype and sizes");
      }
      if (windowTensorType.getSizes().size() != 1) {
        return op.emitError("window should be 1D");
      }
      if (windowTensorType.getSizes().back() == kUnknownSize) {
        Value actualWinLen = getTensorDimSize(rewriter, window, 0);
        Value winSizeEq = AtenEqIntOp::create(
            rewriter, loc, actualWinLen,
            ConstantIntOp::create(rewriter, loc,
                                  rewriter.getI64IntegerAttr(winLengthInt)));
        RuntimeAssertOp::create(
            rewriter, loc, winSizeEq,
            rewriter.getStringAttr(
                "window size should be equal to win_length"));
      } else if (windowTensorType.getSizes().back() != winLengthInt) {
        return op.emitError("window size should be equal to win_length");
      }
    }

    Value cstZero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value cstMinusOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(-1));
    Value cstOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value cstNone = ConstantNoneOp::create(rewriter, loc);
    Value cstStrConstant = ConstantStrOp::create(rewriter, loc, "constant");
    Value cstZeroFloat =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0f));

    Value signalLen = AtenSizeIntOp::create(rewriter, loc, self, cstMinusOne);
    Value nFrames = AtenAddIntOp::create(
        rewriter, loc, cstOne,
        AtenFloordivIntOp::create(
            rewriter, loc,
            AtenSubIntOp::create(rewriter, loc, signalLen, n_fft), hopLength));
    if (hasWindow && winLengthInt < n_fftInt) {
      int64_t totalPad = n_fftInt - winLengthInt;
      int64_t leftPad = totalPad / 2;
      int64_t rightPad = totalPad - leftPad;
      Value p1d = PrimListConstructOp::create(
          rewriter, loc, ListType::get(IntType::get(rewriter.getContext())),
          ValueRange{ConstantIntOp::create(rewriter, loc,
                                           rewriter.getI64IntegerAttr(leftPad)),
                     ConstantIntOp::create(
                         rewriter, loc, rewriter.getI64IntegerAttr(rightPad))});
      Type windowOutType = selfType.getWithSizesAndDtype(
          SmallVector<int64_t>({n_fftInt}), windowDType);
      Value constantValue;
      if (isa<mlir::IntegerType>(windowDType))
        constantValue = cstZero;
      else if (isa<mlir::FloatType>(windowDType))
        constantValue = cstZeroFloat;
      window = AtenPadOp::create(rewriter, loc, windowOutType, window, p1d,
                                 cstStrConstant, constantValue);
    }

    if (hasWindow && selfType.getSizes().size() == 2) {
      SmallVector<int64_t> newWindowSizes = {1, n_fftInt};
      Type windowReshapeTensorType = windowTensorType.getWithSizesAndDtype(
          newWindowSizes, windowTensorType.getOptionalDtype());
      Value newWindowShape = toIntListConstruct(rewriter, loc, newWindowSizes);
      window = AtenReshapeOp::create(rewriter, loc, windowReshapeTensorType,
                                     window, newWindowShape);
    }

    Value nFreqs = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(n_fftInt / 2 + 1));
    SmallVector<Value> sizesValues =
        selfType.getSizes().size() == 2
            ? SmallVector<Value>(
                  {/*batch_size = */ getTensorDimSize(rewriter, self, 0),
                   nFreqs, nFrames})
            : SmallVector<Value>({nFreqs, nFrames});
    Value outputSizesList = Torch::PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(IntType::get(rewriter.getContext())), sizesValues);
    Value resultDtype =
        getDtypeIntValueForType(rewriter, loc, resultType.getDtype());
    Value initFreqTensor = AtenEmptyMemoryFormatOp::create(
        rewriter, loc, resultType, outputSizesList, resultDtype, cstNone,
        cstNone, cstNone, cstNone);
    Value axisSignal = cstMinusOne;
    Value axisFrames = cstMinusOne;
    Value loopCondTrue = ConstantBoolOp::create(rewriter, loc, true);
    auto frameLoop =
        PrimLoopOp::create(rewriter, loc, TypeRange({resultType}), nFrames,
                           loopCondTrue, ValueRange({initFreqTensor}));
    {
      PatternRewriter::InsertionGuard guard(rewriter);
      Type loopIndexType = rewriter.getType<IntType>();
      Block *countLoopBody = rewriter.createBlock(
          &frameLoop.getRegion(), frameLoop.getRegion().begin(),
          TypeRange({loopIndexType, resultType}), {loc, loc});
      Value frame = countLoopBody->getArgument(0);
      Value freqTensor = countLoopBody->getArgument(1);
      Value begin = AtenMulIntOp::create(rewriter, loc, frame, hopLength);
      Value end = AtenAddIntOp::create(rewriter, loc, begin, n_fft);
      Value narrowLen = AtenSubIntOp::create(
          rewriter, loc, PrimMinIntOp::create(rewriter, loc, end, signalLen),
          begin);
      Value missing = AtenSubIntOp::create(rewriter, loc, n_fft, narrowLen);
      SmallVector<int64_t> slicedSizes(selfType.getSizes());
      slicedSizes.back() = kUnknownSize;
      Type slicedTensorType = selfType.getWithSizesAndDtype(
          slicedSizes, selfType.getOptionalDtype());
      Value sliced = AtenNarrowOp::create(rewriter, loc, slicedTensorType, self,
                                          axisSignal, begin, narrowLen);
      Value padList = PrimListConstructOp::create(
          rewriter, loc, ListType::get(IntType::get(rewriter.getContext())),
          ValueRange{cstZero, missing});
      SmallVector<int64_t> paddedSlicedSizes(selfType.getSizes());
      paddedSlicedSizes.back() = n_fftInt;
      Type paddedSlicedTensorType = selfType.getWithSizesAndDtype(
          paddedSlicedSizes, selfType.getOptionalDtype());
      Value paddedSliced = TensorStaticInfoCastOp::create(
          rewriter, loc, paddedSlicedTensorType,
          AtenPadOp::create(rewriter, loc, slicedTensorType, sliced, padList,
                            cstStrConstant, cstZeroFloat));
      Value weighted =
          hasWindow
              ? AtenMulTensorOp::create(rewriter, loc, paddedSlicedTensorType,
                                        paddedSliced, window)
              : paddedSliced;
      int64_t freqsDimSize = returnComplexBool
                                 ? resultSizes[resultSizes.size() - 2]
                                 : resultSizes[resultSizes.size() - 3];
      SmallVector<int64_t> fftSizes(selfType.getSizes());
      fftSizes.back() = freqsDimSize;
      Type fftType = resultType.getWithSizesAndDtype(
          fftSizes, resultType.getOptionalDtype());
      Value freqSliceSq;
      if (onesidedBool) {
        freqSliceSq = AtenFftRfftOp::create(rewriter, loc, fftType, weighted,
                                            cstNone, axisSignal, cstNone);
      } else {
        freqSliceSq = AtenFftFftOp::create(rewriter, loc, fftType, weighted,
                                           cstNone, axisSignal, cstNone);
      }
      SmallVector<int64_t> freqSliceSizes(fftSizes);
      freqSliceSizes.push_back(1);
      Type freqSliceType = resultType.getWithSizesAndDtype(
          freqSliceSizes, resultType.getOptionalDtype());
      Value freqSlice = AtenUnsqueezeOp::create(rewriter, loc, freqSliceType,
                                                freqSliceSq, axisFrames);
      Value newFreqTensor = AtenSliceScatterOp::create(
          rewriter, loc, resultType, freqTensor, freqSlice, /*dim=*/axisFrames,
          /*start=*/frame, /*end=*/cstNone, /*step=*/cstOne);
      PrimLoopConditionOp::create(rewriter, loc, loopCondTrue,
                                  ValueRange({newFreqTensor}));
    }
    rewriter.replaceOp(op, frameLoop.getResults());

    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenSquareOp : public OpRewritePattern<AtenSquareOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSquareOp op,
                                PatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    rewriter.replaceOpWithNewOp<AtenMulTensorOp>(op, op.getType(), self, self);
    return success();
  }
};
} // namespace

// Silu(x) = sigmoid(x) * x
namespace {
class DecomposeAtenSiluOp : public OpRewritePattern<AtenSiluOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSiluOp op,
                                PatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    Value sigmoid =
        AtenSigmoidOp::create(rewriter, op.getLoc(), op.getType(), self);
    rewriter.replaceOpWithNewOp<AtenMulTensorOp>(op, op.getType(), sigmoid,
                                                 self);
    return success();
  }
};
} // namespace

// pDash = 1.0 - p
// boolMask = aten.rand_like(input) < pDash
// dropout(input, p, train=True) = (boolMask * input) / pDash
// dropout(input, p, train=False) = input
namespace {
class DecomposeAtenDropoutOp : public OpRewritePattern<AtenDropoutOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenDropoutOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getInput();
    Value prob = op.getP();
    bool train = false;
    if (!matchPattern(op.getTrain(), m_TorchConstantBool(&train)))
      return rewriter.notifyMatchFailure(op,
                                         "train must be a boolean constant");
    if (!train) {
      rewriter.replaceOp(op, input);
      return success();
    }
    BaseTensorType inputType = cast<BaseTensorType>(input.getType());
    if (!inputType.hasDtype() || !isa<mlir::FloatType>(inputType.getDtype()))
      return rewriter.notifyMatchFailure(
          op, "only support floating type input for training mode");
    Value noneVal = ConstantNoneOp::create(rewriter, loc);
    Value floatOne =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
    Value oneMinusP = AtenSubFloatOp::create(rewriter, loc, floatOne, prob);
    Value boolMask = ValsemVariantAtenBernoulliFloatOp::create(
        rewriter, loc, inputType, input, oneMinusP, /*generator=*/noneVal);
    Value maskedInput =
        AtenMulTensorOp::create(rewriter, loc, inputType, boolMask, input);
    rewriter.replaceOpWithNewOp<AtenDivScalarOp>(op, op.getType(), maskedInput,
                                                 oneMinusP);
    return success();
  }
};

class DeomposeAtenNativeDropoutOp
    : public OpRewritePattern<AtenNativeDropoutOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNativeDropoutOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *context = op->getContext();
    Value input = op.getInput();
    Value prob = op.getP();
    bool train = false;
    if (!isa<Torch::NoneType>(op.getTrain().getType())) {
      if (!matchPattern(op.getTrain(), m_TorchConstantBool(&train))) {
        return rewriter.notifyMatchFailure(
            op, "train must be a boolean constant or none");
      }
    }
    Value noneVal = ConstantNoneOp::create(rewriter, loc);
    if (!train) {
      Value i1Type =
          getDtypeIntValueForType(rewriter, loc, IntegerType::get(context, 1));
      Value inputSize = AtenSizeOp::create(
          rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
          input);
      Value trueValue = ConstantIntOp::create(rewriter, loc, 1);
      Value trueMask = AtenFullOp::create(
          rewriter, loc, op->getResultTypes()[1], inputSize, trueValue, i1Type,
          /*layout=*/noneVal, /*device=*/noneVal, /*pin_memory=*/noneVal);
      rewriter.replaceOp(op, ArrayRef<Value>{input, trueMask});
      return success();
    }
    BaseTensorType inputType = cast<BaseTensorType>(input.getType());
    if (!inputType.hasDtype() || !isa<mlir::FloatType>(inputType.getDtype())) {
      return rewriter.notifyMatchFailure(
          op, "only support floating type input for training mode");
    }
    Value floatOne =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
    Value oneMinusP = AtenSubFloatOp::create(rewriter, loc, floatOne, prob);
    Value boolMask = ValsemVariantAtenBernoulliFloatOp::create(
        rewriter, loc, inputType, input, oneMinusP, /*generator=*/noneVal);
    Value maskedInput =
        AtenMulTensorOp::create(rewriter, loc, inputType, boolMask, input);
    Value output = AtenDivScalarOp::create(
        rewriter, loc, op->getResultTypes()[0], maskedInput, oneMinusP);
    rewriter.replaceOp(
        op, ArrayRef<Value>{
                output, convertTensorToDtype(rewriter, loc, boolMask,
                                             IntegerType::get(context, 1))});
    return success();
  }
};
} // namespace

// Decompose aten.var into: aten.var.dim op.
namespace {
class DecomposeAtenVarOp : public OpRewritePattern<AtenVarOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenVarOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    std::optional<unsigned> maybeInputRank = getTensorRank(self);
    if (!maybeInputRank) {
      return rewriter.notifyMatchFailure(op, "expected input to have a rank");
    }
    unsigned inputRank = *maybeInputRank;
    BaseTensorType rank0FloatTensorTy = cast<BaseTensorType>(op.getType());
    if (!rank0FloatTensorTy.hasSizes() ||
        rank0FloatTensorTy.getSizes().size() != 0) {
      return rewriter.notifyMatchFailure(
          op, "expected aten.var to have a rank 0 tensor type");
    }

    SmallVector<Value> dims;
    for (unsigned i = 0; i < inputRank; i++)
      dims.push_back(Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(i)));
    Value dimList = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op.getContext())), dims);

    Value cstFalse =
        Torch::ConstantBoolOp::create(rewriter, op.getLoc(), false);
    rewriter.replaceOpWithNewOp<AtenVarDimOp>(op, rank0FloatTensorTy, self,
                                              dimList, op.getUnbiased(),
                                              /*keepdim=*/cstFalse);
    return success();
  }
};
} // namespace

// Decompose aten.std to sqrt(var(x))
namespace {
class DecomposeAtenStdOp : public OpRewritePattern<AtenStdOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenStdOp op,
                                PatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    BaseTensorType inputTensorTy = cast<BaseTensorType>(self.getType());
    if (!inputTensorTy.hasDtype() ||
        !isa<mlir::FloatType>(inputTensorTy.getDtype())) {
      return rewriter.notifyMatchFailure(op,
                                         "Only aten.std support floating type");
    }
    Value var = AtenVarOp::create(rewriter, op->getLoc(), op.getType(),
                                  op.getSelf(), op.getUnbiased());
    rewriter.replaceOpWithNewOp<AtenSqrtOp>(op, op.getType(), var);
    return success();
  }
};
} // namespace

// Softplus(x, beta, threshold) =
//   x * beta > threshold ? x : log(1 + exp(x * beta)) / beta
namespace {
class DecomposeAtenSoftplusOp : public OpRewritePattern<AtenSoftplusOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSoftplusOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    BaseTensorType inputType = cast<BaseTensorType>(input.getType());

    Value inputTimesBeta =
        AtenMulScalarOp::create(rewriter, loc, inputType, input, op.getBeta());

    // out = log1p(exp(z)) / beta, with z = input * beta, computed in the
    // numerically stable form (max(z, 0) + log1p(exp(-|z|))) / beta. Only ever
    // exponentiating -|z| <= 0 keeps exp in (0, 1], so the arm stays finite for
    // all inputs.
    Value absZ = AtenAbsOp::create(rewriter, loc, inputType, inputTimesBeta);
    Value negAbsZ = AtenNegOp::create(rewriter, loc, inputType, absZ);
    Value expNegAbsZ = AtenExpOp::create(rewriter, loc, inputType, negAbsZ);
    Value log1p = AtenLog1pOp::create(rewriter, loc, inputType, expNegAbsZ);
    Value reluZ = AtenReluOp::create(rewriter, loc, inputType, inputTimesBeta);
    Value one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value stableSum = AtenAddTensorOp::create(rewriter, loc, inputType, reluZ,
                                              log1p, /*alpha=*/one);
    Value out = AtenDivScalarOp::create(rewriter, loc, inputType, stableSum,
                                        op.getBeta());

    // Select where x * beta > threshold. The threshold arm returns x directly
    // (matching eager); the stable arm above is finite for all inputs.
    auto boolResType = inputType.getWithSizesAndDtype(inputType.getSizes(),
                                                      rewriter.getI1Type());
    Value condition = AtenGtScalarOp::create(rewriter, loc, boolResType,
                                             inputTimesBeta, op.getThreshold());

    rewriter.replaceOpWithNewOp<AtenWhereSelfOp>(op, op.getType(), condition,
                                                 input, out);
    return success();
  }
};
} // namespace

// Decompose aten.std.dim to sqrt(var.dim(x))
namespace {
class DecomposeAtenStdDimOp : public OpRewritePattern<AtenStdDimOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenStdDimOp op,
                                PatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    BaseTensorType inputTensorType = cast<BaseTensorType>(self.getType());
    if (!inputTensorType.hasDtype() ||
        !isa<mlir::FloatType>(inputTensorType.getDtype())) {
      return rewriter.notifyMatchFailure(
          op, "aten.std.dim expects input tensor of floating-point type");
    }

    Value varDim =
        AtenVarDimOp::create(rewriter, op->getLoc(), op.getType(), self,
                             op.getDim(), op.getUnbiased(), op.getKeepdim());
    rewriter.replaceOpWithNewOp<AtenSqrtOp>(op, op.getType(), varDim);
    return success();
  }
};
} // namespace

// Decompose aten.rot90
// github:
// https://github.com/pytorch/pytorch/blob/207564bab1c4fe42750931765734ee604032fb69/torch/_refs/__init__.py#L3830
namespace {
class DecomposeAtenRot90Op : public OpRewritePattern<AtenRot90Op> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRot90Op op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();

    // Convert dims from Value to SmallVector.
    SmallVector<Value> dims;
    if (!getListConstructElements(op.getDims(), dims))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: dims not list of Scalar");

    // Convert k from Value to int
    int64_t k;
    if (!matchPattern(op.getK(), m_TorchConstantInt(&k)))
      return rewriter.notifyMatchFailure(op,
                                         "Unimplemented: k not constant int");

    k = (k % 4 + 4) %
        4; // This is equal to python code k = k % 4, because python and c++
           // have different implementation for operand %.

    if (k == 1) {
      Value flipDimList = Torch::PrimListConstructOp::create(
          rewriter, loc,
          rewriter.getType<Torch::ListType>(rewriter.getType<Torch::IntType>()),
          ArrayRef{dims[1]});

      Value flip =
          AtenFlipOp::create(rewriter, loc, self.getType(), self, flipDimList);

      rewriter.replaceOpWithNewOp<Torch::AtenTransposeIntOp>(
          op, op.getType(), flip, dims[0], dims[1]);
    } else if (k == 2) {
      rewriter.replaceOpWithNewOp<AtenFlipOp>(op, op.getType(), self,
                                              op.getDims());
    } else if (k == 3) {
      Value flipDimList = Torch::PrimListConstructOp::create(
          rewriter, loc,
          rewriter.getType<Torch::ListType>(rewriter.getType<Torch::IntType>()),
          ArrayRef{dims[0]});

      Value flip =
          AtenFlipOp::create(rewriter, loc, self.getType(), self, flipDimList);

      rewriter.replaceOpWithNewOp<Torch::AtenTransposeIntOp>(
          op, op.getType(), flip, dims[0], dims[1]);
    } else {
      rewriter.replaceOpWithNewOp<AtenCloneOp>(
          op, op.getType(), self,
          /*memory_format=*/
          Torch::ConstantIntOp::create(rewriter, loc,
                                       rewriter.getI64IntegerAttr(0)));
    }

    return success();
  }
};
} // namespace

// Decompose aten.count_nonzero to aten.ne.Scalar and
// aten.sum/aten.sum.dim_IntList
namespace {
class DecomposeAtenCountNonzeroOp
    : public OpRewritePattern<AtenCountNonzeroOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenCountNonzeroOp op,
                                PatternRewriter &rewriter) const override {
    Value dim = op.getDim();
    if (!isa<Torch::NoneType>(dim.getType()) &&
        !isa<Torch::IntType>(dim.getType())) {
      return rewriter.notifyMatchFailure(
          op, "expected `dim` to be `None` or `int`");
    }
    Location loc = op.getLoc();
    Value self = op.getSelf();
    BaseTensorType inputType = cast<BaseTensorType>(self.getType());
    auto inpBoolTy = inputType.getWithSizesAndDtype(inputType.getSizes(),
                                                    rewriter.getI1Type());
    Value cstZero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value nonZeroMask =
        AtenNeScalarOp::create(rewriter, loc, inpBoolTy, self, cstZero);
    Value none = ConstantNoneOp::create(rewriter, loc);
    if (isa<Torch::NoneType>(dim.getType())) {
      rewriter.replaceOpWithNewOp<AtenSumOp>(op, op.getResult().getType(),
                                             nonZeroMask, none);
    } else {
      Value cstFalse = ConstantBoolOp::create(rewriter, loc, false);
      Value dimIntList = PrimListConstructOp::create(
          rewriter, loc, ListType::get(IntType::get(op.getContext())),
          SmallVector<Value>{dim});
      rewriter.replaceOpWithNewOp<AtenSumDimIntListOp>(
          op, op.getResult().getType(), nonZeroMask, dimIntList, cstFalse,
          none);
    }
    return success();
  }
};
} // namespace

// Decompose aten.count_nonzero to aten.ne.Scalar and aten.sum.dim_IntList
namespace {
class DecomposeAtenCountNonzeroDimIntListOp
    : public OpRewritePattern<AtenCountNonzeroDimIntListOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenCountNonzeroDimIntListOp op,
                                PatternRewriter &rewriter) const override {
    Value dimList = op.getDim();
    if (isa<Torch::NoneType>(dimList.getType()))
      return rewriter.notifyMatchFailure(
          op, "expected `dim` to be constructed from list");

    SmallVector<int64_t> dimIntListElem;
    if (!matchPattern(dimList, m_TorchListOfConstantInts(dimIntListElem)))
      return rewriter.notifyMatchFailure(
          op, "expected `dim` to be constructed from list of integers");

    Location loc = op.getLoc();
    Value self = op.getSelf();
    BaseTensorType inputType = cast<BaseTensorType>(self.getType());
    auto inpBoolTy = inputType.getWithSizesAndDtype(inputType.getSizes(),
                                                    rewriter.getI1Type());
    Value cstZero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value nonZeroMask =
        AtenNeScalarOp::create(rewriter, loc, inpBoolTy, self, cstZero);
    Value none = ConstantNoneOp::create(rewriter, loc);
    Value cstFalse = ConstantBoolOp::create(rewriter, loc, false);
    rewriter.replaceOpWithNewOp<AtenSumDimIntListOp>(
        op, op.getResult().getType(), nonZeroMask, dimList, cstFalse, none);
    return success();
  }
};
} // namespace

// Decompose aten.std.correction to sqrt(var.correction(x))
namespace {
class DecomposeAtenStdCorrectionOp
    : public OpRewritePattern<AtenStdCorrectionOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenStdCorrectionOp op,
                                PatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    BaseTensorType inputTensorType = cast<BaseTensorType>(self.getType());
    if (!inputTensorType.hasDtype() ||
        !isa<mlir::FloatType>(inputTensorType.getDtype())) {
      return rewriter.notifyMatchFailure(
          op,
          "aten.std.correction expects input tensor of floating-point type");
    }

    Value varCorrection = AtenVarCorrectionOp::create(
        rewriter, op->getLoc(), op.getType(), self, op.getDim(),
        op.getCorrection(), op.getKeepdim());
    rewriter.replaceOpWithNewOp<AtenSqrtOp>(op, op.getType(), varCorrection);
    return success();
  }
};
} // namespace

// Hardsigmoid(x) = max(0, min(1, (x+3)/6))
namespace {
class DecomposeAtenHardsigmoidOp : public OpRewritePattern<AtenHardsigmoidOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenHardsigmoidOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    BaseTensorType inputType = cast<BaseTensorType>(input.getType());
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }

    // outputTensor = (input + 3) / 6.
    Value constantOne = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value constantThree = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(3));
    Value constantSix = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(6));
    Value inputPlusThree = AtenAddScalarOp::create(
        rewriter, loc, inputType, input, constantThree, /*alpha=*/constantOne);
    Value outputTensor = AtenDivScalarOp::create(rewriter, loc, inputType,
                                                 inputPlusThree, constantSix);

    // result = max(0, min(1, (input+3)/6))
    Value constantZero = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value oneTensor = createRank0Tensor(rewriter, loc, inputType, constantOne);
    Value minResult = AtenMinimumOp::create(rewriter, loc, inputType, oneTensor,
                                            outputTensor);
    Value zeroTensor =
        createRank0Tensor(rewriter, loc, inputType, constantZero);
    rewriter.replaceOpWithNewOp<AtenMaximumOp>(op, op.getType(), zeroTensor,
                                               minResult);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenHardtanhOp : public OpRewritePattern<AtenHardtanhOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenHardtanhOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    BaseTensorType inputType = cast<BaseTensorType>(input.getType());
    auto resType = cast<BaseTensorType>(op.getType());
    if (!resType.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result should have dtype");
    }

    // result = min(maxVal, max(minVal, x))
    Value minVal = createRank0Tensor(rewriter, loc, inputType, op.getMinVal());
    Value maxResult =
        AtenMaximumOp::create(rewriter, loc, inputType, input, minVal);
    Value maxVal = createRank0Tensor(rewriter, loc, inputType, op.getMaxVal());
    rewriter.replaceOpWithNewOp<AtenMinimumOp>(op, op.getType(), maxVal,
                                               maxResult);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenRandLikeOp : public OpRewritePattern<AtenRandLikeOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRandLikeOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Type resultType = op.getType();
    auto inputType = cast<BaseTensorType>(input.getType());
    if (!inputType.hasDtype() || !isa<mlir::FloatType>(inputType.getDtype())) {
      return rewriter.notifyMatchFailure(op,
                                         "only support floating-point type");
    }

    // Create a uniform random op with low and high set to 0.0 and 1.0,
    // respectively.
    Value none = ConstantNoneOp::create(rewriter, loc);
    Value zero =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));
    Value one =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
    Value emptyTensor = AtenFullLikeOp::create(
        rewriter, loc, resultType, input, zero, op.getDtype(), op.getLayout(),
        op.getDevice(), op.getPinMemory(), op.getMemoryFormat());
    rewriter.replaceOpWithNewOp<AtenUniformOp>(op, resultType, emptyTensor,
                                               /*from=*/zero, /*to=*/one,
                                               /*generator=*/none);
    return success();
  }
};
} // namespace

namespace {
// Bernoulli(x, p) = (randLike(float(x)) < p).cast(type(x)). Here,
// 1. p must be a float tensor.
// 2. The shape of p should be broadcastable to the shape of x.
// 3. Bernoulli(x, p) returns a tensor of the same type as that of x.
static LogicalResult decomposeBernoulliLikeOp(PatternRewriter &rewriter,
                                              Operation *op, Location loc,
                                              Value input, Value prob,
                                              Value &output) {
  auto inputType = cast<BaseTensorType>(input.getType());
  auto probType = cast<BaseTensorType>(prob.getType());
  // Both the `input` and `prob` must be ranked tensors.
  if (!inputType.hasSizes() || !inputType.hasDtype() || !probType.hasSizes() ||
      !probType.hasDtype()) {
    return rewriter.notifyMatchFailure(
        op, "can't decompose bernoulli like ops without sizes or dtype");
  }
  // The `prob` is expected to be a float type tensor.
  if (!isa<mlir::FloatType>(probType.getDtype())) {
    return rewriter.notifyMatchFailure(
        op, "probabilities must be a float type tensor");
  }

  // Since the `aten.randLike` op expects float-type operand, create a
  // float-type tensor with the same shape as that of the `input`.
  Value floatTensor =
      convertTensorToDtype(rewriter, loc, input, rewriter.getF64Type());
  Value none = ConstantNoneOp::create(rewriter, loc);
  Value randomVal = AtenRandLikeOp::create(
      rewriter, loc, floatTensor.getType(), floatTensor, /*dtype=*/none,
      /*layout=*/none,
      /*device=*/none, /*pinMemory=*/none, /*memoryFormat=*/none);

  // Bernoulli(x, p) = randLike(float(x)) < p.
  auto boolResType = inputType.getWithSizesAndDtype(inputType.getSizes(),
                                                    rewriter.getI1Type());
  Value lessThanP =
      AtenLtTensorOp::create(rewriter, loc, boolResType, randomVal, prob);

  // As the `output` is expected to be of the `input` type, convert the boolean
  // tensor `lessThanP` to a `input` type tensor.
  output = convertTensorToDtype(rewriter, loc, lessThanP, inputType.getDtype());
  return success();
}

// aten.bernoulli(x) = randLike(x) < x. Here, the input x is a tensor
// containing probabilities to be used for drawing the binary random number.
class DecomposeAtenBernoulliOp : public OpRewritePattern<AtenBernoulliOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenBernoulliOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    if (!isa<Torch::NoneType>(op.getGenerator().getType()))
      return rewriter.notifyMatchFailure(
          op, "The generator has to be None because only global default "
              "generator is supported");
    Value output;
    if (failed(
            decomposeBernoulliLikeOp(rewriter, op, loc, input, input, output)))
      return rewriter.notifyMatchFailure(
          op, "decomposeBernoulliLikeOp failed to decompose the op");
    rewriter.replaceOp(op, output);
    return success();
  }
};

// aten.bernoulli.float(x, p) = (randLike(float(x)) < tensor(p)).cast(type(x)).
// Since the input x can be an integer tensor, it's important to cast it to
// float type before passing it to the `aten.randLike` op.
template <typename BernoulliLikeOp>
class DecomposeAtenBernoulliLikeOp : public OpRewritePattern<BernoulliLikeOp> {
public:
  using OpRewritePattern<BernoulliLikeOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(BernoulliLikeOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Value p = op.getP();
    if (!isa<Torch::NoneType>(op.getGenerator().getType()))
      return rewriter.notifyMatchFailure(
          op, "The generator has to be None because only global default "
              "generator is supported");

    auto inputType = cast<BaseTensorType>(input.getType());
    SmallVector<int64_t> empty;
    Type tensorType = inputType.getWithSizesAndDtype(llvm::ArrayRef(empty),
                                                     rewriter.getF64Type());
    Value prob = PrimNumToTensorScalarOp::create(rewriter, loc, tensorType, p);
    Value output;
    if (failed(
            decomposeBernoulliLikeOp(rewriter, op, loc, input, prob, output)))
      return rewriter.notifyMatchFailure(
          op, "decomposeBernoulliLikeOp failed to decompose the op");
    rewriter.replaceOp(op, output);
    return success();
  }
};

// aten.bernoulli.Tensor(x, p) = (randLike(float(x)) < p).cast(type(x)).
// Since the input x can be an integer tensor, it's important to cast it to
// float type before passing it to the `aten.randLike` op.
class DecomposeAtenBernoulliTensorOp
    : public OpRewritePattern<AtenBernoulliTensorOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenBernoulliTensorOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Value prob = op.getP();
    if (!isa<Torch::NoneType>(op.getGenerator().getType()))
      return rewriter.notifyMatchFailure(
          op, "The generator has to be None because only global default "
              "generator is supported");
    Value output;
    if (failed(
            decomposeBernoulliLikeOp(rewriter, op, loc, input, prob, output)))
      return rewriter.notifyMatchFailure(
          op, "decomposeBernoulliLikeOp failed to decompose the op");
    rewriter.replaceOp(op, output);
    return success();
  }
};
} // namespace

namespace {
// Decompose exponential() to do inverse transform sampling.
// - https://en.wikipedia.org/wiki/Inverse_transform_sampling
// With the exponential distribution, F(x) = 1 - exp(-lambda * x). Thus,
// exponential() = - ln(1 - uniform(0, 1)) / lambda.
class DecomposeAtenExponentialOp : public OpRewritePattern<AtenExponentialOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenExponentialOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<Torch::NoneType>(op.getGenerator().getType()))
      return rewriter.notifyMatchFailure(
          op, "The generator has to be None because only global default "
              "generator is supported");

    Location loc = op.getLoc();
    Type resultType = op.getType();

    // Create a uniform random op with low and high set to 0.0 and 1.0,
    // respectively.
    Value none = ConstantNoneOp::create(rewriter, loc);
    Value zero =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));
    Value one =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
    Value emptyTensor = AtenFullLikeOp::create(
        rewriter, loc, resultType, op.getSelf(), zero, /*dtype=*/none,
        /*layout=*/none,
        /*device=*/none, /*pin_memoty=*/none, /*memory_format=*/none);
    Value x = AtenUniformOp::create(rewriter, loc, resultType, emptyTensor,
                                    /*from=*/zero, /*to=*/one,
                                    /*generator=*/none);

    Value negX = AtenNegOp::create(rewriter, loc, resultType, x);
    Value oneMinusX =
        AtenAddScalarOp::create(rewriter, loc, resultType, negX, one,
                                /*alpha=*/one);
    Value lnOneMinusX = AtenLogOp::create(rewriter, loc, resultType, oneMinusX);
    Value negLambda = AtenNegFloatOp::create(rewriter, loc, op.getLambd());
    rewriter.replaceOpWithNewOp<AtenDivScalarOp>(op, resultType, lnOneMinusX,
                                                 negLambda);
    return success();
  }
};

// aten.normal_functional(mean, sigma) = randn() * sigma + mean.
class DecomposeAtenNormalFunctionalOp
    : public OpRewritePattern<AtenNormalFunctionalOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNormalFunctionalOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<Torch::NoneType>(op.getGenerator().getType()))
      return rewriter.notifyMatchFailure(
          op, "The generator has to be None because only global default "
              "generator is supported");

    Location loc = op.getLoc();
    Type resultType = op.getType();
    Value std = op.getStd();
    Value mean = op.getMean();

    Value none = ConstantNoneOp::create(rewriter, loc);
    Value one =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
    Value randN = AtenRandnLikeOp::create(
        rewriter, loc, resultType, op.getSelf(), /*dtype=*/none,
        /*layout=*/none,
        /*device=*/none, /*pin_memory=*/none, /*memory_format=*/none);
    Value stdRandN =
        AtenMulScalarOp::create(rewriter, loc, resultType, randN, std);
    rewriter.replaceOpWithNewOp<AtenAddScalarOp>(op, resultType, stdRandN, mean,
                                                 /*alpha=*/one);
    return success();
  }
};

template <typename OpTy, typename T1T2Op>
class DecomposeAtenAddCLikeOp : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Value tensor1 = op.getTensor1();
    Value tensor2 = op.getTensor2();
    Value value = op.getValue();

    Value product =
        T1T2Op::create(rewriter, loc, op.getType(), tensor1, tensor2);
    rewriter.replaceOpWithNewOp<AtenAddTensorOp>(op, op.getType(), input,
                                                 product, value);
    return success();
  }
};

class DecomposeAtenLayerNormOp : public OpRewritePattern<AtenLayerNormOp> {
  using OpRewritePattern<AtenLayerNormOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLayerNormOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    auto input = cast<BaseTensorType>(op.getInput().getType());
    if (!input.hasSizes())
      return rewriter.notifyMatchFailure(
          op, "input tensor should have known sizes.");
    int64_t inputRank = input.getSizes().size();
    Value normalizedShape = op.getNormalizedShape();
    SmallVector<Value> normalizedShapeSizesTorchInt;
    getListConstructElements(normalizedShape, normalizedShapeSizesTorchInt);
    int64_t axis = inputRank - normalizedShapeSizesTorchInt.size();
    std::vector<int64_t> meanVarSizes(inputRank, 1);
    for (int i = 0; i < axis; i++)
      meanVarSizes[i] = input.getSizes()[i];
    auto meanVarType = input.getWithSizesAndDtype(llvm::ArrayRef(meanVarSizes),
                                                  input.getOptionalDtype());
    auto nativeLayerNorm = AtenNativeLayerNormOp::create(
        rewriter, loc, op.getType(), meanVarType, meanVarType, op.getInput(),
        op.getNormalizedShape(), op.getWeight(), op.getBias(), op.getEps());
    rewriter.replaceOp(op, nativeLayerNorm.getResult(0));
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenInstanceNormOp
    : public OpRewritePattern<AtenInstanceNormOp> {
public:
  using OpRewritePattern<AtenInstanceNormOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenInstanceNormOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();

    auto inputTy = cast<BaseTensorType>(op.getInput().getType());
    if (!inputTy.hasSizes() ||
        !isa_and_nonnull<mlir::FloatType>(inputTy.getOptionalDtype()))
      return rewriter.notifyMatchFailure(
          op, "expected input with sizes and a float dtype");
    bool useInputStats;
    if (!matchPattern(op.getUseInputStats(),
                      m_TorchConstantBool(&useInputStats)))
      return rewriter.notifyMatchFailure(
          op, "use_input_stats must be a constant bool");
    auto isNoneOrRank1 = [](Value v) {
      return isa<Torch::NoneType>(v.getType()) ||
             (isa<BaseTensorType>(v.getType()) && getTensorRank(v) == 1);
    };
    if (!isNoneOrRank1(op.getWeight()) || !isNoneOrRank1(op.getBias()))
      return rewriter.notifyMatchFailure(
          op, "expected weight and bias to be None or rank-1 tensors");

    // With the running stats, instance_norm is batch_norm in inference mode.
    if (!useInputStats) {
      auto hasSizes = [](Value v) {
        auto tensorTy = dyn_cast<BaseTensorType>(v.getType());
        return tensorTy && tensorTy.hasSizes();
      };
      if (!hasSizes(op.getRunningMean()) || !hasSizes(op.getRunningVar()))
        return rewriter.notifyMatchFailure(
            op, "expected running stats to be tensors with sizes");
      rewriter.replaceOpWithNewOp<AtenBatchNormOp>(
          op, op.getType(), op.getInput(), op.getWeight(), op.getBias(),
          op.getRunningMean(), op.getRunningVar(),
          /*training=*/op.getUseInputStats(), op.getMomentum(), op.getEps(),
          op.getCudnnEnabled());
      return success();
    }

    int64_t inputRank = inputTy.getSizes().size();
    SmallVector<int64_t> reducedShape(inputTy.getSizes());
    SmallVector<Value> reduceDimVals;
    for (int64_t i = 2; i < inputRank; ++i) {
      reducedShape[i] = 1;
      reduceDimVals.push_back(Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(i)));
    }

    Type origDtype = inputTy.getDtype();
    Type accDtype = getDefaultAccType(rewriter, origDtype);
    Type inputAccTy =
        inputTy.getWithSizesAndDtype(inputTy.getOptionalSizes(), accDtype);
    Type reducedAccTy =
        ValueTensorType::get(context, llvm::ArrayRef(reducedShape), accDtype);

    // Upcast all operands to the accumulator dtype; downcast once at the end.
    Value input = op.getInput();
    Value weight = op.getWeight();
    Value bias = op.getBias();
    auto convertOperandToAcc = [&](Value v) -> Value {
      if (isa<Torch::NoneType>(v.getType()))
        return v;
      auto tensorTy = cast<BaseTensorType>(v.getType());
      if (tensorTy.getOptionalDtype() == accDtype)
        return v;
      return convertTensorToDtype(rewriter, loc, v, accDtype);
    };
    input = convertOperandToAcc(input);
    weight = convertOperandToAcc(weight);
    bias = convertOperandToAcc(bias);

    auto sizeListType = ListType::get(IntType::get(context));
    Value reduceDimList =
        PrimListConstructOp::create(rewriter, loc, sizeListType, reduceDimVals);
    Value cstTrue = Torch::ConstantBoolOp::create(rewriter, loc, true);
    Value none = Torch::ConstantNoneOp::create(rewriter, loc);

    Value one = Torch::ConstantIntOp::create(rewriter, loc,
                                             rewriter.getI64IntegerAttr(1));

    // mean(x)
    Value inputMean = AtenMeanDimOp::create(rewriter, loc, reducedAccTy, input,
                                            reduceDimList, cstTrue, none);

    // x - mean(x)
    Value inputMeanExpanded =
        AtenExpandAsOp::create(rewriter, loc, inputAccTy, inputMean, input);
    Value inputSubMean = AtenSubTensorOp::create(rewriter, loc, inputAccTy,
                                                 input, inputMeanExpanded, one);
    // (x - mean(x))^2
    Value inputSubMeanSquare = AtenMulTensorOp::create(
        rewriter, loc, inputAccTy, inputSubMean, inputSubMean);

    // var(x) = mean((x - mean(x))^2). aten.mean.dim counts the elements at
    // runtime, so dynamic spatial dims work.
    Value inputVar =
        AtenMeanDimOp::create(rewriter, loc, reducedAccTy, inputSubMeanSquare,
                              reduceDimList, cstTrue, none);

    // rsqrt(var(x) + eps)
    Value inputVarPlusEps = AtenAddScalarOp::create(rewriter, loc, reducedAccTy,
                                                    inputVar, op.getEps(), one);
    Value inputRsqrtVar =
        AtenRsqrtOp::create(rewriter, loc, reducedAccTy, inputVarPlusEps);

    // (x - mean(x)) * rsqrt(var(x) + eps)
    Value inputRsqrtVarExpanded =
        AtenExpandAsOp::create(rewriter, loc, inputAccTy, inputRsqrtVar, input);
    Value inputNormalized = AtenMulTensorOp::create(
        rewriter, loc, inputAccTy, inputSubMean, inputRsqrtVarExpanded);

    Value zero = Torch::ConstantIntOp::create(rewriter, loc,
                                              rewriter.getI64IntegerAttr(0));

    // Reshapes a per-channel tensor from (C) to (1, C, 1, ..., 1) and expands
    // it to the input shape. A None tensor stays null.
    auto expandPerChannel = [&](Value param) -> Value {
      if (isa<Torch::NoneType>(param.getType()))
        return nullptr;
      param = *unsqueezeTensor(rewriter, op, param, zero);
      for (Value dim : reduceDimVals)
        param = *unsqueezeTensor(rewriter, op, param, dim);
      return AtenExpandAsOp::create(rewriter, loc, inputAccTy, param, input);
    };

    Value weightExpanded = expandPerChannel(weight);
    Value biasExpanded = expandPerChannel(bias);

    Value out = inputNormalized;
    if (weightExpanded)
      out = AtenMulTensorOp::create(rewriter, loc, inputAccTy, out,
                                    weightExpanded);
    if (biasExpanded)
      out = AtenAddTensorOp::create(rewriter, loc, inputAccTy, out,
                                    biasExpanded, one);

    if (origDtype != accDtype)
      out = convertTensorToDtype(rewriter, loc, out, origDtype);
    out = TensorStaticInfoCastOp::create(rewriter, loc,
                                         op.getResult().getType(), out);

    rewriter.replaceOp(op, out);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAten_WeightNormInterfaceOp
    : public OpRewritePattern<Aten_WeightNormInterfaceOp> {
  using OpRewritePattern<Aten_WeightNormInterfaceOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(Aten_WeightNormInterfaceOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    Value v = op.getV();
    Value g = op.getG();
    Value dim = op.getDim();

    auto inputType = cast<BaseTensorType>(v.getType());
    if (!inputType.hasSizes())
      return rewriter.notifyMatchFailure(op, "expected input to have sizes");

    if (!cast<ConstantIntOp>(dim.getDefiningOp()))
      return rewriter.notifyMatchFailure(op, "dim is not a ConstantIntOp");

    auto sizes = inputType.getSizes();
    SmallVector<Value> keepDims;
    for (int64_t i = 0; i < static_cast<int64_t>(sizes.size()); ++i) {
      if (i !=
          static_cast<int64_t>(dim.getDefiningOp<ConstantIntOp>().getValue()))
        keepDims.push_back(ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(i)));
    }

    Value ord =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(2));
    Value keepdim =
        ConstantBoolOp::create(rewriter, loc, rewriter.getBoolAttr(true));
    Value dtypeNone = ConstantNoneOp::create(rewriter, loc);

    Value dimList = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op->getContext())), keepDims);

    Value norm = AtenLinalgVectorNormOp::create(
        rewriter, loc, v.getType(), v, ord, dimList, keepdim, dtypeNone);

    auto vShape = AtenSizeOp::create(
        rewriter, loc, Torch::ListType::get(rewriter.getI64Type()), v);

    Value gDivNorm =
        AtenDivTensorOp::create(rewriter, loc, g.getType(), g, norm);
    Value broadcastedGDivNorm =
        AtenBroadcastToOp::create(rewriter, loc, v.getType(), gDivNorm, vShape);
    Value vMulBroadcastedGDivNorm = AtenMulTensorOp::create(
        rewriter, loc, v.getType(), v, broadcastedGDivNorm);

    rewriter.replaceOp(op, ArrayRef<Value>{vMulBroadcastedGDivNorm, norm});
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenNativeLayerNormOp
    : public OpRewritePattern<AtenNativeLayerNormOp> {
  using OpRewritePattern<AtenNativeLayerNormOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNativeLayerNormOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto context = op.getContext();

    auto inputTy = cast<ValueTensorType>(op.getInput().getType());
    if (!inputTy.hasSizes())
      return rewriter.notifyMatchFailure(
          op, "input tensor should have known sizes.");
    int64_t inputRank = inputTy.getSizes().size();
    Value normalizedShape = op.getNormalizedShape();
    SmallVector<Value> normalizedShapeSizesTorchInt;
    getListConstructElements(normalizedShape, normalizedShapeSizesTorchInt);
    int64_t axis = inputRank - normalizedShapeSizesTorchInt.size();
    auto reduceDimInts =
        llvm::to_vector<4>(llvm::seq<int64_t>(axis, inputRank));
    auto reducedTy = op.getResult(1).getType();
    auto sizeListType = ListType::get(IntType::get(context));

    // build reduce dims
    SmallVector<Value> reduceDimVals;
    reduceDimVals.reserve(reduceDimInts.size());
    std::transform(reduceDimInts.begin(), reduceDimInts.end(),
                   std::back_inserter(reduceDimVals), [&](int64_t d) {
                     return Torch::ConstantIntOp::create(
                         rewriter, loc, rewriter.getI64IntegerAttr(d));
                   });
    Value reduceDimList =
        PrimListConstructOp::create(rewriter, loc, sizeListType, reduceDimVals);
    Value one = Torch::ConstantIntOp::create(rewriter, loc,
                                             rewriter.getI64IntegerAttr(1));

    Value cstTrue = Torch::ConstantBoolOp::create(rewriter, loc, true);
    Value none = Torch::ConstantNoneOp::create(rewriter, loc);
    // mean(x)
    Value inputMean = AtenMeanDimOp::create(
        rewriter, loc, reducedTy, op.getInput(), reduceDimList, cstTrue, none);

    Value inputMeanCasted =
        convertTensorToDtype(rewriter, loc, inputMean, inputTy.getDtype());
    // x - mean(x)
    Value inputMeanExpanded = AtenExpandAsOp::create(
        rewriter, loc, inputTy, inputMeanCasted, op.getInput());
    Value inputZeroMean = AtenSubTensorOp::create(
        rewriter, loc, inputTy, op.getInput(), inputMeanExpanded, one);
    // var(x) = mean((x - mean(x))^2)
    Value inputZeroMeanSquare = AtenMulTensorOp::create(
        rewriter, loc, inputTy, inputZeroMean, inputZeroMean);
    Value inputVar =
        AtenMeanDimOp::create(rewriter, loc, reducedTy, inputZeroMeanSquare,
                              reduceDimList, cstTrue, none);

    // rsqrt(var(x) + eps)
    Value inputVarPlusEps = AtenAddScalarOp::create(rewriter, loc, reducedTy,
                                                    inputVar, op.getEps(), one);
    Value inputRsqrtVar =
        AtenRsqrtOp::create(rewriter, loc, reducedTy, inputVarPlusEps);

    Value inputRsqrtVarCasted =
        convertTensorToDtype(rewriter, loc, inputRsqrtVar, inputTy.getDtype());
    // (x - mean(x)) * rsqrt(var(x) + eps)
    Value inputRsqrtVarExpanded = AtenExpandAsOp::create(
        rewriter, loc, inputTy, inputRsqrtVarCasted, op.getInput());
    Value inputNormalized = AtenMulTensorOp::create(
        rewriter, loc, inputTy, inputZeroMean, inputRsqrtVarExpanded);
    // Convert resultType if dtype is different
    auto resultTensorType =
        dyn_cast<ValueTensorType>(op.getResult(0).getType());
    if (inputTy.getDtype() != resultTensorType.getDtype()) {
      Value dtypeValue = Torch::getDtypeIntValueForType(
          rewriter, loc, resultTensorType.getDtype());
      Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
      inputNormalized = Torch::AtenToDtypeOp::create(
          rewriter, loc, resultTensorType, inputNormalized,
          /*dtype=*/dtypeValue, /*non_blocking=*/cstFalse, /*copy=*/cstFalse,
          /*memory_format=*/none);
    }
    Value out = TensorStaticInfoCastOp::create(
        rewriter, loc, op.getResult(0).getType(), inputNormalized);

    Value weight = op.getWeight();
    Value bias = op.getBias();
    if (!isa<Torch::NoneType>(weight.getType())) {
      out = AtenMulTensorOp::create(rewriter, loc, out.getType(), out, weight);
    }
    if (!isa<Torch::NoneType>(bias.getType())) {
      out =
          AtenAddTensorOp::create(rewriter, loc, out.getType(), out, bias, one);
    }
    rewriter.replaceOp(op, {out, inputMean, inputRsqrtVar});

    return success();
  }
};
} // namespace

// RMS normalization:
//     rms(x) = sqrt(eps + mean(x^2))
//     output = (x / rms(x)) * weight
namespace {
class DecomposeAtenRMSLayerNormOp : public OpRewritePattern<AtenRmsNormOp> {
  using OpRewritePattern<AtenRmsNormOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(AtenRmsNormOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto context = op.getContext();
    auto input = op.getInput();
    auto inputTy = dyn_cast<ValueTensorType>(input.getType());
    if (!inputTy || !inputTy.hasSizes() || !inputTy.hasDtype())
      return rewriter.notifyMatchFailure(
          op, "Expected input to be a tensor with sizes and a dtype");

    auto outputTy = dyn_cast<ValueTensorType>(op.getType());
    if (!outputTy || !outputTy.hasDtype())
      return rewriter.notifyMatchFailure(op, "output should have a dtype.");
    if (!isa<mlir::FloatType>(inputTy.getDtype()) ||
        !isa<mlir::FloatType>(outputTy.getDtype()))
      return rewriter.notifyMatchFailure(
          op, "input and output should have floating point dtypes.");

    int64_t inputRank = inputTy.getSizes().size();
    Value normalizedShape = op.getNormalizedShape();
    SmallVector<Value> normalizedShapeSizesTorchInt;
    if (!getListConstructElements(normalizedShape,
                                  normalizedShapeSizesTorchInt))
      return rewriter.notifyMatchFailure(op,
                                         "should have constant shape values.");

    if (static_cast<int64_t>(normalizedShapeSizesTorchInt.size()) > inputRank)
      return rewriter.notifyMatchFailure(
          op, "normalized shape cannot be larger than the input rank.");
    SmallVector<int64_t> normalizedShapeSizes;
    normalizedShapeSizes.reserve(normalizedShapeSizesTorchInt.size());
    for (Value size : normalizedShapeSizesTorchInt) {
      int64_t sizeInt;
      if (!matchPattern(size, m_TorchConstantInt(&sizeInt)))
        return rewriter.notifyMatchFailure(
            op, "normalized shape should contain constant integers.");
      normalizedShapeSizes.push_back(sizeInt);
    }

    int64_t normalize_from_idx = inputRank - normalizedShapeSizes.size();
    for (auto [idx, expectedSize] : llvm::enumerate(normalizedShapeSizes)) {
      int64_t inputSize = inputTy.getSizes()[normalize_from_idx + idx];
      if (inputSize != Torch::kUnknownSize && inputSize != expectedSize)
        return rewriter.notifyMatchFailure(
            op, "normalized shape should match the input trailing sizes.");
    }

    if (llvm::is_contained(inputTy.getSizes(), 0)) {
      if (input.getType() != op.getType())
        return rewriter.notifyMatchFailure(
            op, "zero-extent input and output types should match.");
      rewriter.replaceOp(op, input);
      return success();
    }

    Value weight = op.getWeight();
    if (!isa<Torch::NoneType>(weight.getType())) {
      auto weightTy = dyn_cast<ValueTensorType>(weight.getType());
      if (!weightTy || !weightTy.areAllSizesKnown() || !weightTy.hasDtype())
        return rewriter.notifyMatchFailure(
            op, "weight should have known sizes and a dtype.");
      if (!isa<mlir::FloatType>(weightTy.getDtype()))
        return rewriter.notifyMatchFailure(
            op, "weight should have a floating point dtype.");
      if (!llvm::equal(weightTy.getSizes(), normalizedShapeSizes))
        return rewriter.notifyMatchFailure(
            op, "weight sizes should match normalized shape.");
    }

    auto reduceDimInts =
        llvm::to_vector<4>(llvm::seq<int64_t>(normalize_from_idx, inputRank));
    auto sizeListType = ListType::get(IntType::get(context));

    SmallVector<Value> reduceDimVals;
    for (int64_t dim : reduceDimInts)
      reduceDimVals.push_back(Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(dim)));
    Value reduceDimList =
        PrimListConstructOp::create(rewriter, loc, sizeListType, reduceDimVals);

    auto inputShape = inputTy.getSizes();
    SmallVector<int64_t> reducedShape(inputShape.begin(), inputShape.end());
    for (int64_t i : reduceDimInts)
      reducedShape[i] = 1;
    auto reducedTy =
        ValueTensorType::get(context, reducedShape, inputTy.getDtype());
    // x^2. Emit multiplication directly instead of aten.square so zero-extent
    // tensors do not depend on later pow.Tensor_Scalar legalization.
    Value inputSquared =
        AtenMulTensorOp::create(rewriter, loc, inputTy, input, input);
    Value cstTrue = Torch::ConstantBoolOp::create(rewriter, loc, true);
    Value none = Torch::ConstantNoneOp::create(rewriter, loc);
    // mean(x^2)
    Value mean = AtenMeanDimOp::create(rewriter, loc, reducedTy, inputSquared,
                                       reduceDimList, cstTrue, none);
    //  mean(x^2) + eps: Add eps if provided
    if (!isa<Torch::NoneType>(op.getEps().getType())) {
      Value one = Torch::ConstantIntOp::create(rewriter, loc,
                                               rewriter.getI64IntegerAttr(1));
      mean = AtenAddScalarOp::create(rewriter, loc, reducedTy, mean,
                                     op.getEps(), one);
    }
    // rsqrt(mean(x^2) + eps)
    Value invRMS = AtenRsqrtOp::create(rewriter, loc, reducedTy, mean);
    // rsqrt(mean(x^2) + eps) * x
    Value normalized =
        AtenMulTensorOp::create(rewriter, loc, inputTy, input, invRMS);
    // Optionally multiply by weight if provided
    if (!isa<Torch::NoneType>(weight.getType())) {
      normalized =
          AtenMulTensorOp::create(rewriter, loc, outputTy, normalized, weight);
    }
    rewriter.replaceOp(op, normalized);
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.emptyLike` op into `aten.size` and `aten.empty` ops.
class DecomposeAtenEmptyLikeOp : public OpRewritePattern<AtenEmptyLikeOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenEmptyLikeOp op,
                                PatternRewriter &rewriter) const override {
    auto sizeListType =
        Torch::ListType::get(Torch::IntType::get(op.getContext()));
    Value sizeList =
        AtenSizeOp::create(rewriter, op.getLoc(), sizeListType, op.getSelf());

    FailureOr<Value> dtype = getDtypeFromOp(rewriter, op);
    if (failed(dtype)) {
      return rewriter.notifyMatchFailure(
          op, "could not determine dtype from the op.");
    }

    rewriter.replaceOpWithNewOp<AtenEmptyMemoryFormatOp>(
        op, op.getType(), sizeList, *dtype, op.getLayout(), op.getDevice(),
        op.getPinMemory(), op.getMemoryFormat());
    return success();
  }
};
} // namespace

namespace {
// The `aten.arange` op is converted to `aten.arange.startStep` op.
class DecomposeAtenArangeOp : public OpRewritePattern<AtenArangeOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenArangeOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    // The AtenArangeOp doesn't have a start and step value. Therefore we set
    // them as default values 0 and 1, respectively.
    Value start, step;
    start = Torch::ConstantIntOp::create(rewriter, loc,
                                         rewriter.getI64IntegerAttr(0));
    step = Torch::ConstantIntOp::create(rewriter, loc,
                                        rewriter.getI64IntegerAttr(1));
    rewriter.replaceOpWithNewOp<AtenArangeStartStepOp>(
        op, op.getType(), start, op.getEnd(), step, op.getDtype(),
        op.getLayout(), op.getDevice(), op.getPinMemory());
    return success();
  }
};
} // namespace

namespace {
// The `aten.arange.start` op is converted to `aten.arange.startStep` op.
class DecomposeAtenArangeStartOp : public OpRewritePattern<AtenArangeStartOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenArangeStartOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    // The AtenArangeStartOp doesn't have a step value. Therefore we set it as
    // default value 1.
    Value step;
    step = Torch::ConstantIntOp::create(rewriter, loc,
                                        rewriter.getI64IntegerAttr(1));
    rewriter.replaceOpWithNewOp<AtenArangeStartStepOp>(
        op, op.getType(), op.getStart(), op.getEnd(), step, op.getDtype(),
        op.getLayout(), op.getDevice(), op.getPinMemory());
    return success();
  }
};
} // namespace

namespace {
// The `prims.iota` op is converted to `aten.arange.startStep` op.
class DecomposePrimsIotaOp : public OpRewritePattern<PrimsIotaOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(PrimsIotaOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    int64_t length, start, step;
    if (!matchPattern(op.getLength(), m_TorchConstantInt(&length)))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: low must be a constant integer");
    if (!matchPattern(op.getStart(), m_TorchConstantInt(&start)))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: low must be a constant integer");
    if (!matchPattern(op.getStep(), m_TorchConstantInt(&step)))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: low must be a constant integer");
    auto endVal = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(start + length * step));
    auto none = ConstantNoneOp::create(rewriter, loc);
    rewriter.replaceOpWithNewOp<AtenArangeStartStepOp>(
        op, op.getType(), op.getStart(), endVal, op.getStep(), op.getDtype(),
        none, op.getDevice(), none);
    return success();
  }
};
} // namespace

namespace {
// Decompose constant tensor full like ops.
template <typename OpTy, int fillVal>
class DecomposeConstantTensorAllocLikeOp : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value constVal = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(fillVal));
    rewriter.replaceOpWithNewOp<AtenFullLikeOp>(
        op, op.getType(), op.getSelf(), constVal, op.getDtype(), op.getLayout(),
        op.getDevice(), op.getPinMemory(), op.getMemoryFormat());
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenGroupNormOp : public OpRewritePattern<AtenGroupNormOp> {
  using OpRewritePattern<AtenGroupNormOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenGroupNormOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value input = op.getInput();
    Value weight = op.getWeight();
    Value bias = op.getBias();
    Value numGroups = op.getNumGroups();
    Value eps = op.getEps();

    int64_t numGroupsInt;
    if (!matchPattern(numGroups, m_TorchConstantInt(&numGroupsInt)))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: num_groups must be a constant int");

    Value cstZero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value cstOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));

    auto inputType = cast<BaseTensorType>(input.getType());
    if (!inputType.hasSizes())
      return rewriter.notifyMatchFailure(op, "input should have sizes.");

    SmallVector<int64_t> baseTypeSizes{inputType.getSizes()[0], numGroupsInt};
    auto baseType = inputType.getWithSizesAndDtype(
        baseTypeSizes, inputType.getOptionalDtype());

    Value N = AtenSizeIntOp::create(rewriter, loc, input, cstZero);
    Value C = AtenSizeIntOp::create(rewriter, loc, input, cstOne);
    Value numElements = AtenNumelOp::create(rewriter, loc, input);
    Value numElementsDivN =
        AtenFloordivIntOp::create(rewriter, loc, numElements, N);
    Value HxW = AtenFloordivIntOp::create(rewriter, loc, numElementsDivN, C);

    AtenNativeGroupNormOp newOp = AtenNativeGroupNormOp::create(
        rewriter, loc,
        ArrayRef<Type>{op.getResult().getType(), baseType, baseType}, input,
        weight, bias, N, C, HxW, numGroups, eps);

    rewriter.replaceOp(op, newOp.getResult0());
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenNativeGroupNormOp
    : public OpRewritePattern<AtenNativeGroupNormOp> {
  using OpRewritePattern<AtenNativeGroupNormOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNativeGroupNormOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();

    Value input = op.getInput();
    Value weight = op.getWeight();
    Value bias = op.getBias();
    Value numGroups = op.getGroup();
    Value eps = op.getEps();

    // Check the rank of the input/outputs tensor.
    auto inputType = cast<BaseTensorType>(input.getType());
    auto outputType = cast<BaseTensorType>(op.getResult0().getType());
    auto meanType = cast<BaseTensorType>(op.getResult1().getType());
    auto rsqrtVarType = cast<BaseTensorType>(op.getResult2().getType());
    if (!inputType.hasSizes() || !outputType.hasSizes() ||
        !meanType.hasSizes() || !rsqrtVarType.hasSizes()) {
      return rewriter.notifyMatchFailure(
          op, "input/outputs tensor should have known sizes.");
    }

    Value none = ConstantNoneOp::create(rewriter, loc);
    Value cstZero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value cstOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value cstNegtiveOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(-1));
    Value cstTrue = Torch::ConstantBoolOp::create(rewriter, loc, true);
    Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);

    // GroupNorm requires the channel dimension (C) to be exactly divisible by
    // the number of groups.
    Value channel = AtenSizeIntOp::create(rewriter, loc, input, cstOne);
    Value remainder =
        AtenRemainderIntOp::create(rewriter, loc, channel, numGroups);
    Value eqOrNot = AtenEqIntOp::create(rewriter, loc, remainder, cstZero);
    RuntimeAssertOp::create(
        rewriter, loc, eqOrNot,
        rewriter.getStringAttr("the number of channels must be divisible by "
                               "the number of groups"));

    // Reshape the input tensor to (N, numGroups, -1) to apply normalization.
    int64_t numGroupsInt;
    if (!matchPattern(numGroups, m_TorchConstantInt(&numGroupsInt)))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: num_groups must be a constant int");

    SmallVector<Value> newShape;
    SmallVector<int64_t> inputShapeInt{inputType.getSizes()};
    SmallVector<int64_t> reshapeInputShape{inputShapeInt[0], numGroupsInt};
    int64_t reshapeInputLastDim = 1;
    for (size_t i = 1; i < inputShapeInt.size(); i++) {
      if (inputShapeInt[i] == Torch::kUnknownSize) {
        reshapeInputLastDim = Torch::kUnknownSize;
        break;
      }
      reshapeInputLastDim *= inputShapeInt[i];
    }
    reshapeInputLastDim = reshapeInputLastDim == Torch::kUnknownSize
                              ? reshapeInputLastDim
                              : reshapeInputLastDim / numGroupsInt;
    reshapeInputShape.push_back(reshapeInputLastDim);

    newShape.push_back(AtenSizeIntOp::create(rewriter, loc, input, cstZero));
    newShape.push_back(numGroups);
    newShape.push_back(cstNegtiveOne);
    Type reshapeInputType = inputType.getWithSizesAndDtype(
        reshapeInputShape, inputType.getOptionalDtype());
    Value reshapedInput = AtenViewOp::create(
        rewriter, loc, reshapeInputType, input,
        PrimListConstructOp::create(rewriter, loc,
                                    Torch::ListType::get(IntType::get(context)),
                                    newShape));

    // Now we proceed with the normalization steps across the 'groupSize'
    // Compute the mean and variance for each group
    Value dimList = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        ArrayRef<Value>{cstNegtiveOne});

    reshapeInputShape[2] = 1;
    Type reductionType = inputType.getWithSizesAndDtype(
        reshapeInputShape, inputType.getOptionalDtype());
    auto mean =
        AtenMeanDimOp::create(rewriter, loc, reductionType, reshapedInput,
                              /*dims=*/dimList, /*keepdim=*/cstTrue,
                              /*dtype=*/none);
    auto var = AtenVarDimOp::create(rewriter, loc, reductionType, reshapedInput,
                                    /*dims=*/dimList, /*unbiased=*/cstFalse,
                                    /*keepdim=*/cstTrue);

    // Compute the normalized output: (input - mean) * rsqrt(var + eps)
    auto varPlusEps =
        AtenAddScalarOp::create(rewriter, loc, reductionType, var, eps,
                                /*alpha=*/cstOne);
    auto invStd = AtenRsqrtOp::create(rewriter, loc, reductionType, varPlusEps);
    auto inputSubMean = AtenSubTensorOp::create(
        rewriter, loc, reshapeInputType, reshapedInput, mean, /*alpha=*/cstOne);
    auto normalizedOutput = AtenMulTensorOp::create(
        rewriter, loc, reshapeInputType, inputSubMean, invStd);

    // Reshape normalized output back to the original input shape
    auto inputShape = AtenSizeOp::create(
        rewriter, loc, Torch::ListType::get(IntType::get(context)), input);
    auto reshapedOutput = AtenViewOp::create(
        rewriter, loc, inputType, normalizedOutput, /*shape=*/inputShape);

    // Apply weight and bias if they are not None
    // Reshape weight and bias to C,1,1,...
    SmallVector<Value> viewShape = {channel};
    SmallVector<int64_t> viewShapeInt{inputShapeInt[1]};
    for (unsigned i = 2; i < inputType.getSizes().size(); i++) {
      viewShape.push_back(cstOne);
      viewShapeInt.push_back(1);
    }
    Value viewShapeSizeList = PrimListConstructOp::create(
        rewriter, loc, ListType::get(IntType::get(context)), viewShape);

    Type viewType = inputType.getWithSizesAndDtype(
        viewShapeInt, inputType.getOptionalDtype());
    Value groupNormOutput = reshapedOutput;
    if (!isa<Torch::NoneType>(weight.getType())) {
      auto weightReshaped = AtenViewOp::create(rewriter, loc, viewType, weight,
                                               /*shape=*/viewShapeSizeList);
      groupNormOutput = AtenMulTensorOp::create(
          rewriter, loc, inputType, groupNormOutput, weightReshaped);
    }
    if (!isa<Torch::NoneType>(bias.getType())) {
      auto biasReshaped = AtenViewOp::create(rewriter, loc, viewType, bias,
                                             /*shape=*/viewShapeSizeList);
      groupNormOutput = AtenAddTensorOp::create(rewriter, loc, inputType,
                                                groupNormOutput, biasReshaped,
                                                /*alpha=*/cstOne);
    }

    Value squeezedMean =
        AtenSqueezeDimOp::create(rewriter, loc, meanType, mean, cstNegtiveOne);
    Value squeezedRsqrtVar = AtenSqueezeDimOp::create(
        rewriter, loc, rsqrtVarType, invStd, cstNegtiveOne);

    rewriter.replaceOp(
        op, ArrayRef<Value>{groupNormOutput, squeezedMean, squeezedRsqrtVar});

    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.native_batch_norm` into primitive Torch ops.
//
// Input shape: (N, C, D?, H?, W?). Statistics are over all axes except C.
//
// Training mode (training=true):
//   Computes batch mean/var, normalizes with them, returns (output, mean,
//   invstd).
//
// Inference mode (training=false):
//   Normalizes with provided running_mean/running_var (must not be None).
//   Returns (output, empty, empty) — result1/result2 are unused in inference.
class DecomposeAtenNativeBatchNormOp
    : public OpRewritePattern<AtenNativeBatchNormOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNativeBatchNormOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();
    Value input = op.getInput();
    Value weight = op.getWeight();
    Value bias = op.getBias();
    Value runningMean = op.getRunningMean();
    Value runningVar = op.getRunningVar();
    Value eps = op.getEps();

    bool training = false;
    if (!matchPattern(op.getTraining(), m_TorchConstantBool(&training)))
      return rewriter.notifyMatchFailure(op,
                                         "training must be a constant bool");

    // Input shape is (N, C, D?, H?, W?); rank must be >= 2.
    std::optional<unsigned> maybeInputRank = getTensorRank(input);
    if (!maybeInputRank || *maybeInputRank < 2)
      return rewriter.notifyMatchFailure(
          op, "input must have rank greater than or equal to 2");
    unsigned inputRank = *maybeInputRank;

    // In inference mode, running stats must be present and rank-1.
    if (!training) {
      if (isa<Torch::NoneType>(runningMean.getType()) ||
          isa<Torch::NoneType>(runningVar.getType()))
        return rewriter.notifyMatchFailure(
            op, "running stats must not be None in inference mode");
      std::optional<unsigned> rmRank = getTensorRank(runningMean);
      std::optional<unsigned> rvRank = getTensorRank(runningVar);
      if (!rmRank || !rvRank || *rmRank != 1 || *rvRank != 1)
        return rewriter.notifyMatchFailure(
            op, "expected runningMean and runningVar to be rank 1");
    }

    // Check weight and bias ranks upfront before creating any ops.
    if (!isa<Torch::NoneType>(weight.getType())) {
      std::optional<unsigned> weightRank = getTensorRank(weight);
      if (!weightRank || *weightRank != 1)
        return rewriter.notifyMatchFailure(op, "expected weight to be rank 1");
    }
    if (!isa<Torch::NoneType>(bias.getType())) {
      std::optional<unsigned> biasRank = getTensorRank(bias);
      if (!biasRank || *biasRank != 1)
        return rewriter.notifyMatchFailure(op, "expected bias to be rank 1");
    }

    auto inputType = dyn_cast<BaseTensorType>(input.getType());
    if (!inputType || !inputType.hasDtype())
      return rewriter.notifyMatchFailure(op, "expected input to have a dtype");
    Type originalDtype = inputType.getDtype();
    bool useF32Opmath = !training && originalDtype.isF16();
    if (useF32Opmath) {
      Type f32Type = rewriter.getF32Type();
      input = convertTensorToDtype(rewriter, loc, input, f32Type);
      runningMean = convertTensorToDtype(rewriter, loc, runningMean, f32Type);
      runningVar = convertTensorToDtype(rewriter, loc, runningVar, f32Type);
      if (!isa<Torch::NoneType>(weight.getType()))
        weight = convertTensorToDtype(rewriter, loc, weight, f32Type);
      if (!isa<Torch::NoneType>(bias.getType()))
        bias = convertTensorToDtype(rewriter, loc, bias, f32Type);
    }

    Value zero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value none = ConstantNoneOp::create(rewriter, loc);
    Value numFeatures = AtenSizeIntOp::create(rewriter, loc, input, one);

    Type dtype = cast<ValueTensorType>(input.getType()).getOptionalDtype();

    // Determine static channel size for type construction.
    int64_t channelSize = cast<BaseTensorType>(input.getType()).getSizes()[1];
    SmallVector<int64_t> bcShapeInts(inputRank, 1);
    bcShapeInts[1] = channelSize;
    Type bcType = ValueTensorType::get(context, bcShapeInts, dtype);
    Type statsType = ValueTensorType::get(context, {channelSize}, dtype);

    // Helper: unsqueeze a rank-1 [C] tensor to [1, C, 1, ..., 1] for
    // broadcast. This produces tensor.expand_shape-friendly reshape ops.
    auto unsqueezeForBC = [&](Value tensor) -> Value {
      Value cur = tensor;
      SmallVector<int64_t> shape = {1, channelSize};
      Type ty = ValueTensorType::get(context, shape, dtype);
      cur = AtenUnsqueezeOp::create(rewriter, loc, ty, cur, zero);
      for (unsigned i = 2; i < inputRank; ++i) {
        shape.push_back(1);
        ty = ValueTensorType::get(context, shape, dtype);
        Value dimVal =
            ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(i));
        cur = AtenUnsqueezeOp::create(rewriter, loc, ty, cur, dimVal);
      }
      return cur;
    };

    // meanBC and invstdBC are broadcast-shaped tensors used for normalization.
    // meanOut and invstdOut are the [C]-shaped result1/result2 outputs.
    Value meanBC, invstdBC, meanOut, invstdOut;

    if (training) {
      // Reduction dims: [0, 2, 3, ..., inputRank-1] — all axes except C.
      SmallVector<Value> dimVals;
      dimVals.push_back(zero);
      for (unsigned i = 2; i < inputRank; ++i)
        dimVals.push_back(ConstantIntOp::create(rewriter, loc,
                                                rewriter.getI64IntegerAttr(i)));
      Value dimList = PrimListConstructOp::create(
          rewriter, loc, ListType::get(IntType::get(context)), dimVals);
      Value cstFalse =
          ConstantBoolOp::create(rewriter, loc, rewriter.getBoolAttr(false));

      // batch_mean = mean(input, dims, keepdim=false)
      Value batchMean = AtenMeanDimOp::create(rewriter, loc, statsType, input,
                                              dimList, cstFalse, none);
      // batch_var = var(input, dims, unbiased=false) — biased for normalization
      Value batchVar = AtenVarDimOp::create(rewriter, loc, statsType, input,
                                            dimList, cstFalse, cstFalse);
      // batch_invstd = rsqrt(batch_var + eps)
      Value batchVarEps =
          AtenAddScalarOp::create(rewriter, loc, statsType, batchVar, eps, one);
      Value batchInvstd =
          AtenRsqrtOp::create(rewriter, loc, statsType, batchVarEps);

      meanBC = unsqueezeForBC(batchMean);
      invstdBC = unsqueezeForBC(batchInvstd);
      // result1/result2 are the batch mean and invstd.
      meanOut = batchMean;
      invstdOut = batchInvstd;
    } else {
      // Inference: normalize with running stats.
      meanBC = unsqueezeForBC(runningMean);
      Value runningVarBC = unsqueezeForBC(runningVar);
      Value varEps = AtenAddScalarOp::create(rewriter, loc, bcType,
                                             runningVarBC, eps, one);
      invstdBC = AtenRsqrtOp::create(rewriter, loc, bcType, varEps);

      // result1/result2 are empty [C] tensors in inference mode.
      Type listTy = Torch::ListType::get(IntType::get(context));
      Value numFeaturesList =
          PrimListConstructOp::create(rewriter, loc, listTy, numFeatures);
      meanOut = AtenEmptyMemoryFormatOp::create(rewriter, loc, op.getType(1),
                                                numFeaturesList, none, none,
                                                none, none, none);
      invstdOut = AtenEmptyMemoryFormatOp::create(rewriter, loc, op.getType(2),
                                                  numFeaturesList, none, none,
                                                  none, none, none);
    }

    // output = (input - mean) * invstd
    Value inputSubMean = AtenSubTensorOp::create(rewriter, loc, input.getType(),
                                                 input, meanBC, one);
    Value normalizedInput = AtenMulTensorOp::create(
        rewriter, loc, input.getType(), inputSubMean, invstdBC);

    // Optionally apply weight and bias, each unsqueezed to [1, C, 1, ..., 1].
    Value batchNormOutput = normalizedInput;
    if (!isa<Torch::NoneType>(weight.getType())) {
      Value weightBC = unsqueezeForBC(weight);
      batchNormOutput = AtenMulTensorOp::create(
          rewriter, loc, batchNormOutput.getType(), batchNormOutput, weightBC);
    }
    if (!isa<Torch::NoneType>(bias.getType())) {
      Value biasBC = unsqueezeForBC(bias);
      batchNormOutput =
          AtenAddTensorOp::create(rewriter, loc, batchNormOutput.getType(),
                                  batchNormOutput, biasBC, one);
    }

    if (useF32Opmath)
      batchNormOutput =
          convertTensorToDtype(rewriter, loc, batchNormOutput, originalDtype);

    rewriter.replaceOp(op, {batchNormOutput, meanOut, invstdOut});
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.batch_norm` into `aten.native_batch_norm`.
// The only difference is that `aten.batch_norm` has an extra `cudnn_enabled`
// argument (which is dropped) and returns a single tensor instead of three.
class DecomposeAtenBatchNormOp : public OpRewritePattern<AtenBatchNormOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenBatchNormOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();
    Type dtype =
        cast<ValueTensorType>(op.getInput().getType()).getOptionalDtype();
    std::vector<int64_t> meanInvStdShape{kUnknownSize};
    Type meanInvStdType = ValueTensorType::get(context, meanInvStdShape, dtype);
    auto nativeBatchNorm = AtenNativeBatchNormOp::create(
        rewriter, loc, op.getType(), meanInvStdType, meanInvStdType,
        op.getInput(), op.getWeight(), op.getBias(), op.getRunningMean(),
        op.getRunningVar(), op.getTraining(), op.getMomentum(), op.getEps());
    rewriter.replaceOp(op, nativeBatchNorm.getResult(0));
    return success();
  }
};
} // namespace

// Decompse `Aten_UnsafeViewOp` into `AtenViewOp`. UnsafeView() differs from
// view() in that the returned tensor isn't treated as a view for the purposes
// of automatic differentiation.  It's only safe to use if the `self` tensor is
// temporary. For example, the viewed tensor here (a + b) is discarded
// immediately after viewing:
//
//  res = UnsafeView(a + b, size);
//
// This is a hack because in-place operations on tensors treated like views
// can be much more expensive than the same operations on non-view tensors.

// Refer to
// https://github.com/pytorch/pytorch/blob/364055b2771ecf9b54f1d67a8bf44bb5496476d4/aten/src/ATen/native/TensorShape.cpp#L2072
namespace {
class DecomposeAten_UnsafeViewOp : public OpRewritePattern<Aten_UnsafeViewOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(Aten_UnsafeViewOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<AtenViewOp>(op, op.getType(), op.getSelf(),
                                            op.getSize());
    return success();
  }
};
} // namespace

// In PyTorch, ReshapeAlias just uses an already computed stride.
// See
// https://github.com/pytorch/pytorch/blob/d8c31a819d4a65e732b5901e3b994e1869851f1a/aten/src/ATen/native/TensorShape.cpp#L1153
// Note that this is the same decomposition as in AOTAutograd
// https://github.com/pytorch/functorch/blob/a3042d94e616d4143813668b1372d9d4545be14e/functorch/Src/aotAutograd.py#L104
namespace {
class DecomposeAten_ReshapeAliasOp
    : public OpRewritePattern<Aten_ReshapeAliasOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(Aten_ReshapeAliasOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<AtenViewOp>(op, op.getType(), op.getSelf(),
                                            op.getSize());
    return success();
  }
};
} // namespace

namespace {
// Decompose constant tensor like ops.
template <typename OpTy, typename NewOpTy>
class DecomposeConstantTensorNewLikeOp : public OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    Value dtype = op.getDtype();
    if (isa<Torch::NoneType>(dtype.getType())) {
      BaseTensorType tensorType = cast<BaseTensorType>(op.getSelf().getType());
      if (!tensorType.hasDtype()) {
        return rewriter.notifyMatchFailure(
            op, "expected input tensor to have a dtype");
      }
      dtype =
          getDtypeIntValueForType(rewriter, op.getLoc(), tensorType.getDtype());
    }
    rewriter.replaceOpWithNewOp<NewOpTy>(op, op.getType(), op.getSize(), dtype,
                                         op.getLayout(), op.getDevice(),
                                         op.getPinMemory());
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.full` op into `aten.broadcastTo`
class DecomposeAtenFullOp : public OpRewritePattern<AtenFullOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFullOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    BaseTensorType outTy = cast<BaseTensorType>(op.getType());
    if (!outTy.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "expected result type to have a dtype");
    }
    SmallVector<int64_t> empty;
    auto dtype =
        getTypeForTorchType(op.getContext(), op.getFillValue().getType());
    Type tensorType = outTy.getWithSizesAndDtype(llvm::ArrayRef(empty), dtype);
    Value fillVal = PrimNumToTensorScalarOp::create(rewriter, loc, tensorType,
                                                    op.getFillValue());
    fillVal = convertTensorToDtype(rewriter, loc, fillVal, outTy.getDtype());
    rewriter.replaceOpWithNewOp<AtenBroadcastToOp>(op, op.getType(), fillVal,
                                                   op.getSize());
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.linear` op into `aten.matmul` and `aten.add` ops.
class DecomposeAtenLinearOp : public OpRewritePattern<AtenLinearOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLinearOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getInput();
    Value weight = op.getWeight();
    Value bias = op.getBias();

    BaseTensorType inputType = cast<BaseTensorType>(input.getType());
    if (!inputType.hasSizes())
      return rewriter.notifyMatchFailure(op, "expected input to have sizes");

    BaseTensorType weightType = cast<BaseTensorType>(weight.getType());
    if (!weightType.hasSizes())
      return rewriter.notifyMatchFailure(op, "expected weight to have sizes");

    auto transposeWeight = [&]() -> Value {
      SmallVector<int64_t> transposeShape =
          llvm::to_vector(llvm::reverse(weightType.getSizes()));
      Type transposeType = weightType.getWithSizesAndDtype(
          llvm::ArrayRef(transposeShape), weightType.getOptionalDtype());
      Value transposeWeight =
          AtenTOp::create(rewriter, loc, transposeType, weight);
      return transposeWeight;
    };

    if (isa<Torch::NoneType>(bias.getType())) {
      auto weightRank = weightType.getSizes().size();
      if (weightRank > 2 || weightRank <= 0)
        return rewriter.notifyMatchFailure(
            op, "expected weight's rank <= 2 && >= 1");
      if (weightRank == 1) {
        rewriter.replaceOpWithNewOp<AtenMatmulOp>(op, op.getType(), input,
                                                  weight);
        return success();
      } else if (weightRank == 2) {
        rewriter.replaceOpWithNewOp<AtenMatmulOp>(op, op.getType(), input,
                                                  transposeWeight());
        return success();
      }
      llvm_unreachable("unsupported weightRank");
    } else {
      BaseTensorType biasType = cast<BaseTensorType>(bias.getType());
      if (!biasType.hasSizes() || biasType.getSizes().size() != 1)
        return rewriter.notifyMatchFailure(op, "expected bias to be rank 1");

      // `weight` must be a rank 2 matrix.
      auto weightRank = weightType.getSizes().size();
      if (weightRank != 2)
        return rewriter.notifyMatchFailure(op,
                                           "expected weight to be a rank 2");

      Value matmul = AtenMatmulOp::create(rewriter, loc, op.getType(), input,
                                          transposeWeight());
      Value alpha =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
      rewriter.replaceOpWithNewOp<AtenAddTensorOp>(op, op.getType(), matmul,
                                                   op.getBias(), alpha);
      return success();
    }
  }
};
} // namespace

namespace {
// Decompose `aten.bilinear` op into `aten._trilinear` and `aten.add` ops.
class DecomposeAtenBilinearOp : public OpRewritePattern<AtenBilinearOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenBilinearOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input1 = op.getInput1();
    Value input2 = op.getInput2();
    Value weight = op.getWeight();
    Value bias = op.getBias();

    BaseTensorType inputType1 = cast<BaseTensorType>(input1.getType());
    BaseTensorType inputType2 = cast<BaseTensorType>(input2.getType());
    if (!inputType1.hasSizes() || !inputType2.hasSizes())
      return rewriter.notifyMatchFailure(op, "expected input to have sizes");
    if (inputType1.getSizes().empty() || inputType2.getSizes().empty())
      return rewriter.notifyMatchFailure(op,
                                         "expected input to have rank >= 1");

    BaseTensorType weightType = cast<BaseTensorType>(weight.getType());
    if (!weightType.hasSizes())
      return rewriter.notifyMatchFailure(op, "expected weight to have sizes");
    // `weight` must be a rank 3 matrix.
    ArrayRef<int64_t> weightSizes = weightType.getSizes();
    if (weightSizes.size() != 3)
      return rewriter.notifyMatchFailure(op, "expected weight to be a rank 3");

    if (!isa<Torch::NoneType>(bias.getType())) {
      BaseTensorType biasType = cast<BaseTensorType>(bias.getType());
      if (!biasType.hasSizes() || biasType.getSizes().size() != 1)
        return rewriter.notifyMatchFailure(op, "expected bias to be rank 1");
    }

    // Generate `aten._trilinear` op. `aten.bilinear` is a special case of
    // `aten._trilinear`:
    // aten._trilinear(input1, weight, input2, {n,n+2}, {0,...,n-1}, {n,n+1},
    // {n+1,n+2}) where `n` equals rank(input1) - 1.
    unsigned n = inputType1.getSizes().size() - 1;
    Type intListType =
        Torch::ListType::get(Torch::IntType::get(op.getContext()));
    Value n0 =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(n));
    Value n1 =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(n + 1));
    Value n2 =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(n + 2));
    Value expand1 = PrimListConstructOp::create(rewriter, loc, intListType,
                                                SmallVector<Value>{n0, n2});
    Value expand2 = PrimListConstructOp::create(rewriter, loc, intListType,
                                                SmallVector<Value>{n0, n1});
    SmallVector<Value> expandWeightValue;
    for (unsigned i = 0; i < n; i++) {
      Value value =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(i));
      expandWeightValue.push_back(value);
    }
    Value expandWeight = PrimListConstructOp::create(rewriter, loc, intListType,
                                                     expandWeightValue);
    Value sumDimList = PrimListConstructOp::create(rewriter, loc, intListType,
                                                   SmallVector<Value>{n1, n2});
    Value constOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value trilinear = Aten_TrilinearOp::create(
        rewriter, loc, op.getType(), input1, weight, input2, expand1,
        expandWeight, expand2, sumDimList, constOne);

    if (isa<Torch::NoneType>(bias.getType())) {
      rewriter.replaceOp(op, trilinear);
      return success();
    }
    rewriter.replaceOpWithNewOp<AtenAddTensorOp>(op, op.getType(), trilinear,
                                                 bias, constOne);
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.mish` op into `aten.tanh` and `aten.softplus` ops.
// Mish(x) = x * Tanh(Softplus(x))
class DecomposeAtenMishOp : public OpRewritePattern<AtenMishOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenMishOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    Type type = op.getType();

    auto inputType = cast<BaseTensorType>(input.getType());
    if (!inputType.hasDtype())
      return rewriter.notifyMatchFailure(op, "Dtype not present");

    Type dType = inputType.getDtype();
    // Form default Value tensors for `beta` and `threshold` operands
    // of `aten.softplus` op.
    Value beta = getConstantWithGivenDtypeAndValue(rewriter, loc, 1.0, dType);
    Value threshold =
        getConstantWithGivenDtypeAndValue(rewriter, loc, 20.0, dType);
    Value softplusOp =
        AtenSoftplusOp::create(rewriter, loc, type, input, beta, threshold);
    Value tanhOp = AtenTanhOp::create(rewriter, loc, type, softplusOp);
    rewriter.replaceOpWithNewOp<AtenMulTensorOp>(op, type, input, tanhOp);
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.fullLike` op into `aten.emptyLike` and `aten.fill` ops.
class DecomposeAtenFullLikeOp : public OpRewritePattern<AtenFullLikeOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFullLikeOp op,
                                PatternRewriter &rewriter) const override {
    BaseTensorType outTy = cast<BaseTensorType>(op.getType());
    if (!outTy.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "expected result type to have a dtype");
    }
    SmallVector<int64_t> empty;
    auto dtype =
        getTypeForTorchType(op.getContext(), op.getFillValue().getType());
    Type tensorType = outTy.getWithSizesAndDtype(llvm::ArrayRef(empty), dtype);
    Value fillVal = PrimNumToTensorScalarOp::create(
        rewriter, op.getLoc(), tensorType, op.getFillValue());
    fillVal =
        convertTensorToDtype(rewriter, op.getLoc(), fillVal, outTy.getDtype());
    rewriter.replaceOpWithNewOp<AtenExpandAsOp>(op, op.getType(), fillVal,
                                                op.getSelf());
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.new_full` op into `aten.full` op.
class DecomposeAtenNewFullOp : public OpRewritePattern<AtenNewFullOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNewFullOp op,
                                PatternRewriter &rewriter) const override {
    Value dtype = op.getDtype();
    if (isa<Torch::NoneType>(dtype.getType())) {
      BaseTensorType tensorType = cast<BaseTensorType>(op.getSelf().getType());
      if (!tensorType.hasDtype()) {
        return rewriter.notifyMatchFailure(
            op, "expected input tensor to have a dtype");
      }
      dtype =
          getDtypeIntValueForType(rewriter, op.getLoc(), tensorType.getDtype());
    }
    rewriter.replaceOpWithNewOp<AtenFullOp>(
        op, op.getType(), op.getSize(), op.getFillValue(), dtype,
        op.getLayout(), op.getDevice(), op.getPinMemory());

    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenExpandAsOp : public OpRewritePattern<AtenExpandAsOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenExpandAsOp op,
                                PatternRewriter &rewriter) const override {

    auto sizeListType =
        Torch::ListType::get(Torch::IntType::get(op.getContext()));
    Value sizeList =
        AtenSizeOp::create(rewriter, op.getLoc(), sizeListType, op.getOther());
    rewriter.replaceOpWithNewOp<AtenBroadcastToOp>(op, op.getType(),
                                                   op.getSelf(), sizeList);
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.ToCopy` op into `valsem.aten.copy` op.
class DecomposeAten_ToCopyOp : public OpRewritePattern<Aten_ToCopyOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(Aten_ToCopyOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = cast<BaseTensorType>(op.getType());
    if (!resultType.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "expected result type to have a dtype");
    }
    Type resultDtype = resultType.getDtype();
    Value zero = getConstantWithGivenDtypeAndValue(rewriter, op.getLoc(), 0.0,
                                                   resultDtype);
    Value emptyTensor = AtenFullLikeOp::create(
        rewriter, op.getLoc(), op.getType(), op.getSelf(), zero, op.getDtype(),
        op.getLayout(), op.getDevice(), op.getPinMemory(),
        op.getMemoryFormat());
    rewriter.replaceOpWithNewOp<AtenCopyOp>(op, op.getType(), emptyTensor,
                                            op.getSelf(), op.getNonBlocking());
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.copy` op into `aten.to.dtype` and `aten.expand_as`.
class DecomposeAtenCopyOp : public OpRewritePattern<AtenCopyOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenCopyOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = cast<BaseTensorType>(op.getType());
    if (!resultType.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "expected result type to have a dtype");
    }
    auto srcTy = cast<BaseTensorType>(op.getSrc().getType());
    if (!srcTy.hasSizes() || !srcTy.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "expected src type to have a known rank and dtype");
    }
    Type resultDtype = resultType.getDtype();
    Value srcToDtype =
        convertTensorToDtype(rewriter, op.getLoc(), op.getSrc(), resultDtype);
    rewriter.replaceOpWithNewOp<AtenExpandAsOp>(op, op.getType(), srcToDtype,
                                                op.getSelf());
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.newEmpty` op into `aten.empty.memoryFormat` op.
class DecomposeAtenNewEmptyOp : public OpRewritePattern<AtenNewEmptyOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNewEmptyOp op,
                                PatternRewriter &rewriter) const override {
    Value noneVal = ConstantNoneOp::create(rewriter, op.getLoc());
    FailureOr<Value> dtype = getDtypeFromOp(rewriter, op);
    if (failed(dtype)) {
      return rewriter.notifyMatchFailure(
          op, "could not determine dtype from the op.");
    }
    rewriter.replaceOpWithNewOp<AtenEmptyMemoryFormatOp>(
        op, op.getType(), op.getSize(), *dtype, op.getLayout(), op.getDevice(),
        op.getPinMemory(), /*memoryFormat=*/noneVal);
    return success();
  }
};
} // namespace

namespace {
// Returns the pads of the circular pad `op` if it can be decomposed into
// slices and a concatenation, and failure otherwise.
FailureOr<SmallVector<int64_t>> getCircularPads(AtenPadOp op,
                                                PatternRewriter &rewriter) {
  SmallVector<int64_t> padInts;
  if (!matchPattern(op.getPad(), m_TorchListOfConstantInts(padInts)))
    return rewriter.notifyMatchFailure(op,
                                       "circular mode requires constant pads");
  auto selfTy = cast<BaseTensorType>(op.getSelf().getType());
  if (!selfTy.hasSizes())
    return rewriter.notifyMatchFailure(op, "expected a ranked input");
  ArrayRef<int64_t> sizes = selfTy.getSizes();
  int64_t rank = sizes.size();
  int64_t numPadDims = padInts.size() / 2;
  if (numPadDims > rank)
    return rewriter.notifyMatchFailure(op, "more padded dims than input dims");
  for (int64_t i = 0; i < numPadDims; ++i) {
    int64_t left = padInts[2 * i];
    int64_t right = padInts[2 * i + 1];
    if (left == 0 && right == 0)
      continue;
    // A dynamic dim size cannot be checked, so the pads are assumed valid.
    int64_t size = sizes[rank - 1 - i];
    if (size == kUnknownSize)
      continue;
    // Negative pads crop the dim, and positive pads then wrap the cropped dim
    // at most once.
    int64_t croppedSize =
        size - std::max<int64_t>(-left, 0) - std::max<int64_t>(-right, 0);
    if (croppedSize < 0)
      return rewriter.notifyMatchFailure(
          op, "negative pads must not crop more than the dim size");
    if (left > croppedSize || right > croppedSize)
      return rewriter.notifyMatchFailure(
          op, "circular pads must not exceed the cropped dim size");
  }
  return padInts;
}

// Decompose `aten.pad` by mode: `constant` into `aten.constant_pad_nd`,
// `reflect` and `replicate` into the matching 1d/2d/3d pad op, and
// `circular` into `aten.slice` and `aten.cat` along each padded dim.
class DecomposeAtenPadOp : public OpRewritePattern<AtenPadOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenPadOp op,
                                PatternRewriter &rewriter) const override {
    std::string mode;
    if (!matchPattern(op.getMode(), m_TorchConstantStr(mode)))
      return rewriter.notifyMatchFailure(op, "mode must be a constant string");

    if (mode == "constant") {
      Value value = op.getValue();
      if (isa<Torch::OptionalType>(value.getType()))
        return rewriter.notifyMatchFailure(op, "optional type not supported");
      if (isa<Torch::NoneType>(value.getType()))
        value = Torch::ConstantFloatOp::create(rewriter, op.getLoc(),
                                               rewriter.getF64FloatAttr(0));

      rewriter.replaceOpWithNewOp<AtenConstantPadNdOp>(
          op, op.getType(), op.getSelf(), op.getPad(), value);
      return success();
    }

    SmallVector<Value> padValues;
    if (!getListConstructElements(op.getPad(), padValues))
      return failure();
    SmallVector<int64_t> padInts;
    Value usefulPads = op.getPad();
    uint64_t usefulPadIndexEnd = padValues.size();

    // try to reduce the number of padding dims if possible
    if (matchPattern(op.getPad(), m_TorchListOfConstantInts(padInts))) {
      if ((padInts.size() % 2) == 1)
        return rewriter.notifyMatchFailure(op,
                                           "expected an even number of pads");

      // The pads are (start, end) pairs, last dim first, so a trailing (0, 0)
      // pair leaves a leading dim unpadded. Drop those pairs. When every pair
      // is (0, 0), no dim is padded and the pad is removed.
      while (usefulPadIndexEnd >= 2 && padInts[usefulPadIndexEnd - 1] == 0 &&
             padInts[usefulPadIndexEnd - 2] == 0)
        usefulPadIndexEnd -= 2;
      if (usefulPadIndexEnd == 0) {
        rewriter.replaceOpWithNewOp<Torch::TensorStaticInfoCastOp>(
            op, op.getType(), op.getSelf());
        return success();
      }
    }

    uint64_t numPadDims = usefulPadIndexEnd / 2;

    // Decompose circular padding of each padded dim d into
    //   cat([x[n-left:n], x, x[0:right]], d)
    // where n is the size of d, and left and right are the pads added at the
    // start and end of d. A negative pad first crops x along d, and the
    // positive pads then wrap the cropped x.
    if (mode == "circular") {
      FailureOr<SmallVector<int64_t>> circularPads =
          getCircularPads(op, rewriter);
      if (failed(circularPads))
        return failure();
      auto selfTy = cast<BaseTensorType>(op.getSelf().getType());
      SmallVector<int64_t> sizes(selfTy.getSizes());
      int64_t rank = sizes.size();

      Location loc = op.getLoc();
      auto getTypeWithDimSize = [&](int64_t dim, int64_t size) {
        SmallVector<int64_t> newSizes(sizes);
        newSizes[dim] = size;
        return selfTy.getWithSizesAndDtype(newSizes, selfTy.getOptionalDtype());
      };
      auto getConstantInt = [&](int64_t value) -> Value {
        return ConstantIntOp::create(rewriter, loc,
                                     rewriter.getI64IntegerAttr(value));
      };
      Value none = ConstantNoneOp::create(rewriter, loc);
      Value one = getConstantInt(1);
      Value result = op.getSelf();
      for (uint64_t i = 0; i < numPadDims; ++i) {
        const int64_t left = (*circularPads)[2 * i];
        const int64_t right = (*circularPads)[2 * i + 1];
        if (left == 0 && right == 0)
          continue;
        int64_t dim = rank - 1 - i;
        Value dimValue = getConstantInt(dim);
        // The trimmed pad list ends with a nonzero pair, so the last iteration
        // always runs, and its last op produces the op's result type.
        bool isLastDim = i + 1 == numPadDims;
        auto addToDimSize = [&](int64_t delta) {
          if (sizes[dim] != kUnknownSize)
            sizes[dim] += delta;
        };

        int64_t cropStart = std::max<int64_t>(-left, 0);
        int64_t cropEnd = std::max<int64_t>(-right, 0);
        int64_t wrapLeft = std::max<int64_t>(left, 0);
        int64_t wrapRight = std::max<int64_t>(right, 0);
        if (cropStart > 0 || cropEnd > 0) {
          addToDimSize(-cropStart - cropEnd);
          Type cropType = isLastDim && wrapLeft == 0 && wrapRight == 0
                              ? op.getType()
                              : getTypeWithDimSize(dim, sizes[dim]);
          Value cropEndValue = cropEnd > 0 ? getConstantInt(-cropEnd) : none;
          result = AtenSliceTensorOp::create(
              rewriter, loc, cropType, result, dimValue,
              getConstantInt(cropStart), cropEndValue, one);
        }
        if (wrapLeft == 0 && wrapRight == 0)
          continue;

        SmallVector<Value> parts;
        if (wrapLeft > 0)
          parts.push_back(AtenSliceTensorOp::create(
              rewriter, loc, getTypeWithDimSize(dim, wrapLeft), result,
              dimValue, getConstantInt(-wrapLeft), none, one));
        parts.push_back(result);
        if (wrapRight > 0)
          parts.push_back(AtenSliceTensorOp::create(
              rewriter, loc, getTypeWithDimSize(dim, wrapRight), result,
              dimValue, getConstantInt(0), getConstantInt(wrapRight), one));
        Value list = PrimListConstructOp::create(
            rewriter, loc,
            Torch::ListType::get(getTypeWithDimSize(dim, kUnknownSize)), parts);
        addToDimSize(wrapLeft + wrapRight);
        Type catType =
            isLastDim ? op.getType() : getTypeWithDimSize(dim, sizes[dim]);
        result = AtenCatOp::create(rewriter, loc, catType, list, dimValue);
      }
      rewriter.replaceOp(op, result);
      return success();
    }

    if (mode != "reflect" && mode != "replicate")
      return rewriter.notifyMatchFailure(op, "unsupported mode: " + mode);
    if (numPadDims < 1 || numPadDims > 3)
      return rewriter.notifyMatchFailure(
          op, "unsupported number of dims for '" + mode +
                  "' mode: " + std::to_string(numPadDims));

    // make a new list of padding ints if dimensionality reduction can be
    // performed
    if (usefulPadIndexEnd < padValues.size()) {
      ArrayRef<Value> usefulPadValues(padValues.begin(),
                                      padValues.begin() + usefulPadIndexEnd);
      usefulPads = PrimListConstructOp::create(
          rewriter, op.getLoc(),
          rewriter.getType<Torch::ListType>(rewriter.getType<Torch::IntType>()),
          usefulPadValues);
    }

    if (mode == "reflect") {
      // only support for relectionpad 1d and 2d
      switch (numPadDims) {
      case 1:
        rewriter.replaceOpWithNewOp<AtenReflectionPad1dOp>(
            op, op.getType(), op.getSelf(), usefulPads);
        break;
      case 2:
        rewriter.replaceOpWithNewOp<AtenReflectionPad2dOp>(
            op, op.getType(), op.getSelf(), usefulPads);
        break;
      default: // numPadDims is 3
        rewriter.replaceOpWithNewOp<AtenReflectionPad3dOp>(
            op, op.getType(), op.getSelf(), usefulPads);
      }
      return success();
    }

    // mode is "replicate"
    switch (numPadDims) {
    case 1:
      rewriter.replaceOpWithNewOp<AtenReplicationPad1dOp>(
          op, op.getType(), op.getSelf(), usefulPads);
      break;
    case 2:
      rewriter.replaceOpWithNewOp<AtenReplicationPad2dOp>(
          op, op.getType(), op.getSelf(), usefulPads);
      break;
    default: // numPadDims is 3
      rewriter.replaceOpWithNewOp<AtenReplicationPad3dOp>(
          op, op.getType(), op.getSelf(), usefulPads);
    }
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.to.dtypeLayout` op into `aten.to.dtype` op.
class DecomposeAtenToDtypeLayoutOp
    : public OpRewritePattern<AtenToDtypeLayoutOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenToDtypeLayoutOp op,
                                PatternRewriter &rewriter) const override {
    // TODO: Add support for pinMemory arg equal to `True`.
    if (!isa<Torch::NoneType>(op.getPinMemory().getType())) {
      bool pinMemory;
      if (!matchPattern(op.getPinMemory(), m_TorchConstantBool(&pinMemory)))
        return rewriter.notifyMatchFailure(
            op, "unimplemented: pinMemory must be a constant");
      else if (pinMemory)
        return rewriter.notifyMatchFailure(
            op, "unimplemented: pinMemory is expected to be false");
    }

    // TODO: Add support for device arg other than cpu.
    if (!isa<Torch::NoneType>(op.getDevice().getType())) {
      std::string device;
      if (!matchPattern(op.getDevice(), m_TorchConstantDevice(device)))
        return rewriter.notifyMatchFailure(
            op, "unimplemented: device must be a constant str");
      else if (device != "cpu")
        return rewriter.notifyMatchFailure(
            op, "unimplemented: device is expected to be cpu");
    }

    // TODO: Add support for non-strided layout.
    // torch.layout is by default strided i.e. 0.
    if (!isa<Torch::NoneType>(op.getLayout().getType())) {
      int64_t tensorLayout;
      if (!matchPattern(op.getLayout(), m_TorchConstantInt(&tensorLayout)))
        return rewriter.notifyMatchFailure(
            op, "unimplemented: layout must be a constant");
      else if (tensorLayout != torch_upstream::Layout::Strided)
        return rewriter.notifyMatchFailure(
            op, "unimplemented: layout is expected to be strided");
    }

    rewriter.replaceOpWithNewOp<AtenToDtypeOp>(
        op, op.getType(), op.getSelf(), op.getDtype(), op.getNonBlocking(),
        op.getCopy(), op.getMemoryFormat());
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.to.prim_Device` op into `aten.to.dtype` op.
class DecomposeAtenToPrimDeviceOp
    : public OpRewritePattern<AtenToPrimDeviceOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenToPrimDeviceOp op,
                                PatternRewriter &rewriter) const override {

    // Device information isn't relevant to torch-mlir, so we can drop that info
    // here.
    auto loc = op.getLoc();
    Value constNone = ConstantNoneOp::create(rewriter, loc);

    Value dtype = op.getDtype();
    if (isa<Torch::NoneType>(dtype.getType())) {
      dtype = Torch::PrimDtypeOp::create(rewriter, loc, op.getSelf());
    }
    rewriter.replaceOpWithNewOp<AtenToDtypeOp>(op, op.getType(), op.getSelf(),
                                               dtype, op.getNonBlocking(),
                                               op.getCopy(), constNone);

    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.to.device` op into `aten.to.dtype` op.
class DecomposeAtenToDeviceOp : public OpRewritePattern<AtenToDeviceOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenToDeviceOp op,
                                PatternRewriter &rewriter) const override {

    // Device information isn't relevant to torch-mlir, so we can drop that info
    // here.
    rewriter.replaceOpWithNewOp<AtenToDtypeOp>(
        op, op.getType(), op.getSelf(), op.getDtype(), op.getNonBlocking(),
        op.getCopy(), op.getMemoryFormat());

    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.adaptive_avg_pool1d` op into `aten.avg_pool1d`.
// Decompose `aten.adaptive_max_pool1d` op into `aten.max_pool1d_with_indices`
// or `aten.max_pool1d`.
//
// Only following two cases are supported:
//  1. inputSize = outputSize
//  2. outputSize = 1
template <typename AtenOpT>
class DecomposeAtenAdaptivePool1dOp : public OpRewritePattern<AtenOpT> {
  using OpRewritePattern<AtenOpT>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenOpT op,
                                PatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    MLIRContext *context = op.getContext();

    Value input = op.getSelf();
    std::optional<unsigned> maybeRank = getTensorRank(input);
    if (!maybeRank) {
      return rewriter.notifyMatchFailure(op, "expected input to have a rank");
    }
    unsigned rank = *maybeRank;
    Value sizeDim = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(rank - 1));
    Value inputSize = rewriter.createOrFold<AtenSizeIntOp>(loc, input, sizeDim);

    SmallVector<Value> outputShapeSizesTorchInt;
    getListConstructElements(op.getOutputSize(), outputShapeSizesTorchInt);
    Value outputSize = outputShapeSizesTorchInt[0];

    Value constantOne = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value constantZero = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value constantFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
    Value constantTrue = Torch::ConstantBoolOp::create(rewriter, loc, true);

    int64_t outputSizeInt;
    if (!matchPattern(outputSize, m_TorchConstantInt(&outputSizeInt))) {
      return rewriter.notifyMatchFailure(
          op, "the output size of adaptive pool1d must be a constant int");
    }

    SmallVector<Value, 1> kernelSize;
    if (outputSizeInt == 1) {
      kernelSize.push_back(inputSize);
    } else {
      if (!isAssumingStrictSymbolicShapes(rewriter)) {
        Value cond = AtenEqIntOp::create(rewriter, loc, inputSize, outputSize);
        RuntimeAssertOp::create(
            rewriter, loc, cond,
            "unimplemented: only support cases where input and output size are "
            "equal for non-unit output size");
      }
      kernelSize.push_back(constantOne);
    }

    Value kernelSizeList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
        kernelSize);
    Value strideList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
        ValueRange{constantOne});
    Value paddingSizeList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
        ValueRange{constantZero});

    if constexpr (std::is_same_v<AtenAdaptiveAvgPool1dOp, AtenOpT>) {
      rewriter.replaceOpWithNewOp<AtenAvgPool1dOp>(
          op, op.getType(), input, kernelSizeList, strideList, paddingSizeList,
          /*ceil_mode=*/constantFalse, /*count_include_pad=*/constantTrue);
      return success();
    } else if constexpr (std::is_same_v<AtenAdaptiveMaxPool1dOp, AtenOpT>) {
      Value dilationList = PrimListConstructOp::create(
          rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
          ValueRange{constantOne});
      if (op.getResult(1).use_empty()) {
        auto maxPool = AtenMaxPool1dOp::create(
            rewriter, loc, op.getType(0), input, kernelSizeList, strideList,
            paddingSizeList, dilationList,
            /*ceil_mode=*/constantFalse);
        rewriter.replaceOp(op, {maxPool.getResult(), Value()});
      } else {
        auto maxPool = AtenMaxPool1dWithIndicesOp::create(
            rewriter, loc, op.getType(0), op.getType(1), input, kernelSizeList,
            strideList, paddingSizeList, dilationList,
            /*ceil_mode=*/constantFalse);
        rewriter.replaceOp(op, maxPool.getResults());
      }
      return success();
    }
    return rewriter.notifyMatchFailure(
        op, "unimplemented: unsupported template op");
  }
};
} // namespace

namespace {
// Decompose `aten.adaptive_avg_pool2d` op into `aten.avg_pool2d` op.
// Decompose `aten.adaptive_max_pool2d` op into `aten.max_pool2d` or
// `aten.max_pool2d_with_indices` op.
//
// For AdaptiveAvgPool2d op, when the input size is an integer multiple of
// output size the kernelSize, stride and padding is calculated as follows:
// strideH = inH // outH
// strideW = inH // outH
// kernelH = inH - [(outH - 1) * strideH] = strideH
// kernelW = inW - [(outW - 1) * strideW] = strideW
// paddingH = 0, paddingW = 0
//
template <typename AtenOpT>
class DecomposeAtenAdaptivePool2dOp : public OpRewritePattern<AtenOpT> {
  using OpRewritePattern<AtenOpT>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenOpT op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();

    Value input = op.getSelf();
    std::optional<unsigned> maybeRank = getTensorRank(input);
    if (!maybeRank) {
      return rewriter.notifyMatchFailure(op, "expected input to have a rank");
    }
    unsigned rank = *maybeRank;
    SmallVector<Value, 2> inputHW;
    Value dimH = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(rank - 2));
    inputHW.push_back(
        /*inH=*/rewriter.createOrFold<AtenSizeIntOp>(loc, input, dimH));
    Value dimW = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(rank - 1));
    inputHW.push_back(
        /*inW=*/rewriter.createOrFold<AtenSizeIntOp>(loc, input, dimW));

    SmallVector<Value> outputShapeSizesTorchInt;
    getListConstructElements(op.getOutputSize(), outputShapeSizesTorchInt);

    // TODO: Add support for cases other than:
    // inH % outH != 0 or inW % outW != 0 where
    // the stride/kernel size is not fixed.
    // The following logic of stride/kernel size derivation is consistent
    // with torch/_decomp/decomposations.py:adaptive_avg_pool2d.
    Value constantZero = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value constantOne = Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value constantFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
    Value constantTrue = Torch::ConstantBoolOp::create(rewriter, loc, true);
    Value constantNone = Torch::ConstantNoneOp::create(rewriter, loc);

    SmallVector<Value, 2> strideSize;
    SmallVector<Value, 2> kernelSize;
    for (unsigned i = 0; i < inputHW.size(); i++) {
      Value remainder = AtenRemainderIntOp::create(rewriter, loc, inputHW[i],
                                                   outputShapeSizesTorchInt[i]);

      // Filter cases with fixed stride size.
      Value cond1 = Torch::AtenGtIntOp::create(
          rewriter, loc, outputShapeSizesTorchInt[i],
          Torch::AtenMulIntOp::create(
              rewriter, loc, remainder,
              Torch::AtenSubIntOp::create(
                  rewriter, loc, outputShapeSizesTorchInt[i], constantOne)));
      RuntimeAssertOp::create(
          rewriter, loc, cond1,
          "unimplemented: only support cases with fixed stride size.");

      // Filter cases with fixed kernel size.
      // cond2: whether input_size % output_size == 0.
      Value cond2 =
          Torch::AtenEqIntOp::create(rewriter, loc, remainder, constantZero);
      // cond3: whether output_size % (input_size % output_size) == 0.
      // To avoid potential crash (eg. tosa) happens,choose to mod 1 (add
      // offset) when remainder equals 0, which has no side effect on
      // effectiveness.
      Value offset = Torch::AtenIntBoolOp::create(
          rewriter, loc,
          Torch::Aten__Not__Op::create(
              rewriter, loc,
              Torch::AtenBoolIntOp::create(rewriter, loc, remainder)));
      Value remainder_not_zero =
          Torch::AtenAddIntOp::create(rewriter, loc, remainder, offset);
      Value cond3 = Torch::AtenEqIntOp::create(
          rewriter, loc,
          Torch::AtenRemainderIntOp::create(
              rewriter, loc, outputShapeSizesTorchInt[i], remainder_not_zero),
          constantZero);
      Value cond = Torch::Aten__Or__BoolOp::create(rewriter, loc, cond2, cond3);

      RuntimeAssertOp::create(
          rewriter, loc, cond,
          "unimplemented: only support cases with fixed kernel size.");

      Value stride = Torch::AtenFloordivIntOp::create(
          rewriter, loc, inputHW[i], outputShapeSizesTorchInt[i]);
      strideSize.emplace_back(stride);

      Value kernel = Torch::AtenFloordivIntOp::create(
          rewriter, loc, inputHW[i], outputShapeSizesTorchInt[i]);

      // When remainder equals 0, it is no need for kernel to add 1
      // and just keep the same as stride, otherwise it is necessary
      // to add 1 (torch/_decomp/decomposations.py:adaptive_avg_pool2d).
      Value boolMod = Torch::AtenBoolIntOp::create(rewriter, loc, remainder);
      Value intMod = Torch::AtenIntBoolOp::create(rewriter, loc, boolMod);

      kernel = Torch::AtenAddIntOp::create(rewriter, loc, kernel, intMod);
      kernelSize.emplace_back(kernel);
    }

    Value kernelSizeList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
        kernelSize);
    Value strideList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
        strideSize);
    Value paddingSizeList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
        ValueRange{constantZero, constantZero});

    if constexpr (std::is_same_v<AtenOpT, AtenAdaptiveAvgPool2dOp>) {
      rewriter.replaceOpWithNewOp<AtenAvgPool2dOp>(
          op, op.getType(), input, kernelSizeList, strideList, paddingSizeList,
          /*ceilMode=*/constantFalse, /*countIncludePad=*/constantTrue,
          /*divisorOverride=*/constantNone);
      return success();
    } else if constexpr (std::is_same_v<AtenOpT, AtenAdaptiveMaxPool2dOp>) {
      Value dilationList = PrimListConstructOp::create(
          rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
          ValueRange{constantOne, constantOne});
      if (op.getResult(1).use_empty()) {
        auto maxPool = AtenMaxPool2dOp::create(
            rewriter, loc, op.getType(0), input, kernelSizeList, strideList,
            paddingSizeList, dilationList, /*ceil_mode=*/constantFalse);
        rewriter.replaceOp(op, {maxPool.getResult(), Value()});
      } else {
        auto maxPool = AtenMaxPool2dWithIndicesOp::create(
            rewriter, loc, op.getType(0), op.getType(1), input, kernelSizeList,
            strideList, paddingSizeList, dilationList,
            /*ceil_mode=*/constantFalse);
        rewriter.replaceOp(op, maxPool.getResults());
      }
      return success();
    }
    return rewriter.notifyMatchFailure(
        op, "unimplemented: unsupported template op");
  }
};
} // namespace

namespace {
// Decompose `aten.clampMin` op into `aten.clamp` op.
class DecomposeAtenClampMinOp : public OpRewritePattern<AtenClampMinOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenClampMinOp op,
                                PatternRewriter &rewriter) const override {
    Value constantNone = Torch::ConstantNoneOp::create(rewriter, op.getLoc());
    rewriter.replaceOpWithNewOp<AtenClampOp>(op, op.getType(), op.getSelf(),
                                             op.getMin(), /*max=*/constantNone);
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.clamp_min.Tensor` op into `aten.clamp.Tensor` op.
class DecomposeAtenClampMinTensorOp
    : public OpRewritePattern<AtenClampMinTensorOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenClampMinTensorOp op,
                                PatternRewriter &rewriter) const override {
    Value constantNone = Torch::ConstantNoneOp::create(rewriter, op.getLoc());
    rewriter.replaceOpWithNewOp<AtenClampTensorOp>(
        op, op.getType(), op.getSelf(), op.getMin(), /*max=*/constantNone);
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.clampMax` op into `aten.clamp` op.
class DecomposeAtenClampMaxOp : public OpRewritePattern<AtenClampMaxOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenClampMaxOp op,
                                PatternRewriter &rewriter) const override {
    Value constantNone = Torch::ConstantNoneOp::create(rewriter, op.getLoc());
    rewriter.replaceOpWithNewOp<AtenClampOp>(op, op.getType(), op.getSelf(),
                                             /*min=*/constantNone, op.getMax());
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenRad2degOp : public OpRewritePattern<AtenRad2degOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRad2degOp op,
                                PatternRewriter &rewriter) const override {
    Value constant180OverPi = Torch::ConstantFloatOp::create(
        rewriter, op.getLoc(), rewriter.getF64FloatAttr(180 / 3.14159));
    rewriter.replaceOpWithNewOp<AtenMulScalarOp>(op, op.getType(), op.getSelf(),
                                                 constant180OverPi);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenCosineSimilarityOp
    : public OpRewritePattern<AtenCosineSimilarityOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenCosineSimilarityOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value x1 = op.getX1();
    Value x2 = op.getX2();
    Value dim = op.getDim();

    // Broadcast x1 and x2 to the same shape
    SmallVector<int64_t> indexBroadcastShapeInt;
    SmallVector<Value> indexBroadcastShapeValue;
    computeBroadcastShape(rewriter, loc, {x1, x2}, indexBroadcastShapeInt,
                          indexBroadcastShapeValue);
    Type dtype = cast<BaseTensorType>(x1.getType()).getOptionalDtype();
    Type broadcastType = ValueTensorType::get(
        op.getContext(), llvm::ArrayRef(indexBroadcastShapeInt), dtype);
    Value indexBroadcastShapeTorchList = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        indexBroadcastShapeValue);
    x1 = AtenBroadcastToOp::create(rewriter, loc, broadcastType, x1,
                                   indexBroadcastShapeTorchList);
    x2 = AtenBroadcastToOp::create(rewriter, loc, broadcastType, x2,
                                   indexBroadcastShapeTorchList);

    // Compute the mul of A and B
    Value dotProduct =
        AtenMulTensorOp::create(rewriter, loc, broadcastType, x1, x2);
    Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
    Value cstNone = Torch::ConstantNoneOp::create(rewriter, loc);
    Value dimList = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op->getContext())),
        ValueRange{dim});
    Value sumDotProduct = Torch::AtenSumDimIntListOp::create(
        rewriter, loc, op.getType(), /*self=*/dotProduct, /*dim=*/dimList,
        /*keepdim=*/cstFalse,
        /*dtype=*/cstNone);

    // Compute the norm of A and B
    Value ord = Torch::ConstantFloatOp::create(rewriter, loc,
                                               rewriter.getF64FloatAttr(2.0));
    Value normA = AtenLinalgVectorNormOp::create(
        rewriter, loc, op.getType(), x1, ord, dimList, /*keepdim=*/cstFalse,
        /*dtype=*/cstNone);
    Value normB = AtenLinalgVectorNormOp::create(
        rewriter, loc, op.getType(), x2, ord, dimList, /*keepdim=*/cstFalse,
        /*dtype=*/cstNone);

    // Compute the product of the norms
    Value normProduct =
        AtenMulTensorOp::create(rewriter, loc, op.getType(), normA, normB);
    Value normProductClamp = AtenClampOp::create(
        rewriter, loc, op.getType(), normProduct, op.getEps(), /*max=*/cstNone);
    // Compute the final cosine similarity by division
    rewriter.replaceOpWithNewOp<AtenDivTensorOp>(
        op, op.getType(), sumDotProduct, normProductClamp);
    return success();
  }
};
} // namespace

namespace {
// decompose `trunc(x)` to `sign(x) * floor(abs(x))`
class DecomposeAtenTruncOp : public OpRewritePattern<AtenTruncOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenTruncOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();

    auto resultTy = dyn_cast<ValueTensorType>(op.getType());
    if (!resultTy || !resultTy.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result must have dtype");
    }

    if (isa<mlir::FloatType>(resultTy.getDtype())) {
      Value sign = AtenSgnOp::create(rewriter, loc, resultTy, self);
      Value abs = AtenAbsOp::create(rewriter, loc, resultTy, self);
      Value floor = AtenFloorOp::create(rewriter, loc, resultTy, abs);
      rewriter.replaceOpWithNewOp<AtenMulTensorOp>(op, resultTy, sign, floor);
      return success();
    }
    return failure();
  }
};
} // namespace

namespace {
// fix Op is an alias for trunc Op
class DecomposeAtenFixOp : public OpRewritePattern<AtenFixOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFixOp op,
                                PatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    rewriter.replaceOpWithNewOp<AtenTruncOp>(op, op.getType(), self);
    return success();
  }
};
} // namespace

namespace {
// decompose `signbit(x)` to `view.dtype(x, si32/si64) < 0 `
class DecomposeAtenSignbitOp : public OpRewritePattern<AtenSignbitOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSignbitOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();

    auto operandTy = dyn_cast<ValueTensorType>(self.getType());
    auto resultTy = dyn_cast<ValueTensorType>(op.getType());
    if (!operandTy || !operandTy.hasDtype() || !resultTy ||
        !resultTy.hasDtype()) {
      return rewriter.notifyMatchFailure(op,
                                         "operand and result must have dtype");
    }

    if (isa<mlir::FloatType>(operandTy.getDtype())) {
      mlir::IntegerType intType = rewriter.getIntegerType(
          operandTy.getDtype().getIntOrFloatBitWidth(), /*isSigned*/ true);
      Value dtype = getDtypeIntValueForType(rewriter, loc, intType);
      Value view = AtenViewDtypeOp::create(
          rewriter, loc,
          operandTy.getWithSizesAndDtype(operandTy.getOptionalSizes(), intType),
          self, dtype);
      Value zero =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
      Value shift = AtenLtScalarOp::create(rewriter, loc, resultTy, view, zero);
      rewriter.replaceOp(op, shift);
      return success();
    } else if (isa<mlir::IntegerType>(operandTy.getDtype())) {
      Value zero =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
      Value shift = AtenLtScalarOp::create(rewriter, loc, resultTy, self, zero);
      rewriter.replaceOp(op, shift);
    }
    return failure();
  }
};
} // namespace

namespace {
// decompose `frac(x)` to `x - trunc(x)`
class DecomposeAtenFracOp : public OpRewritePattern<AtenFracOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFracOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    auto resultTy = op.getType();

    Value one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value trunc = AtenTruncOp::create(rewriter, loc, resultTy, self);
    rewriter.replaceOpWithNewOp<AtenSubTensorOp>(op, resultTy, self, trunc,
                                                 /*alpha=*/one);
    return success();
  }
};
} // namespace

namespace {
// decompose `copysign(x, y)` to `signbit(y) ? -abs(x) : abs(x)`
class DecomposeAtenCopysignTensorOp
    : public OpRewritePattern<AtenCopysignTensorOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenCopysignTensorOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value other = op.getOther();
    auto selfTy = self.getType();
    auto otherTy = cast<BaseTensorType>(other.getType());
    auto resultTy = op.getType();

    Value signbit = AtenSignbitOp::create(
        rewriter, loc,
        otherTy.getWithSizesAndDtype(otherTy.getOptionalSizes(),
                                     rewriter.getI1Type()),
        other);
    Value abs = AtenAbsOp::create(rewriter, loc, selfTy, self);
    Value neg = AtenNegOp::create(rewriter, loc, selfTy, abs);
    rewriter.replaceOpWithNewOp<AtenWhereSelfOp>(op, resultTy, signbit, neg,
                                                 abs);
    return success();
  }
};
} // namespace

namespace {
// decompose `ldexp(x, y)` to `x * 2^y`
class DecomposeAtenLdexpTensorOp : public OpRewritePattern<AtenLdexpTensorOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLdexpTensorOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value other = op.getOther();

    auto otherTy = dyn_cast<BaseTensorType>(other.getType());
    auto resultTy = dyn_cast<ValueTensorType>(op.getType());
    if (!resultTy || !resultTy.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result must have dtype");
    }

    Value exp2 =
        AtenExp2Op::create(rewriter, loc,
                           resultTy.getWithSizesAndDtype(
                               otherTy.getOptionalSizes(), resultTy.getDtype()),
                           other);
    rewriter.replaceOpWithNewOp<AtenMulTensorOp>(op, resultTy, self, exp2);
    return success();
  }
};
} // namespace

namespace {
// decompose `fmod(x, y)` to `x - trunc(x/y) * y`
class DecomposeAtenFmodTensorOp : public OpRewritePattern<AtenFmodTensorOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFmodTensorOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value other = op.getOther();

    auto resultTy = dyn_cast<ValueTensorType>(op.getType());
    if (!resultTy || !resultTy.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result must have dtype");
    }

    if (isa<mlir::IntegerType>(resultTy.getDtype())) {
      Value div = AtenDivTensorOp::create(rewriter, loc, resultTy, self, other);
      Value mul = AtenMulTensorOp::create(rewriter, loc, resultTy, div, other);
      Value alpha =
          ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1));
      rewriter.replaceOpWithNewOp<AtenSubTensorOp>(op, resultTy, self, mul,
                                                   alpha);
      return success();
    } else if (isa<mlir::FloatType>(resultTy.getDtype())) {
      Value div = AtenDivTensorOp::create(rewriter, loc, resultTy, self, other);
      Value trunc = AtenTruncOp::create(rewriter, loc, resultTy, div);
      Value mul =
          AtenMulTensorOp::create(rewriter, loc, resultTy, trunc, other);
      Value alpha =
          ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1));
      rewriter.replaceOpWithNewOp<AtenSubTensorOp>(op, resultTy, self, mul,
                                                   alpha);
      return success();
    }
    return failure();
  }
};
} // namespace

namespace {
// Decompose `aten.addbmm` into a matrix multiplication that contracts both the
// batch and inner dimensions, followed by a scaled addition.
class DecomposeAtenAddbmmOp : public OpRewritePattern<AtenAddbmmOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenAddbmmOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto inputType = cast<BaseTensorType>(op.getSelf().getType());
    auto batch1Type = cast<BaseTensorType>(op.getBatch1().getType());
    auto batch2Type = cast<BaseTensorType>(op.getBatch2().getType());
    auto resultType = cast<BaseTensorType>(op.getType());
    if (!inputType.hasDtype() || !batch1Type.hasDtype() ||
        !batch2Type.hasDtype() || !resultType.hasDtype() ||
        !inputType.getDtype().isF32() || !batch1Type.getDtype().isF32() ||
        !batch2Type.getDtype().isF32() || !resultType.getDtype().isF32())
      return rewriter.notifyMatchFailure(
          op, "expected all tensor operands and the result to be float32");
    Type resultDtype = resultType.getDtype();
    Value input = op.getSelf();
    Value batch1 = op.getBatch1();
    Value batch2 = op.getBatch2();

    bool betaIsZero;
    double betaFloat;
    int64_t betaInt;
    if (matchPattern(op.getBeta(), m_TorchConstantFloat(&betaFloat))) {
      betaIsZero = betaFloat == 0.0;
    } else if (matchPattern(op.getBeta(), m_TorchConstantInt(&betaInt))) {
      betaIsZero = betaInt == 0;
    } else {
      return rewriter.notifyMatchFailure(op, "expected beta to be constant");
    }

    if (!batch1Type.hasSizes() || !batch2Type.hasSizes())
      return rewriter.notifyMatchFailure(
          op, "expected batch1 and batch2 to be ranked");
    ArrayRef<int64_t> batch1Sizes = batch1Type.getSizes();
    ArrayRef<int64_t> batch2Sizes = batch2Type.getSizes();
    if (batch1Sizes.size() != 3 || batch2Sizes.size() != 3)
      return rewriter.notifyMatchFailure(
          op, "expected batch1 and batch2 to have rank 3");

    Value zero = ConstantIntOp::create(rewriter, loc, 0);
    Value one = ConstantIntOp::create(rewriter, loc, 1);
    Value two = ConstantIntOp::create(rewriter, loc, 2);
    Value permutation = PrimListConstructOp::create(
        rewriter, loc, ListType::get(zero.getType()),
        ArrayRef<Value>{one, zero, two});

    // Unlike baddbmm, addbmm sums the batch matmul results into a rank-2
    // output. A direct bmm followed by sum would materialize a [B, N, P]
    // intermediate. Instead, fold B and K into one contraction dimension and
    // compute [N, B*K] @ [B*K, P], performing both reductions in one mm.
    SmallVector<int64_t> permutedBatch1Sizes{batch1Sizes[1], batch1Sizes[0],
                                             batch1Sizes[2]};
    Type permutedBatch1Type =
        batch1Type.getWithSizesAndDtype(permutedBatch1Sizes, resultDtype);
    Value permutedBatch1 = AtenPermuteOp::create(
        rewriter, loc, permutedBatch1Type, batch1, permutation);

    auto multiplySizes = [](int64_t lhs, int64_t rhs) {
      if (lhs == kUnknownSize || rhs == kUnknownSize)
        return kUnknownSize;
      return lhs * rhs;
    };
    int64_t batch1ContractingSize =
        multiplySizes(batch1Sizes[0], batch1Sizes[2]);
    int64_t batch2ContractingSize =
        multiplySizes(batch2Sizes[0], batch2Sizes[1]);
    SmallVector<int64_t> flattenedBatch1Sizes{batch1Sizes[1],
                                              batch1ContractingSize};
    SmallVector<int64_t> flattenedBatch2Sizes{batch2ContractingSize,
                                              batch2Sizes[2]};
    Type flattenedBatch1Type =
        batch1Type.getWithSizesAndDtype(flattenedBatch1Sizes, resultDtype);
    Type flattenedBatch2Type =
        batch2Type.getWithSizesAndDtype(flattenedBatch2Sizes, resultDtype);
    Value flattenedBatch1 = PrimsCollapseOp::create(
        rewriter, loc, flattenedBatch1Type, permutedBatch1, one, two);
    Value flattenedBatch2 = PrimsCollapseOp::create(
        rewriter, loc, flattenedBatch2Type, batch2, zero, one);
    Value contraction = AtenMmOp::create(rewriter, loc, op.getType(),
                                         flattenedBatch1, flattenedBatch2);
    if (betaIsZero) {
      rewriter.replaceOpWithNewOp<AtenMulScalarOp>(op, op.getType(),
                                                   contraction, op.getAlpha());
      return success();
    }
    Value scaledInput = AtenMulScalarOp::create(rewriter, loc, input.getType(),
                                                input, op.getBeta());
    Value result = AtenAddTensorOp::create(
        rewriter, loc, op.getType(), scaledInput, contraction, op.getAlpha());
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.baddbmm` op into `aten.bmm`, `aten.mul.Scalar`, and
// `aten.add.Tensor` op.
class DecomposeAtenBaddbmmOp : public OpRewritePattern<AtenBaddbmmOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenBaddbmmOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value bmm = AtenBmmOp::create(rewriter, loc, op.getType(), op.getBatch1(),
                                  op.getBatch2());
    Value alphaTimesBmm = AtenMulScalarOp::create(rewriter, loc, op.getType(),
                                                  bmm, op.getAlpha());
    Value input = op.getSelf();
    BaseTensorType inputType = cast<BaseTensorType>(input.getType());
    BaseTensorType resultType =
        cast<BaseTensorType>(op->getResult(0).getType());
    if (inputType.hasDtype() && resultType.hasDtype() &&
        inputType.getDtype() != resultType.getDtype()) {
      input = convertTensorToDtype(rewriter, loc, input, resultType.getDtype());
    }
    rewriter.replaceOpWithNewOp<AtenAddTensorOp>(
        op, op.getType(), alphaTimesBmm, op.getSelf(), op.getBeta());
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.floorDivide` op into `aten.div.TensorMode` op.
class DecomposeAtenFloorDivideOp : public OpRewritePattern<AtenFloorDivideOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFloorDivideOp op,
                                PatternRewriter &rewriter) const override {
    // https://pytorch.org/docs/stable/generated/torch.floorDivide.html
    // PyTorch aten.floorDivide is a misnomer because it actually rounds
    // the quotient towards zero instead of taking its floor.
    Value cstStrFloor =
        Torch::ConstantStrOp::create(rewriter, op.getLoc(), "floor");
    rewriter.replaceOpWithNewOp<AtenDivTensorModeOp>(
        op, op.getType(), op.getSelf(), op.getOther(),
        /*roundingMode=*/cstStrFloor);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenFloorDivideScalarOp
    : public OpRewritePattern<AtenFloorDivideScalarOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFloorDivideScalarOp op,
                                PatternRewriter &rewriter) const override {
    Value cstStrFloor =
        Torch::ConstantStrOp::create(rewriter, op.getLoc(), "floor");
    rewriter.replaceOpWithNewOp<AtenDivScalarModeOp>(
        op, op.getType(), op.getSelf(), op.getOther(),
        /*roundingMode=*/cstStrFloor);
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.numpyT` op into `aten.permute` op.
class DecomposeAtenNumpyTOp : public OpRewritePattern<AtenNumpyTOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNumpyTOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    std::optional<unsigned> maybeInputRank = getTensorRank(self);
    if (!maybeInputRank) {
      return rewriter.notifyMatchFailure(op, "expected input to have a rank");
    }
    unsigned inputRank = *maybeInputRank;

    SmallVector<Value> dimListElements;
    SmallVector<int> dimListInts(llvm::reverse(
        llvm::iota_range<int>(0, inputRank, /*inclusive=*/false)));
    for (int dimListInt : dimListInts) {
      dimListElements.push_back(Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(dimListInt)));
    }
    Value dimList = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op->getContext())),
        dimListElements);
    rewriter.replaceOpWithNewOp<AtenPermuteOp>(op, op.getType(), self, dimList);
    return success();
  }
};
} // namespace

template <typename OpTy>
static LogicalResult calculateVariance(OpTy op, PatternRewriter &rewriter,
                                       bool unbiased, double correction) {
  Location loc = op.getLoc();
  Value self = op.getSelf();
  Value dimList = op.getDim();
  Value keepDim = op.getKeepdim();
  BaseTensorType inputTensorTy = cast<BaseTensorType>(self.getType());
  Type outputType = op.getType();
  BaseTensorType outputTensorType = cast<BaseTensorType>(outputType);
  if (!outputTensorType.hasDtype()) {
    return rewriter.notifyMatchFailure(op,
                                       "expected result type to have a dtype");
  }
  Type newOutputType = outputTensorType.getWithSizesAndDtype(
      outputTensorType.getSizes(), rewriter.getF64Type());
  if (!inputTensorTy.hasDtype() ||
      !isa<mlir::FloatType>(inputTensorTy.getDtype())) {
    return rewriter.notifyMatchFailure(
        op, "support floating-point type input only");
  }

  // Upcasting the input tensor to a double-bitwidth dtype for higher precision
  // during the computation of the result.
  unsigned bitwidth = inputTensorTy.getDtype().getIntOrFloatBitWidth();
  if (bitwidth != 64) {
    Type targetTy = rewriter.getF64Type();
    if (bitwidth == 8)
      targetTy = rewriter.getBF16Type();
    else if (bitwidth == 16)
      targetTy = rewriter.getF32Type();
    self = convertTensorToDtype(rewriter, loc, self, rewriter.getF64Type());
    inputTensorTy = cast<BaseTensorType>(self.getType());
  }

  std::optional<unsigned> maybeInputRank = getTensorRank(self);
  if (!maybeInputRank) {
    return rewriter.notifyMatchFailure(op, "expected input to have a rank");
  }
  unsigned inputRank = *maybeInputRank;
  SmallVector<Value> dimListElements;
  bool isNoneOrEmpty = true;
  if (!isa<Torch::NoneType>(dimList.getType())) {
    if (!getListConstructElements(dimList, dimListElements))
      return rewriter.notifyMatchFailure(
          op, "expect dimList to be constructed from list construct");
    if (!dimListElements.empty() || inputRank == 0)
      isNoneOrEmpty = false;
  }
  if (isNoneOrEmpty) {
    for (unsigned i = 0; i < inputRank; i++)
      dimListElements.push_back(Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(i)));
    dimList = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        dimListElements);
  }
  Type meanDimResultType = inputTensorTy;
  for (unsigned i = 0; i < dimListElements.size(); i++)
    meanDimResultType = computeReductionType(
        rewriter, op, cast<BaseTensorType>(meanDimResultType),
        dimListElements[i],
        /*keepDim=*/true);

  Value constantNone = ConstantNoneOp::create(rewriter, loc);
  Value constantTrue = ConstantBoolOp::create(rewriter, loc, true);
  Value meanAlongDims = AtenMeanDimOp::create(
      rewriter, loc, meanDimResultType, self, dimList, /*keepDim=*/constantTrue,
      /*dtype=*/constantNone);
  Value subMean =
      createTensorSub(rewriter, loc, inputTensorTy, self, meanAlongDims);
  Value square = AtenSquareOp::create(rewriter, loc, inputTensorTy, subMean);

  if (!unbiased) {
    Value result =
        AtenMeanDimOp::create(rewriter, loc, newOutputType, square, dimList,
                              keepDim, /*dtype=*/constantNone);
    result = convertTensorToDtype(rewriter, loc, result,
                                  outputTensorType.getDtype());
    rewriter.replaceOp(op, result);
    return success();
  }
  // Divide the square sum by productDimSize - correction.
  Value squareSum =
      AtenSumDimIntListOp::create(rewriter, loc, newOutputType, square, dimList,
                                  keepDim, /*dtype=*/constantNone);

  // `productDimSize` is product of sizes of dimensions to be reduced.
  Value constantOne = Torch::ConstantIntOp::create(
      rewriter, loc, rewriter.getI64IntegerAttr(1));
  Value productDimSize = constantOne;
  for (Value dim : dimListElements) {
    Value dimSize = AtenSizeIntOp::create(rewriter, loc, self, dim);
    productDimSize =
        AtenMulIntOp::create(rewriter, loc, productDimSize, dimSize);
  }
  productDimSize = AtenFloatScalarOp::create(rewriter, loc, productDimSize);
  constantOne = Torch::ConstantFloatOp::create(rewriter, loc,
                                               rewriter.getF64FloatAttr(1.0));
  Value cstCorrection = Torch::ConstantFloatOp::create(
      rewriter, loc, rewriter.getF64FloatAttr(correction));
  // The `correction` value should be less than or equal to `productDimSize +
  // 1`.
  if (!isAssumingStrictSymbolicShapes(rewriter)) {
    Value productDimSizePlusOne = AtenAddOp::create(
        rewriter, loc, productDimSize.getType(), productDimSize, constantOne);
    Value cond = AtenGeFloatOp::create(rewriter, loc, productDimSizePlusOne,
                                       cstCorrection);
    RuntimeAssertOp::create(
        rewriter, loc, cond,
        "correction value should be less than or equal to productDimSize + 1");
  }
  Value productDimSizeSubCorrection =
      AtenSubFloatOp::create(rewriter, loc, productDimSize, cstCorrection);
  Value result = AtenDivScalarOp::create(
      rewriter, loc, newOutputType, squareSum, productDimSizeSubCorrection);
  result =
      convertTensorToDtype(rewriter, loc, result, outputTensorType.getDtype());
  rewriter.replaceOp(op, result);
  return success();
}

// Decompose aten.var(x, dims) into:
// sub = aten.sub(x, aten.mean(x, dims))
// square = aten.square(sub)
// For Unbiased case:
// out = aten.sum(square, dims) / (productDimSize-1)
// For Biased case:
// out = aten.mean(square, dims)
namespace {
class DecomposeAtenVarDimOp : public OpRewritePattern<AtenVarDimOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenVarDimOp op,
                                PatternRewriter &rewriter) const override {
    bool unbiased;
    if (!matchPattern(op.getUnbiased(), m_TorchConstantBool(&unbiased))) {
      return rewriter.notifyMatchFailure(
          op, "Only support constant unbiased for aten.var");
    }
    double correction = unbiased ? 1.0 : 0.0;
    if (failed(calculateVariance<AtenVarDimOp>(op, rewriter, unbiased,
                                               correction)))
      return rewriter.notifyMatchFailure(op, "invalid variance parameters");
    return success();
  }
};
} // namespace

// Decompose aten.var(x, dims) into:
// sub = aten.sub(x, aten.mean(x, dims))
// square = aten.square(sub)
// out = aten.sum(square, dims) / (productDimSize - correction)
namespace {
class DecomposeAtenVarCorrectionOp
    : public OpRewritePattern<AtenVarCorrectionOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenVarCorrectionOp op,
                                PatternRewriter &rewriter) const override {
    int64_t correctionValInt;
    double correctionValFloat = 1.0;
    if (!isa<Torch::NoneType>(op.getCorrection().getType())) {
      if (isa<Torch::FloatType>(op.getCorrection().getType())) {
        if (!matchPattern(op.getCorrection(),
                          m_TorchConstantFloat(&correctionValFloat)))
          return rewriter.notifyMatchFailure(
              op, "Only support constant int or float correction value for "
                  "aten.var");
      } else if (isa<Torch::IntType>(op.getCorrection().getType())) {
        if (!matchPattern(op.getCorrection(),
                          m_TorchConstantInt(&correctionValInt)))
          return rewriter.notifyMatchFailure(
              op, "Only support constant int or float correction value for "
                  "aten.var");
        correctionValFloat = (double)correctionValInt;
      } else {
        return rewriter.notifyMatchFailure(
            op, "unimplemented: correction value should be only constant int "
                "or float for aten.var");
      }
    }

    bool unbiased = correctionValFloat == 0.0 ? false : true;
    if (failed(calculateVariance<AtenVarCorrectionOp>(op, rewriter, unbiased,
                                                      correctionValFloat)))
      return rewriter.notifyMatchFailure(op, "invalid variance parameters");
    return success();
  }
};
} // namespace

namespace {
// Decompose the `aten.selectScatter` operation into `aten.sliceScatter` op.
class DecomposeAtenSelectScatterOp
    : public OpRewritePattern<AtenSelectScatterOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSelectScatterOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value start = op.getIndex();
    Value dim = op.getDim();
    Value self = op.getSelf();
    Value src = op.getSrc();

    Value one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value startPlusOne =
        AtenAddIntOp::create(rewriter, loc, one.getType(), start, one);

    auto unsqueezedInfo = unsqueezeTensor(rewriter, op, src, dim);
    if (failed(unsqueezedInfo)) {
      return rewriter.notifyMatchFailure(op,
                                         "cannot generate unsqueeze tensor op");
    }
    src = *unsqueezedInfo;
    rewriter.replaceOpWithNewOp<AtenSliceScatterOp>(
        op, op.getSelf().getType(), self, src, dim, start, startPlusOne,
        /*step=*/one);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAten_EmbeddingBagOp
    : public OpRewritePattern<Aten_EmbeddingBagOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(Aten_EmbeddingBagOp op,
                                PatternRewriter &rewriter) const override {
    Value weight = op.getWeight();
    Value indices = op.getIndices();
    Value offsets = op.getOffsets();
    Value scaleGradByFreq = op.getScaleGradByFreq();
    Value mode = op.getMode();
    Value sparse = op.getSparse();
    Value perSampleWeights = op.getPerSampleWeights();
    Value includeLastOffset = op.getIncludeLastOffset();
    Value paddingIdx = op.getPaddingIdx();

    // _embedding_bag takes padding_idx already wrapped into
    // [0, num_embeddings) and marks "no padding" with a negative value, while
    // embedding_bag.padding_idx takes None for that and wraps negative values.
    int64_t paddingIdxInt;
    if (!matchPattern(paddingIdx, m_TorchConstantInt(&paddingIdxInt)))
      return rewriter.notifyMatchFailure(
          op, "padding_idx is expected to be a constant integer value.");
    if (paddingIdxInt < 0)
      paddingIdx = ConstantNoneOp::create(rewriter, op.getLoc());

    auto resultType0 = op->getResult(0).getType();
    auto resultType1 = op->getResult(1).getType();
    auto resultType2 = op->getResult(2).getType();
    auto resultType3 = op->getResult(3).getType();

    llvm::SmallVector<Type> returnTypes{resultType0, resultType1, resultType2,
                                        resultType3};

    rewriter.replaceOpWithNewOp<AtenEmbeddingBagPaddingIdxOp>(
        op, returnTypes, weight, indices, offsets, scaleGradByFreq, mode,
        sparse, perSampleWeights, includeLastOffset, paddingIdx);
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.liftFreshCopy` op into `aten.clone` op.
class DecomposeAtenLiftFreshCopyOp
    : public OpRewritePattern<AtenLiftFreshCopyOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLiftFreshCopyOp op,
                                PatternRewriter &rewriter) const override {
    Value constantNone = ConstantNoneOp::create(rewriter, op.getLoc());
    rewriter.replaceOpWithNewOp<AtenCloneOp>(op, op.getType(), op.getSelf(),
                                             /*memoryFormat=*/constantNone);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenMseLossOp : public OpRewritePattern<AtenMseLossOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenMseLossOp op,
                                PatternRewriter &rewriter) const override {

    // The `reduction` arg would have only three valid values.
    // 0 means no reduction.
    // 1 means mean reduction.
    // 2 means sum reduction.
    int64_t reductionType;
    if (!matchPattern(op.getReduction(), m_TorchConstantInt(&reductionType)))
      return rewriter.notifyMatchFailure(
          op, "Expected a constant integer value for reduction");

    Location loc = op.getLoc();
    BaseTensorType resultType = cast<BaseTensorType>(op.getType());
    BaseTensorType inputType = cast<BaseTensorType>(op.getSelf().getType());
    if (!inputType.hasSizes())
      return rewriter.notifyMatchFailure(
          op, "Expected the input tensor to have sizes");
    BaseTensorType subType = cast<BaseTensorType>(
        inputType.getWithSizesAndDtype(llvm::ArrayRef(inputType.getSizes()),
                                       resultType.getOptionalDtype()));

    Value sub =
        createTensorSub(rewriter, loc, subType, op.getSelf(), op.getTarget());
    Value result = AtenSquareOp::create(rewriter, loc, subType, sub);
    if (reductionType == torch_upstream::Reduction::None) {
      rewriter.replaceOp(op, result);
      return success();
    }
    Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
    Value cstNone = Torch::ConstantNoneOp::create(rewriter, loc);
    if (reductionType == torch_upstream::Reduction::Mean)
      result = AtenMeanDimOp::create(rewriter, loc, resultType, result,
                                     /*dim=*/cstNone,
                                     /*keepdim=*/cstFalse,
                                     /*dtype=*/cstNone);
    else
      result =
          AtenSumDimIntListOp::create(rewriter, loc, resultType, result,
                                      /*dim=*/cstNone, /*keepdim=*/cstFalse,
                                      /*dtype=*/cstNone);
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenL1LossOp : public OpRewritePattern<AtenL1LossOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenL1LossOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    auto selfTy = dyn_cast<BaseTensorType>(self.getType());
    if (!selfTy || !selfTy.hasSizes() || !selfTy.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "Expected self to be a tensor with sizes and a dtype");
    }

    Value target = op.getTarget();
    auto targetTy = dyn_cast<BaseTensorType>(target.getType());
    if (!targetTy || !targetTy.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "Expected target to be a tensor with sizes and a dtype");
    }

    auto outTy = dyn_cast<BaseTensorType>(op.getType());
    if (!outTy || !outTy.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "Expected output type to be a tensor with a dtype");
    }

    auto outDtype = outTy.getDtype();
    if (selfTy.getDtype() != outDtype) {
      self = convertTensorToDtype(rewriter, loc, self, outDtype);
    }
    if (targetTy.getDtype() != outDtype) {
      target = convertTensorToDtype(rewriter, loc, target, outDtype);
    }

    Value reduction = op.getReduction();
    int64_t reductionInt;
    if (!matchPattern(reduction, m_TorchConstantInt(&reductionInt))) {
      return rewriter.notifyMatchFailure(
          op, "Expected reduction to be a constant int");
    }

    auto subTy = outTy.getWithSizesAndDtype(selfTy.getSizes(), outDtype);
    Value sub = createTensorSub(rewriter, loc, subTy, self, target);
    Value abs = AtenAbsOp::create(rewriter, loc, subTy, sub);

    if (reductionInt == 0) {
      rewriter.replaceOp(op, abs);
    } else if (reductionInt == 1) {
      Value none = ConstantNoneOp::create(rewriter, loc);
      Value sum = AtenSumOp::create(rewriter, loc, outTy, abs, none);
      Value numel = AtenNumelOp::create(rewriter, loc, abs);
      Value mean = AtenDivScalarOp::create(rewriter, loc, outTy, sum, numel);
      rewriter.replaceOp(op, mean);
    } else {
      Value none = ConstantNoneOp::create(rewriter, loc);
      Value sum = AtenSumOp::create(rewriter, loc, outTy, abs, none);
      rewriter.replaceOp(op, sum);
    }

    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.norm.ScalarOpt_dim` op to `aten.linalg_vector_norm` op
class DecomposeAtenNormScalarOptDimOp
    : public OpRewritePattern<AtenNormScalarOptDimOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNormScalarOptDimOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    Value none = Torch::ConstantNoneOp::create(rewriter, loc);
    Value ord = op.getP();
    if (isa<Torch::NoneType>(ord.getType())) {
      ord = Torch::ConstantFloatOp::create(rewriter, loc,
                                           rewriter.getF64FloatAttr(2.0));
    }
    rewriter.replaceOpWithNewOp<AtenLinalgVectorNormOp>(
        op, op.getType(), op.getSelf(), ord, op.getDim(), op.getKeepdim(),
        /*dtype=*/none);
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.linalg_vector_norm` for the `ord` values where the generic
// `(sum |x|^ord)^(1/ord)` lowering is undefined: `ord = +inf` is `max(|x|)`,
// `ord = -inf` is `min(|x|)`, and `ord = 0` is the count of nonzero elements
// `sum(|x| != 0)`. Handling these here makes every backend correct through the
// already-supported `aten.amax`/`aten.amin`/`aten.sum.dim_IntList` ops. Finite,
// nonzero `ord` (and non-constant `ord`) are left for the backends' generic
// lowering.
class DecomposeAtenLinalgVectorNormOp
    : public OpRewritePattern<AtenLinalgVectorNormOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLinalgVectorNormOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    // `ord` is an `AnyTorchScalarType`, so an integer `ord` (e.g. `ord = 0`)
    // imports as a `torch.constant.int`, not a `torch.constant.float`.
    double ordLiteral;
    int64_t ordInt;
    if (matchPattern(op.getOrd(), m_TorchConstantInt(&ordInt)))
      ordLiteral = static_cast<double>(ordInt);
    else if (!matchPattern(op.getOrd(), m_TorchConstantFloat(&ordLiteral)))
      return rewriter.notifyMatchFailure(op, "non-constant `ord` unsupported");

    bool isInf = std::isinf(ordLiteral);
    bool isZero = ordLiteral == 0.0;
    if (!isInf && !isZero)
      return rewriter.notifyMatchFailure(
          op, "only ord = 0 / +/-inf are decomposed; finite ord is lowered by "
              "the backends");

    Value self = op.getSelf();
    auto selfType = dyn_cast<BaseTensorType>(self.getType());
    if (!selfType || !selfType.hasSizes())
      return rewriter.notifyMatchFailure(op, "expected input with known rank");

    // `dim = None` means reduce over all dimensions.
    Value dim = op.getDim();
    if (isa<Torch::NoneType>(dim.getType())) {
      SmallVector<Value> allDims;
      for (int64_t i = 0, rank = selfType.getSizes().size(); i < rank; ++i)
        allDims.push_back(ConstantIntOp::create(rewriter, loc,
                                                rewriter.getI64IntegerAttr(i)));
      dim = PrimListConstructOp::create(
          rewriter, loc,
          Torch::ListType::get(Torch::IntType::get(op.getContext())), allDims);
    }

    Value abs = AtenAbsOp::create(rewriter, loc, self.getType(), self);

    // `ord = +/-inf` are the max/min of the absolute values.
    if (isInf) {
      if (ordLiteral > 0)
        rewriter.replaceOpWithNewOp<AtenAmaxOp>(op, op.getType(), abs, dim,
                                                op.getKeepdim());
      else
        rewriter.replaceOpWithNewOp<AtenAminOp>(op, op.getType(), abs, dim,
                                                op.getKeepdim());
      return success();
    }

    // `ord = 0` is the count of nonzero elements: `sum(|x| != 0)`.
    Value zero =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));
    auto boolType = selfType.getWithSizesAndDtype(selfType.getOptionalSizes(),
                                                  rewriter.getI1Type());
    Value nonzero = AtenNeScalarOp::create(rewriter, loc, boolType, abs, zero);
    Value none = ConstantNoneOp::create(rewriter, loc);
    rewriter.replaceOpWithNewOp<AtenSumDimIntListOp>(
        op, op.getType(), nonzero, dim, op.getKeepdim(), /*dtype=*/none);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenRandintLowOp : public OpRewritePattern<AtenRandintLowOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRandintLowOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    Type resultType = op.getType();
    BaseTensorType resultTensorType = cast<BaseTensorType>(resultType);
    if (!resultTensorType.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "expected result type to have a dtype");
    }

    int64_t cstLow, cstHigh;
    if (!matchPattern(op.getLow(), m_TorchConstantInt(&cstLow)))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: low must be a constant integer");
    if (!matchPattern(op.getHigh(), m_TorchConstantInt(&cstHigh)))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: high must be a constant integer");

    Value none = ConstantNoneOp::create(rewriter, loc);
    Value cstFalse = ConstantBoolOp::create(rewriter, loc, false);
    Value low = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr((double)cstLow));
    Value high = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr((double)cstHigh));

    BaseTensorType floatResultType =
        cast<BaseTensorType>(resultTensorType.getWithSizesAndDtype(
            resultTensorType.getSizes(), rewriter.getF32Type()));
    Value emptyTensor = AtenEmptyMemoryFormatOp::create(
        rewriter, loc, floatResultType, op.getSize(), /*dtype=*/none,
        /*layout=*/op.getLayout(),
        /*device=*/op.getDevice(), /*pinMemory=*/op.getPinMemory(),
        /*memoryFormat=*/none);

    Value result =
        AtenUniformOp::create(rewriter, loc, floatResultType, emptyTensor,
                              /*from=*/low,
                              /*to=*/high,
                              /*generator=*/none);
    rewriter.replaceOpWithNewOp<AtenToDtypeOp>(
        op, resultType, result,
        getDtypeIntValueForType(rewriter, loc, resultTensorType.getDtype()),
        /*nonBlocking=*/cstFalse, /*copy=*/cstFalse, /*memoryFormat=*/none);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenRandintOp : public OpRewritePattern<AtenRandintOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRandintOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    Type resultType = op.getType();

    Value low = Torch::ConstantIntOp::create(rewriter, loc,
                                             rewriter.getI64IntegerAttr(0));

    rewriter.replaceOpWithNewOp<AtenRandintLowOp>(
        op, resultType, low, op.getHigh(), op.getSize(), op.getDtype(),
        op.getLayout(), op.getDevice(), op.getPinMemory());

    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.varMean.correction` op into `aten.var.correction` and
// `aten.mean.dim` op.
class DecomposeAtenVarMeanCorrectionOp
    : public OpRewritePattern<AtenVarMeanCorrectionOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenVarMeanCorrectionOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value noneVal = ConstantNoneOp::create(rewriter, loc);
    Value var = AtenVarCorrectionOp::create(
        rewriter, loc, op.getType(0), op.getSelf(), op.getDim(),
        op.getCorrection(), op.getKeepdim());
    Value mean =
        AtenMeanDimOp::create(rewriter, loc, op.getType(0), op.getSelf(),
                              op.getDim(), op.getKeepdim(),
                              /*dtype=*/noneVal);
    rewriter.replaceOp(op, {var, mean});
    return success();
  }
};
} // namespace

namespace {
// Decompose `prims.convertElementType` op into `aten.to.dtype` op.
class DecomposePrimsConvertElementTypeOp
    : public OpRewritePattern<PrimsConvertElementTypeOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(PrimsConvertElementTypeOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc, false);
    Value cstNone = Torch::ConstantNoneOp::create(rewriter, loc);
    rewriter.replaceOpWithNewOp<AtenToDtypeOp>(
        op, op.getType(), op.getA(), op.getDtype(), /*nonBlocking=*/cstFalse,
        /*copy=*/cstFalse, /*memoryFormat=*/cstNone);
    return success();
  }
};
} // namespace

namespace {
// Decompose `prims.var` op into `aten.var.correction` op.
class DecomposePrimsVarOp : public OpRewritePattern<PrimsVarOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(PrimsVarOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<Torch::NoneType>(op.getOutputDtype().getType()))
      return rewriter.notifyMatchFailure(
          op, "Unimplemented non-None dtype for prims::var op");
    Value cstFalse =
        Torch::ConstantBoolOp::create(rewriter, op.getLoc(), false);
    rewriter.replaceOpWithNewOp<AtenVarCorrectionOp>(
        op, op.getType(), op.getInp(), op.getDims(), op.getCorrection(),
        /*keepdim=*/cstFalse);
    return success();
  }
};
} // namespace

namespace {
// Decompose `prims.sqrt` op into `aten.sqrt` op.
class DecomposePrimsSqrtOp : public OpRewritePattern<PrimsSqrtOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(PrimsSqrtOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<AtenSqrtOp>(op, op.getType(), op.getSelf());
    return success();
  }
};
} // namespace

namespace {
// The op is decomposed using the Box-Muller transform.
// Refer: https://en.wikipedia.org/wiki/Box-Muller_transform
class DecomposeAtenRandnGeneratorOp
    : public OpRewritePattern<AtenRandnGeneratorOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRandnGeneratorOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resultType = cast<BaseTensorType>(op.getType());

    FailureOr<Value> dtype = getDtypeFromOp(rewriter, op);
    if (failed(dtype)) {
      return rewriter.notifyMatchFailure(
          op, "could not determine dtype from the op.");
    }

    Value none = ConstantNoneOp::create(rewriter, loc);
    Value low = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr((double)0.0));
    Value high = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr((double)1.0));
    Value cstMinusTwo = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr((double)-2.0));
    Value cstTwoPie = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr((double)(2.0 * 3.14159)));

    Value emptyTensorA = AtenEmptyMemoryFormatOp::create(
        rewriter, loc, resultType, op.getSize(), /*dtype=*/*dtype,
        /*layout=*/op.getLayout(),
        /*device=*/op.getDevice(), /*pin_memory=*/op.getPinMemory(),
        /*memory_format=*/none);
    Value emptyTensorB = AtenEmptyMemoryFormatOp::create(
        rewriter, loc, resultType, op.getSize(), /*dtype=*/*dtype,
        /*layout=*/op.getLayout(),
        /*device=*/op.getDevice(), /*pin_memory=*/op.getPinMemory(),
        /*memory_format=*/none);

    Value uOne = AtenUniformOp::create(rewriter, loc, resultType, emptyTensorA,
                                       /*from=*/low,
                                       /*to=*/high,
                                       /*generator=*/op.getGenerator());
    Value uTwo = AtenUniformOp::create(rewriter, loc, resultType, emptyTensorB,
                                       /*from=*/low,
                                       /*to=*/high,
                                       /*generator=*/op.getGenerator());

    Value logUOne = AtenLogOp::create(rewriter, loc, resultType, uOne);
    Value minusTwoLogUOne = AtenMulScalarOp::create(rewriter, loc, resultType,
                                                    logUOne, cstMinusTwo);
    Value r = AtenSqrtOp::create(rewriter, loc, resultType, minusTwoLogUOne);
    Value theta =
        AtenMulScalarOp::create(rewriter, loc, resultType, uTwo, cstTwoPie);
    Value cosTheta = AtenCosOp::create(rewriter, loc, resultType, theta);
    rewriter.replaceOpWithNewOp<AtenMulTensorOp>(op, op.getType(), r, cosTheta);
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.randn` op into `aten.randn.generator` op.
class DecomposeAtenRandnOp : public OpRewritePattern<AtenRandnOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRandnOp op,
                                PatternRewriter &rewriter) const override {
    Value none = Torch::ConstantNoneOp::create(rewriter, op.getLoc());
    rewriter.replaceOpWithNewOp<AtenRandnGeneratorOp>(
        op, op.getType(), op.getSize(), /*generator=*/none, op.getDtype(),
        op.getLayout(), op.getDevice(), op.getPinMemory());
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.randn_like` op into `aten.randn.generator` op.
class DecomposeAtenRandnLikeOp : public OpRewritePattern<AtenRandnLikeOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRandnLikeOp op,
                                PatternRewriter &rewriter) const override {
    // Only `none`, `contiguous` and `preserve` memory_format is supported.
    if (!isa<Torch::NoneType>(op.getMemoryFormat().getType())) {
      int64_t memoryFormat;
      if (!matchPattern(op.getMemoryFormat(),
                        m_TorchConstantInt(&memoryFormat)))
        return rewriter.notifyMatchFailure(
            op, "unimplemented: the memory format should be specified in "
                "an integer constant");
      if (memoryFormat != torch_upstream::MemoryFormat::Contiguous &&
          memoryFormat != torch_upstream::MemoryFormat::Preserve)
        return rewriter.notifyMatchFailure(
            op, "unimplemented: only none, contiguous and preserve "
                "memory_format is supported");
    }
    Value none = Torch::ConstantNoneOp::create(rewriter, op.getLoc());
    auto sizeListType =
        Torch::ListType::get(Torch::IntType::get(op.getContext()));
    Value sizeList =
        AtenSizeOp::create(rewriter, op.getLoc(), sizeListType, op.getSelf());
    rewriter.replaceOpWithNewOp<AtenRandnGeneratorOp>(
        op, op.getType(), sizeList, /*generator=*/none, op.getDtype(),
        op.getLayout(), op.getDevice(), op.getPinMemory());
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenRandOp : public OpRewritePattern<AtenRandOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRandOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    auto resultType = cast<BaseTensorType>(op.getType());

    if (!resultType.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "expected result type to have a dtype");
    }
    Value noneVal = Torch::ConstantNoneOp::create(rewriter, loc);
    Value low = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr((double)0.0));
    Value high = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr((double)1.0));
    FailureOr<Value> dtype = getDtypeFromOp(rewriter, op);
    if (failed(dtype)) {
      return rewriter.notifyMatchFailure(
          op, "could not determine dtype from the op.");
    }
    Value emptyTensor = AtenEmptyMemoryFormatOp::create(
        rewriter, loc, resultType, op.getSize(), /*dtype=*/*dtype,
        /*layout=*/op.getLayout(),
        /*device=*/op.getDevice(), /*pin_memory=*/op.getPinMemory(),
        /*memory_format=*/noneVal);
    rewriter.replaceOpWithNewOp<AtenUniformOp>(op, resultType, emptyTensor,
                                               /*from=*/low,
                                               /*to=*/high,
                                               /*generator=*/noneVal);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenLinspaceOp : public OpRewritePattern<AtenLinspaceOp> {
public:
  using OpRewritePattern<AtenLinspaceOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLinspaceOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *context = getContext();

    Value none = ConstantNoneOp::create(rewriter, loc);
    Value falseVal = ConstantBoolOp::create(rewriter, loc, false);
    Value zero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    Value one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));

    Value addStart;
    int64_t steps;
    auto si64Type = rewriter.getIntegerType(/*width=*/64, /*isSigned*/ true);
    auto fp32Type = rewriter.getF32Type();
    auto arangeIntType =
        getTensorTypeFromShapeValues({op.getSteps()}, si64Type);
    auto arangeFp32Type =
        getTensorTypeFromShapeValues({op.getSteps()}, fp32Type);
    if (matchPattern(op.getSteps(), m_TorchConstantInt(&steps)) && steps == 1) {
      // specically handle steps == 1
      Value arange = AtenArangeStartOp::create(
          rewriter, loc, arangeIntType, zero, op.getSteps(), /*dtype=*/none,
          op.getLayout(), op.getDevice(), op.getPinMemory());
      if (isa<Torch::FloatType>(op.getEnd().getType()) ||
          isa<Torch::FloatType>(op.getStart().getType())) {
        addStart = AtenAddScalarOp::create(rewriter, loc, arangeFp32Type,
                                           arange, op.getStart(), one);
      } else {
        addStart = AtenAddScalarOp::create(rewriter, loc, arangeIntType, arange,
                                           op.getStart(), one);
      }
    } else {
      // handle steps != 1 or dynamic steps
      Value neOrNot = AtenNeIntOp::create(rewriter, loc, op.getSteps(), one);
      RuntimeAssertOp::create(
          rewriter, loc, neOrNot,
          rewriter.getStringAttr("linspace's dynamic steps must not be 1"));
      // create arange: [0, ..., steps - 1]
      Value arange = AtenArangeStartOp::create(
          rewriter, loc, arangeIntType, zero, op.getSteps(), /*dtype=*/none,
          op.getLayout(), op.getDevice(), op.getPinMemory());
      // calculate (end - start) / (steps - 1)
      Value sub;
      if (isa<Torch::FloatType>(op.getEnd().getType()) ||
          isa<Torch::FloatType>(op.getStart().getType())) {
        sub = AtenSubOp::create(rewriter, loc, Torch::FloatType::get(context),
                                op.getEnd(), op.getStart());
      } else {
        sub = AtenSubIntOp::create(rewriter, loc, op.getEnd(), op.getStart());
      }
      Value div = AtenDivOp::create(
          rewriter, loc, sub,
          AtenSubIntOp::create(rewriter, loc, op.getSteps(), one));
      // calculate [0, ..., steps - 1] * ((end - start) / (steps - 1)) + start
      Value mulScalar =
          AtenMulScalarOp::create(rewriter, loc, arangeFp32Type, arange, div);
      addStart = AtenAddScalarOp::create(rewriter, loc, arangeFp32Type,
                                         mulScalar, op.getStart(), one);
    }
    // to dtype
    Value result;
    if (!isa<Torch::NoneType>(op.getDtype().getType())) {
      result = AtenToDtypeOp::create(rewriter, loc, op.getType(), addStart,
                                     op.getDtype(),
                                     /*non_blocking=*/falseVal,
                                     /*copy=*/falseVal, /*memory_format=*/none);
    } else {
      Value f32Type = ConstantIntOp::create(
          rewriter, loc, (int)torch_upstream::ScalarType::Float);
      result = AtenToDtypeOp::create(rewriter, loc, op.getType(), addStart,
                                     f32Type, /*non_blocking=*/falseVal,
                                     /*copy=*/falseVal, /*memory_format=*/none);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenVarMeanOp : public OpRewritePattern<AtenVarMeanOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenVarMeanOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value falseVal = ConstantBoolOp::create(rewriter, loc, false);
    Value noneVal = ConstantNoneOp::create(rewriter, loc);
    Value var = AtenVarDimOp::create(rewriter, loc, op.getType(0), op.getSelf(),
                                     /*dim=*/noneVal, op.getUnbiased(),
                                     /*keepdim=*/falseVal);
    Value mean = AtenMeanOp::create(rewriter, loc, op.getType(0), op.getSelf(),
                                    /*dtype=*/noneVal);
    rewriter.replaceOp(op, {var, mean});
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenNewEmptyStridedOp
    : public OpRewritePattern<AtenNewEmptyStridedOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNewEmptyStridedOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value opSize = op.getSize();
    Value opStride = op.getStride();

    if (failed(checkDefaultStrideHelper(op, rewriter, opSize, opStride, loc)))
      return rewriter.notifyMatchFailure(
          op, "Unable to determine if stride is default");

    rewriter.replaceOpWithNewOp<AtenNewEmptyOp>(
        op, op.getType(), op.getSelf(), op.getSize(), op.getDtype(),
        op.getLayout(), op.getDevice(), op.getPinMemory());

    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenEmptyStridedOp
    : public OpRewritePattern<AtenEmptyStridedOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenEmptyStridedOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value opSize = op.getSize();
    Value opStride = op.getStride();

    if (failed(checkDefaultStrideHelper(op, rewriter, opSize, opStride, loc)))
      return rewriter.notifyMatchFailure(
          op, "Unable to determine if stride is default");

    Value noneVal = ConstantNoneOp::create(rewriter, op.getLoc());

    FailureOr<Value> dtype = getDtypeFromOp(rewriter, op);
    if (failed(dtype)) {
      return rewriter.notifyMatchFailure(
          op, "could not determine dtype from the op.");
    }
    rewriter.replaceOpWithNewOp<AtenEmptyMemoryFormatOp>(
        op, op.getType(), op.getSize(), *dtype, op.getLayout(), op.getDevice(),
        op.getPinMemory(), /*memoryFormat=*/noneVal);
    return success();
  }
};
} // namespace

namespace {
class DecomposePrimsSqueezeOp : public OpRewritePattern<PrimsSqueezeOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(PrimsSqueezeOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getA();
    SmallVector<int64_t> dimensions;
    if (!matchPattern(op.getDimensions(),
                      m_TorchListOfConstantInts(dimensions)))
      return rewriter.notifyMatchFailure(
          op, "all dimensions must be constant ints");

    std::sort(dimensions.rbegin(), dimensions.rend());

    if (dimensions.size() == 0) {
      rewriter.replaceOp(op, input);
      return success();
    }
    Value result = input;
    for (unsigned i = 0; i < dimensions.size(); i++) {
      auto squeezeTensorInfo =
          squeezeTensor(rewriter, op, loc, dimensions[i], result);
      if (failed(squeezeTensorInfo)) {
        return rewriter.notifyMatchFailure(op,
                                           "cannot generate unsqueeze tensor");
      }
      result = *squeezeTensorInfo;
    }
    rewriter.replaceOpWithNewOp<Torch::TensorStaticInfoCastOp>(op, op.getType(),
                                                               result);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenMovedimIntOp : public OpRewritePattern<AtenMovedimIntOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenMovedimIntOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    std::optional<unsigned> maybeInputRank = getTensorRank(input);
    if (!maybeInputRank) {
      return rewriter.notifyMatchFailure(
          op, "expected input tensor to have a rank");
    }
    unsigned inputRank = *maybeInputRank;
    if (inputRank <= 1) {
      rewriter.replaceOp(op, input);
      return success();
    }

    int64_t srcDimInt, dstDimInt;
    if (matchPattern(op.getSource(), m_TorchConstantInt(&srcDimInt))) {
      srcDimInt = toPositiveDim(srcDimInt, inputRank);
      if (!isValidDim(srcDimInt, inputRank))
        return rewriter.notifyMatchFailure(op, "source is not a valid dim");
    } else {
      return rewriter.notifyMatchFailure(op, "source is not a constant int");
    }
    if (matchPattern(op.getDestination(), m_TorchConstantInt(&dstDimInt))) {
      dstDimInt = toPositiveDim(dstDimInt, inputRank);
      if (!isValidDim(dstDimInt, inputRank))
        return rewriter.notifyMatchFailure(op,
                                           "destination is not a valid dim");
    } else {
      return rewriter.notifyMatchFailure(op,
                                         "destination is not a constant int");
    }

    SmallVector<int64_t> dimsOrder =
        computeDimsOrderForMoveDim(srcDimInt, dstDimInt, inputRank);
    SmallVector<Value> cstDimsOrder;
    for (int64_t dim : dimsOrder)
      cstDimsOrder.push_back(Torch::ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(dim)));
    Value permuteDimsOrder = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op->getContext())),
        cstDimsOrder);
    rewriter.replaceOpWithNewOp<AtenPermuteOp>(op, op.getType(), input,
                                               permuteDimsOrder);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenCrossEntropyLossOp
    : public OpRewritePattern<AtenCrossEntropyLossOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenCrossEntropyLossOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value target = op.getTarget();
    std::optional<unsigned> maybeRank = getTensorRank(self);
    if (!maybeRank)
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: unranked input tensor");
    unsigned selfRank = maybeRank.value();
    maybeRank = getTensorRank(target);
    if (!maybeRank)
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: unranked target tensor");
    unsigned targetRank = maybeRank.value();
    Value reduction = op.getReduction();
    int64_t reductionInt;
    if (!matchPattern(reduction, m_TorchConstantInt(&reductionInt))) {
      return rewriter.notifyMatchFailure(op,
                                         "reduction should be a constant int!");
    }

    // When the input is 2-d i.e. of the form [minibatch, C] and target is 1-d
    // of the form [minibatch] the cross entropy loss decomposes to the
    // combination of softmax and nll loss as follows:
    // cross_entropy_loss = NLLLoss(LogSoftmax(input, dim=1), target)
    // Currently, we only support the above-mentioned case.
    if (selfRank != 2 || targetRank != 1) {
      return rewriter.notifyMatchFailure(
          op,
          "unimplemented: only support cases with 2-d input and 1-d target");
    }

    // TODO: Add support for label_smoothing value other than 0.0 (default
    // value).
    double labelSmoothing;
    if (!matchPattern(op.getLabelSmoothing(),
                      m_TorchConstantFloat(&labelSmoothing))) {
      return rewriter.notifyMatchFailure(
          op, "Only support constant float label_smoothing value");
    } else if (labelSmoothing != 0.0) {
      return rewriter.notifyMatchFailure(op,
                                         "unimplemented: only support default "
                                         "value of 0.0 for label_smoothing");
    }

    Value noneVal = ConstantNoneOp::create(rewriter, loc);
    Value dim = Torch::ConstantIntOp::create(rewriter, loc,
                                             rewriter.getI64IntegerAttr(1));
    Value logSoftmax = AtenLogSoftmaxIntOp::create(
        rewriter, loc, self.getType(), self, dim, /*dtype=*/noneVal);

    Type secondType;
    if (reductionInt == 0) {
      secondType = target.getType();
    } else {
      auto targetType = dyn_cast<BaseTensorType>(target.getType());
      secondType = targetType.getWithSizesAndDtype({}, targetType.getDtype());
    }

    Value nllLoss =
        AtenNllLossForwardOp::create(rewriter, loc, op.getType(), secondType,
                                     logSoftmax, target, op.getWeight(),
                                     op.getReduction(), op.getIgnoreIndex())
            ->getResult(0);
    rewriter.replaceOp(op, nllLoss);
    return success();
  }
};
} // namespace

namespace {
// Decompose aten::nll_loss_forward according to :
//  torch/_decomp/decompositions.py and
//  https://pytorch.org/docs/stable/generated/torch.nn.NLLLoss.html.
// The (self, target) can be:
//  1. [N, C] and [C],
//   or
//  2. [N] or [].
// The weight must be None or 1d where the numel must keep consistent with the
// number of classes.
class DecomposeAtenNllLossForwardOp
    : public OpRewritePattern<AtenNllLossForwardOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenNllLossForwardOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto ctx = op.getContext();

    auto self = op.getSelf();
    auto target = op.getTarget();

    auto selfType = dyn_cast<BaseTensorType>(self.getType());
    auto targetType = dyn_cast<BaseTensorType>(target.getType());

    // constraints.
    if (!selfType.hasSizes() || !targetType.hasSizes()) {
      return rewriter.notifyMatchFailure(
          op, "require self and target having sizes!");
    }

    if (!selfType.hasDtype() || !targetType.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "require self and target having dtype!");
    }

    auto selfSizes = selfType.getSizes();
    auto targetSizes = targetType.getSizes();
    int64_t selfRank = selfSizes.size();
    int64_t targetRank = targetSizes.size();
    if (selfRank <= 0 || selfRank > 2) {
      return rewriter.notifyMatchFailure(op, "input tensor should be 1D or 2D");
    }
    if (targetRank > 1) {
      return rewriter.notifyMatchFailure(op,
                                         "target tensor shoule be 0D or 1D!");
    }

    if (selfRank != 1 || targetRank != 0) {
      if (!(selfSizes[0] == kUnknownSize && targetSizes[0] == kUnknownSize) &&
          selfSizes[0] != targetSizes[0]) {
        return rewriter.notifyMatchFailure(
            op,
            "input tensor and target tensor should have the same batch size!");
      }
    }

    int64_t numClasses = selfSizes.back();
    auto weight = op.getWeight();
    auto weightT = weight.getType();
    if (!isa<Torch::NoneType>(weightT) && numClasses != kUnknownSize) {
      auto weightType = dyn_cast<BaseTensorType>(weightT);
      if (weightType.areAllSizesKnown()) {
        auto weightSizes = weightType.getSizes();
        int64_t weightNumel = 1;
        for (size_t i = 0; i < weightSizes.size(); i++) {
          weightNumel *= weightSizes[i];
        }
        if (weightNumel != numClasses) {
          return rewriter.notifyMatchFailure(
              op, "weight tensor should be defined either for all classes or "
                  "no classes!");
        }
      }
    }

    Value reductionValue = op.getReduction();
    int64_t reduction;
    if (!matchPattern(reductionValue, m_TorchConstantInt(&reduction))) {
      return rewriter.notifyMatchFailure(op,
                                         "reduction should be a constant int!");
    }

    // decomposation.
    uint64_t channelDim = 1;
    if (selfRank < 2) {
      channelDim = 0;
    }
    Value channelDimValue = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(channelDim));

    auto ignoreIndex = op.getIgnoreIndex();
    Value w;
    if (!isa<Torch::NoneType>(weightT)) {
      if (selfRank > 1) {
        auto weightType = dyn_cast<BaseTensorType>(weightT);
        auto weightSizes = weightType.getSizes();
        SmallVector<int64_t> newShapeList(selfRank, 1);
        newShapeList[channelDim] = weightSizes[0];
        SmallVector<Value> newShapeListValue;
        for (size_t i = 0; i < newShapeList.size(); ++i) {
          newShapeListValue.push_back(ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(newShapeList[i])));
        }
        Value newShape =
            PrimListConstructOp::create(rewriter, loc,
                                        rewriter.getType<Torch::ListType>(
                                            rewriter.getType<Torch::IntType>()),
                                        newShapeListValue);
        auto newType = weightType.getWithSizesAndDtype(newShapeList,
                                                       weightType.getDtype());
        w = AtenViewOp::create(rewriter, loc, newType, weight, newShape);
      } else {
        w = weight;
      }

      self = AtenMulTensorOp::create(rewriter, loc, self.getType(), self, w);
    }

    SmallVector<int64_t> targetDimSizes(targetSizes);
    Value zero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    auto condType =
        ValueTensorType::get(ctx, targetDimSizes, rewriter.getI1Type());
    auto unequalCond =
        AtenNeScalarOp::create(rewriter, loc, condType, target, ignoreIndex);
    auto zeroTensorType =
        ValueTensorType::get(ctx, {}, rewriter.getIntegerType(64, true));
    Value zeroTensor =
        PrimNumToTensorScalarOp::create(rewriter, loc, zeroTensorType, zero);
    auto safeTarget = AtenWhereSelfOp::create(rewriter, loc, target.getType(),
                                              unequalCond, target, zeroTensor);

    SmallVector<int64_t> safeTargetShape;
    for (size_t i = 0; i < targetSizes.size(); ++i) {
      if (channelDim == i) {
        safeTargetShape.push_back(1);
      }
      safeTargetShape.push_back(targetSizes[i]);
    }
    if (channelDim == safeTargetShape.size()) {
      safeTargetShape.push_back(1);
    }

    auto gatherType =
        ValueTensorType::get(ctx, safeTargetShape, targetType.getDtype());
    auto safeTarget_ = AtenUnsqueezeOp::create(rewriter, loc, gatherType,
                                               safeTarget, channelDimValue);
    auto falseValue =
        ConstantBoolOp::create(rewriter, loc, rewriter.getBoolAttr(false));
    auto none = ConstantNoneOp::create(rewriter, loc);
    auto _gather = AtenGatherOp::create(
        rewriter, loc,
        ValueTensorType::get(ctx, safeTargetShape, selfType.getDtype()), self,
        channelDimValue, safeTarget_, falseValue);
    Value gather = AtenNegOp::create(rewriter, loc, _gather.getType(), _gather);
    auto unequalCondType = cast<BaseTensorType>(unequalCond.getType());
    auto result = AtenWhereSelfOp::create(
        rewriter, loc,
        unequalCondType.getWithSizesAndDtype(unequalCondType.getSizes(),
                                             selfType.getDtype()),
        unequalCond,
        AtenSqueezeDimOp::create(
            rewriter, loc,
            ValueTensorType::get(ctx, targetSizes, selfType.getDtype()), gather,
            channelDimValue),
        zeroTensor);

    Value totalWeight;
    if (reduction == 0 && selfRank > 1) {
      auto zeroFloat =
          ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));
      Value twSize = PrimListConstructOp::create(
          rewriter, loc,
          rewriter.getType<Torch::ListType>(rewriter.getType<Torch::IntType>()),
          ValueRange({}));

      totalWeight =
          AtenNewFullOp::create(rewriter, loc, op.getType(1), self, twSize,
                                zeroFloat, none, none, none, none);
      rewriter.replaceOp(op, {result, totalWeight});

      return success();
    }

    if (!isa<Torch::NoneType>(weightT)) {
      auto wType = cast<BaseTensorType>(w.getType());
      auto newWType = wType.getWithSizesAndDtype(selfSizes, wType.getDtype());
      SmallVector<Value> selfSizesValue;
      for (size_t i = 0; i < selfSizes.size(); ++i) {
        selfSizesValue.push_back(ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(selfSizes[i])));
      }
      auto wSize = PrimListConstructOp::create(
          rewriter, loc,
          rewriter.getType<Torch::ListType>(rewriter.getType<Torch::IntType>()),
          selfSizesValue);
      w = AtenExpandOp::create(rewriter, loc, newWType, w, wSize, falseValue);
      auto wSumGather = AtenGatherOp::create(
          rewriter, loc,
          ValueTensorType::get(ctx, safeTargetShape, wType.getDtype()), w,
          channelDimValue, safeTarget_, falseValue);
      auto wSumSq = AtenSqueezeDimOp::create(
          rewriter, loc,
          ValueTensorType::get(ctx, targetSizes, wType.getDtype()), wSumGather,
          channelDimValue);
      auto wSum = AtenWhereSelfOp::create(
          rewriter, loc,
          ValueTensorType::get(ctx, unequalCondType.getSizes(),
                               wType.getDtype()),
          unequalCond, wSumSq, zeroTensor);

      totalWeight = AtenSumOp::create(rewriter, loc, op.getType(1), wSum, none);
    } else {
      totalWeight =
          AtenSumOp::create(rewriter, loc, op.getType(1), unequalCond, none);
    }

    auto resultSum =
        AtenSumOp::create(rewriter, loc, op.getType(0), result, none);
    if (reduction == 1) {
      auto resultMean = AtenDivTensorOp::create(rewriter, loc, op.getType(0),
                                                resultSum, totalWeight);
      rewriter.replaceOp(op, {resultMean, totalWeight});

      return success();
    }

    rewriter.replaceOp(op, {resultSum, totalWeight});
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenPoissonNllLossOp
    : public OpRewritePattern<AtenPoissonNllLossOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenPoissonNllLossOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getInput();
    Value target = op.getTarget();
    Value logInput = op.getLogInput();
    Value full = op.getFull();
    Value reduction = op.getReduction();
    Value eps = op.getEps();

    bool logInVal, fullVal;
    if (!matchPattern(logInput, m_TorchConstantBool(&logInVal)))
      return rewriter.notifyMatchFailure(
          op, "expected logInput argument to be constant bool");
    if (!matchPattern(full, m_TorchConstantBool(&fullVal)))
      return rewriter.notifyMatchFailure(
          op, "expected full argument to be constant bool");

    int64_t reductionInt;
    if (!matchPattern(reduction, m_TorchConstantInt(&reductionInt)))
      return rewriter.notifyMatchFailure(op, "expected constant reduction");

    double epsFloat;
    if (!matchPattern(eps, m_TorchConstantFloat(&epsFloat))) {
      return rewriter.notifyMatchFailure(op, "expected constant eps");
    }
    // TODO: add support for full=true (Stirling approximation)
    if (fullVal)
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: full loss computation is not supported");

    Value one =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(1.0));
    Value epsConst = ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(epsFloat));

    Value safeInput = AtenAddScalarOp::create(rewriter, loc, input.getType(),
                                              input, epsConst, one);

    Value loss;
    if (logInVal) {
      Value expIn = AtenExpOp::create(rewriter, loc, input.getType(), input);
      Value targetMulInput = AtenMulTensorOp::create(
          rewriter, loc, input.getType(), target, input);
      loss = AtenSubTensorOp::create(rewriter, loc, input.getType(), expIn,
                                     targetMulInput, one);
    } else {
      Value logSafeInput =
          AtenLogOp::create(rewriter, loc, input.getType(), safeInput);
      Value targetMulLog = AtenMulTensorOp::create(
          rewriter, loc, input.getType(), target, logSafeInput);
      loss = AtenSubTensorOp::create(rewriter, loc, input.getType(), input,
                                     targetMulLog, one);
    }

    Value result = loss;
    if (reductionInt == 1) {
      // Case 1: Mean Reduction
      result = AtenMeanOp::create(rewriter, loc, op.getType(), loss,
                                  ConstantNoneOp::create(rewriter, loc));
    } else if (reductionInt == 2) {
      // Case 2: Sum Reduction
      result = AtenSumOp::create(rewriter, loc, op.getType(), loss,
                                 ConstantNoneOp::create(rewriter, loc));
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenKlDivOp : public OpRewritePattern<AtenKlDivOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenKlDivOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value target = op.getTarget();
    Value reductionValue = op.getReduction();
    Value logTargetValue = op.getLogTarget();

    auto selfTy = cast<ValueTensorType>(self.getType());
    auto targetTy = cast<ValueTensorType>(target.getType());
    auto outTy = cast<ValueTensorType>(op.getType());

    if (!selfTy.hasSizes() || !targetTy.hasSizes() || !outTy.hasSizes()) {
      return rewriter.notifyMatchFailure(
          op, "require self, target and output having sizes!");
    }

    if (!selfTy.hasDtype() || !targetTy.hasDtype() || !outTy.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "require self, target and output having dtype!");
    }

    // Extract boolean value from logTarget argument
    bool logTargetBool;
    if (!matchPattern(logTargetValue, m_TorchConstantBool(&logTargetBool)))
      return rewriter.notifyMatchFailure(
          op, "Expected a constant boolean value for logTargetBool");

    // Default: target tensor is not in log space
    Value logOfTarget;
    if (!logTargetBool) {
      logOfTarget = AtenLogOp::create(rewriter, loc, targetTy, target);
    } else {
      logOfTarget = target;
    }

    Value constOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value subValue = AtenSubTensorOp::create(rewriter, loc, selfTy, logOfTarget,
                                             self, constOne);

    // if target tensor is already in log space
    if (logTargetBool) {
      target = AtenExpOp::create(rewriter, loc, targetTy, target);
    }
    Value lossPointwise =
        AtenMulTensorOp::create(rewriter, loc, targetTy, target, subValue);

    // Extract reduction int value from reduction argument
    int64_t reduction;
    if (!matchPattern(reductionValue, m_TorchConstantInt(&reduction))) {
      return rewriter.notifyMatchFailure(op,
                                         "reduction should be a constant int!");
    }

    Value loss;
    Value none = ConstantNoneOp::create(rewriter, loc);
    // reduction: mean
    if (reduction == 1) {
      loss = AtenMeanOp::create(rewriter, loc, outTy, lossPointwise, none);
    } else if (reduction == 2) {
      // reduction: sum
      loss = AtenSumOp::create(rewriter, loc, outTy, lossPointwise, none);
    } else {
      // reduction: none
      loss = lossPointwise;
    }

    rewriter.replaceOp(op, loss);

    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenBinaryCrossEntropyWithLogitsOp
    : public OpRewritePattern<AtenBinaryCrossEntropyWithLogitsOp> {
  using OpRewritePattern<AtenBinaryCrossEntropyWithLogitsOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenBinaryCrossEntropyWithLogitsOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto self = op.getSelf();
    auto target = op.getTarget();
    auto posWeight = op.getPosWeight();
    auto weight = op.getWeight();
    auto reduction = op.getReduction();

    Value loss;
    auto one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    auto _one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(-1));

    auto _target =
        AtenMulScalarOp::create(rewriter, loc, target.getType(), target, _one);
    auto _target_1 = AtenAddScalarOp::create(rewriter, loc, _target.getType(),
                                             _target, one, one);
    Value mm =
        AtenMulTensorOp::create(rewriter, loc, self.getType(), _target_1, self);
    Value logSigm =
        AtenLogSigmoidOp::create(rewriter, loc, self.getType(), self);

    if (!isa<Torch::NoneType>(posWeight.getType())) {
      auto logWeight = AtenAddScalarOp::create(
          rewriter, loc, posWeight.getType(),
          AtenSubScalarOp::create(rewriter, loc, posWeight.getType(), posWeight,
                                  one, one),
          one, one);
      loss = AtenSubTensorOp::create(
          rewriter, loc, mm.getType(), mm,
          AtenMulTensorOp::create(rewriter, loc, logWeight.getType(), logWeight,
                                  logSigm),
          one);
    } else {
      loss = AtenSubTensorOp::create(rewriter, loc, mm.getType(), mm, logSigm,
                                     one);
    }

    if (!isa<Torch::NoneType>(weight.getType())) {
      loss =
          AtenMulTensorOp::create(rewriter, loc, loss.getType(), loss, weight);
    }

    // apply loss reduction.
    int64_t reductionInt;
    if (!matchPattern(reduction, m_TorchConstantInt(&reductionInt))) {
      return rewriter.notifyMatchFailure(op, "no reduction type is appointed!");
    }

    auto none = ConstantNoneOp::create(rewriter, loc);
    Value res;
    if (reductionInt == 1) {
      res = AtenMeanOp::create(rewriter, loc, op.getType(), loss, none);
    } else if (reductionInt == 2) {
      res = AtenSumOp::create(rewriter, loc, op.getType(), loss, none);
    } else {
      res = loss;
    }

    rewriter.replaceOp(op, res);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenExp2Op : public OpRewritePattern<AtenExp2Op> {
  using OpRewritePattern<AtenExp2Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenExp2Op op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();

    auto resultTy = dyn_cast<ValueTensorType>(op.getType());
    if (!resultTy || !resultTy.hasDtype()) {
      return rewriter.notifyMatchFailure(op, "result must have dtype");
    }

    auto two =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(2));
    Value to = convertTensorToDtype(rewriter, loc, self, resultTy.getDtype());
    Value pow = AtenPowScalarOp::create(rewriter, loc, resultTy, two, to);
    rewriter.replaceOp(op, pow);
    return success();
  }
};

} // namespace

namespace {
class DecomposeAtenOneHotOp : public OpRewritePattern<AtenOneHotOp> {
  using OpRewritePattern<AtenOneHotOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenOneHotOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto context = op.getContext();

    Value input = op.getSelf();
    auto inputType = cast<BaseTensorType>(input.getType());
    if (!inputType.hasSizes())
      return rewriter.notifyMatchFailure(
          op, "input tensor should have known sizes.");
    int64_t inputRank = inputType.getSizes().size();
    int64_t numClasses = Torch::kUnknownSize;
    auto resultType = cast<ValueTensorType>(op.getType());
    matchPattern(op.getNumClasses(), m_TorchConstantInt(&numClasses));
    Value none = ConstantNoneOp::create(rewriter, loc);

    // arange tensor
    auto si64Type = IntegerType::get(context, 64, IntegerType::Signed);
    auto arangeType =
        ValueTensorType::get(context, llvm::ArrayRef(numClasses), si64Type);
    Value arangeTensor =
        AtenArangeOp::create(rewriter, loc, arangeType, op.getNumClasses(),
                             /*dtype=*/none, /*layout=*/none,
                             /*device=*/none, /*pin_memory=*/none);

    // unsqueeze input
    Value rankV = ConstantIntOp::create(rewriter, loc,
                                        rewriter.getI64IntegerAttr(inputRank));
    auto unsqueeze = Torch::unsqueezeTensor(rewriter, op, input, rankV);
    if (failed(unsqueeze))
      return rewriter.notifyMatchFailure(op,
                                         "cannot generate unsqueeze tensor");

    Value unsqueezeTensor =
        convertTensorToDtype(rewriter, loc, *unsqueeze, si64Type);

    // compare
    auto eqType = ValueTensorType::get(
        context, cast<BaseTensorType>(op.getType()).getSizes(),
        IntegerType::get(context, 1));
    Value eqTensor = AtenEqTensorOp::create(rewriter, loc, eqType,
                                            unsqueezeTensor, arangeTensor);

    // convert to si64
    Value result =
        convertTensorToDtype(rewriter, loc, eqTensor, resultType.getDtype());
    rewriter.replaceOp(op, result);
    return success();
  }
};

} // namespace

namespace {
// Decompose `aten.var_mean.dim` op into `aten.var.dim` and
// `aten.mean.dim` op.
class DecomposeAtenVarMeanDimOp : public OpRewritePattern<AtenVarMeanDimOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenVarMeanDimOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value noneVal = ConstantNoneOp::create(rewriter, loc);
    Value var =
        AtenVarDimOp::create(rewriter, loc, op.getType(0), op.getSelf(),
                             op.getDim(), op.getUnbiased(), op.getKeepdim());
    Value mean =
        AtenMeanDimOp::create(rewriter, loc, op.getType(0), op.getSelf(),
                              op.getDim(), op.getKeepdim(),
                              /*dtype=*/noneVal);
    rewriter.replaceOp(op, {var, mean});
    return success();
  }
};
} // namespace

namespace {
// decompose aten.scalar_tensor to prim.NumToTensor.Scalar and
// aten.to.dtype_layout
class DecomposeAtenScalarTensor : public OpRewritePattern<AtenScalarTensorOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenScalarTensorOp op,
                                PatternRewriter &rewriter) const override {

    auto resultTy = cast<BaseTensorType>(op.getResult().getType());
    auto scalarTy = getBuiltInTypeForTorchScalar(op.getS().getType());
    Value numToTensor = PrimNumToTensorScalarOp::create(
        rewriter, op.getLoc(),
        resultTy.getWithSizesAndDtype(resultTy.getOptionalSizes(), scalarTy),
        op.getS());

    Value cstNone = ConstantNoneOp::create(rewriter, op.getLoc());
    Value cstFalse =
        Torch::ConstantBoolOp::create(rewriter, op.getLoc(), false);
    Value dtype =
        getDtypeIntValueForType(rewriter, op.getLoc(), resultTy.getDtype());
    Value toDTypeLayout = AtenToDtypeLayoutOp::create(
        rewriter, op.getLoc(), op.getType(), numToTensor, dtype, op.getLayout(),
        op.getDevice(), op.getPinMemory(), /*non_blocking=*/cstFalse,
        /*copy=*/cstFalse, /*memory_format=*/cstNone);
    rewriter.replaceOp(op, toDTypeLayout);
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.topk` op into `aten.sort` and `aten.slice.Tensor` op.
class DecomposeAtenTopkOp : public OpRewritePattern<AtenTopkOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenTopkOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto context = op.getContext();

    bool sorted;
    if (!matchPattern(op.getSorted(), m_TorchConstantBool(&sorted)))
      return rewriter.notifyMatchFailure(
          op, "Expected a constant boolean value for sorted");
    if (!sorted)
      return rewriter.notifyMatchFailure(
          op, "unimplemented: sorted value arg must be set to True");

    Value self = op.getSelf();
    Value dim = op.getDim();
    auto selfType = cast<BaseTensorType>(self.getType());
    auto sortIndicesType = selfType.getWithSizesAndDtype(
        selfType.getOptionalSizes(),
        IntegerType::get(context, 64, IntegerType::Signed));
    auto sortOpResult = AtenSortOp::create(rewriter, loc, self.getType(),
                                           sortIndicesType, self, dim,
                                           /*descending=*/op.getLargest());
    Value start = Torch::ConstantIntOp::create(rewriter, loc,
                                               rewriter.getI64IntegerAttr(0));
    Value step = Torch::ConstantIntOp::create(rewriter, loc,
                                              rewriter.getI64IntegerAttr(1));
    Value resultValue =
        AtenSliceTensorOp::create(rewriter, loc, op->getResultTypes()[0],
                                  sortOpResult->getResult(0), dim, start,
                                  /*end=*/op.getK(), step);
    Value resultIndices =
        AtenSliceTensorOp::create(rewriter, loc, op->getResultTypes()[1],
                                  sortOpResult->getResult(1), dim, start,
                                  /*end=*/op.getK(), step);
    rewriter.replaceOp(op, {resultValue, resultIndices});
    return success();
  }
};
} // namespace

namespace {
// decompose aten.argsort to aten.sort
class DecomposeAtenArgsortOp : public OpRewritePattern<AtenArgsortOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenArgsortOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto context = op.getContext();

    Value self = op.getSelf();
    Value dim = op.getDim();
    Value descending = op.getDescending();
    auto selfType = cast<BaseTensorType>(self.getType());
    auto sortIndicesType = selfType.getWithSizesAndDtype(
        selfType.getOptionalSizes(),
        IntegerType::get(context, 64, IntegerType::Signed));
    auto sortOpResult = AtenSortOp::create(
        rewriter, loc, self.getType(), sortIndicesType, self, dim, descending);
    rewriter.replaceOp(op, sortOpResult->getResult(1));
    return success();
  }
};
} // namespace

namespace {

/// Creates coefficients based on DFT definition, see
/// https://en.wikipedia.org/wiki/Discrete_Fourier_transform.
/// Even indices of the second dimension are for the real components of the
/// output. Odd indices for the imaginary components.
Value getDFTMatmulCoeff(PatternRewriter &rewriter, Location loc,
                        ValueTensorType matrixType) {
  // scale = 2 * pi / N
  double scale = 2 * llvm::numbers::pi / matrixType.getSizes()[0];

  SmallVector<Attribute> values;
  assert(matrixType.getSizes().size() == 2 && "expected 2D matrix");
  for (auto i : llvm::seq<unsigned>(0, matrixType.getSizes()[0])) {
    for (auto j : llvm::seq<unsigned>(0, matrixType.getSizes()[1])) {
      const bool isImagPart = j % 2;
      double v = scale * i * (j / 2);
      v = isImagPart ? -sin(v) : cos(v);
      values.push_back(rewriter.getF32FloatAttr(v));
    }
  }

  return ValueTensorLiteralOp::create(
      rewriter, loc, matrixType,
      DenseElementsAttr::get(matrixType.toBuiltinTensor(),
                             ArrayRef<Attribute>(values)));
}

class DecomposeAtenFftRfftOp final : public OpRewritePattern<AtenFftRfftOp> {

  using OpRewritePattern<AtenFftRfftOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFftRfftOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();

    int64_t dim;
    auto dimVal = op.getDim();
    if (isa<torch::Torch::NoneType>(dimVal.getType())) {
      dim = -1;
    } else if (!matchPattern(dimVal, torch::Torch::m_TorchConstantInt(&dim))) {
      return rewriter.notifyMatchFailure(
          op, "unimplemented: requires dim to be constant");
    }

    if (!isa<torch::Torch::NoneType>(op.getN().getType())) {
      return rewriter.notifyMatchFailure(op, "unimplemented: parameter n");
    }

    if (!isa<torch::Torch::NoneType>(op.getNorm().getType())) {
      return rewriter.notifyMatchFailure(op, "unimplemented: parameter norm");
    }

    BaseTensorType inputType = cast<BaseTensorType>(self.getType());

    if (!inputType.hasSizes()) {
      return rewriter.notifyMatchFailure(
          op, "unsupported: only ranked tensors are supported");
    }

    const ArrayRef<int64_t> inputShape = inputType.getSizes();
    dim += dim < 0 ? inputShape.size() : 0;

    const int64_t fftLength = inputShape[dim];
    if (fftLength == kUnknownSize) {
      return rewriter.notifyMatchFailure(
          op, "unsupported: input signal length must be known");
    }
    const int64_t rank = inputShape.size();
    const int64_t lastDim = rank - 1;
    const int64_t outputFftDim = fftLength / 2 + 1;
    const bool needTranspose = dim != lastDim;

    auto transposeValue = [](PatternRewriter &rewriter, Location loc,
                             Value input, int64_t dimA, int64_t dimB,
                             Value &transposed) {
      Type transposedType;
      if (failed(getTransposedType(cast<BaseTensorType>(input.getType()), dimA,
                                   dimB, transposedType)))
        return failure();
      Value cstDimA = ConstantIntOp::create(rewriter, loc,
                                            rewriter.getI64IntegerAttr(dimA));
      Value cstDimB = ConstantIntOp::create(rewriter, loc,
                                            rewriter.getI64IntegerAttr(dimB));
      transposed = AtenTransposeIntOp::create(rewriter, loc, transposedType,
                                              input, cstDimA, cstDimB);
      return success();
    };

    SmallVector<int64_t> lhsShape(inputShape);
    // Transpose if FFT dimension is not the last one
    if (needTranspose) {
      if (failed(transposeValue(rewriter, loc, self, dim, lastDim, self))) {
        return failure();
      }
      std::swap(lhsShape[dim], lhsShape[lastDim]);
    }
    // self : (D_0 x ... x D_m x fftLength)

    Type dtype = inputType.getOptionalDtype();

    // coeff : (fftLength x outputFftDim*2)
    ValueTensorType matrixType = ValueTensorType::get(
        op.getContext(), SmallVector<int64_t>{fftLength, outputFftDim * 2},
        dtype);
    Value coeffMatrix = getDFTMatmulCoeff(rewriter, loc, matrixType);

    // X = matmul(self, coeff) : (D_0 x ... x D_m x outputFftDim*2)
    SmallVector<int64_t> matmulShape(lhsShape.begin(), lhsShape.end() - 1);
    matmulShape.push_back(outputFftDim * 2);
    ValueTensorType matmulType =
        ValueTensorType::get(op.getContext(), matmulShape, dtype);
    Value flatRes =
        AtenMatmulOp::create(rewriter, loc, matmulType, self, coeffMatrix);

    // Y = unflatten(X, -1, [outputFftDim, 2])
    //        : (D_0 x ... x D_m x outputFftDim x 2)
    // Z = view_as_complex(Y) : complex(D_0 x ... x D_m x outputFftDim)
    SmallVector<int64_t> complexResShape(matmulShape);
    complexResShape.back() = outputFftDim;
    SmallVector<int64_t> unflattenedResShape(complexResShape);
    unflattenedResShape.push_back(2);
    Type unflattenedResType =
        ValueTensorType::get(op.getContext(), unflattenedResShape, dtype);
    Value cstMinusOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(-1));
    Value unflattenSizes = toIntListConstruct(rewriter, loc, {outputFftDim, 2});
    Value unflattenedRes =
        AtenUnflattenIntOp::create(rewriter, loc, unflattenedResType, flatRes,
                                   /*dim=*/cstMinusOne, unflattenSizes);
    Type complexResType = ValueTensorType::get(op.getContext(), complexResShape,
                                               ComplexType::get(dtype));
    Value complexRes = AtenViewAsComplexOp::create(
        rewriter, loc, complexResType, unflattenedRes);

    // Transpose back
    if (needTranspose) {
      if (failed(transposeValue(rewriter, loc, complexRes, dim, lastDim,
                                complexRes))) {
        return failure();
      }
    }

    rewriter.replaceOp(op, {complexRes});

    return success();
  }
};

} // namespace

namespace {
// Decompose `aten.hann_window` into `aten.arange.start`, `aten.mul.Scalar`,
// `aten.sin` and `aten.square` or into `aten.ones` in the trivial case
class DecomposeAtenHannWindowPeriodicOp
    : public OpRewritePattern<AtenHannWindowPeriodicOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenHannWindowPeriodicOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();
    Type opType = op.getType();

    Value opWindowLength = op.getWindowLength();
    Value opDtype = op.getDtype();
    Value opLayout = op.getLayout();
    Value opDevice = op.getDevice();
    Value opPinMemory = op.getPinMemory();

    int64_t window_length;
    if (!matchPattern(opWindowLength, m_TorchConstantInt(&window_length)) ||
        window_length <= 0)
      return rewriter.notifyMatchFailure(
          op, "Expected a constant integer greater than zero");
    bool periodic;
    if (!matchPattern(op.getPeriodic(), m_TorchConstantBool(&periodic)))
      return rewriter.notifyMatchFailure(
          op, "Expected a constant boolean value for periodic");

    if (window_length == 1) {
      Value one =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
      SmallVector<Value> sizes({one});
      Value sizeList = PrimListConstructOp::create(
          rewriter, loc, ListType::get(IntType::get(context)), sizes);
      rewriter.replaceOpWithNewOp<AtenOnesOp>(op, opType, sizeList, opDtype,
                                              opLayout, opDevice, opPinMemory);
      return success();
    }

    Value zero =
        ConstantFloatOp::create(rewriter, loc, rewriter.getF64FloatAttr(0.0));

    Value arange = AtenArangeStartOp::create(rewriter, loc, opType, zero,
                                             op.getWindowLength(), opDtype,
                                             opLayout, opDevice, opPinMemory);

    double denominator = !periodic ? window_length - 1 : window_length;

    double piOverDenominator = 3.14159 / denominator;

    Value cstFactor = ConstantFloatOp::create(
        rewriter, loc, rewriter.getF64FloatAttr(piOverDenominator));

    Value fraction =
        AtenMulScalarOp::create(rewriter, loc, opType, arange, cstFactor);
    Value sine = AtenSinOp::create(rewriter, loc, opType, fraction);

    rewriter.replaceOpWithNewOp<AtenSquareOp>(op, opType, sine);

    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.scatter.value` op into `aten.scatter.src` op.
class DecomposeAtenScatterValueOp
    : public OpRewritePattern<AtenScatterValueOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenScatterValueOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();
    Value self = op.getSelf();
    Value index = op.getIndex();
    std::optional<unsigned> maybeIndexRank = getTensorRank(index);
    if (!maybeIndexRank) {
      return rewriter.notifyMatchFailure(
          op, "expected index tensor to have a rank");
    }
    unsigned indexRank = *maybeIndexRank;
    SmallVector<Value> sizes;
    for (int64_t i = 0; i < indexRank; ++i) {
      Value dim =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(i));
      sizes.push_back(AtenSizeIntOp::create(rewriter, loc, index, /*dim=*/dim));
    }
    Value sizeList = PrimListConstructOp::create(
        rewriter, loc, ListType::get(IntType::get(context)), sizes);

    auto selfType = cast<BaseTensorType>(self.getType());
    auto indexType = cast<BaseTensorType>(index.getType());
    BaseTensorType srcType = cast<BaseTensorType>(selfType.getWithSizesAndDtype(
        indexType.getOptionalSizes(), selfType.getOptionalDtype()));
    Value src =
        createInitTensor(rewriter, loc, srcType, op.getValue(), sizeList);
    rewriter.replaceOpWithNewOp<AtenScatterSrcOp>(op, op.getType(), self,
                                                  op.getDim(), index, src);
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.max_unpool2d` and `aten.max_unpool3d` into `aten.view`,
// `aten.zeros`, `aten.scatter.src`, and `aten.view`:
//
//   src  = aten.view(self,    [leading..., prod(in_spatial)])
//   idx  = aten.view(indices, [leading..., prod(in_spatial)])
//   zero = aten.zeros([leading..., prod(out_spatial)], dtype=self.dtype)
//   out  = aten.scatter.src(zero, dim=leadingDims, idx, src)
//   res  = aten.view(out, [leading..., out_spatial...])
//
// This runs in O(#in) linear time and handles arbitrary stride, padding, and
// overlapping pooling windows uniformly across all backends.
template <typename OpTy, int64_t SpatialDims>
class DecomposeAtenMaxUnpoolOp : public OpRewritePattern<OpTy> {
public:
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();
    Value self = op.getSelf();
    Value indices = op.getIndices();

    auto selfType = dyn_cast<BaseTensorType>(self.getType());
    auto indicesType = dyn_cast<BaseTensorType>(indices.getType());
    auto resultType = dyn_cast<BaseTensorType>(op.getType());
    if (!selfType || !indicesType || !resultType || !selfType.hasSizes() ||
        !selfType.hasDtype() || !indicesType.hasSizes() ||
        !indicesType.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "expected ranked tensors with known dtypes");
    }

    ArrayRef<int64_t> selfSizes = selfType.getSizes();
    ArrayRef<int64_t> indicesSizes = indicesType.getSizes();
    int64_t rank = static_cast<int64_t>(selfSizes.size());
    if (rank != SpatialDims + 1 && rank != SpatialDims + 2) {
      return rewriter.notifyMatchFailure(
          op, "unexpected input rank for max_unpool");
    }
    if (static_cast<int64_t>(indicesSizes.size()) != rank) {
      return rewriter.notifyMatchFailure(
          op, "expected self and indices to have the same rank");
    }
    int64_t leadingDims = rank - SpatialDims;

    SmallVector<Value> outputSizeElems;
    if (!getListConstructElements(op.getOutputSize(), outputSizeElems) ||
        (static_cast<int64_t>(outputSizeElems.size()) != SpatialDims &&
         static_cast<int64_t>(outputSizeElems.size()) != rank)) {
      return rewriter.notifyMatchFailure(
          op, "expected output_size to be a list construct of spatial dims");
    }
    ArrayRef<Value> outputSpatialSizes =
        ArrayRef<Value>(outputSizeElems).take_back(SpatialDims);

    // Collect leading dimension values and static sizes.
    SmallVector<Value> leadingSizeValues;
    SmallVector<int64_t> selfFlatStaticShape;
    SmallVector<int64_t> indicesFlatStaticShape;
    SmallVector<int64_t> outFlatStaticShape;
    for (int64_t i = 0; i < leadingDims; ++i) {
      int64_t selfDim = selfSizes[i];
      int64_t outDim = selfDim;
      if (resultType.hasSizes() &&
          static_cast<int64_t>(resultType.getSizes().size()) == rank &&
          resultType.getSizes()[i] != kUnknownSize) {
        outDim = resultType.getSizes()[i];
      }
      if (selfDim != kUnknownSize) {
        leadingSizeValues.push_back(ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(selfDim)));
      } else {
        Value dimIdx =
            ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(i));
        leadingSizeValues.push_back(
            AtenSizeIntOp::create(rewriter, loc, self, dimIdx));
      }
      selfFlatStaticShape.push_back(selfDim);
      indicesFlatStaticShape.push_back(indicesSizes[i]);
      outFlatStaticShape.push_back(outDim);
    }

    // Compute flattened input spatial size (runtime Value and static size).
    int64_t staticSelfSpatialProd = 1;
    bool selfSpatialAllStatic = true;
    int64_t staticIndicesSpatialProd = 1;
    bool indicesSpatialAllStatic = true;
    for (int64_t i = leadingDims; i < rank; ++i) {
      if (selfSizes[i] == kUnknownSize)
        selfSpatialAllStatic = false;
      else
        staticSelfSpatialProd *= selfSizes[i];
      if (indicesSizes[i] == kUnknownSize)
        indicesSpatialAllStatic = false;
      else
        staticIndicesSpatialProd *= indicesSizes[i];
    }
    Value inSpatialProd;
    if (selfSpatialAllStatic) {
      inSpatialProd = ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(staticSelfSpatialProd));
    } else {
      for (int64_t i = leadingDims; i < rank; ++i) {
        Value dimVal;
        if (selfSizes[i] != kUnknownSize) {
          dimVal = ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(selfSizes[i]));
        } else {
          Value dimIdx = ConstantIntOp::create(rewriter, loc,
                                               rewriter.getI64IntegerAttr(i));
          dimVal = AtenSizeIntOp::create(rewriter, loc, self, dimIdx);
        }
        inSpatialProd =
            inSpatialProd
                ? AtenMulIntOp::create(rewriter, loc, inSpatialProd, dimVal)
                : dimVal;
      }
    }
    selfFlatStaticShape.push_back(selfSpatialAllStatic ? staticSelfSpatialProd
                                                       : kUnknownSize);
    indicesFlatStaticShape.push_back(
        indicesSpatialAllStatic ? staticIndicesSpatialProd : kUnknownSize);

    // Compute flattened output spatial size (runtime Value and static size).
    int64_t staticOutSpatialProd = 1;
    bool outSpatialAllStatic = true;
    for (int64_t i = 0; i < SpatialDims; ++i) {
      int64_t staticDim = kUnknownSize;
      if (matchPattern(outputSpatialSizes[i], m_TorchConstantInt(&staticDim))) {
        staticOutSpatialProd *= staticDim;
      } else if (resultType.hasSizes() &&
                 static_cast<int64_t>(resultType.getSizes().size()) == rank &&
                 resultType.getSizes()[leadingDims + i] != kUnknownSize) {
        staticOutSpatialProd *= resultType.getSizes()[leadingDims + i];
      } else {
        outSpatialAllStatic = false;
      }
    }
    Value outSpatialProd;
    if (outSpatialAllStatic) {
      outSpatialProd = ConstantIntOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(staticOutSpatialProd));
    } else {
      for (Value dimVal : outputSpatialSizes) {
        outSpatialProd =
            outSpatialProd
                ? AtenMulIntOp::create(rewriter, loc, outSpatialProd, dimVal)
                : dimVal;
      }
    }
    outFlatStaticShape.push_back(outSpatialAllStatic ? staticOutSpatialProd
                                                     : kUnknownSize);

    auto listIntType = ListType::get(IntType::get(context));

    SmallVector<Value> inFlatShapeElems(leadingSizeValues.begin(),
                                        leadingSizeValues.end());
    inFlatShapeElems.push_back(inSpatialProd);
    Value inFlatShapeList = PrimListConstructOp::create(
        rewriter, loc, listIntType, inFlatShapeElems);

    SmallVector<Value> outFlatShapeElems(leadingSizeValues.begin(),
                                         leadingSizeValues.end());
    outFlatShapeElems.push_back(outSpatialProd);
    Value outFlatShapeList = PrimListConstructOp::create(
        rewriter, loc, listIntType, outFlatShapeElems);

    SmallVector<Value> outShapeElems(leadingSizeValues.begin(),
                                     leadingSizeValues.end());
    outShapeElems.append(outputSpatialSizes.begin(), outputSpatialSizes.end());
    Value outShapeList =
        PrimListConstructOp::create(rewriter, loc, listIntType, outShapeElems);

    auto selfFlatType = cast<BaseTensorType>(selfType.getWithSizesAndDtype(
        selfFlatStaticShape, selfType.getDtype()));
    auto indicesFlatType =
        cast<BaseTensorType>(indicesType.getWithSizesAndDtype(
            indicesFlatStaticShape, indicesType.getDtype()));
    auto outFlatType = cast<BaseTensorType>(resultType.getWithSizesAndDtype(
        outFlatStaticShape, selfType.getDtype()));

    Value srcFlat =
        AtenViewOp::create(rewriter, loc, selfFlatType, self, inFlatShapeList);
    Value idxFlat = AtenViewOp::create(rewriter, loc, indicesFlatType, indices,
                                       inFlatShapeList);

    Value cstNone = ConstantNoneOp::create(rewriter, loc);
    Value dtype = getDtypeIntValueForType(rewriter, loc, selfType.getDtype());
    Value zerosFlat =
        AtenZerosOp::create(rewriter, loc, outFlatType, outFlatShapeList, dtype,
                            /*layout=*/cstNone,
                            /*device=*/cstNone,
                            /*pin_memory=*/cstNone);

    Value scatterDim = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(leadingDims));
    Value scatteredFlat = AtenScatterSrcOp::create(
        rewriter, loc, outFlatType, zerosFlat, scatterDim, idxFlat, srcFlat);

    rewriter.replaceOpWithNewOp<AtenViewOp>(op, op.getType(), scatteredFlat,
                                            outShapeList);
    return success();
  }
};
} // namespace

namespace {
// Decompose prims.sum into aten.sum
class DecomposePrimsSumOp : public OpRewritePattern<PrimsSumOp> {
public:
  using OpRewritePattern<PrimsSumOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(PrimsSumOp op,
                                PatternRewriter &rewriter) const override {
    Value cstFalse =
        Torch::ConstantBoolOp::create(rewriter, op.getLoc(), false);

    rewriter.replaceOpWithNewOp<AtenSumDimIntListOp>(
        op, op.getType(), op.getInp(), op.getDims(), /*keepdim=*/cstFalse,
        op.getOutputDtype());
    return success();
  }
};
} // namespace

namespace {
// Decompose `aten.sgn` op into comparisons and aten.where.
class DecomposeAtenSgnOp : public OpRewritePattern<AtenSgnOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSgnOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto outType = cast<BaseTensorType>(op.getType());
    if (!outType.hasDtype()) {
      return rewriter.notifyMatchFailure(op,
                                         "expected result type to have dtype");
    }
    // TODO: support complex type in future.
    if (isa<mlir::ComplexType>(outType.getDtype())) {
      return rewriter.notifyMatchFailure(op,
                                         "doesn't support complex type now");
    }

    auto zero =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
    auto one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    auto minusOne =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(-1));

    auto compTy = outType.getWithSizesAndDtype(outType.getOptionalSizes(),
                                               rewriter.getI1Type());

    auto greater =
        AtenGtScalarOp::create(rewriter, loc, compTy, op.getSelf(), zero);
    auto less =
        AtenLtScalarOp::create(rewriter, loc, compTy, op.getSelf(), zero);

    // Pseudo code:
    // if (in > 0)
    //     return 1
    // else if (in < 0)
    //   return -1
    // else
    //   return 0
    // note: return 0 if nan/0.0/-0.0
    //       return 1 if inf
    //       return -1 if -inf
    auto selectGreater =
        AtenWhereScalarOp::create(rewriter, loc, outType, greater, one, zero);

    rewriter.replaceOpWithNewOp<AtenWhereScalarSelfOp>(op, outType, less,
                                                       minusOne, selectGreater);
    return success();
  }
};
} // namespace

namespace {
// Decomposed aten.heaviside op into
// using aten.eq, aten.lt, aten.logical_or, aten.where
// Heaviside(x, y) returns
//  0 if x < 0
//  y if x == 0
//  1 if x > 0
class DecomposeAtenHeaviside : public OpRewritePattern<AtenHeavisideOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenHeavisideOp op,
                                PatternRewriter &rewriter) const override {
    auto input = op.getSelf();
    auto value = op.getValues();
    auto loc = op.getLoc();
    auto inputTy = dyn_cast<BaseTensorType>(input.getType());
    if (!inputTy || !inputTy.hasDtype() || !inputTy.hasSizes())
      return rewriter.notifyMatchFailure(op, "input must have dtype and size.");

    auto valueTy = dyn_cast<BaseTensorType>(value.getType());
    if (!valueTy || !valueTy.hasDtype() || !valueTy.hasSizes())
      return rewriter.notifyMatchFailure(op, "value must have dtype and size.");
    auto resultTy = dyn_cast<BaseTensorType>(op.getType());
    SmallVector<int64_t> broadcastShape;
    SmallVector<Value> broadcastShapeValue;
    computeBroadcastShape(rewriter, loc, {input, value}, broadcastShape,
                          broadcastShapeValue);

    auto broadcastType = ValueTensorType::get(
        op.getContext(), llvm::ArrayRef(broadcastShape), resultTy.getDtype());
    auto boolBroadcastType = ValueTensorType::get(
        op.getContext(), llvm::ArrayRef(broadcastShape), rewriter.getI1Type());
    Value indexBroadcastShapeTorchList = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        broadcastShapeValue);
    auto inputBroadcasted = AtenBroadcastToOp::create(
        rewriter, loc, broadcastType, input, indexBroadcastShapeTorchList);
    auto valueBroadcasted = AtenBroadcastToOp::create(
        rewriter, loc, broadcastType, value, indexBroadcastShapeTorchList);

    Value zero = getConstantWithGivenDtypeAndValue(rewriter, loc, 0,
                                                   resultTy.getDtype());
    Value one = getConstantWithGivenDtypeAndValue(rewriter, loc, 1,
                                                  resultTy.getDtype());
    // Compute mask: input == 0
    auto inputEqZero = AtenEqScalarOp::create(rewriter, loc, boolBroadcastType,
                                              inputBroadcasted, zero)
                           ->getResult(0);
    // Compute mask: input < 0
    auto inputLtZero = AtenLtScalarOp::create(rewriter, loc, boolBroadcastType,
                                              inputBroadcasted, zero);
    // Compute mask: isnan(input)
    auto isNan =
        AtenIsnanOp::create(rewriter, loc, boolBroadcastType, inputBroadcasted);
    // Combine: input < 0 || isnan(input)
    auto inputNegativeOrNan = AtenLogicalOrOp::create(
        rewriter, loc, boolBroadcastType, inputLtZero, isNan);
    // Select 0 if input < 0 or input is nan, else 1
    auto zerosOrOnes = AtenWhereScalarOp::create(rewriter, loc, resultTy,
                                                 inputNegativeOrNan, zero, one);
    // Final result: if input == 0, take from valueBroadcasted, else take from
    // zerosOrOnes
    rewriter.replaceOpWithNewOp<AtenWhereSelfOp>(op, resultTy, inputEqZero,
                                                 valueBroadcasted, zerosOrOnes);
    return success();
  }
};
} // namespace

namespace {
// Unconditionally decompose `torch.type_as` into `prim.dtype` +
// `torch.to.dtype`.
class DecomposeAtenTypeAsOp : public OpRewritePattern<AtenTypeAsOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenTypeAsOp op,
                                PatternRewriter &rewriter) const override {
    auto input = op.getSelf();
    auto other = op.getOther();
    Location loc = op.getLoc();

    Value targetDtype = Torch::PrimDtypeOp::create(rewriter, loc, other);
    Value nonBlocking = Torch::ConstantBoolOp::create(rewriter, loc, false);
    Value copy = Torch::ConstantBoolOp::create(rewriter, loc, false);
    Value memoryFormat = Torch::ConstantNoneOp::create(rewriter, loc);
    rewriter.replaceOpWithNewOp<Torch::AtenToDtypeOp>(
        op, op.getType(), input, targetDtype, nonBlocking, copy, memoryFormat);
    return success();
  }
};
} // namespace

// Torch ops related to indexing tensors, e.g., AtenIndexTensor, AtenIndexPut.
namespace {

// unsqueeze is more easily optimized than a generic view, and we prefer to
// enjoy ops with more structure than less in compositions.
static FailureOr<Value> unsqueezeTensorAtTrailingDim(Operation *op,
                                                     PatternRewriter &rewriter,
                                                     Value input, int count) {
  Location loc = op->getLoc();
  Value constMinusOne = Torch::ConstantIntOp::create(
      rewriter, loc, rewriter.getI64IntegerAttr(-1));
  Value result = input;
  while (count--) {
    auto unsqzTensorInfo =
        unsqueezeTensor(rewriter, op, result, /*dim=*/constMinusOne);
    if (failed(unsqzTensorInfo)) {
      return failure();
    }

    result = *unsqzTensorInfo;
  }
  return result;
}

static Value createIndexToReplaceNone(Operation *op, PatternRewriter &rewriter,
                                      Value input, int dimInt,
                                      int64_t dimSize) {
  Location loc = op->getLoc();
  MLIRContext *context = op->getContext();
  Value none = Torch::ConstantNoneOp::create(rewriter, loc);
  auto int64Dtype = getDtypeIntValueForType(
      rewriter, loc, rewriter.getIntegerType(/*width=*/64, /*isSigned=*/true));

  auto resultType = ValueTensorType::get(
      context, {dimSize},
      rewriter.getIntegerType(/*width=*/64, /*isSigned=*/true));
  auto dim = Torch::ConstantIntOp::create(rewriter, loc,
                                          rewriter.getI64IntegerAttr(dimInt));
  auto end = Torch::AtenSizeIntOp::create(rewriter, loc, input, dim);
  auto v = Torch::AtenArangeOp::create(rewriter, loc, resultType, /*end=*/end,
                                       /*dtype=*/int64Dtype, /*layout=*/none,
                                       /*device=*/none, /*pin_memory=*/none);
  return v;
}

static FailureOr<Value> createNewIndices(Operation *op,
                                         PatternRewriter &rewriter, Value input,
                                         llvm::ArrayRef<Value> oldIndices,
                                         llvm::ArrayRef<int64_t> newToOldDimMap,
                                         llvm::ArrayRef<bool> oldIndexUsed) {
  Location loc = op->getLoc();
  MLIRContext *context = op->getContext();

  auto inputType = cast<BaseTensorType>(input.getType());
  if (!inputType.hasSizes()) {
    return failure();
  }
  auto inputSizes = inputType.getSizes();
  int64_t inputRank = inputSizes.size();

  int64_t maxIndexRank = 0;
  for (auto index : oldIndices) {
    auto indexType = dyn_cast<BaseTensorType>(index.getType());
    if (!indexType) // None index
      continue;
    if (!indexType.hasSizes())
      return failure();
    int64_t indexRank = indexType.getSizes().size();
    maxIndexRank = maxIndexRank > indexRank ? maxIndexRank : indexRank;
  }

  // manually generate new indices.
  SmallVector<Value> listElements(inputRank);

  int64_t noneIndexCnt = 0;
  int64_t i;
  // handle trailing none indices.
  for (i = inputRank - 1; i >= 0; --i) {
    int64_t oldI = newToOldDimMap[i];
    if (oldIndexUsed[oldI])
      break;
    Value v = createIndexToReplaceNone(op, rewriter, input, i, inputSizes[i]);
    auto vInfo = unsqueezeTensorAtTrailingDim(op, rewriter, v, noneIndexCnt);
    if (failed(vInfo)) {
      return failure();
    }
    listElements[i] = *vInfo;
    noneIndexCnt++;
  }
  // handle non-none index in between.
  for (; i >= 0; --i) {
    int64_t oldI = newToOldDimMap[i];
    if (!oldIndexUsed[oldI])
      break;
    auto vInfo = unsqueezeTensorAtTrailingDim(op, rewriter, oldIndices[oldI],
                                              noneIndexCnt);
    if (failed(vInfo)) {
      return failure();
    }
    listElements[i] = *vInfo;
  }

  // handle possible leading none indices.
  for (; i >= 0; --i) {
    int64_t oldI = newToOldDimMap[i];
    if (oldIndexUsed[oldI]) {
      return failure();
    }
    Value v = createIndexToReplaceNone(op, rewriter, input, i, inputSizes[i]);
    auto vInfo = unsqueezeTensorAtTrailingDim(op, rewriter, v,
                                              noneIndexCnt + maxIndexRank);
    if (failed(vInfo)) {
      return failure();
    }
    listElements[i] = *vInfo;
    noneIndexCnt++;
  }

  auto listElemType = ValueTensorType::get(context, std::nullopt, nullptr);
  Value newIndexList = Torch::PrimListConstructOp::create(
      rewriter, loc, Torch::ListType::get(listElemType), listElements);

  return newIndexList;
}

// The goal of this pattern is to eliminate `None` index in aten.Index.Tensor's
// `indices` param and transform it to aten.index.Tensor_hacked_twin, for the
// ease of various backend.
class DecomposeAtenIndexTensorOp : public OpRewritePattern<AtenIndexTensorOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(AtenIndexTensorOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *context = op.getContext();
    SmallVector<Value> indices;
    if (!getListConstructElements(op.getIndices(), indices))
      return rewriter.notifyMatchFailure(op,
                                         "failed to get elements of `indices`");

    auto input = op.getSelf();
    auto inputType = cast<BaseTensorType>(input.getType());
    if (!inputType.hasSizes()) {
      return rewriter.notifyMatchFailure(
          op, "only input with shape information is supported");
    }
    auto inputSizes = inputType.getSizes();
    int64_t inputRank = inputSizes.size();

    auto isTensor = [](Value v) {
      return isa<Torch::BaseTensorType>(v.getType());
    };

    // directly replace aten.Index.Tensor with aten.index.Tensor_hacked_twin
    if (llvm::all_of(indices, isTensor)) {
      // By default, we regard the first index type as the list element type.
      auto indexElemType = cast<BaseTensorType>(indices[0].getType())
                               .getWithSizesAndDtype(std::nullopt, nullptr);
      auto newIndices = PrimListConstructOp::create(
          rewriter, loc, Torch::ListType::get(indexElemType), indices);
      rewriter.replaceOpWithNewOp<AtenIndexTensorHackedTwinOp>(
          op, op.getType(), input, newIndices);
      return success();
    }

    SmallVector<bool> indexUsed =
        llvm::to_vector(llvm::map_range(indices, isTensor));
    for (int64_t i = indices.size(); i < inputRank; ++i)
      indexUsed.emplace_back(false);

    bool indexIsConsecutive = true;
    int64_t firstUsedIndex = -1;
    for (size_t i = 0; i < indices.size(); ++i) {
      if (indexUsed[i] && firstUsedIndex == -1) {
        firstUsedIndex = i;
      } else if (indexUsed[i] && !indexUsed[i - 1]) {
        indexIsConsecutive = false;
        break;
      }
    }

    Value newInput;
    SmallVector<int64_t> newToOldDimMap;
    // permute input to make the non-none indices consecutive.
    if (!indexIsConsecutive) {
      SmallVector<Value> dimValues;
      SmallVector<int64_t> permutedSizes;
      for (int i = 0; i < inputRank; i++) {
        if (indexUsed[i]) {
          newToOldDimMap.emplace_back(i);
          dimValues.emplace_back(Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(i)));
          permutedSizes.emplace_back(inputSizes[i]);
        }
      }
      for (int i = 0; i < inputRank; i++) {
        if (!indexUsed[i]) {
          newToOldDimMap.emplace_back(i);
          dimValues.emplace_back(Torch::ConstantIntOp::create(
              rewriter, loc, rewriter.getI64IntegerAttr(i)));
          permutedSizes.emplace_back(inputSizes[i]);
        }
      }
      auto dimValueList = Torch::PrimListConstructOp::create(
          rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
          dimValues);
      newInput = Torch::AtenPermuteOp::create(
          rewriter, loc,
          inputType.getWithSizesAndDtype(permutedSizes,
                                         inputType.getOptionalDtype()),
          input, dimValueList);
    } else {
      newInput = input;
      for (int i = 0; i < inputRank; i++) {
        newToOldDimMap.emplace_back(i);
      }
    }

    auto newIndeicesInfo = createNewIndices(op, rewriter, newInput, indices,
                                            newToOldDimMap, indexUsed);
    if (failed(newIndeicesInfo)) {
      return rewriter.notifyMatchFailure(op, "failed to replcae `None` index");
    }
    rewriter.replaceOpWithNewOp<Torch::AtenIndexTensorHackedTwinOp>(
        op, op.getType(), newInput, *newIndeicesInfo);
    return success();
  }
};

// The goal of this pattern is to eliminate `None` index in aten.inde_put-like
// ops' `indices` param and transform it to aten.index_put.hacked_twin, for the
// ease of various backend.
template <typename AtenIndexPutLikeOpT>
class DecomposeAtenIndexPutLikeOp
    : public OpRewritePattern<AtenIndexPutLikeOpT> {
public:
  using OpRewritePattern<AtenIndexPutLikeOpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(AtenIndexPutLikeOpT op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    SmallVector<Value> indices;
    if (!getListConstructElements(op.getIndices(), indices))
      return rewriter.notifyMatchFailure(op,
                                         "failed to get elements of `indices`");

    auto input = op.getSelf();
    auto inputType = cast<BaseTensorType>(input.getType());
    if (!inputType.hasSizes()) {
      return rewriter.notifyMatchFailure(
          op, "only input with shape information is supported");
    }
    auto inputSizes = inputType.getSizes();
    int64_t inputRank = inputSizes.size();

    // A bool index tensor semantically selects positions where the mask is
    // true.  Replace each bool index with its equivalent integer indices:
    //   rank-1 mask → nonzero(mask).flatten() → one [N] index tensor
    //   rank-k mask → nonzero(mask) gives [N,k]; split into k [N] tensors
    //                 via select(nz, dim=1, i) for i in 0..k-1
    // The expanded slots replace the single bool slot in-place; the rest of
    // this pattern only handles the integer-indexed case.
    // We require the rank to be statically known (to emit the right number of
    // select ops), but individual dimensions may be dynamic.
    //
    // Validation pass: check all preconditions before emitting any IR so that
    // a late failure (e.g. non-consecutive indices) does not leave dangling
    // ops. Bool masks always expand to tensor slots, so we can compute
    // indexUsed without emitting anything.
    SmallVector<bool> indexUsed;
    {
      int64_t inputDimOffset = 0;
      for (Value idx : indices) {
        auto tt = dyn_cast<BaseTensorType>(idx.getType());
        if (!tt) {
          // None index — selects the entire dimension, not a tensor index.
          indexUsed.push_back(false);
          continue;
        }
        if (!tt.hasDtype())
          return rewriter.notifyMatchFailure(
              op, "index with unknown dtype not supported");
        if (!tt.getDtype().isInteger(1)) {
          indexUsed.push_back(true);
          ++inputDimOffset;
          continue;
        }
        if (!tt.hasSizes())
          return rewriter.notifyMatchFailure(
              op, "bool mask index with unknown rank not supported");
        int64_t maskRank = tt.getSizes().size();
        if (maskRank == 0)
          return rewriter.notifyMatchFailure(op,
                                             "rank-0 bool mask not supported");
        auto maskSizes = tt.getSizes();
        for (int64_t j = 0; j < maskRank; ++j) {
          int64_t inputDim = inputDimOffset + j;
          if (inputDim >= inputRank)
            return rewriter.notifyMatchFailure(
                op, "bool mask rank exceeds remaining input dimensions");
          if (maskSizes[j] != Torch::kUnknownSize &&
              inputSizes[inputDim] != Torch::kUnknownSize &&
              maskSizes[j] != inputSizes[inputDim])
            return rewriter.notifyMatchFailure(
                op, "bool mask dimension does not match input dimension");
          indexUsed.push_back(true); // each expanded slot is a tensor
        }
        inputDimOffset += maskRank;
      }
      for (int64_t i = indexUsed.size(); i < inputRank; ++i)
        indexUsed.push_back(false);

      // Reject non-consecutive tensor index slots before emitting any IR.
      bool isConsecutive = true;
      int64_t firstUsed = -1;
      for (size_t i = 0; i < indexUsed.size(); ++i) {
        if (indexUsed[i] && firstUsed == -1) {
          firstUsed = i;
        } else if (indexUsed[i] && !indexUsed[i - 1]) {
          isConsecutive = false;
          break;
        }
      }
      if (!isConsecutive)
        return rewriter.notifyMatchFailure(
            op, "non consecutive indices is not supported");
    }

    // Emission pass: all checks passed, now build the expanded index list.
    SmallVector<Value> expandedIndices;
    expandedIndices.reserve(indices.size());
    for (Value idx : indices) {
      auto tt = dyn_cast<BaseTensorType>(idx.getType());
      if (!tt || !tt.hasDtype() || !tt.getDtype().isInteger(1)) {
        expandedIndices.push_back(idx);
        continue;
      }
      int64_t maskRank = tt.getSizes().size();
      auto si64Ty =
          IntegerType::get(rewriter.getContext(), 64, IntegerType::Signed);
      auto nzType = rewriter.getType<ValueTensorType>(
          SmallVector<int64_t>{Torch::kUnknownSize, maskRank}, si64Ty);
      Value nz = AtenNonzeroOp::create(rewriter, loc, nzType, idx);
      auto colType = rewriter.getType<ValueTensorType>(
          SmallVector<int64_t>{Torch::kUnknownSize}, si64Ty);
      Value dimOne =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
      if (maskRank == 1) {
        // Single column: flatten [N,1] → [N].
        Value d0 =
            ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
        expandedIndices.push_back(AtenFlattenUsingIntsOp::create(
            rewriter, loc, colType, nz, d0, dimOne));
      } else {
        // k columns: emit one select per dimension.
        for (int64_t col = 0; col < maskRank; ++col) {
          Value colIdx = ConstantIntOp::create(rewriter, loc,
                                               rewriter.getI64IntegerAttr(col));
          expandedIndices.push_back(AtenSelectIntOp::create(
              rewriter, loc, colType, nz, dimOne, colIdx));
        }
      }
    }
    indices = std::move(expandedIndices);

    auto isTensor = [](Value v) {
      return isa<Torch::BaseTensorType>(v.getType());
    };

    // directly replace current op with aten.index_put.hacked_twin
    if (llvm::all_of(indices, isTensor)) {
      // By default, we regard the first index type as the list element type.
      auto indexElemType = cast<BaseTensorType>(indices[0].getType())
                               .getWithSizesAndDtype(std::nullopt, nullptr);
      auto newIndex = PrimListConstructOp::create(
          rewriter, loc, Torch::ListType::get(indexElemType), indices);
      rewriter.replaceOpWithNewOp<AtenIndexPutHackedTwinOp>(
          op, op.getType(), input, newIndex, op.getValues(),
          op.getAccumulate());
      return success();
    }

    SmallVector<int64_t> newToOldDimMap;
    for (int i = 0; i < inputRank; i++) {
      newToOldDimMap.emplace_back(i);
    }

    auto newIndicesInfo = createNewIndices(op, rewriter, input, indices,
                                           newToOldDimMap, indexUsed);
    if (failed(newIndicesInfo)) {
      return rewriter.notifyMatchFailure(op, "failed to replace `None` index");
    }
    rewriter.replaceOpWithNewOp<AtenIndexPutHackedTwinOp>(
        op, op.getType(), input, *newIndicesInfo, op.getValues(),
        op.getAccumulate());
    return success();
  }
};
} // namespace

namespace {
// Unconditionally decompose `aten.tile` into `aten.repeat`.
class DecomposeAtenTileOp : public OpRewritePattern<AtenTileOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenTileOp op,
                                PatternRewriter &rewriter) const override {
    auto input = op.getSelf();
    auto repeats = op.getDims();
    SmallVector<Value> dimsElements;
    if (!getListConstructElements(repeats, dimsElements)) {
      return rewriter.notifyMatchFailure(
          op, "failed to get elements of `dims` param");
    }
    auto dimsSize = dimsElements.size();
    auto inputType = cast<BaseTensorType>(input.getType());
    if (!inputType.hasSizes()) {
      return rewriter.notifyMatchFailure(
          op, "only support input tensor with shape information");
    }
    auto inputRank = inputType.getSizes().size();
    if (dimsSize < inputRank) {
      auto constantOne = Torch::ConstantIntOp::create(
          rewriter, op.getLoc(), rewriter.getI64IntegerAttr(1));
      for (auto i = dimsSize; i < inputRank; ++i) {
        dimsElements.insert(dimsElements.begin(), constantOne);
      }
      repeats = Torch::PrimListConstructOp::create(
          rewriter, op.getLoc(),
          Torch::ListType::get(Torch::IntType::get(op.getContext())),
          dimsElements);
    }
    rewriter.replaceOpWithNewOp<Torch::AtenRepeatOp>(op, op.getType(), input,
                                                     repeats);
    return success();
  }
};
} // namespace

namespace {
// Unconditionally decompose `aten.reshape_as` into `aten.size` +
// `aten.reshape`.
class DecomposeAtenReshapeAsOp : public OpRewritePattern<AtenReshapeAsOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenReshapeAsOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    MLIRContext *context = op->getContext();
    Value input = op.getSelf();
    Value other = op.getOther();

    auto otherShape = Torch::AtenSizeOp::create(
        rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
        other);
    rewriter.replaceOpWithNewOp<Torch::AtenReshapeOp>(op, op.getType(), input,
                                                      otherShape);
    return success();
  }
};
} // namespace

namespace {
// Decompose AtenLinalgNormOp to AtenLinalgVectorNormOp only
class DecomposeAtenLinalgNormOp : public OpRewritePattern<AtenLinalgNormOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenLinalgNormOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    SmallVector<Value> dimList;
    if (!getListConstructElements(op.getDim(), dimList)) {
      return rewriter.notifyMatchFailure(
          op, "dim should comes from a PrimListConstructOp");
    }
    if (dimList.size() != 1) {
      return rewriter.notifyMatchFailure(
          op, "Unimplemented: only dim size of 1 is supported");
    }

    // default ord value is 2 for vector_norm
    auto ord = op.getOrd();
    if (isa<Torch::NoneType>(ord.getType())) {
      ord = ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(2));
    }
    rewriter.replaceOpWithNewOp<Torch::AtenLinalgVectorNormOp>(
        op, op.getType(), op.getSelf(), ord, op.getDim(), op.getKeepdim(),
        op.getDtype());
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenFakeQuantizePerTensorAffineOp
    : public OpRewritePattern<AtenFakeQuantizePerTensorAffineOp> {
public:
  using OpRewritePattern<AtenFakeQuantizePerTensorAffineOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFakeQuantizePerTensorAffineOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *context = getContext();

    Value none = ConstantNoneOp::create(rewriter, loc);
    Value falseVal = ConstantBoolOp::create(rewriter, loc, false);
    Value one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));

    // input/scale
    Value divScale = AtenDivScalarOp::create(rewriter, loc, op.getType(),
                                             op.getSelf(), op.getScale());
    // std::nearby_int(input/scale)
    Value round = AtenRoundOp::create(rewriter, loc, op.getType(), divScale);
    // std::nearby_int(input/scale) + zero_point
    Value addZeroPoint = AtenAddScalarOp::create(rewriter, loc, op.getType(),
                                                 round, op.getZeroPoint(), one);
    // max(quant_min, std::nearby_int(input/scale) + zero_point)
    auto si64Type = IntegerType::get(context, 64, IntegerType::Signed);
    auto tensorIntType =
        ValueTensorType::get(context, ArrayRef<int64_t>{1}, si64Type);
    Value max = AtenMaximumOp::create(
        rewriter, loc, op.getType(), addZeroPoint,
        AtenTensorIntOp::create(rewriter, loc, tensorIntType, op.getQuantMin(),
                                /*dtype=*/none,
                                /*device=*/none,
                                /*requires_grad=*/falseVal));
    // min(quant_max, max(quant_min, std::nearby_int(input/scale) + zero_point))
    Value min = AtenMinimumOp::create(
        rewriter, loc, op.getType(), max,
        AtenTensorIntOp::create(rewriter, loc, tensorIntType, op.getQuantMax(),
                                /*dtype=*/none, /*device=*/none,
                                /*requires_grad=*/falseVal));
    // min(quant_max, max(quant_min, std::nearby_int(input/scale) + zero_point))
    // - zero_point
    Value subZeroPoint = AtenSubScalarOp::create(rewriter, loc, op.getType(),
                                                 min, op.getZeroPoint(), one);
    // (min(quant_max, max(quant_min, std::nearby_int(input/scale) +
    // zero_point)) - zero_point) * scale
    Value result = AtenMulScalarOp::create(rewriter, loc, op.getType(),
                                           subZeroPoint, op.getScale());
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

namespace {
// Decompose aten.fake_quantize_per_tensor_affine_cachemask
// into aten.fake_quantize_per_tensor_affine
// when the second result is unused.
class DecomposeAtenFakeQuantizePerTensorAffineCachemaskOp
    : public OpRewritePattern<AtenFakeQuantizePerTensorAffineCachemaskOp> {
public:
  using OpRewritePattern<
      AtenFakeQuantizePerTensorAffineCachemaskOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFakeQuantizePerTensorAffineCachemaskOp op,
                                PatternRewriter &rewriter) const override {
    if (!op->getResult(1).use_empty())
      return failure();

    auto newOp = AtenFakeQuantizePerTensorAffineOp::create(
        rewriter, op.getLoc(), op->getResult(0).getType(), op.getSelf(),
        op.getScale(), op.getZeroPoint(), op.getQuantMin(), op.getQuantMax());

    rewriter.replaceAllUsesWith(op->getResult(0), newOp);
    rewriter.eraseOp(op);
    return success();
  }
};
} // namespace

namespace {
// Decompose aten._fake_quantize_per_tensor_affine_cachemask_tensor_qparams
// into aten.fake_quantize_per_tensor_affine.tensor_qparams
// when the second result is unused.
class DecomposeAten_FakeQuantizePerTensorAffineCachemaskTensorQparamsOp
    : public OpRewritePattern<
          Aten_FakeQuantizePerTensorAffineCachemaskTensorQparamsOp> {
public:
  using OpRewritePattern<
      Aten_FakeQuantizePerTensorAffineCachemaskTensorQparamsOp>::
      OpRewritePattern;
  LogicalResult
  matchAndRewrite(Aten_FakeQuantizePerTensorAffineCachemaskTensorQparamsOp op,
                  PatternRewriter &rewriter) const override {
    if (!op->getResult(1).use_empty())
      return failure();

    auto newOp = AtenFakeQuantizePerTensorAffineTensorQparamsOp::create(
        rewriter, op.getLoc(), op->getResult(0).getType(), op.getSelf(),
        op.getScale(), op.getZeroPoint(), op.getQuantMin(), op.getQuantMax());

    rewriter.replaceAllUsesWith(op->getResult(0), newOp);
    rewriter.eraseOp(op);
    return success();
  }
};
} // namespace

namespace {
// Decompose the quantized_decomposed.quantize_per_tensor.{tensor,tensor2} and
// dequantize_per_tensor.{tensor,tensor2} into the scalar-qparam
// quantized_decomposed.quantize_per_tensor / dequantize_per_tensor ops.

static Value extractScalarItem(PatternRewriter &rewriter, Location loc,
                               Value tensor, Type scalarTy) {
  return Torch::AtenItemOp::create(rewriter, loc, scalarTy, tensor);
}

class DecomposeQuantizedDecomposedQuantizePerTensorTensorOp
    : public OpRewritePattern<QuantizedDecomposedQuantizePerTensorTensorOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(QuantizedDecomposedQuantizePerTensorTensorOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type floatTy = rewriter.getType<Torch::FloatType>();
    Type intTy = rewriter.getType<Torch::IntType>();
    Value scale = extractScalarItem(rewriter, loc, op.getScale(), floatTy);
    Value zp = extractScalarItem(rewriter, loc, op.getZeroPoint(), intTy);
    rewriter.replaceOpWithNewOp<QuantizedDecomposedQuantizePerTensorOp>(
        op, op.getType(), op.getInput(), scale, zp, op.getQuantMin(),
        op.getQuantMax(), op.getDtype());
    return success();
  }
};

class DecomposeQuantizedDecomposedQuantizePerTensorTensor2Op
    : public OpRewritePattern<QuantizedDecomposedQuantizePerTensorTensor2Op> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult
  matchAndRewrite(QuantizedDecomposedQuantizePerTensorTensor2Op op,
                  PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type floatTy = rewriter.getType<Torch::FloatType>();
    Type intTy = rewriter.getType<Torch::IntType>();
    Value scale = extractScalarItem(rewriter, loc, op.getScale(), floatTy);
    Value zp = extractScalarItem(rewriter, loc, op.getZeroPoint(), intTy);
    Value qmin = extractScalarItem(rewriter, loc, op.getQuantMin(), intTy);
    Value qmax = extractScalarItem(rewriter, loc, op.getQuantMax(), intTy);
    rewriter.replaceOpWithNewOp<QuantizedDecomposedQuantizePerTensorOp>(
        op, op.getType(), op.getInput(), scale, zp, qmin, qmax, op.getDtype());
    return success();
  }
};

class DecomposeQuantizedDecomposedDequantizePerTensorTensorOp
    : public OpRewritePattern<QuantizedDecomposedDequantizePerTensorTensorOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult
  matchAndRewrite(QuantizedDecomposedDequantizePerTensorTensorOp op,
                  PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type floatTy = rewriter.getType<Torch::FloatType>();
    Type intTy = rewriter.getType<Torch::IntType>();
    Value scale = extractScalarItem(rewriter, loc, op.getScale(), floatTy);
    Value zp = extractScalarItem(rewriter, loc, op.getZeroPoint(), intTy);
    rewriter.replaceOpWithNewOp<QuantizedDecomposedDequantizePerTensorOp>(
        op, op.getType(), op.getInput(), scale, zp, op.getQuantMin(),
        op.getQuantMax(), op.getDtype(), op.getOutDtype());
    return success();
  }
};

class DecomposeQuantizedDecomposedDequantizePerTensorTensor2Op
    : public OpRewritePattern<QuantizedDecomposedDequantizePerTensorTensor2Op> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult
  matchAndRewrite(QuantizedDecomposedDequantizePerTensorTensor2Op op,
                  PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type floatTy = rewriter.getType<Torch::FloatType>();
    Type intTy = rewriter.getType<Torch::IntType>();
    Value scale = extractScalarItem(rewriter, loc, op.getScale(), floatTy);
    Value zp = extractScalarItem(rewriter, loc, op.getZeroPoint(), intTy);
    Value qmin = extractScalarItem(rewriter, loc, op.getQuantMin(), intTy);
    Value qmax = extractScalarItem(rewriter, loc, op.getQuantMax(), intTy);
    rewriter.replaceOpWithNewOp<QuantizedDecomposedDequantizePerTensorOp>(
        op, op.getType(), op.getInput(), scale, zp, qmin, qmax, op.getDtype(),
        op.getOutDtype());
    return success();
  }
};
} // namespace

namespace {
// Decompose aten.fake_quantize_per_channel_affine_cachemask
// into aten.fake_quantize_per_channel_affine
// when the second result is unused.
class DecomposeAtenFakeQuantizePerChannelAffineCachemaskOp
    : public OpRewritePattern<AtenFakeQuantizePerChannelAffineCachemaskOp> {
public:
  using OpRewritePattern<
      AtenFakeQuantizePerChannelAffineCachemaskOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFakeQuantizePerChannelAffineCachemaskOp op,
                                PatternRewriter &rewriter) const override {
    if (!op->getResult(1).use_empty())
      return failure();

    auto newOp = AtenFakeQuantizePerChannelAffineOp::create(
        rewriter, op.getLoc(), op->getResult(0).getType(), op.getSelf(),
        op.getScale(), op.getZeroPoint(), op.getAxis(), op.getQuantMin(),
        op.getQuantMax());

    rewriter.replaceAllUsesWith(op->getResult(0), newOp);
    rewriter.eraseOp(op);
    return success();
  }
};
} // namespace

namespace {
// Decompose aten.fmax/fmin to aten.maximum/minimum + aten.where(nanMask)
template <typename AtenFOpT, typename AtenOpT>
class DecomposeAtenFMaxMinOp : public OpRewritePattern<AtenFOpT> {
public:
  using OpRewritePattern<AtenFOpT>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFOpT op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    BaseTensorType outType = cast<BaseTensorType>(op.getType());
    Type nanMaskType = outType.getWithSizesAndDtype(
        !outType.hasSizes() ? std::optional<ArrayRef<int64_t>>()
                            : llvm::ArrayRef(outType.getSizes()),
        rewriter.getI1Type());

    Value self = op.getSelf();
    Value other = op.getOther();

    Value normalResult =
        AtenOpT::create(rewriter, loc, outType, self, other).getResult();
    Value selfIsNan =
        Torch::AtenIsnanOp::create(rewriter, loc, nanMaskType, self)
            .getResult();
    Value otherIsNan =
        Torch::AtenIsnanOp::create(rewriter, loc, nanMaskType, other)
            .getResult();
    normalResult = Torch::AtenWhereSelfOp::create(
        rewriter, loc, outType, otherIsNan, self, normalResult);
    rewriter.replaceOpWithNewOp<AtenWhereSelfOp>(op, outType, selfIsNan, other,
                                                 normalResult);

    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenThresholdOp : public OpRewritePattern<AtenThresholdOp> {
public:
  using OpRewritePattern<AtenThresholdOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenThresholdOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    auto selfType = dyn_cast<BaseTensorType>(self.getType());
    if (!selfType || !selfType.hasSizes()) {
      return rewriter.notifyMatchFailure(op,
                                         "requires input is tensor with sizes");
    }

    Value threshold = op.getThreshold();
    Value value = op.getValue();

    auto comOp =
        AtenGtScalarOp::create(rewriter, loc,
                               selfType.getWithSizesAndDtype(
                                   selfType.getSizes(), rewriter.getI1Type()),
                               self, threshold);

    rewriter.replaceOpWithNewOp<AtenWhereScalarOtherOp>(op, op.getType(), comOp,
                                                        self, value);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenFloatPowerTensorTensorOp
    : public OpRewritePattern<AtenFloatPowerTensorTensorOp> {
public:
  using OpRewritePattern<AtenFloatPowerTensorTensorOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenFloatPowerTensorTensorOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value self = op.getSelf();
    Value exp = op.getExponent();

    auto selfTy = dyn_cast<BaseTensorType>(self.getType());
    if (!selfTy || !selfTy.hasDtype() || !selfTy.hasSizes()) {
      return rewriter.notifyMatchFailure(
          op, "requires input is tensor with dtype and sizes");
    }

    Value selfF64 =
        convertTensorToDtype(rewriter, loc, self, rewriter.getF64Type());
    rewriter.replaceOpWithNewOp<AtenPowTensorTensorOp>(op, op.getType(),
                                                       selfF64, exp);

    return success();
  }
};
} // namespace

namespace {
class DecomposeTorchvisionNmsOp : public OpRewritePattern<TorchvisionNmsOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(TorchvisionNmsOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    MLIRContext *context = op->getContext();
    Value boxes = op.getDets();
    Value scores = op.getScores();
    Value iouThreshold = op.getIouThreshold();

    Value cst0 = Torch::ConstantIntOp::create(rewriter, loc,
                                              rewriter.getI64IntegerAttr(0));
    Value cst1 = Torch::ConstantIntOp::create(rewriter, loc,
                                              rewriter.getI64IntegerAttr(1));
    Value cst2 = Torch::ConstantIntOp::create(rewriter, loc,
                                              rewriter.getI64IntegerAttr(2));
    Value cst4 = Torch::ConstantIntOp::create(rewriter, loc,
                                              rewriter.getI64IntegerAttr(4));
    Value cstNone = Torch::ConstantNoneOp::create(rewriter, loc);
    Value cstTrue = Torch::ConstantBoolOp::create(rewriter, loc,
                                                  rewriter.getBoolAttr(true));
    Value cstFalse = Torch::ConstantBoolOp::create(rewriter, loc,
                                                   rewriter.getBoolAttr(false));

    // Get number of boxes for the loop count
    auto boxesTensorType = dyn_cast<Torch::ValueTensorType>(boxes.getType());
    auto dType = boxesTensorType.getDtype();
    int64_t boxesSize = boxesTensorType.getSizes()[0];
    Value len = AtenSizeIntOp::create(rewriter, loc, boxes, /*dim=*/cst0);

    // Calculate the area of each box: (x2 - x1) * (y2 - y1)
    auto sliceTy = rewriter.getType<ValueTensorType>(
        SmallVector<int64_t>{boxesSize, 2}, dType);
    Value lowSlice = AtenSliceTensorOp::create(rewriter, loc, sliceTy, boxes,
                                               /*dim=*/cst1, /*start=*/cst0,
                                               /*end=*/cst2, /*step=*/cst1);
    Value highSlice = AtenSliceTensorOp::create(rewriter, loc, sliceTy, boxes,
                                                /*dim=*/cst1, /*start=*/cst2,
                                                /*end=*/cst4, /*step=*/cst1);
    // Normalize coordinates: actualLow = min(corner0, corner1),
    // actualHigh = max(corner0, corner1). ONNX NMS (center_point_box=0)
    // permits flipped corners (x2 < x1 or y2 < y1); normalize so area and
    // intersection are always non-negative.
    Value actualLow = Torch::AtenMinimumOp::create(rewriter, loc, sliceTy,
                                                   lowSlice, highSlice);
    Value actualHigh = Torch::AtenMaximumOp::create(rewriter, loc, sliceTy,
                                                    lowSlice, highSlice);
    Value distance = Torch::AtenSubTensorOp::create(
        rewriter, loc, sliceTy, actualHigh, actualLow, cst1);
    auto areaTy = rewriter.getType<ValueTensorType>(
        SmallVector<int64_t>{boxesSize}, dType);
    Value area = Torch::AtenProdDimIntOp::create(
        rewriter, loc, areaTy, distance, /*dim=*/cst1, /*keepdim=*/cstFalse,
        /*dtype=*/cstNone);

    // Sort scores in descending order
    // Use the sorted indices to iterate boxes
    auto scoresType = dyn_cast<BaseTensorType>(scores.getType());
    auto intTensorType = scoresType.getWithSizesAndDtype(
        scoresType.getOptionalSizes(),
        IntegerType::get(context, 64, IntegerType::Signed));
    auto sortResult = Torch::AtenSortOp::create(
        rewriter, loc, TypeRange({scores.getType(), intTensorType}), scores,
        /*dim=*/cst0, /*descending=*/cstTrue);

    // Create a mask to mark if we keep the boxes
    Value lenShapeList = Torch::PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
        SmallVector<Value>{len});
    Value mask =
        Torch::AtenOnesOp::create(rewriter, loc, intTensorType, lenShapeList,
                                  cstNone, cstNone, cstNone, cstNone);
    Value zeroShapeList = Torch::PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(Torch::IntType::get(context)),
        SmallVector<Value>{cst1});
    auto zeroTy = rewriter.getType<ValueTensorType>(
        SmallVector<int64_t>{1}, rewriter.getIntegerType(64, /*signed=*/true));
    Value falseMask =
        Torch::AtenZerosOp::create(rewriter, loc, zeroTy, zeroShapeList,
                                   cstNone, cstNone, cstNone, cstNone);

    // Create an empty tensor for result
    Value result = Torch::AtenEmptyMemoryFormatOp::create(
        rewriter, loc, intTensorType, lenShapeList, /*dtype=*/cst4,
        /*layout=*/cstNone,
        /*device=*/cstNone, /*pinMemory=*/cstNone, /*memoryFormat=*/cstNone);

    auto intTy = rewriter.getType<Torch::IntType>();
    auto rowSliceTy =
        rewriter.getType<ValueTensorType>(SmallVector<int64_t>{1, 4}, dType);
    auto pointTy =
        rewriter.getType<ValueTensorType>(SmallVector<int64_t>{1, 2}, dType);
    auto extractTy = rewriter.getType<ValueTensorType>(
        SmallVector<int64_t>{1}, rewriter.getIntegerType(64, true));
    Value float0 = Torch::ConstantFloatOp::create(
        rewriter, loc, rewriter.getFloatAttr(dType, 0.0));
    auto scalarFloatType = rewriter.getType<Torch::ValueTensorType>(
        SmallVector<int64_t>{1}, dType);
    Value float0Tensor = Torch::PrimNumToTensorScalarOp::create(
        rewriter, loc, scalarFloatType, float0);

    // 1. Loop through the boxes based on sorted indices
    // 2. Add the current box to result if it's not suppressed
    // 3. Calculate the IoUs with all boxes
    // 4. Loop through the rest boxes in sorted indices
    // 5. Suppress the box if the corresponding IoU is larger than threshold
    auto loop1 = Torch::PrimLoopOp::create(
        rewriter, loc, TypeRange({intTensorType, intTensorType, intTy}), len,
        cstTrue, ValueRange({mask, result, cst0}));
    {
      PatternRewriter::InsertionGuard guard(rewriter);
      Block *loopBody1 = rewriter.createBlock(
          &loop1.getRegion(), loop1.getRegion().begin(),
          TypeRange({intTy, intTensorType, intTensorType, intTy}),
          {loc, loc, loc, loc});
      Value i = loopBody1->getArgument(0);
      Value mask1 = loopBody1->getArgument(1);
      Value curResult = loopBody1->getArgument(2);
      Value curCnt = loopBody1->getArgument(3);

      // Extract the mask to check if the base box is suppressed
      Value extract = AtenSelectIntOp::create(rewriter, loc, extractTy, mask1,
                                              /*dim=*/cst0, /*index=*/i);
      Value scalar = Torch::AtenItemOp::create(rewriter, loc, intTy, extract);
      Value iskept = Torch::AtenBoolIntOp::create(
          rewriter, loc, rewriter.getType<Torch::BoolType>(), scalar);
      auto ifFilterOthers = Torch::PrimIfOp::create(
          rewriter, loc, TypeRange({intTensorType, intTensorType, intTy}),
          iskept);
      {
        PatternRewriter::InsertionGuard guard(rewriter);
        rewriter.createBlock(&ifFilterOthers.getThenRegion(),
                             ifFilterOthers.getThenRegion().begin());

        // Scatter the selected indices into result
        Value extractIdx1 = AtenSelectIntOp::create(
            rewriter, loc, extractTy, sortResult.getResults()[1], /*dim=*/cst0,
            /*index=*/i);
        Value next = Torch::AtenAddIntOp::create(rewriter, loc, curCnt, cst1);
        Value updatedResult = Torch::AtenSliceScatterOp::create(
            rewriter, loc, intTensorType, curResult, extractIdx1, /*dim=*/cst0,
            /*start=*/curCnt, /*end=*/next, /*step=*/cst1);

        // Get the coordinates of base box
        Value idx1 =
            Torch::AtenItemOp::create(rewriter, loc, intTy, extractIdx1);
        Value idx1End = Torch::AtenAddIntOp::create(rewriter, loc, idx1, cst1);
        Value curBox = AtenSliceTensorOp::create(
            rewriter, loc, rowSliceTy, boxes,
            /*dim=*/cst0, /*start=*/idx1, /*end=*/idx1End, /*step=*/cst1);

        // Calculate IoUs: intersectionArea / unionArea
        // Intersection area = intersectionWidth * intersectionHeight
        Value point1 = AtenSliceTensorOp::create(rewriter, loc, pointTy, curBox,
                                                 /*dim=*/cst1, /*start=*/cst0,
                                                 /*end=*/cst2, /*step=*/cst1);
        Value point2 = AtenSliceTensorOp::create(rewriter, loc, pointTy, curBox,
                                                 /*dim=*/cst1, /*start=*/cst2,
                                                 /*end=*/cst4, /*step=*/cst1);
        Value curLow = Torch::AtenMinimumOp::create(rewriter, loc, pointTy,
                                                    point1, point2);
        Value curHigh = Torch::AtenMaximumOp::create(rewriter, loc, pointTy,
                                                     point1, point2);
        Value innerLow = Torch::AtenMaximumOp::create(rewriter, loc, sliceTy,
                                                      actualLow, curLow);
        Value innerHigh = Torch::AtenMinimumOp::create(rewriter, loc, sliceTy,
                                                       actualHigh, curHigh);
        Value innerDistance = Torch::AtenSubTensorOp::create(
            rewriter, loc, sliceTy, innerHigh, innerLow, cst1);
        innerDistance = Torch::AtenMaximumOp::create(
            rewriter, loc, sliceTy, innerDistance, float0Tensor);
        Value intersectionArea = Torch::AtenProdDimIntOp::create(
            rewriter, loc, areaTy, innerDistance, /*dim=*/cst1,
            /*keepdim=*/cstFalse,
            /*dtype=*/cstNone);
        // area[] is in original input order; idx1 is the original index for
        // this iteration, not i (the score-sorted rank).
        Value curArea = AtenSliceTensorOp::create(
            rewriter, loc, scalarFloatType, area,
            /*dim=*/cst0, /*start=*/idx1, /*end=*/idx1End, /*step=*/cst1);
        // Union area = area1 + area2 - intersectionArea
        Value unionArea = Torch::AtenAddTensorOp::create(rewriter, loc, areaTy,
                                                         area, curArea, cst1);
        unionArea = Torch::AtenSubTensorOp::create(
            rewriter, loc, areaTy, unionArea, intersectionArea, cst1);
        Value iou = Torch::AtenDivTensorOp::create(rewriter, loc, areaTy,
                                                   intersectionArea, unionArea);

        // Loop through the rest of boxes in sorted indices
        auto loop2 = Torch::PrimLoopOp::create(rewriter, loc, intTensorType,
                                               len, cstTrue, mask1);
        {
          PatternRewriter::InsertionGuard guard(rewriter);
          Block *loopBody2 = rewriter.createBlock(
              &loop2.getRegion(), loop2.getRegion().begin(),
              TypeRange({intTy, intTensorType}), {loc, loc});
          Value j = loopBody2->getArgument(0);
          Value mask2 = loopBody2->getArgument(1);

          // Check if current index is out of range
          j = Torch::AtenAddIntOp::create(rewriter, loc, j, i);
          j = Torch::AtenAddIntOp::create(rewriter, loc, j, cst1);
          Value isInRange = Torch::AtenLtIntOp::create(rewriter, loc, j, len);
          auto ifCalculateIou = Torch::PrimIfOp::create(
              rewriter, loc, TypeRange({intTensorType}), isInRange);
          {
            PatternRewriter::InsertionGuard guard(rewriter);
            rewriter.createBlock(&ifCalculateIou.getThenRegion(),
                                 ifCalculateIou.getThenRegion().begin());

            // Retrieve IoU and check if suppress the box
            Value extractIdx2 = AtenSelectIntOp::create(
                rewriter, loc, extractTy, sortResult.getResults()[1],
                /*dim=*/cst0,
                /*index=*/j);
            Value idx2 =
                Torch::AtenItemOp::create(rewriter, loc, intTy, extractIdx2);
            Value idx2End =
                Torch::AtenAddIntOp::create(rewriter, loc, idx2, cst1);
            Value curIoU = AtenSliceTensorOp::create(
                rewriter, loc, scalarFloatType, iou,
                /*dim=*/cst0, /*start=*/idx2, /*end=*/idx2End, /*step=*/cst1);
            curIoU = Torch::AtenItemOp::create(
                rewriter, loc, rewriter.getType<Torch::FloatType>(), curIoU);
            Value isSuppressed = Torch::AtenGtFloatOp::create(
                rewriter, loc, curIoU, iouThreshold);

            auto ifUnmask = Torch::PrimIfOp::create(
                rewriter, loc, TypeRange({intTensorType}), isSuppressed);
            {
              PatternRewriter::InsertionGuard guard(rewriter);
              rewriter.createBlock(&ifUnmask.getThenRegion(),
                                   ifUnmask.getThenRegion().begin());

              // Update the mask if suppress
              Value jEnd = Torch::AtenAddIntOp::create(rewriter, loc, j, cst1);
              Value updatedMask = Torch::AtenSliceScatterOp::create(
                  rewriter, loc, intTensorType, mask2, falseMask, /*dim=*/cst0,
                  /*start=*/j, /*end=*/jEnd, /*step=*/cst1);
              Torch::PrimIfYieldOp::create(rewriter, loc, updatedMask);
            }
            {
              PatternRewriter::InsertionGuard guard(rewriter);
              rewriter.createBlock(&ifUnmask.getElseRegion(),
                                   ifUnmask.getElseRegion().begin());
              Torch::PrimIfYieldOp::create(rewriter, loc, mask2);
            }

            Torch::PrimIfYieldOp::create(rewriter, loc, ifUnmask.getResult(0));
          }
          {
            PatternRewriter::InsertionGuard guard(rewriter);
            rewriter.createBlock(&ifCalculateIou.getElseRegion(),
                                 ifCalculateIou.getElseRegion().begin());
            Torch::PrimIfYieldOp::create(rewriter, loc, mask2);
          }

          Torch::PrimLoopConditionOp::create(rewriter, loc, cstTrue,
                                             ifCalculateIou.getResult(0));
        }

        Torch::PrimIfYieldOp::create(
            rewriter, loc,
            ValueRange({loop2.getResult(0), updatedResult, next}));
      }
      {
        PatternRewriter::InsertionGuard guard(rewriter);
        rewriter.createBlock(&ifFilterOthers.getElseRegion(),
                             ifFilterOthers.getElseRegion().begin());
        Torch::PrimIfYieldOp::create(rewriter, loc,
                                     ValueRange({mask1, curResult, curCnt}));
      }

      Torch::PrimLoopConditionOp::create(rewriter, loc, cstTrue,
                                         ifFilterOthers.getResults());
    }

    rewriter.replaceOpWithNewOp<AtenSliceTensorOp>(
        op, op.getType(), loop1.getResult(1), /*dim=*/cst0, /*start=*/cst0,
        /*end=*/loop1.getResult(2), /*step=*/cst1);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenSpecialExpm1Op
    : public OpRewritePattern<AtenSpecialExpm1Op> {
public:
  using OpRewritePattern<AtenSpecialExpm1Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSpecialExpm1Op op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<AtenExpm1Op>(op, op.getType(), op.getSelf());
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenConstrainRangeForSizeOp
    : public OpRewritePattern<AtenSymConstrainRangeForSizeOp> {
public:
  using OpRewritePattern<AtenSymConstrainRangeForSizeOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenSymConstrainRangeForSizeOp op,
                                PatternRewriter &rewriter) const override {

    auto loc = op.getLoc();
    auto min = op.getMin();
    auto max = op.getMax();

    int64_t minValue, maxValue;

    if (isa<Torch::NoneType>(min.getType())) {
      // Set min value to 0
      min = Torch::ConstantIntOp::create(rewriter, loc, 0);
    } else {
      // Check if min value is a constant
      if (!matchPattern(min, m_TorchConstantInt(&minValue)))
        return rewriter.notifyMatchFailure(
            op, "Expected min value to be constant integer");
    }

    if (!isa<Torch::NoneType>(max.getType())) {
      // Verify that max value is greater than 2
      if (!matchPattern(max, m_TorchConstantInt(&maxValue)))
        return rewriter.notifyMatchFailure(
            op, "Expected max value to be constant integer");

      if (maxValue <= 2) {
        std::string errorMsg = "Max value to constrain_range_for_size must be "
                               "greater than 2, got: " +
                               std::to_string(maxValue);
        return op.emitError(errorMsg);
      }
    }

    rewriter.replaceOpWithNewOp<AtenSymConstrainRangeOp>(op, op.getSize(), min,
                                                         max);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAten_AssertScalarOp
    : public OpRewritePattern<Aten_AssertScalarOp> {
public:
  using OpRewritePattern<Aten_AssertScalarOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(Aten_AssertScalarOp op,
                                PatternRewriter &rewriter) const override {

    auto loc = op.getLoc();
    auto assertCond = op.getSelf();

    if (isa<Torch::IntType>(assertCond.getType()))
      assertCond = AtenBoolIntOp::create(rewriter, loc, assertCond);
    else if (isa<Torch::FloatType>(assertCond.getType()))
      assertCond = AtenBoolFloatOp::create(rewriter, loc, assertCond);
    assert(isa<Torch::BoolType>(assertCond.getType()) &&
           "Unhandled type encountered in aten._assert_scalar op");

    std::string assertMessage;
    if (!matchPattern(op.getAssertMsg(), m_TorchConstantStr(assertMessage)))
      return rewriter.notifyMatchFailure(
          op, "Assert message must be a constant string");

    rewriter.replaceOpWithNewOp<RuntimeAssertOp>(op, assertCond, assertMessage);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenRoundDecimalsOp
    : public OpRewritePattern<AtenRoundDecimalsOp> {
public:
  using OpRewritePattern<AtenRoundDecimalsOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenRoundDecimalsOp op,
                                PatternRewriter &rewriter) const override {
    // AtenRoundDecimalsOp is decomposed as follows if the decimals value is
    // non-zero: scale = 10 ** decimals return round(x * scale) / scale
    // otherwise:
    // return round(x)

    auto loc = op.getLoc();
    auto input = op.getSelf();
    auto inputType = cast<BaseTensorType>(input.getType());

    if (!inputType.hasDtype() || !isa<mlir::FloatType>(inputType.getDtype())) {
      return rewriter.notifyMatchFailure(
          op, "unimplemented: non-floating point dtype");
    }

    int64_t decimals;
    if (!matchPattern(op.getDecimals(), m_TorchConstantInt(&decimals))) {
      return rewriter.notifyMatchFailure(
          op, "non-constant decimal point is not supported.");
    }

    Value newOp = op->getOperand(0);
    Value scale;
    if (decimals) {
      auto scaleVal = pow(10, decimals);
      scale = ConstantFloatOp::create(rewriter, loc,
                                      rewriter.getF64FloatAttr(scaleVal));
      newOp =
          AtenMulScalarOp::create(rewriter, loc, op.getType(), input, scale);
    }

    newOp = AtenRoundOp::create(rewriter, loc, op.getType(), newOp);

    if (decimals) {
      newOp =
          AtenDivScalarOp::create(rewriter, loc, op.getType(), newOp, scale);
    }

    rewriter.replaceOp(op, newOp);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenBroadcastTensorsOp
    : public OpRewritePattern<AtenBroadcastTensorsOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenBroadcastTensorsOp op,
                                PatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    SmallVector<Value> tensors;
    if (!getListConstructElements(op.getTensors(), tensors))
      return rewriter.notifyMatchFailure(op, "Unable to get tensors");
    int64_t numTensors = tensors.size();

    SmallVector<int64_t> broadcastShape;
    SmallVector<Value> broadcastShapeValue;

    computeBroadcastShape(rewriter, loc, tensors, broadcastShape,
                          broadcastShapeValue);

    auto resType = cast<BaseTensorType>(tensors[0].getType());
    auto dtype = resType.getDtype();
    Type broadcastType = ValueTensorType::get(
        op.getContext(), llvm::ArrayRef(broadcastShape), dtype);

    Value broadcastShapeTorchList = PrimListConstructOp::create(
        rewriter, loc,
        Torch::ListType::get(Torch::IntType::get(op.getContext())),
        broadcastShapeValue);

    auto listType = cast<Torch::ListType>(op.getType());
    Type declaredType = listType.getContainedType();
    SmallVector<Value> broadcastedValues;
    for (int64_t i = 0; i < numTensors; i++) {
      auto inputTensor = tensors[i];
      Value broadcastedVal = AtenBroadcastToOp::create(
          rewriter, loc, broadcastType, inputTensor, broadcastShapeTorchList);
      // The broadcast sizes can be more static than the declared type.
      if (broadcastedVal.getType() != declaredType)
        broadcastedVal = TensorStaticInfoCastOp::create(
            rewriter, loc, declaredType, broadcastedVal);
      broadcastedValues.push_back(broadcastedVal);
    }

    auto broadcastedValuesList = Torch::PrimListConstructOp::create(
        rewriter, loc, listType, broadcastedValues);

    rewriter.replaceOp(op, broadcastedValuesList);
    return success();
  }
};
} // namespace

namespace {
class DecomposeAtenAbsoluteOp : public OpRewritePattern<AtenAbsoluteOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenAbsoluteOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<AtenAbsOp>(op, op.getType(), op.getSelf());
    return success();
  }
};
} // namespace

namespace {

class DecomposeComplexOpsPass
    : public impl::DecomposeComplexOpsBase<DecomposeComplexOpsPass> {
private:
  llvm::StringSet<> legalOpsSet;

  template <typename DecomposePattern>
  void addPatternIfTargetOpIsIllegal(RewritePatternSet &patterns) {
    MLIRContext *context = &getContext();
    std::optional<OperationName> opName =
        DecomposePattern(context).getRootKind();
    // Because the `DecomposeComplexOpsPass` uses a greedy algorithm
    // to apply patterns, only patterns that we for sure know we want to run
    // must be added. This restricts the set of patterns allowed in this file to
    // patterns that apply to a single op. In other words, patterns that match
    // on `Operation *` are not allowed, since there is no way of telling if
    // that pattern will match on an op in the `legalOpsSet` or not.
    assert(opName && "All decomposition patterns must target a single op");
    if (!legalOpsSet.contains(opName->getStringRef().ltrim(kTorchOpPrefix)))
      patterns.add<DecomposePattern>(context);
  }

public:
  using impl::DecomposeComplexOpsBase<
      DecomposeComplexOpsPass>::DecomposeComplexOpsBase;
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    // The strings in the `legalOps` ArrayRef don't exist during the call to the
    // constructor `DecomposeComplexOpsPass`, so the creation of the
    // `legalOpsSet` must be delayed to when `runOnOperation` gets called.
    legalOpsSet.clear();
    legalOpsSet.insert(legalOps.begin(), legalOps.end());

    // The following 62 patterns are superseded by core_aten_decompositions()
    // on the FX path, and are not produced by the ONNX import path either.
    // They are retained and will be removed after a deprecation period:
    // ScaledDotProductAttention, Hardshrink, Softshrink, Hstack, ColumnStack,
    // NanToNum, TanhBackward, Mv, Renorm, LinalgCross, PixelShuffle,
    // PixelUnshuffle, ChannelShuffle, LayerNorm, Linspace, Aminmax, Std,
    // Zero, Hardsigmoid, Prelu, Celu, Fliplr, Flipud, Diag, Trace, Silu,
    // Heaviside, Linear, Bilinear, BroadcastTensors, ClampMax,
    // CosineSimilarity, Fix, Frac, Baddbmm, SelectScatter, CountNonzero,
    // Glu, MseLoss, Selu, PoissonNllLoss, BinaryCrossEntropyWithLogits,
    // KlDiv, Argsort, TypeAs, Threshold, Absolute, Deg2rad, Rad2deg,
    // Isneginf, Isposinf, L1Loss, LogSigmoid, Matmul, Relu6, Rot90,
    // Rrelu, SpecialExpm1, T, Var, VarMean, GroupNorm

    addPatternIfTargetOpIsIllegal<DecomposeAtenScaledDotProductAttentionOp>(
        patterns);

    addPatternIfTargetOpIsIllegal<DecomposeAten_WeightNormInterfaceOp>(
        patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenSoftmaxIntOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAten_SoftmaxOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAten_SafeSoftmaxOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAten_LogSoftmaxOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLogSoftmaxIntOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLogSigmoidOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLogCumsumExpOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLogAddExpOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLogAddExp2Op>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenHardshrinkOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenSoftshrinkOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenEmptyLikeOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeConstantTensorAllocLikeOp<AtenOnesLikeOp, 1>>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeConstantTensorAllocLikeOp<AtenZerosLikeOp, 0>>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenStackOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenHstackOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenColumnStackOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRollOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRepeatOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRepeatInterleaveSelfIntOp>(
        patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRepeatInterleaveTensorOp>(
        patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenExpandOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenFlattenUsingIntsOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenUnflattenIntOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenUpsampleNearestVecOp<AtenUpsampleNearest1dVecOp>>(
        patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenUpsampleNearestVecOp<AtenUpsampleNearest2dVecOp>>(
        patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenWhereScalarOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenWhereScalarOtherOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenWhereScalarSelfOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNanToNumOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenMaskedFillScalarOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenMaskedFillTensorOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenMaskedScatterOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenSizeOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenReshapeOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAten_SoftmaxBackwardDataOp>(
        patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenTanhBackwardOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNonzeroOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenAddmmOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenMeanOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenMeanDimOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenStftCenterOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenGatherOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenSelectIntOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenMatmulOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenMvOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRenormOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLinalgCrossOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenPixelShuffleOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenPixelUnshuffleOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenChannelShuffleOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenTOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAten_LogSoftmaxBackwardDataOp>(
        patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenAddCLikeOp<AtenAddcmulOp, AtenMulTensorOp>>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenAddCLikeOp<AtenAddcdivOp, AtenDivTensorOp>>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenInstanceNormOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLayerNormOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNativeLayerNormOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRMSLayerNormOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenGroupNormOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNativeGroupNormOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNativeBatchNormOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenBatchNormOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAten_ConvolutionLikeOp<Aten_ConvolutionOp>>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAten_ConvolutionLikeOp<Aten_ConvolutionDeprecatedOp>>(
        patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenConvolutionBackwardOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenConvTranspose1dOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenConvTranspose2dOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenConvTranspose3dOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenArangeOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenArangeStartOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposePrimsIotaOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLinspaceOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenAminAmaxOp<AtenAmaxOp, AtenMaxDimOp>>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenAminAmaxOp<AtenAminOp, AtenMinDimOp>>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenMaxDimOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenArgMinMaxOp<AtenArgmaxOp, AtenMaxDimOp>>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenArgMinMaxOp<AtenArgminOp, AtenMinDimOp>>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenAminmaxOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenSquareOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenVarOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenStdOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAten_UnsafeViewOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAten_ReshapeAliasOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenBernoulliOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenBernoulliLikeOp<ValsemVariantAtenBernoulliFloatOp>>(
        patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenBernoulliLikeOp<AtenBernoulliPOp>>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenBernoulliTensorOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenExponentialOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenZeroOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenEyeOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenEyeMOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenIsnanOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenIsinfOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenIsneginfOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenIsposinfOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRandLikeOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenHardsigmoidOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRelu6Op>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenPreluOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRreluOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRreluWithNoiseOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRreluWithNoiseFunctionalOp>(
        patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRreluWithNoiseBackwardOp>(
        patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenCeluOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenFliplrOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenFlipudOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenAtleast1dOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenAtleast2dOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenEinsumOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAten_TrilinearOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenDiagOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenTraceOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenHardswishOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenSoftplusOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenSiluOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeConstantTensorNewLikeOp<AtenNewZerosOp, AtenZerosOp>>(
        patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeConstantTensorNewLikeOp<AtenNewOnesOp, AtenOnesOp>>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenHardtanhOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenFullOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenHeaviside>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLinearOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenBilinearOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenMishOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenFullLikeOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNewFullOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenExpandAsOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAten_ToCopyOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenCopyOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenDropoutOp>(patterns);
    addPatternIfTargetOpIsIllegal<DeomposeAtenNativeDropoutOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNewEmptyOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenIndexTensorOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenIndexPutLikeOp<AtenIndexPutOp>>(
        patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenIndexPutLikeOp<Aten_UnsafeIndexPutHackedTwinOp>>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenIndexPutLikeOp<Aten_IndexPutImplOp>>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenPadOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenToDtypeLayoutOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenToDeviceOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenToPrimDeviceOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenAdaptivePool1dOp<AtenAdaptiveMaxPool1dOp>>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenAdaptivePool1dOp<AtenAdaptiveAvgPool1dOp>>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenAdaptivePool2dOp<AtenAdaptiveMaxPool2dOp>>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenAdaptivePool2dOp<AtenAdaptiveAvgPool2dOp>>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenBroadcastTensorsOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenClampMinOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenClampMinTensorOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenClampMaxOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRad2degOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenCosineSimilarityOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenTruncOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenFixOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenSignbitOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenFracOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenCopysignTensorOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLdexpTensorOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenFmodTensorOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenAddbmmOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenBaddbmmOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenFloorDivideOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenFloorDivideScalarOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNumpyTOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenSelectScatterOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenVarDimOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenVarCorrectionOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenStdDimOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRot90Op>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenCountNonzeroOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenCountNonzeroDimIntListOp>(
        patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenStdCorrectionOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenSplitWithSizesOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNarrowOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNarrowTensorOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenGluOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAten_EmbeddingBagOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLiftFreshCopyOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenMseLossOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenL1LossOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNormScalarOptDimOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLinalgVectorNormOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRandintOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRandintLowOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenVarMeanCorrectionOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposePrimsConvertElementTypeOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposePrimsVarOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposePrimsSqrtOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRandOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRandnOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRandnGeneratorOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRandnLikeOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNormalFunctionalOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenVarMeanOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenEluOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenFakeQuantizePerTensorAffineOp>(
        patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenSeluOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLeakyReluOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLeakyReluBackwardOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLerpScalarOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLerpTensorOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNewEmptyStridedOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenEmptyStridedOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenBucketizeTensorOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposePrimTolistOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposePrimsSqueezeOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenMovedimIntOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenExp2Op>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenOneHotOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenCrossEntropyLossOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenNllLossForwardOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenPoissonNllLossOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenBinaryCrossEntropyWithLogitsOp>(
        patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenKlDivOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenVarMeanDimOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenTopkOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenArgsortOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenFftRfftOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenHannWindowPeriodicOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenScalarTensor>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenScatterValueOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenMaxUnpoolOp<AtenMaxUnpool2dOp, 2>>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenMaxUnpoolOp<AtenMaxUnpool3dOp, 3>>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenSgnOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposePrimsSumOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenTypeAsOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenTileOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenReshapeAsOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenTriuIndicesOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenTrilIndicesOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenDeg2radOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLinalgNormOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAten_LinalgDetOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenLinalgSlogdetOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenFakeQuantizePerTensorAffineCachemaskOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAten_FakeQuantizePerTensorAffineCachemaskTensorQparamsOp>(
        patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenFakeQuantizePerChannelAffineCachemaskOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeQuantizedDecomposedQuantizePerTensorTensorOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeQuantizedDecomposedQuantizePerTensorTensor2Op>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeQuantizedDecomposedDequantizePerTensorTensorOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeQuantizedDecomposedDequantizePerTensorTensor2Op>(patterns);
    // More specific conv ops
    addPatternIfTargetOpIsIllegal<DecomposeAtenConvTbcOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenConv1dOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenConv2dOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenConv3dOp>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenConvPaddingOp<AtenConv1dPaddingOp>>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenConvPaddingOp<AtenConv2dPaddingOp>>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenConvPaddingOp<AtenConv3dPaddingOp>>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenThresholdOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenFloatPowerTensorTensorOp>(
        patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenSpecialExpm1Op>(patterns);

    addPatternIfTargetOpIsIllegal<
        DecomposeAtenFMaxMinOp<AtenFmaxOp, AtenMaximumOp>>(patterns);
    addPatternIfTargetOpIsIllegal<
        DecomposeAtenFMaxMinOp<AtenFminOp, AtenMinimumOp>>(patterns);

    // Torchvision ops
    addPatternIfTargetOpIsIllegal<DecomposeTorchvisionNmsOp>(patterns);

    addPatternIfTargetOpIsIllegal<DecomposeAtenConstrainRangeForSizeOp>(
        patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAten_AssertScalarOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenRoundDecimalsOp>(patterns);
    addPatternIfTargetOpIsIllegal<DecomposeAtenAbsoluteOp>(patterns);

    // Wrap patterns to forward user-discardable attributes (mlir.user.*)
    // from source operations to newly created operations during decomposition.
    wrapPatternsWithForwarding(patterns);

    static std::unique_ptr<RewriterBase::Listener> listener =
        createConversionForwardingListener();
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
createDecomposeComplexOpsPass(ArrayRef<std::string> legalOps) {
  DecomposeComplexOpsOptions options;
  options.legalOps.append(legalOps.begin(), legalOps.end());
  return std::make_unique<DecomposeComplexOpsPass>(options);
}

} // namespace mlir::torch::Torch
