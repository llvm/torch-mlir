//===----------------------------------------------------------------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;

bool Torch::useUnsignedIntegerSemantics(IntegerType intType) {
  return intType.isUnsigned() || intType.getWidth() == 1;
}

Value Torch::toIntListConstruct(PatternRewriter &rewriter, Location loc,
                                ArrayRef<int64_t> cstInput) {
  SmallVector<Value> cstValues;
  for (int64_t i : cstInput) {
    cstValues.push_back(Torch::ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(i)));
  }
  return Torch::PrimListConstructOp::create(
      rewriter, loc, Torch::ListType::get(IntType::get(rewriter.getContext())),
      cstValues);
}

Type Torch::getTypeForTorchType(
    MLIRContext *context, Type type,
    mlir::IntegerType::SignednessSemantics signedness) {
  if (isa<Torch::IntType>(type))
    return IntegerType::get(context, 64, signedness);
  if (isa<Torch::FloatType>(type))
    return Float64Type::get(context);
  llvm::report_fatal_error("unhandled type for getTypeForTorchType");
}

FailureOr<Type>
Torch::getTorchTypeForScalarType(MLIRContext *context,
                                 torch_upstream::ScalarType dtypeInt) {
  switch (dtypeInt) {
  case torch_upstream::ScalarType::Double:
    return Torch::FloatType::get(context);
  case torch_upstream::ScalarType::Long:
    return Torch::IntType::get(context);
  case torch_upstream::ScalarType::Undefined:
  default:
    return failure();
  }
}

Type Torch::getDefaultDtypeForTorchScalar(Type type) {
  MLIRContext *context = type.getContext();
  if (isa<Torch::FloatType>(type)) {
    // For now, use float32 which is the initial default dtype returned by
    // `torch.get_default_dtype`.
    return Float32Type::get(context);
  }
  if (isa<Torch::IntType>(type))
    return IntegerType::get(context, 64, IntegerType::Signed);
  if (isa<Torch::BoolType>(type))
    return IntegerType::get(context, 1);
  llvm_unreachable(
      "getDefaultDtypeForTorchScalar called on an unsupported type");
}

Type Torch::getBuiltInTypeForTorchScalar(Type type) {
  MLIRContext *context = type.getContext();
  if (isa<Torch::FloatType>(type))
    return Float64Type::get(context);
  if (isa<Torch::IntType>(type))
    return IntegerType::get(context, 64, IntegerType::Signed);
  if (isa<Torch::BoolType>(type))
    return IntegerType::get(context, 1);
  llvm_unreachable(
      "getBuiltInTypeForTorchScalar called on an unsupported type");
}

Value Torch::getDtypeIntValueForType(PatternRewriter &rewriter, Location loc,
                                     Type dtype) {
  int intType = (int)getScalarTypeForType(dtype);
  return ConstantIntOp::create(rewriter, loc,
                               rewriter.getI64IntegerAttr(intType));
}

template <typename OpTy>
FailureOr<Value> Torch::getDtypeFromOp(PatternRewriter &rewriter, OpTy op) {
  // For ops like AtenEmptyLikeOp, if dtype specified in the op is none, then it
  // defaults to dtype of input. Since dtype specifies the dtype of output, in
  // this scenario we can look at dtype of output instead of input itself.
  // For ops like AtenRandOp, if dtype specified in the op is none, then it
  // defaults to a global value. In this case as well we can look at dtype of
  // output as it will already be set according to the default global value.
  Value dtype = op.getDtype();
  if (isa<Torch::NoneType>(dtype.getType())) {
    BaseTensorType tensorType = cast<BaseTensorType>(op.getType());
    if (!tensorType.hasDtype()) {
      return rewriter.notifyMatchFailure(
          op, "expected input tensor to have a dtype");
    }
    dtype =
        getDtypeIntValueForType(rewriter, op.getLoc(), tensorType.getDtype());
  }
  return dtype;
}
// Template instantiation template std::optional<Value>
template FailureOr<Value>
Torch::getDtypeFromOp<AtenEmptyLikeOp>(PatternRewriter &rewriter,
                                       AtenEmptyLikeOp op);
template FailureOr<Value>
Torch::getDtypeFromOp<AtenNewEmptyOp>(PatternRewriter &rewriter,
                                      AtenNewEmptyOp op);
template FailureOr<Value>
Torch::getDtypeFromOp<AtenRandOp>(PatternRewriter &rewriter, AtenRandOp op);
template FailureOr<Value>
Torch::getDtypeFromOp<AtenEmptyStridedOp>(PatternRewriter &rewriter,
                                          AtenEmptyStridedOp op);
template FailureOr<Value>
Torch::getDtypeFromOp<AtenRandnGeneratorOp>(PatternRewriter &rewriter,
                                            AtenRandnGeneratorOp op);

// Helper to convert a tensor to a specific scalar type.
Value Torch::convertTensorToDtype(PatternRewriter &rewriter, Location loc,
                                  Value input, Type dtype) {
  BaseTensorType origType = cast<BaseTensorType>(input.getType());
  Type newType = origType.getWithSizesAndDtype(origType.getSizes(), dtype);
  // `convertIntVal` contains the corresponding integer for the dtype which is
  // used by the aten.to.dtype op.
  Value convertIntVal = getDtypeIntValueForType(rewriter, loc, dtype);
  Value falseVal = ConstantBoolOp::create(rewriter, loc, false);
  Value noneVal = ConstantNoneOp::create(rewriter, loc);
  Value converted =
      AtenToDtypeOp::create(rewriter, loc, newType, input, convertIntVal,
                            falseVal, falseVal, noneVal);
  return converted;
}

bool Torch::isBuiltInType(Type type) {
  return isa<BuiltinDialect>(type.getDialect());
}

std::optional<int64_t> Torch::getTensorNumel(Value tensor) {
  auto tensorType = cast<BaseTensorType>(tensor.getType());
  if (!tensorType.hasSizes())
    return std::nullopt;
  int64_t numel = 1;
  for (int64_t dim : tensorType.getSizes()) {
    if (dim == kUnknownSize)
      return kUnknownSize;
    numel *= dim;
  }
  return numel;
}

bool Torch::isViewLikeOp(Operation *op) {
  // AtenContiguousOp might return a view, so this is conservatively
  // correct. We could potentially be more precise and identify the cases
  // that it does not return a view and treat those as having value
  // semantics.
  return isa<
      AtenAsStridedOp, AtenBroadcastToOp, AtenContiguousOp, AtenDetachOp,
      AtenExpandAsOp, AtenExpandOp, AtenFlattenUsingIntsOp, AtenUnflattenIntOp,
      AtenPermuteOp, AtenReshapeOp, Aten_ReshapeAliasOp, AtenSelectIntOp,
      AtenSliceTensorOp, AtenSqueezeDimOp, AtenSqueezeOp, AtenTOp,
      AtenToDtypeOp, AtenTransposeIntOp, AtenUnsqueezeOp, AtenViewOp,
      TensorStaticInfoCastOp, AtenToDtypeLayoutOp, AtenNumpyTOp, AtenNarrowOp,
      AtenNarrowTensorOp, AtenToDeviceOp, PrimsSqueezeOp, AtenMovedimIntOp,
      PrimsViewOfOp, AtenRealOp, AtenImagOp, PrimsSplitDimOp,
      AtenViewAsComplexOp, AtenViewAsRealOp, AtenPixelShuffleOp,
      AtenPixelUnshuffleOp, AtenChannelShuffleOp, AtenDiagonalOp, AtenUnfoldOp>(
      op);
}

Value Torch::getConstantWithGivenDtypeAndValue(PatternRewriter &rewriter,
                                               Location loc, float value,
                                               Type dtype) {
  // Creating constants satisfying backend contract.
  if (dtype.isInteger(64) || dtype.isInteger(32) || dtype.isInteger(16) ||
      dtype.isInteger(8) || dtype.isInteger(1))
    return ConstantIntOp::create(rewriter, loc,
                                 rewriter.getI64IntegerAttr((int64_t)value));
  if (dtype.isF64() || dtype.isF32() || dtype.isF16() || dtype.isBF16() ||
      isa<Float8E5M2Type, Float8E4M3FNType, Float8E5M2FNUZType,
          Float8E4M3FNUZType>(dtype) ||
      (isa<Float8E8M0FNUType>(dtype) && value != 0.0f))
    return ConstantFloatOp::create(rewriter, loc,
                                   rewriter.getF64FloatAttr(value));
  llvm::report_fatal_error(
      "unhandled type or value for getConstantWithGivenDtypeAndValue");
}

// Return the number of elements of a tensor if the shape is static; otherwise,
// return -1.
int64_t Torch::getNumberOfElements(RankedTensorType inputType) {
  if (!inputType.hasStaticShape())
    return -1;
  SmallVector<int64_t> inputShape =
      makeShapeTorchCompatible(inputType.getShape());
  int64_t numel = 1;
  for (int64_t i = 0; i < inputType.getRank(); i++)
    numel *= inputShape[i];
  return numel;
}

SmallVector<int64_t> Torch::makeShapeTorchCompatible(ArrayRef<int64_t> shape) {
  SmallVector<int64_t> updatedShape(shape);
  int64_t kDynamic = ShapedType::kDynamic;
  for (unsigned i = 0; i < shape.size(); i++) {
    assert(shape[i] >= 0 || shape[i] == kDynamic);
    if (shape[i] == kDynamic)
      updatedShape[i] = kUnknownSize;
  }
  return updatedShape;
}

ValueTensorType Torch::getTensorTypeFromShapeValues(ArrayRef<Value> shapes,
                                                    Type dtype) {
  assert(!shapes.empty() && "shape vector cannot be empty");
  SmallVector<int64_t> shapeInts;
  for (Value shape : shapes) {
    int64_t dim;
    if (matchPattern(shape, m_TorchConstantInt(&dim)))
      shapeInts.push_back(dim);
    else
      shapeInts.push_back(kUnknownSize);
  }
  return Torch::ValueTensorType::get(shapes[0].getContext(), shapeInts, dtype);
}

// Helper function to get the size of the tensor at the given dimension.
Value Torch::getTensorDimSize(OpBuilder &builder, Value tensor, int64_t dim) {
  auto loc = tensor.getLoc();
  auto dimVal =
      ConstantIntOp::create(builder, loc, builder.getI64IntegerAttr(dim));
  // Use 'createOrFold' instead of 'create':
  // If the dimension is a constant, then the AtenSizeIntOp is folded to a
  // ContantIntOp.
  return builder.createOrFold<AtenSizeIntOp>(loc, tensor, dimVal);
}

std::optional<std::pair<double, double>>
Torch::getTorchaoDtypeBounds(int64_t dtypeInt) {
  using torch_upstream::ScalarType;
  switch (static_cast<ScalarType>(dtypeInt)) {
  case ScalarType::Byte:
    return std::make_pair(0, UINT8_MAX);
  case ScalarType::Char:
    return std::make_pair(INT8_MIN, INT8_MAX);
  case ScalarType::Short:
    return std::make_pair(INT16_MIN, INT16_MAX);
  case ScalarType::Int:
    return std::make_pair(INT32_MIN, INT32_MAX);
  default:
    return std::nullopt;
  }
}

std::optional<TorchaoMappingType> Torch::getTorchaoMappingType(StringRef name) {
  return llvm::StringSwitch<std::optional<TorchaoMappingType>>(name)
      .Case("ASYMMETRIC", TorchaoMappingType::Asymmetric)
      .Case("SYMMETRIC", TorchaoMappingType::Symmetric)
      .Case("SYMMETRIC_NO_CLIPPING_ERR",
            TorchaoMappingType::SymmetricNoClippingErr)
      .Default(std::nullopt);
}

FailureOr<std::pair<double, double>>
Torch::getTorchaoQuantBounds(Value quantMin, Value quantMax, Value dtype) {
  int64_t dtypeInt;
  if (!matchPattern(dtype, m_TorchConstantInt(&dtypeInt)))
    return failure();
  std::optional<std::pair<double, double>> bounds =
      getTorchaoDtypeBounds(dtypeInt);
  auto matchBound = [](Value bound, double &value) {
    int64_t intValue;
    if (matchPattern(bound, m_TorchConstantInt(&intValue))) {
      value = intValue;
      return true;
    }
    return isa<Torch::NoneType>(bound.getType()) ||
           matchPattern(bound, m_TorchConstantFloat(&value));
  };
  if (!bounds || !matchBound(quantMin, bounds->first) ||
      !matchBound(quantMax, bounds->second))
    return failure();
  return *bounds;
}

FailureOr<SmallVector<int64_t>>
Torch::getTorchaoBlockSize(Value blockSize, ArrayRef<int64_t> inputSizes) {
  SmallVector<Value> entries;
  if (!getListConstructElements(blockSize, entries) ||
      entries.size() != inputSizes.size())
    return failure();
  SmallVector<int64_t> blocks;
  for (auto [entry, size] : llvm::zip_equal(entries, inputSizes)) {
    int64_t block;
    if (matchPattern(entry, m_TorchConstantInt(&block)))
      blocks.push_back(block);
    else
      blocks.push_back(size);
  }
  return blocks;
}

bool Torch::getTorchaoReducedDims(ArrayRef<int64_t> inputSizes,
                                  ArrayRef<int64_t> blocks,
                                  SmallVectorImpl<bool> &reduced,
                                  SmallVectorImpl<bool> &spans) {
  for (auto [size, block] : llvm::zip_equal(inputSizes, blocks)) {
    spans.push_back(block == size && size != 1);
    reduced.push_back(block > 1 || spans.back());
  }
  if (llvm::is_contained(reduced, true))
    return true;
  spans.assign(inputSizes.size(), true);
  reduced.assign(inputSizes.size(), true);
  return false;
}

SmallVector<int64_t> Torch::getTorchaoQparamsShape(ArrayRef<int64_t> inputSizes,
                                                   ArrayRef<int64_t> blocks,
                                                   ArrayRef<bool> spans,
                                                   bool keepdim) {
  SmallVector<int64_t> shape;
  for (auto [size, block, spanned] :
       llvm::zip_equal(inputSizes, blocks, spans)) {
    if (spanned) {
      if (keepdim)
        shape.push_back(1);
      continue;
    }
    shape.push_back(size == kUnknownSize ? kUnknownSize : size / block);
  }
  return shape;
}

void Torch::computeBroadcastShape(PatternRewriter &rewriter, Location loc,
                                  ArrayRef<Value> inputs,
                                  SmallVector<int64_t> &resultShape,
                                  SmallVector<Value> &resultShapeValue) {

  SmallVector<unsigned> ranks;
  SmallVector<Value> broadcastSizes;

  for (auto input : inputs)
    ranks.push_back(cast<BaseTensorType>(input.getType()).getSizes().size());

  Value torchCstOne = Torch::ConstantIntOp::create(
      rewriter, loc, rewriter.getI64IntegerAttr(1));
  unsigned maxRank = *llvm::max_element(ranks);
  bool elideDynamicCheck = isAssumingStrictSymbolicShapes(rewriter);

  // Check whether the shapes of the tensors are broadcastable or not.
  // Two tensors are “broadcastable” if the following rules hold:
  // 1.) Each tensor has at least one dimension.
  // 2.) When iterating over the dimension sizes, starting at the trailing
  // dimension, the dimension sizes must either be equal, one of them is 1, or
  // one of them does not exist.
  for (unsigned i = 0; i < maxRank; i++) {

    SmallVector<Value> sizeInputs;
    for (auto [idx, input] : llvm::enumerate(inputs)) {
      int sizeDimIdx = ranks[idx] - i - 1;
      if (sizeDimIdx >= 0) {
        auto sizeDim = Torch::ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(sizeDimIdx));
        sizeInputs.push_back(
            rewriter.createOrFold<AtenSizeIntOp>(loc, input, sizeDim));
      }
    }

    // The broadcast size is not the max of the sizes, as a size of 1
    // broadcasts to any other size, also to 0. A size known to be 1 keeps the
    // broadcast size and a size known to be another value replaces it. Two
    // runtime sizes give:
    //   broadcast + (size - broadcast) * (broadcast == 1)
    Value broadcastSize = sizeInputs.front();
    for (Value size : llvm::drop_begin(sizeInputs)) {
      int64_t knownSize;
      if (matchPattern(size, m_TorchConstantInt(&knownSize))) {
        if (knownSize != 1)
          broadcastSize = size;
        continue;
      }
      if (matchPattern(broadcastSize, m_TorchConstantInt(&knownSize))) {
        if (knownSize == 1)
          broadcastSize = size;
        continue;
      }
      Value isOne =
          rewriter.createOrFold<AtenEqIntOp>(loc, broadcastSize, torchCstOne);
      Value difference =
          rewriter.createOrFold<AtenSubIntOp>(loc, size, broadcastSize);
      Value step = rewriter.createOrFold<AtenMulIntOp>(
          loc, difference, rewriter.createOrFold<AtenIntBoolOp>(loc, isOne));
      broadcastSize =
          rewriter.createOrFold<AtenAddIntOp>(loc, broadcastSize, step);
    }
    broadcastSizes.push_back(broadcastSize);

    // Dynamic sizes are assumed to be broadcast compatible in strict mode.
    if (elideDynamicCheck && llvm::any_of(sizeInputs, [](Value size) {
          int64_t knownSize;
          return !matchPattern(size, m_TorchConstantInt(&knownSize));
        }))
      continue;

    SmallVector<Value> predicates;
    for (auto sizeVal : sizeInputs) {
      Value cmpSizeEquals =
          Torch::AtenEqIntOp::create(rewriter, loc, sizeVal, broadcastSize);
      Value cmpSizeEqualsOne =
          Torch::AtenEqIntOp::create(rewriter, loc, sizeVal, torchCstOne);
      Value anyBoolOpList = PrimListConstructOp::create(
          rewriter, loc, Torch::ListType::get(cmpSizeEquals.getType()),
          SmallVector<Value>{cmpSizeEquals, cmpSizeEqualsOne});
      Value cmp = Torch::AtenAnyBoolOp::create(rewriter, loc, anyBoolOpList);
      predicates.push_back(cmp);
    }

    if (!predicates.empty()) {
      Value anyBoolOpList = PrimListConstructOp::create(
          rewriter, loc, Torch::ListType::get(predicates.front().getType()),
          predicates);
      Value cmp = Torch::AtenAllBoolOp::create(rewriter, loc, anyBoolOpList);
      Torch::RuntimeAssertOp::create(rewriter, loc, cmp,
                                     "tensors are not broadcast compatible");
    }
  }

  // A result size is static exactly when its broadcast size folds to a
  // constant.
  resultShapeValue.assign(broadcastSizes.rbegin(), broadcastSizes.rend());
  resultShape.clear();
  for (Value size : resultShapeValue) {
    int64_t knownSize;
    resultShape.push_back(matchPattern(size, m_TorchConstantInt(&knownSize))
                              ? knownSize
                              : kUnknownSize);
  }
}

bool Torch::isAssumingStrictSymbolicShapes(Block *block) {
  for (Operation *parentOp = block->getParentOp(); parentOp;
       parentOp = parentOp->getParentOp()) {
    if (parentOp->hasAttr("torch.assume_strict_symbolic_shapes"))
      return true;
  }
  return false;
}

LogicalResult Torch::checkDefaultStrideHelper(Operation *op,
                                              PatternRewriter &rewriter,
                                              Value opSize, Value opStride,
                                              Location loc) {

  SmallVector<int64_t> sizeListInts, strideListInts;
  if (matchPattern(opSize, m_TorchListOfConstantInts(sizeListInts)) &&
      matchPattern(opStride, m_TorchListOfConstantInts(strideListInts))) {

    // We only support the cases with default stride values.
    // For ex: aten.new_empty_strided(self, size=[2, 3, 4], stride=[12, 4, 1])
    // Here the stride[0] == size[1] * size[2], stride[1] == size[2], and
    // stride[2] == 1.
    bool isDefaultStride = true;
    for (unsigned i = 0; i < strideListInts.size(); i++) {
      int64_t defaultStride = 1;
      for (unsigned j = i + 1; j < sizeListInts.size(); j++)
        defaultStride *= sizeListInts[j];
      if (defaultStride != strideListInts[i]) {
        isDefaultStride = false;
        break;
      }
    }
    if (!isDefaultStride)
      return rewriter.notifyMatchFailure(
          op, "only default strides supported for empty_strided op");

    return success();

  } else {
    SmallVector<Value> sizeListValues;
    if (!getListConstructElements(opSize, sizeListValues))
      return rewriter.notifyMatchFailure(op, "couldn't get size list values");
    SmallVector<Value> strideListValues;
    if (!getListConstructElements(opStride, strideListValues))
      return rewriter.notifyMatchFailure(op,
                                         "couldn't get stride list values.");
    SmallVector<Value> boolVector;
    for (unsigned i = 0; i < strideListValues.size(); i++) {
      Value defaultStride = rewriter.createOrFold<Torch::ConstantIntOp>(
          loc, rewriter.getI64IntegerAttr(1));
      for (unsigned j = i + 1; j < sizeListValues.size(); j++) {
        defaultStride = rewriter.createOrFold<Torch::AtenMulIntOp>(
            loc, defaultStride, sizeListValues[j]);
      }
      boolVector.push_back(rewriter.createOrFold<Torch::AtenEqIntOp>(
          loc, defaultStride, strideListValues[i]));
    }
    Value allBoolOpList = rewriter.createOrFold<PrimListConstructOp>(
        loc, Torch::ListType::get(rewriter.getType<Torch::BoolType>()),
        boolVector);
    Value cmp = rewriter.createOrFold<Torch::AtenAllBoolOp>(loc, allBoolOpList);
    rewriter.createOrFold<Torch::RuntimeAssertOp>(
        loc, cmp, "not all strides are default");
    return success();
  }
}

// Helper to create a tensor filled with the given scalar. Scalar would be
// converted the to the element type of the given tensor type.
Value Torch::createInitTensor(PatternRewriter &rewriter, Location loc,
                              BaseTensorType resultType, Value scalar,
                              Value sizeList) {
  assert(resultType.hasDtype() && "result must have dtype");
  Value noneVal = ConstantNoneOp::create(rewriter, loc);
  Value dtype = getDtypeIntValueForType(rewriter, loc, resultType.getDtype());
  return AtenFullOp::create(rewriter, loc, resultType, sizeList, scalar, dtype,
                            /*layout=*/noneVal,
                            /*device=*/noneVal,
                            /*memory_format=*/noneVal);
}

// Helper to create a rank 0 tensor filled with the given `scalar`. `scalar`
// would be converted to the element type of the given `inputType`.
Value Torch::createRank0Tensor(PatternRewriter &rewriter, Location loc,
                               BaseTensorType inputType, Value scalar) {
  assert(inputType.hasDtype() && "input must have dtype");
  SmallVector<int64_t> sizes;
  BaseTensorType rank0TensorTy = cast<BaseTensorType>(
      inputType.getWithSizesAndDtype(ArrayRef(sizes), inputType.getDtype()));
  Value dimList = PrimListConstructOp::create(
      rewriter, loc,
      Torch::ListType::get(Torch::IntType::get(inputType.getContext())),
      ValueRange{});
  return createInitTensor(rewriter, loc, rank0TensorTy, scalar, dimList);
}

LogicalResult Torch::getTransposedType(BaseTensorType inType, int64_t dimA,
                                       int64_t dimB, Type &transposedType) {
  if (!inType.hasSizes())
    return failure();
  SmallVector<int64_t> shape(inType.getSizes());
  int64_t tmp = shape[dimA];
  shape[dimA] = shape[dimB];
  shape[dimB] = tmp;
  transposedType = inType.getWithSizesAndDtype(llvm::ArrayRef(shape),
                                               inType.getOptionalDtype());
  return success();
}

LogicalResult Torch::getPermutedType(BaseTensorType inType,
                                     SmallVector<int64_t> permuteDims,
                                     Type &permutedType) {
  if (!inType.hasSizes())
    return failure();

  SmallVector<int64_t> shape(inType.getSizes());
  if (shape.size() != permuteDims.size())
    return failure();

  SmallVector<int64_t> permutedShape;
  for (unsigned i = 0; i < shape.size(); i++)
    permutedShape.push_back(shape[permuteDims[i]]);
  permutedType = inType.getWithSizesAndDtype(llvm::ArrayRef(permutedShape),
                                             inType.getOptionalDtype());
  return success();
}

Type Torch::getDefaultAccType(PatternRewriter &rewriter, Type inputType) {
  if (inputType.isF16())
    return rewriter.getF32Type();
  if (inputType.isBF16())
    return rewriter.getF32Type();
  if (isa<Float32Type>(inputType))
    return rewriter.getF32Type();
  if (isa<Float64Type>(inputType))
    return rewriter.getF64Type();
  if (isa<Float8E5M2Type>(inputType))
    return rewriter.getF32Type();
  if (isa<Float8E4M3FNType>(inputType))
    return rewriter.getF32Type();
  if (isa<Float8E5M2FNUZType>(inputType))
    return rewriter.getF32Type();
  if (isa<Float8E4M3FNUZType>(inputType))
    return rewriter.getF32Type();
  if (isa<Float8E8M0FNUType>(inputType))
    return rewriter.getF32Type();
  if (inputType.isInteger(8))
    // this is an intentional deviation from CUDA (which accumulates i8 to i64)
    return rewriter.getI32Type();
  if (inputType.isInteger(16))
    return rewriter.getI64Type();
  if (inputType.isInteger(32))
    return rewriter.getI64Type();
  if (inputType.isInteger(64))
    return rewriter.getI64Type();
  return inputType;
}
