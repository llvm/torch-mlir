//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#include "torch-mlir/Conversion/TorchToTosa/TosaLegalizeUtils.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h" // from @llvm-project
#include "mlir/Dialect/Tosa/Utils/ConversionUtils.h"
#include "mlir/Dialect/Tosa/Utils/QuantUtils.h" // from @llvm-project
#include "torch-mlir/Conversion/Utils/Utils.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/ADT/ArrayRef.h"
#include <numeric>

namespace mlir {
namespace tosa {

Value buildRescaleMultiplier(bool scale32, PatternRewriter &rewriter,
                             Operation *op, ArrayRef<int32_t> multipliers) {
  if (scale32) {
    return tosa::getConstTensor<int32_t>(
               rewriter, op, multipliers,
               {static_cast<int64_t>(multipliers.size())})
        .value();
  } else {
    SmallVector<int16_t> vec(multipliers.begin(), multipliers.end());
    return tosa::getConstTensor<int16_t>(rewriter, op, vec,
                                         {static_cast<int64_t>(vec.size())})
        .value();
  }
}

// Create a TOSA rescale op from input framework tensor, zero points and
// rounding mode
Value buildRescale(PatternRewriter &rewriter, Operation *op,
                   ShapedType output_type, Value input_val, double scale,
                   int64_t input_zp, int64_t output_zp,
                   tosa::RoundingMode rounding_mode, bool scale32) {
  int32_t multiplier;
  int32_t shift;

  int32_t scale_width = scale32 ? 32 : 16;

  if (!computeMultiplierAndShift(scale, multiplier, shift, scale_width))
    op->emitError("buildRescale: shift must be in the range 2 <= shift <= 62");

  Value multiplier_val =
      buildRescaleMultiplier(scale32, rewriter, op, {multiplier});
  auto shift_val = tosa::getConstTensor<int8_t>(
                       rewriter, op, {static_cast<int8_t>(shift)}, {1})
                       .value();

  bool input_unsigned = input_val.getType().isUnsignedInteger();
  bool output_unsigned = output_type.isUnsignedInteger();

  // Create input_zp matches the input type and output_zp matches the output
  // type of RescaleOp
  const auto input_zp_val = tosa::createZeroPointTensor(
      rewriter, op->getLoc(), dyn_cast<TensorType>(input_val.getType()),
      input_zp);
  if (!input_zp_val.has_value())
    op->emitError("Failed to create input zero-point tensor for RescaleOp.");

  const auto output_zp_val = tosa::createZeroPointTensor(
      rewriter, op->getLoc(), output_type, output_zp);
  if (!output_zp_val.has_value())
    op->emitError("Failed to create output zero-point tensor for RescaleOp.");

  auto rescale_op = CreateOpAndInfer<tosa::RescaleOp>(
      rewriter, op->getLoc(), output_type, input_val, multiplier_val, shift_val,
      input_zp_val.value(), output_zp_val.value(),
      rewriter.getBoolAttr(scale32),
      tosa::RoundingModeAttr::get(rewriter.getContext(), rounding_mode),
      rewriter.getBoolAttr(false), rewriter.getBoolAttr(input_unsigned),
      rewriter.getBoolAttr(output_unsigned));

  return rescale_op.getResult();
}

// Creates TOSA rescale op with int32 output
Value buildRescaleToInt32(PatternRewriter &rewriter, Operation *op,
                          Value input_val, double input_scale,
                          int64_t input_zp) {
  // Output is always int32 type
  auto input_type = dyn_cast<mlir::ShapedType>(input_val.getType());
  assert(input_type);
  auto output_type = input_type.clone(rewriter.getI32Type());

  return buildRescale(rewriter, op, output_type, input_val, input_scale,
                      input_zp, 0, tosa::RoundingMode::SINGLE_ROUND, true);
}

// Check if scale32 mode is used for given output_element_type
bool isScale32(mlir::quant::UniformQuantizedType output_element_type) {
  return (output_element_type.getStorageTypeIntegralWidth() == 8);
}

// Create a 32-bit float constant operator from a float
Value getTosaConstTensorSingleF32(PatternRewriter &rewriter, Operation *op,
                                  float val) {
  auto const_type = RankedTensorType::get({}, rewriter.getF32Type());
  auto const_attr = DenseElementsAttr::get(const_type, val);

  auto const_op =
      tosa::ConstOp::create(rewriter, op->getLoc(), const_type, const_attr);
  return const_op.getResult();
}

FailureOr<Value> getBroadcastableConstTensorSingleF32(PatternRewriter &rewriter,
                                                      Operation *op, Value like,
                                                      float val) {
  auto likeTy = dyn_cast<RankedTensorType>(like.getType());
  if (!likeTy || !isa<FloatType>(likeTy.getElementType()))
    return failure();

  Value constant = getTosaConstTensorSingleF32(rewriter, op, val);
  if (!likeTy.getElementType().isF32()) {
    auto castedConstant = tosa::tosaCastTensorToType(
        rewriter, constant, RankedTensorType::get({}, likeTy.getElementType()));
    if (!castedConstant)
      return failure();
    constant = *castedConstant;
  }
  if (failed(mlir::tosa::EqualizeRanks(rewriter, op->getLoc(), like, constant)))
    return failure();
  return constant;
}

// Create an int8_t const tosa.mul shift tensor from an int
Value getTosaMulShiftConstTensor(PatternRewriter &rewriter, Operation *op,
                                 int32_t shift) {
  auto shiftType = RankedTensorType::get({1}, rewriter.getIntegerType(8));
  auto shiftAttr = DenseElementsAttr::get(
      shiftType, rewriter.getIntegerAttr(rewriter.getIntegerType(8), shift));

  auto constShift =
      tosa::ConstOp::create(rewriter, op->getLoc(), shiftType, shiftAttr);

  return constShift.getResult();
}

// Create a zero constant tensor of the desired type and shape.
std::optional<Value> getZerosLikeTensor(PatternRewriter &rewriter,
                                        Operation *op, Type type) {
  RankedTensorType resultType = dyn_cast<RankedTensorType>(type);

  if (!resultType) {
    (void)rewriter.notifyMatchFailure(op, "not ranked tensor type");
    return std::nullopt;
  }

  auto resultShape = resultType.getShape();
  ShapedType zeroType =
      RankedTensorType::get(resultShape, resultType.getElementType());
  Attribute zeroAttr = rewriter.getZeroAttr(zeroType);

  return CreateOpAndInfer<tosa::ConstOp>(rewriter, op->getLoc(), zeroType,
                                         cast<ElementsAttr>(zeroAttr))
      .getResult();
}

// Templated function to create a constant op for given type and shape.
// T: storage C type.
// Default template creates a constant tensor in T.
template <typename T>
std::optional<Value> getConstTensor(PatternRewriter &rewriter, Operation *op,
                                    ArrayRef<T> vec, ArrayRef<int64_t> shape,
                                    std::optional<Type> dtype) {
  uint64_t num_total_elements = 1;
  for (int64_t a : shape) {
    num_total_elements *= a;
  }

  if (vec.size() != num_total_elements) {
    op->emitOpError("getConstTensor(): number of elements mismatch.");
    return std::nullopt;
  }

  auto width = sizeof(T) * 8;
  if constexpr (std::is_same_v<T, bool>)
    width = 1;

  auto const_type =
      RankedTensorType::get(shape, rewriter.getIntegerType(width));
  auto const_attr = DenseElementsAttr::get(const_type, vec);

  auto const_op =
      tosa::ConstOp::create(rewriter, op->getLoc(), const_type, const_attr);

  if (dtype) {
    return tosa::tosaCastTensorToType(rewriter, const_op,
                                      RankedTensorType::get(shape, *dtype))
        .value();
  }
  return const_op.getResult();
}

// Template specialization for APInt
template <>
std::optional<Value> getConstTensor<APInt>(PatternRewriter &rewriter,
                                           Operation *op, ArrayRef<APInt> vec,
                                           ArrayRef<int64_t> shape,
                                           std::optional<Type> dtype) {
  uint64_t num_total_elements = 1;
  for (int64_t a : shape) {
    num_total_elements *= a;
  }

  if (vec.size() != num_total_elements) {
    op->emitOpError("getConstTensor(): number of elements mismatch.");
    return std::nullopt;
  }

  auto const_type = RankedTensorType::get(
      shape, rewriter.getIntegerType(vec[0].getBitWidth()));
  auto const_attr = DenseElementsAttr::get(const_type, vec);

  auto const_op =
      tosa::ConstOp::create(rewriter, op->getLoc(), const_type, const_attr);

  if (dtype) {
    return tosa::tosaCastTensorToType(rewriter, const_op,
                                      RankedTensorType::get(shape, *dtype))
        .value();
  }
  return const_op.getResult();
}

// Template specialization for float
template <>
std::optional<Value> getConstTensor<float>(PatternRewriter &rewriter,
                                           Operation *op, ArrayRef<float> vec,
                                           ArrayRef<int64_t> shape,
                                           std::optional<Type> dtype) {
  uint64_t num_total_elements = 1;
  for (int64_t a : shape) {
    num_total_elements *= a;
  }

  if (vec.size() != num_total_elements) {
    op->emitOpError("getConstTensor(): number of elements mismatch.");
    return std::nullopt;
  }

  auto const_type = RankedTensorType::get(shape, rewriter.getF32Type());
  auto const_attr = DenseElementsAttr::get(const_type, vec);

  auto const_op =
      tosa::ConstOp::create(rewriter, op->getLoc(), const_type, const_attr);

  if (dtype) {
    return tosa::tosaCastTensorToType(rewriter, const_op,
                                      RankedTensorType::get(shape, *dtype))
        .value();
  }
  return const_op.getResult();
}

template <typename T>
std::optional<Value>
getSplatConstTensor(PatternRewriter &rewriter, Operation *op, T value,
                    ArrayRef<int64_t> shape, std::optional<Type> dtype) {
  auto width = sizeof(T) * 8;
  if constexpr (std::is_same_v<T, bool>)
    width = 1;

  auto constType = RankedTensorType::get(shape, rewriter.getIntegerType(width));
  auto constAttr = DenseElementsAttr::get(constType, value);
  Value constTensor =
      tosa::ConstOp::create(rewriter, op->getLoc(), constType, constAttr);

  if (dtype)
    return tosa::tosaCastTensorToType(rewriter, constTensor,
                                      RankedTensorType::get(shape, *dtype));
  return constTensor;
}

template <>
std::optional<Value> getSplatConstTensor<float>(PatternRewriter &rewriter,
                                                Operation *op, float value,
                                                ArrayRef<int64_t> shape,
                                                std::optional<Type> dtype) {
  auto constType = RankedTensorType::get(shape, rewriter.getF32Type());
  auto constAttr = DenseElementsAttr::get(constType, value);
  Value constTensor =
      tosa::ConstOp::create(rewriter, op->getLoc(), constType, constAttr);

  if (dtype)
    return tosa::tosaCastTensorToType(rewriter, constTensor,
                                      RankedTensorType::get(shape, *dtype));
  return constTensor;
}

// Valid TOSA casting pairs according to TOSA spec:
// https://www.mlplatform.org/tosa/tosa_spec.html#_cast
// Note: currently TOSA doesn't support casting to and from I64 and F64
[[maybe_unused]] static LogicalResult checkValidityOfCast(Type src, Type dest) {
  // clang-format off
  if ((src == dest) ||
      // int32 -> *
      (src.isInteger(32) && dest.isInteger(16)) ||
      (src.isInteger(32) && dest.isInteger(8)) ||
      (src.isInteger(32) && dest.isInteger(1)) ||
      (src.isInteger(32) && dest.isF32()) ||
      (src.isInteger(32) && dest.isF16()) ||
      (src.isInteger(32) && dest.isBF16()) ||
      // int16 -> *
      (src.isInteger(16) && dest.isInteger(32)) ||
      (src.isInteger(16) && dest.isInteger(8)) ||
      (src.isInteger(16) && dest.isInteger(1)) ||
      (src.isInteger(16) && dest.isBF16()) ||
      (src.isInteger(16) && dest.isF32()) ||
      (src.isInteger(16) && dest.isF16()) ||
      // int8 -> *
      (src.isInteger(8) && dest.isInteger(32)) ||
      (src.isInteger(8) && dest.isInteger(16)) ||
      (src.isInteger(8) && dest.isInteger(1)) ||
      (src.isInteger(8) && dest.isBF16()) ||
      (src.isInteger(8) && dest.isF32()) ||
      (src.isInteger(8) && dest.isF16()) ||
      // int1 -> *
      (src.isInteger(1) && dest.isInteger(32)) ||
      (src.isInteger(1) && dest.isInteger(16)) ||
      (src.isInteger(1) && dest.isInteger(8)) ||
      // f32 -> *
      (src.isF32() && dest.isInteger(32)) ||
      (src.isF32() && dest.isInteger(16)) ||
      (src.isF32() && dest.isInteger(8)) ||
      (src.isF32() && dest.isBF16()) ||
      (src.isF32() && dest.isF16()) ||
      (src.isF32() && isa<Float8E4M3Type>(dest)) ||
      (src.isF32() && isa<Float8E5M2Type>(dest)) ||
      // f16 -> *
      (src.isF16() && dest.isInteger(32)) ||
      (src.isF16() && dest.isInteger(16)) ||
      (src.isF16() && dest.isInteger(8)) ||
      (src.isF16() && dest.isF32()) ||
      (src.isF16() && isa<Float8E4M3Type>(dest)) ||
      (src.isF16() && isa<Float8E5M2Type>(dest)) ||
      // bf16 -> *
      (src.isBF16() && dest.isInteger(32)) ||
      (src.isBF16() && dest.isInteger(16)) ||
      (src.isBF16() && dest.isInteger(8)) ||
      (src.isBF16() && dest.isF32()) ||
      (src.isBF16() && isa<Float8E4M3Type>(dest)) ||
      (src.isBF16() && isa<Float8E5M2Type>(dest)) ||
      // fp8e4m3 -> *
      (isa<Float8E4M3Type>(src) && dest.isBF16()) ||
      (isa<Float8E4M3Type>(src) && dest.isF32()) ||
      (isa<Float8E4M3Type>(src) && dest.isF16()) ||
      // fp8e5m2 -> *
      (isa<Float8E5M2Type>(src) && dest.isBF16()) ||
      (isa<Float8E5M2Type>(src) && dest.isF32()) ||
      (isa<Float8E5M2Type>(src) && dest.isF16())) {
    return success();
  }
  // clang-format on
  return failure();
}

// Default function to create tosa.cast op. This should be called instead of
// directly calling rewriter.create<tosa::CastOp>.
std::optional<Value> tosaCastTensorToType(PatternRewriter &rewriter, Value src,
                                          TensorType destType,
                                          bool inputUnsigned) {
  Operation *op = src.getDefiningOp();
  TensorType srcType = dyn_cast<TensorType>(src.getType());
  Type srcElemTy = srcType.getElementType();
  Type destElemTy = dyn_cast<TensorType>(destType).getElementType();

  // Temporarily disable checkValidityOfCast as it's currently strictly
  // following TOSA spec and might cause many e2e tests to fail. This is because
  // even though there are some casting pairs that are not congruent to TOSA
  // spec, they are still permissible. TOSA validation should flag these illegal
  // constructs in a per-profile manner. This strict validity check will be
  // enabled later in a potential `--strict` mode which checks for strict
  // casting only when needed (the default value of `--strict` mode will be
  // off).
  // if (failed(checkValidityOfCast(srcElemTy, destElemTy)))
  //   return std::nullopt;

  if (llvm::isa<FloatType>(srcElemTy) && destElemTy.isInteger(1)) {
    // TOSA does not support casting from float->i1.
    // In PyTorch the bool value will be True if any element is non-zero
    Value zeroValue = *getConstTensor<float>(rewriter, op, 0.0f, {}, srcElemTy);
    if (mlir::tosa::EqualizeRanks(rewriter, op->getLoc(), src, zeroValue)
            .failed())
      return std::nullopt;

    auto cmpTy = srcType.clone(rewriter.getIntegerType(1));
    Value isEq =
        tosa::EqualOp::create(rewriter, op->getLoc(), cmpTy, src, zeroValue);
    return tosa::LogicalNotOp::create(rewriter, op->getLoc(),
                                      srcType.clone(destElemTy), isEq);
  }

  if (srcElemTy.isInteger(1) && llvm::isa<FloatType>(destElemTy)) {
    // TOSA does not support casting from i1->float.
    // Instead, we cast to i8 and then to the float.
    TensorType midType = srcType.clone(rewriter.getIntegerType(8));
    Value mid = tosa::CastOp::create(rewriter, op->getLoc(), midType, src);
    return tosa::CastOp::create(rewriter, op->getLoc(),
                                srcType.clone(destElemTy), mid);
  }

  if (srcElemTy == destElemTy)
    return src;

  // TOSA has no cast between f16 and bf16. Widening to f32 is exact, so the
  // value is still rounded only once.
  if ((srcElemTy.isF16() && destElemTy.isBF16()) ||
      (srcElemTy.isBF16() && destElemTy.isF16())) {
    std::optional<Value> wide = tosaCastTensorToType(
        rewriter, src, srcType.clone(rewriter.getF32Type()));
    if (!wide)
      return std::nullopt;
    return tosaCastTensorToType(rewriter, *wide, destType);
  }

  // tosa.cast from float saturates to the signed range of the integer type,
  // whereas PyTorch keeps the low bits (e.g. 200.0 -> int8 gives -56). For a
  // destination narrower than i32, convert to i32 first; the narrowing cast
  // from i32 keeps the low bits.
  if (isa<FloatType>(srcElemTy) && destElemTy.isInteger() &&
      !destElemTy.isInteger(1) && destElemTy.getIntOrFloatBitWidth() < 32) {
    std::optional<Value> wide = tosaCastTensorToType(
        rewriter, src, srcType.clone(rewriter.getIntegerType(32)));
    if (!wide)
      return std::nullopt;
    return tosaCastTensorToType(rewriter, *wide, destType);
  }

  if (llvm::isa<FloatType>(srcElemTy) && destElemTy.isInteger() &&
      !destElemTy.isInteger(1)) {
    // For float->int conversion, tosa.cast performs round-to-nearest.
    // PyTorch performs round-to-zero instead.
    // Generate round-to-zero conversion prior to tosa.cast to match with
    // expected torch behavior.
    auto floor = tosa::FloorOp::create(rewriter, op->getLoc(), srcType, src);
    auto ceil = tosa::CeilOp::create(rewriter, op->getLoc(), srcType, src);

    auto zeroValue =
        tosa::getConstTensor<float>(rewriter, op, 0, {}, srcElemTy).value();

    if (mlir::tosa::EqualizeRanks(rewriter, op->getLoc(), src, zeroValue)
            .failed())
      return std::nullopt;

    auto boolType = srcType.clone(rewriter.getIntegerType(1));
    auto isNegative = tosa::CreateOpAndInfer<tosa::GreaterOp>(
        rewriter, op->getLoc(), boolType, zeroValue, src);
    src = tosa::CreateOpAndInfer<tosa::SelectOp>(
        rewriter, op->getLoc(), srcType, isNegative, ceil, floor);
  }

  TensorType castedSrcType = srcType.clone(destElemTy);
  auto castOp =
      tosa::CastOp::create(rewriter, op->getLoc(), castedSrcType, src);
  // Narrowing integer casts keep the low bits, so signedness only matters
  // when the cast widens the integer or converts it to float.
  if (inputUnsigned && srcElemTy.isInteger() && !srcElemTy.isInteger(1) &&
      (isa<FloatType>(destElemTy) ||
       destElemTy.getIntOrFloatBitWidth() > srcElemTy.getIntOrFloatBitWidth()))
    castOp.setInputUnsigned(true);
  return castOp.getResult();
}

Value legalizeArgMaxInputType(PatternRewriter &rewriter, Operation *op,
                              Value input) {
  auto inputTy = cast<RankedTensorType>(input.getType());
  auto elemTy = inputTy.getElementType();
  // Keep i8 as-is (supported by TOSA pro_int argmax). Cast other integer
  // types to f32, including i1 (handled via i1->i8->f32).
  if (!elemTy.isInteger() || elemTy.isInteger(8))
    return input;
  auto castTy =
      RankedTensorType::get(inputTy.getShape(), rewriter.getF32Type());
  auto casted = tosa::tosaCastTensorToType(rewriter, input, castTy);
  return casted ? *casted : input;
}

// Create a tosa.gather op. Casts i1 inputs to i8 internally if needed.
std::optional<Value> createGatherOp(PatternRewriter &rewriter, Location loc,
                                    RankedTensorType resultType, Value input,
                                    Value indices) {
  if (tosa::isI1Type(resultType)) {
    auto i8Ty = rewriter.getI8Type();
    auto inputTy = dyn_cast<RankedTensorType>(input.getType());
    if (!inputTy)
      return std::nullopt;
    auto inputI8Ty = inputTy.clone(i8Ty);
    auto inputI8 =
        tosa::tosaCastTensorToType(rewriter, input, inputI8Ty).value();
    auto gatherI8Ty = resultType.clone(i8Ty);
    auto gatheredI8 =
        tosa::GatherOp::create(rewriter, loc, gatherI8Ty, inputI8, indices);
    return tosa::tosaCastTensorToType(rewriter, gatheredI8, resultType).value();
  }

  return tosa::GatherOp::create(rewriter, loc, resultType, input, indices)
      .getResult();
}

// Template instantiation
template std::optional<Value>
getConstTensor<bool>(PatternRewriter &, Operation *, ArrayRef<bool> vec,
                     ArrayRef<int64_t> shape, std::optional<Type> dtype);

template std::optional<Value>
getConstTensor<int8_t>(PatternRewriter &, Operation *, ArrayRef<int8_t> vec,
                       ArrayRef<int64_t> shape, std::optional<Type> dtype);

template std::optional<Value>
getConstTensor<int16_t>(PatternRewriter &, Operation *, ArrayRef<int16_t> vec,
                        ArrayRef<int64_t> shape, std::optional<Type> dtype);

template std::optional<Value>
getConstTensor<int32_t>(PatternRewriter &, Operation *, ArrayRef<int32_t> vec,
                        ArrayRef<int64_t> shape, std::optional<Type> dtype);

template std::optional<Value>
getConstTensor<int64_t>(PatternRewriter &, Operation *, ArrayRef<int64_t> vec,
                        ArrayRef<int64_t> shape, std::optional<Type> dtype);

template std::optional<Value>
getSplatConstTensor<bool>(PatternRewriter &, Operation *, bool value,
                          ArrayRef<int64_t> shape, std::optional<Type> dtype);

template std::optional<Value>
getSplatConstTensor<int8_t>(PatternRewriter &, Operation *, int8_t value,
                            ArrayRef<int64_t> shape, std::optional<Type> dtype);

template std::optional<Value>
getSplatConstTensor<int16_t>(PatternRewriter &, Operation *, int16_t value,
                             ArrayRef<int64_t> shape,
                             std::optional<Type> dtype);

template std::optional<Value>
getSplatConstTensor<int32_t>(PatternRewriter &, Operation *, int32_t value,
                             ArrayRef<int64_t> shape,
                             std::optional<Type> dtype);

template std::optional<Value>
getSplatConstTensor<int64_t>(PatternRewriter &, Operation *, int64_t value,
                             ArrayRef<int64_t> shape,
                             std::optional<Type> dtype);

LogicalResult getAvgPool2dAccType(PatternRewriter &rewriter, Value input,
                                  TypeAttr &accType) {
  auto inputTy = llvm::dyn_cast<ShapedType>(input.getType());
  if (!inputTy)
    return failure();
  auto inputETy = inputTy.getElementType();

  if (auto quantType =
          llvm::dyn_cast<mlir::quant::UniformQuantizedType>(inputETy))
    inputETy = quantType.getStorageType();

  // Tosa supports FP16 and FP32 accumulator type for FP16 input. When the time
  // FP16 is supported, the accumulator type can be selected based on trade-off
  // between performance and accuracy. Set to FP32 by default.
  accType = isa<FloatType>(inputETy)
                ? mlir::TypeAttr::get(rewriter.getF32Type())
                : mlir::TypeAttr::get(rewriter.getIntegerType(32));

  return success();
}

// Get accumulator type for TOSA convolution ops
LogicalResult getConvOpsAccType(PatternRewriter &rewriter,
                                RankedTensorType inputTy,
                                RankedTensorType weightTy,
                                RankedTensorType outputTy, TypeAttr &accType) {
  auto inputElemTy = inputTy.getElementType();
  auto weightElemTy = weightTy.getElementType();
  auto outputElemTy = outputTy.getElementType();

  auto quantTy = dyn_cast<quant::QuantizedType>(inputElemTy);
  if (quantTy)
    inputElemTy = quantTy.getStorageType();

  // Get TOSA conv ops acc type based on input, weight, and output types
  // according to the spec:
  // https://www.mlplatform.org/tosa/tosa_spec.html#_conv2d
  // https://www.mlplatform.org/tosa/tosa_spec.html#_depthwise_conv2d
  // https://www.mlplatform.org/tosa/tosa_spec.html#_conv3d
  //
  // For undefined dtypes in TOSA like I64 and F64, acc_type will be set to the
  // output type but does not offer any guarantee on the numerical precision
  // since such cases will fail TOSA validation.
  if ((inputElemTy.isF32() && weightElemTy.isF32() && outputElemTy.isF32()) ||
      (inputElemTy.isF16() && weightElemTy.isF16() && outputElemTy.isF16()) ||
      (inputElemTy.isBF16() && weightElemTy.isBF16() &&
       outputElemTy.isBF16())) {
    accType = mlir::TypeAttr::get(rewriter.getF32Type());
  } else if (inputElemTy.isInteger(8) &&
             (weightElemTy.isInteger(8) || weightElemTy.isInteger(4)) &&
             outputElemTy.isInteger(32)) {
    accType = mlir::TypeAttr::get(rewriter.getIntegerType(32));
  } else if (inputElemTy.isInteger(16)) {
    accType = mlir::TypeAttr::get(rewriter.getIntegerType(48));
  } else if ((isa<Float8E4M3Type>(inputElemTy) &&
              isa<Float8E4M3Type>(weightElemTy) && outputElemTy.isF16()) ||
             (isa<Float8E5M2Type>(inputElemTy) &&
              isa<Float8E5M2Type>(weightElemTy) && outputElemTy.isF16())) {
    accType = mlir::TypeAttr::get(rewriter.getF16Type());
  } else {
    accType = mlir::TypeAttr::get(outputElemTy);
  }

  return success();
}

FailureOr<Value> getConvBiasForNoneType(Operation *op,
                                        PatternRewriter &rewriter,
                                        Type inputElemTy, Type outputElemTy,
                                        int64_t numOutputChannels) {

  Type biasElemTy;

  if (isa<quant::QuantizedType>(outputElemTy)) {
    auto input_qtype = dyn_cast<mlir::quant::QuantizedType>(inputElemTy);
    if (!input_qtype) {
      return rewriter.notifyMatchFailure(op,
                                         "output is qtype but input is not");
    }
    int input_bits = input_qtype.getStorageTypeIntegralWidth();
    if (input_bits != 8) {
      // TBD: This is only valid for quantized 8-bit. For 16-bit, the bias (and
      // accumulator) are 48-bit and not 32-bit, and requires the use of APInt
      // to define a 48-bit int.
      return rewriter.notifyMatchFailure(
          op, "Only int8 input tensor to conv2d is supported.");
    }
    // For signed int8 input tensor, int32 bias and output
    // tensor are generated.
    int bias_bits = 32;
    biasElemTy = rewriter.getIntegerType(bias_bits);
  } else {
    biasElemTy = outputElemTy;
  }

  if (ShapedType::isDynamic(numOutputChannels))
    return rewriter.notifyMatchFailure(
        op, "cannot synthesize conv bias with dynamic output channels");

  int32_t oc = static_cast<int32_t>(numOutputChannels);

  if (biasElemTy.isInteger())
    return tosa::getSplatConstTensor<int32_t>(rewriter, op, 0, {oc}).value();
  return tosa::getSplatConstTensor<float>(rewriter, op, 0.0f, {oc}, biasElemTy)
      .value();
}

Value emitExplicitZeroPadNHWC(Location loc, PatternRewriter &rewriter,
                              Operation *op, Value inputNHWC,
                              ArrayRef<int64_t> padExtents) {
  assert(padExtents.size() == 4 && "expected [top, bottom, left, right]");

  if (llvm::all_of(padExtents, [](int64_t v) { return v == 0; }))
    return inputNHWC;

  SmallVector<int64_t, 8> nhwcPadding = {
      0, 0, padExtents[0], padExtents[1], padExtents[2], padExtents[3], 0, 0};
  Value nhwcPadShape = tosa::getTosaConstShape(rewriter, loc, nhwcPadding);

  auto inputTy = dyn_cast<RankedTensorType>(inputNHWC.getType());
  if (!inputTy)
    return inputNHWC;
  SmallVector<int64_t, 4> resultShape(inputTy.getShape().begin(),
                                      inputTy.getShape().end());
  auto addPad = [](int64_t dim, int64_t before, int64_t after) -> int64_t {
    if (ShapedType::isDynamic(dim))
      return ShapedType::kDynamic;
    return dim + before + after;
  };
  resultShape[1] = addPad(resultShape[1], padExtents[0], padExtents[1]);
  resultShape[2] = addPad(resultShape[2], padExtents[2], padExtents[3]);

  auto resultTy = RankedTensorType::get(resultShape, inputTy.getElementType());

  Type elemTy = inputTy.getElementType();
  Value padConst;
  if (isa<mlir::FloatType>(elemTy)) {
    padConst = *getConstTensor<float>(rewriter, op, {0.0f}, {1}, elemTy);
  } else {
    padConst = *getConstTensor<int32_t>(rewriter, op, {0}, {1}, elemTy);
  }

  return tosa::PadOp::create(rewriter, loc, resultTy, inputNHWC, nhwcPadShape,
                             padConst)
      .getResult();
}

FailureOr<Value> getZeroPointValue(PatternRewriter &rewriter, Operation *op,
                                   Value tensor, Type elemType) {
  Location loc = op->getLoc();

  Value zp;
  // Torch::getZeroPoint looks at the defining op of `tensor` to find
  // the quantization parameters.
  torch::Torch::getZeroPoint(tensor, zp);

  if (!zp) {
    // Initialize zero constant values as zero-points, if the input tensor isn't
    // quantized
    zp = tosa::createZeroPointTensor(rewriter, loc, elemType, 0).value();
  } else {

    int64_t zpConst;
    if (!matchPattern(zp, torch::Torch::m_TorchConstantInt(&zpConst)))
      return rewriter.notifyMatchFailure(
          op, "zero point must be a scalar constant");

    zp = tosa::createZeroPointTensor(rewriter, loc, elemType, zpConst).value();
  }

  return zp;
}

bool typeHasZeroDim(ShapedType type) {
  auto outShape = type.getShape();
  return llvm::any_of(outShape, [](int64_t dim) { return dim == 0; });
}

bool isI1Type(Type type) {
  if (auto shapedTy = dyn_cast<ShapedType>(type))
    type = shapedTy.getElementType();
  if (auto intTy = dyn_cast<IntegerType>(type))
    return intTy.getWidth() == 1;
  return false;
}

void computeResizeParams(int inputSize, int outputSize, bool alignCorners,
                         tosa::ResizeMode mode, int &scaleN, int &scaleD,
                         int &offset, int &border) {
  // Dimension is length 1, we are just sampling from one value.
  if (inputSize == 1) {
    scaleN = outputSize;
    scaleD = 1;
    offset = 0;
    border = outputSize - 1;
    return;
  }

  // Apply if aligned and capable to be aligned.
  bool applyAligned = alignCorners && (outputSize > 1);
  scaleN = applyAligned ? (outputSize - 1) : outputSize;
  scaleD = applyAligned ? (inputSize - 1) : inputSize;

  // Simplify the scalers, make sure they are even values.
  int gcd = std::gcd(scaleN, scaleD);
  scaleN = 2 * scaleN / gcd;
  scaleD = 2 * scaleD / gcd;

  offset = 0;
  if (mode == tosa::ResizeMode::BILINEAR && !applyAligned) {
    // Set offset to match PyTorch half-pixel centers
    offset = (scaleD - scaleN) / 2;
  } else if (mode == tosa::ResizeMode::NEAREST_NEIGHBOR && alignCorners) {
    // If nearest neighbors we need to guarantee we round up.
    offset = scaleN / 2;
  } else if (mode == tosa::ResizeMode::NEAREST_NEIGHBOR) {
    // PyTorch "nearest" uses src = floor(dst * scaleD / scaleN), while TOSA
    // rounds the source coordinate half up. Shifting by half a step turns the
    // rounding into a floor. scaleN is even, so the shift is exact.
    offset = -scaleN / 2;
  }

  // We can compute this directly based on previous values.
  border = scaleD * (outputSize - 1) - scaleN * (inputSize - 1) + offset;
}

} // namespace tosa
} // namespace mlir
