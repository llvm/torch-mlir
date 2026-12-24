// RUN: torch-mlir-opt <%s -convert-torch-to-linalg -split-input-file -mlir-print-local-scope -verify-diagnostics | FileCheck %s


// CHECK-LABEL:   func.func @elementwise$unary(
// CHECK-SAME:                            %[[ARG:.*]]: !torch.vtensor<[],f32>) -> !torch.vtensor<[],f32> {
// CHECK-DAG:       %[[BUILTIN_TENSOR:.*]] = torch_c.to_builtin_tensor %[[ARG]] : !torch.vtensor<[],f32> -> tensor<f32>
// CHECK:           %[[INIT_TENSOR:.*]] = tensor.empty() : tensor<f32>
// CHECK:           %[[GENERIC:.*]] = linalg.generic {indexing_maps = [affine_map<() -> ()>, affine_map<() -> ()>], iterator_types = []} ins(%[[BUILTIN_TENSOR]] : tensor<f32>) outs(%[[INIT_TENSOR]] : tensor<f32>) {
// CHECK:           ^bb0(%[[BBARG0:.*]]: f32, %{{.*}}: f32):
// CHECK:             %[[TANH:.*]] = math.tanh %[[BBARG0]] : f32
// CHECK:             linalg.yield %[[TANH]] : f32
// CHECK:           } -> tensor<f32>
// CHECK:           %[[CASTED:.*]] = tensor.cast %[[GENERIC:.*]] : tensor<f32> to tensor<f32>
// CHECK:           %[[RESULT:.*]] = torch_c.from_builtin_tensor %[[CASTED]] : tensor<f32> -> !torch.vtensor<[],f32>
// CHECK:           return %[[RESULT]] : !torch.vtensor<[],f32>
// CHECK:         }
func.func @elementwise$unary(%arg0: !torch.vtensor<[],f32>) -> !torch.vtensor<[],f32> {
  %0 = torch.aten.tanh %arg0 : !torch.vtensor<[],f32> -> !torch.vtensor<[],f32>
  return %0 : !torch.vtensor<[],f32>
}

// -----

// CHECK-LABEL:   func.func @elementwise$binary(
// CHECK-SAME:                             %[[ARG0:.*]]: !torch.vtensor<[?,?],f32>,
// CHECK-SAME:                             %[[ARG1:.*]]: !torch.vtensor<[?],f32>) -> !torch.vtensor<[?,?],f32> {
// CHECK-DAG:       %[[BUILTIN_ARG0:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[?,?],f32> -> tensor<?x?xf32>
// CHECK-DAG:       %[[BUILTIN_ARG1:.*]] = torch_c.to_builtin_tensor %[[ARG1]] : !torch.vtensor<[?],f32> -> tensor<?xf32>
// CHECK:           %[[C0:.*]] = arith.constant 0 : index
// CHECK:           %[[ARG0_DIM0:.*]] = tensor.dim %[[BUILTIN_ARG0]], %[[C0]] : tensor<?x?xf32>
// CHECK:           %[[C1:.*]] = arith.constant 1 : index
// CHECK:           %[[ARG0_DIM1:.*]] = tensor.dim %[[BUILTIN_ARG0]], %[[C1]] : tensor<?x?xf32>
// CHECK:           %[[C0_2:.*]] = arith.constant 0 : index
// CHECK:           %[[ARG1_DIM0:.*]] = tensor.dim %[[BUILTIN_ARG1]], %[[C0_2]] : tensor<?xf32>
// CHECK:           %[[LEGAL_SIZES:.*]] = arith.cmpi eq, %[[ARG0_DIM1]], %[[ARG1_DIM0]] : index
// CHECK:           assert %[[LEGAL_SIZES]], "mismatched size for broadcast"
// CHECK:           %[[INIT_TENSOR:.*]] = tensor.empty(%[[ARG0_DIM0]], %[[ARG0_DIM1]]) : tensor<?x?xf32>
// CHECK:           %[[GENERIC:.*]] = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%[[BUILTIN_ARG0]], %[[BUILTIN_ARG1]] : tensor<?x?xf32>, tensor<?xf32>) outs(%[[INIT_TENSOR]] : tensor<?x?xf32>) {
// CHECK:           ^bb0(%[[LHS:.*]]: f32, %[[RHS:.*]]: f32, %{{.*}}: f32):
// CHECK:             %[[MUL:.*]] = arith.mulf %[[LHS]], %[[RHS]] : f32
// CHECK:             linalg.yield %[[MUL]] : f32
// CHECK:           } -> tensor<?x?xf32>
// CHECK:           %[[CASTED:.*]] = tensor.cast %[[GENERIC:.*]] : tensor<?x?xf32> to tensor<?x?xf32>
// CHECK:           %[[RESULT:.*]] = torch_c.from_builtin_tensor %[[CASTED]] : tensor<?x?xf32> -> !torch.vtensor<[?,?],f32>
// CHECK:           return %[[RESULT]] : !torch.vtensor<[?,?],f32>
func.func @elementwise$binary(%arg0: !torch.vtensor<[?,?],f32>, %arg1: !torch.vtensor<[?],f32>) -> !torch.vtensor<[?,?],f32> {
  %0 = torch.aten.mul.Tensor %arg0, %arg1 : !torch.vtensor<[?,?],f32>, !torch.vtensor<[?],f32> -> !torch.vtensor<[?,?],f32>
  return %0 : !torch.vtensor<[?,?],f32>
}

// -----

// CHECK-LABEL:   func.func @elementwise$ternary(
// CHECK:       linalg.generic {indexing_maps = [
// CHECK-SAME:    affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
// CHECK-SAME:    affine_map<(d0, d1, d2) -> (d1, d2)>,
// CHECK-SAME:    affine_map<(d0, d1, d2) -> (d2)>,
// CHECK-SAME:    affine_map<(d0, d1, d2) -> (d0, d1, d2)>]
func.func @elementwise$ternary(%arg0: !torch.vtensor<[?,?,?],f32>, %arg1: !torch.vtensor<[?,?],f32>, %arg2: !torch.vtensor<[?],f32>) -> !torch.vtensor<[?,?,?],f32> {
  %0 = torch.aten.lerp.Tensor %arg0, %arg1, %arg2 : !torch.vtensor<[?,?,?],f32>, !torch.vtensor<[?,?],f32>, !torch.vtensor<[?],f32> -> !torch.vtensor<[?,?,?],f32>
  return %0 : !torch.vtensor<[?,?,?],f32>
}

// -----

// CHECK-LABEL:   func.func @elementwise$with_scalar_capture(
// CHECK-SAME:                                          %[[VAL_0:.*]]: !torch.vtensor<[?],f32>,
// CHECK-SAME:                                          %[[VAL_1:.*]]: !torch.vtensor<[],f32>) -> !torch.vtensor<[?],f32> {
// CHECK:           %[[C1:.*]] = torch.constant.int 1
// CHECK:           %[[BUILTIN_C1:.*]] = arith.constant 1 : i64
// CHECK:           linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>]
// CHECK:           ^bb0(%[[LHS:.*]]: f32, %[[RHS:.*]]: f32, %{{.*}}: f32):
// CHECK:             %[[ALPHA:.*]] = arith.sitofp %[[BUILTIN_C1]] : i64 to f32
// CHECK:             %[[SCALED:.*]] = arith.mulf %[[RHS]], %[[ALPHA]] : f32
// CHECK:             %[[RES:.*]] = arith.addf %[[LHS]], %[[SCALED]] : f32
// CHECK:             linalg.yield %[[RES]] : f32
// CHECK:           } -> tensor<?xf32>
func.func @elementwise$with_scalar_capture(%arg0: !torch.vtensor<[?],f32>, %arg1: !torch.vtensor<[],f32>) -> !torch.vtensor<[?],f32> {
  %int1 = torch.constant.int 1
  %0 = torch.aten.add.Tensor %arg0, %arg1, %int1 : !torch.vtensor<[?],f32>, !torch.vtensor<[],f32>, !torch.int -> !torch.vtensor<[?],f32>
  return %0 : !torch.vtensor<[?],f32>
}

// -----

// CHECK-LABEL:   func.func @elementwise$static_1(
// CHECK:           linalg.generic {indexing_maps = [
// CHECK-SAME:        affine_map<(d0) -> (d0)>,
// CHECK-SAME:        affine_map<(d0) -> (0)>,
// CHECK-SAME:        affine_map<(d0) -> (d0)>]
func.func @elementwise$static_1(%arg0: !torch.vtensor<[?],f32>, %arg1: !torch.vtensor<[1],f32>) -> !torch.vtensor<[?],f32> {
  %1 = torch.aten.mul.Tensor %arg0, %arg1 : !torch.vtensor<[?],f32>, !torch.vtensor<[1],f32> -> !torch.vtensor<[?],f32>
  return %1 : !torch.vtensor<[?],f32>
}

// -----

// CHECK-LABEL:    func.func @elementwise_sinh
// CHECK:            linalg.generic
// CHECK:            math.sinh
func.func @elementwise_sinh(%arg0: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32> {
  %0 = torch.aten.sinh %arg0 : !torch.vtensor<[3],f32> -> !torch.vtensor<[3],f32>
  return %0 : !torch.vtensor<[3],f32>
}

// -----

// CHECK-LABEL:   func.func @elementwise_todtype_bf162f16(
// CHECK:                linalg.generic
// CHECK:                  arith.extf
// CHECK-SAME:               bf16 to f32
// CHECK:                  arith.truncf
// CHECK-SAME:               f32 to f16
func.func @elementwise_todtype_bf162f16(%arg0: !torch.vtensor<[1,?,32,128],bf16>) -> !torch.vtensor<[1,?,32,128],f16> {
  %int5 = torch.constant.int 5
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.to.dtype %arg0, %int5, %false, %false, %none : !torch.vtensor<[1,?,32,128],bf16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,?,32,128],f16>
  return %0 : !torch.vtensor<[1,?,32,128],f16>
}

// -----

// CHECK-LABEL:   func.func @elementwise_add_non_broadcast_unit_dims(
// CHECK:           linalg.generic {indexing_maps = [
// CHECK-SAME:        affine_map<(d0, d1) -> (d0, d1)>,
// CHECK-SAME:        affine_map<(d0, d1) -> (d1)>,
// CHECK-SAME:        affine_map<(d0, d1) -> (d0, d1)>]
func.func @elementwise_add_non_broadcast_unit_dims(%arg0: !torch.vtensor<[6,1],bf16>, %arg1 : !torch.vtensor<[1],bf16>) -> !torch.vtensor<[6,1],bf16> {
  %int1_13 = torch.constant.int 1
  %11 = torch.aten.add.Tensor %arg0, %arg1, %int1_13 : !torch.vtensor<[6,1],bf16>, !torch.vtensor<[1],bf16>, !torch.int -> !torch.vtensor<[6,1],bf16>
  return %11 : !torch.vtensor<[6,1],bf16>
}

// -----

// CHECK-LABEL:   func.func @elementwise_sub_unsigned_extend(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i32, %[[RHS:.*]]: i8, %{{.*}}: i32):
// CHECK-NOT:         arith.extsi %[[RHS]]
// CHECK:             %[[EXT:.*]] = arith.extui %[[RHS]] : i8 to i32
// CHECK:             arith.subi %[[LHS]], %{{.*}} : i32
func.func @elementwise_sub_unsigned_extend(%arg0: !torch.vtensor<[?],si32>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],si32> {
  %int1 = torch.constant.int 1
  %0 = torch.aten.sub.Tensor %arg0, %arg1, %int1 : !torch.vtensor<[?],si32>, !torch.vtensor<[?],ui8>, !torch.int -> !torch.vtensor<[?],si32>
  return %0 : !torch.vtensor<[?],si32>
}

// -----

// CHECK-LABEL:   func.func @elementwise_add_unsigned_extend(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i32, %[[RHS:.*]]: i8, %{{.*}}: i32):
// CHECK-NOT:         arith.extsi %[[RHS]]
// CHECK:             %[[EXT:.*]] = arith.extui %[[RHS]] : i8 to i32
// CHECK:             arith.addi %[[LHS]], %{{.*}} : i32
func.func @elementwise_add_unsigned_extend(%arg0: !torch.vtensor<[?],si32>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],si32> {
  %int1 = torch.constant.int 1
  %0 = torch.aten.add.Tensor %arg0, %arg1, %int1 : !torch.vtensor<[?],si32>, !torch.vtensor<[?],ui8>, !torch.int -> !torch.vtensor<[?],si32>
  return %0 : !torch.vtensor<[?],si32>
}

// -----

// CHECK-LABEL:   func.func @elementwise_mul_unsigned_extend(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i32, %[[RHS:.*]]: i8, %{{.*}}: i32):
// CHECK-NOT:         arith.extsi %[[RHS]]
// CHECK:             %[[EXT:.*]] = arith.extui %[[RHS]] : i8 to i32
// CHECK:             arith.muli %[[LHS]], %[[EXT]] : i32
func.func @elementwise_mul_unsigned_extend(%arg0: !torch.vtensor<[?],si32>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],si32> {
  %0 = torch.aten.mul.Tensor %arg0, %arg1 : !torch.vtensor<[?],si32>, !torch.vtensor<[?],ui8> -> !torch.vtensor<[?],si32>
  return %0 : !torch.vtensor<[?],si32>
}

// -----

// CHECK-LABEL:   func.func @elementwise_mul_unsigned_to_float(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: f32, %[[RHS:.*]]: i8, %{{.*}}: f32):
// CHECK-NOT:         arith.sitofp %[[RHS]]
// CHECK:             %[[CVT:.*]] = arith.uitofp %[[RHS]] : i8 to f32
// CHECK:             arith.mulf %[[LHS]], %[[CVT]] : f32
func.func @elementwise_mul_unsigned_to_float(%arg0: !torch.vtensor<[?],f32>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],f32> {
  %0 = torch.aten.mul.Tensor %arg0, %arg1 : !torch.vtensor<[?],f32>, !torch.vtensor<[?],ui8> -> !torch.vtensor<[?],f32>
  return %0 : !torch.vtensor<[?],f32>
}

// -----

// CHECK-LABEL:   func.func @elementwise_rshift_scalar_signed(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %{{.*}}: i8):
// CHECK-NOT:         arith.shrui %[[LHS]]
// CHECK:             arith.shrsi %[[LHS]], %{{.*}} : i8
func.func @elementwise_rshift_scalar_signed(%arg0: !torch.vtensor<[?],si8>) -> !torch.vtensor<[?],si8> {
  %int1 = torch.constant.int 1
  %0 = torch.aten.__rshift__.Scalar %arg0, %int1 : !torch.vtensor<[?],si8>, !torch.int -> !torch.vtensor<[?],si8>
  return %0 : !torch.vtensor<[?],si8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_rshift_scalar_unsigned(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %{{.*}}: i8):
// CHECK-NOT:         arith.shrsi %[[LHS]]
// CHECK:             arith.shrui %[[LHS]], %{{.*}} : i8
func.func @elementwise_rshift_scalar_unsigned(%arg0: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],ui8> {
  %int1 = torch.constant.int 1
  %0 = torch.aten.__rshift__.Scalar %arg0, %int1 : !torch.vtensor<[?],ui8>, !torch.int -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_bitwise_right_shift_tensor_signed(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i8, %{{.*}}: i8):
// CHECK-NOT:         arith.shrui %[[LHS]]
// CHECK:             arith.shrsi %[[LHS]], %[[RHS]] : i8
func.func @elementwise_bitwise_right_shift_tensor_signed(%arg0: !torch.vtensor<[?],si8>, %arg1: !torch.vtensor<[?],si8>) -> !torch.vtensor<[?],si8> {
  %0 = torch.aten.bitwise_right_shift.Tensor %arg0, %arg1 : !torch.vtensor<[?],si8>, !torch.vtensor<[?],si8> -> !torch.vtensor<[?],si8>
  return %0 : !torch.vtensor<[?],si8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_bitwise_right_shift_tensor_unsigned(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i8, %{{.*}}: i8):
// CHECK-NOT:         arith.shrsi %[[LHS]]
// CHECK:             arith.shrui %[[LHS]], %[[RHS]] : i8
func.func @elementwise_bitwise_right_shift_tensor_unsigned(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],ui8> {
  %0 = torch.aten.bitwise_right_shift.Tensor %arg0, %arg1 : !torch.vtensor<[?],ui8>, !torch.vtensor<[?],ui8> -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_div_tensor_unsigned(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i8, %{{.*}}: i8):
// CHECK-NEXT:        %[[DIV:.*]] = arith.divui %[[LHS]], %[[RHS]] : i8
// CHECK-NEXT:        linalg.yield %[[DIV]] : i8
func.func @elementwise_div_tensor_unsigned(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],ui8> {
  %0 = torch.aten.div.Tensor %arg0, %arg1 : !torch.vtensor<[?],ui8>, !torch.vtensor<[?],ui8> -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_div_tensor_mode_trunc_unsigned(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i8, %{{.*}}: i8):
// CHECK-NEXT:        %[[DIV:.*]] = arith.divui %[[LHS]], %[[RHS]] : i8
// CHECK-NEXT:        linalg.yield %[[DIV]] : i8
func.func @elementwise_div_tensor_mode_trunc_unsigned(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],ui8> {
  %str = torch.constant.str "trunc"
  %0 = torch.aten.div.Tensor_mode %arg0, %arg1, %str : !torch.vtensor<[?],ui8>, !torch.vtensor<[?],ui8>, !torch.str -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}

// -----

// Floor division of unsigned integers is the same as truncating division.
// CHECK-LABEL:   func.func @elementwise_div_tensor_mode_floor_unsigned(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i8, %{{.*}}: i8):
// CHECK-NEXT:        %[[DIV:.*]] = arith.divui %[[LHS]], %[[RHS]] : i8
// CHECK-NEXT:        linalg.yield %[[DIV]] : i8
func.func @elementwise_div_tensor_mode_floor_unsigned(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],ui8> {
  %str = torch.constant.str "floor"
  %0 = torch.aten.div.Tensor_mode %arg0, %arg1, %str : !torch.vtensor<[?],ui8>, !torch.vtensor<[?],ui8>, !torch.str -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_div_tensor_unsigned_to_float(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i8, %{{.*}}: f32):
// CHECK-NEXT:        %[[LHS_F:.*]] = arith.uitofp %[[LHS]] : i8 to f32
// CHECK-NEXT:        %[[RHS_F:.*]] = arith.uitofp %[[RHS]] : i8 to f32
// CHECK-NEXT:        %[[DIV:.*]] = arith.divf %[[LHS_F]], %[[RHS_F]] : f32
// CHECK-NEXT:        linalg.yield %[[DIV]] : f32
func.func @elementwise_div_tensor_unsigned_to_float(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],f32> {
  %0 = torch.aten.div.Tensor %arg0, %arg1 : !torch.vtensor<[?],ui8>, !torch.vtensor<[?],ui8> -> !torch.vtensor<[?],f32>
  return %0 : !torch.vtensor<[?],f32>
}

// -----

// CHECK-LABEL:   func.func @elementwise_div_scalar_unsigned(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: i8, %{{.*}}: f32):
// CHECK-NEXT:        %[[IN_F:.*]] = arith.uitofp %[[IN]] : i8 to f32
// CHECK:             %[[DIV:.*]] = arith.divf %[[IN_F]], %{{.*}} : f32
// CHECK-NEXT:        linalg.yield %[[DIV]] : f32
func.func @elementwise_div_scalar_unsigned(%arg0: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],f32> {
  %float = torch.constant.float 2.550000e+02
  %0 = torch.aten.div.Scalar %arg0, %float : !torch.vtensor<[?],ui8>, !torch.float -> !torch.vtensor<[?],f32>
  return %0 : !torch.vtensor<[?],f32>
}

// -----

// CHECK-LABEL:   func.func @elementwise_div_tensor_mode_trunc_mixed_sign(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i8, %{{.*}}: i16):
// CHECK-NEXT:        %[[LHS_I16:.*]] = arith.extui %[[LHS]] : i8 to i16
// CHECK-NEXT:        %[[RHS_I16:.*]] = arith.extsi %[[RHS]] : i8 to i16
// CHECK-NEXT:        %[[DIV:.*]] = arith.divsi %[[LHS_I16]], %[[RHS_I16]] : i16
// CHECK-NEXT:        linalg.yield %[[DIV]] : i16
func.func @elementwise_div_tensor_mode_trunc_mixed_sign(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[?],si8>) -> !torch.vtensor<[?],si16> {
  %str = torch.constant.str "trunc"
  %0 = torch.aten.div.Tensor_mode %arg0, %arg1, %str : !torch.vtensor<[?],ui8>, !torch.vtensor<[?],si8>, !torch.str -> !torch.vtensor<[?],si16>
  return %0 : !torch.vtensor<[?],si16>
}

// -----

// CHECK-LABEL:   func.func @elementwise_div_scalar_mode_floor_unsigned(
// CHECK:           %[[SCALAR:.*]] = arith.constant 3 : i64
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: i8, %{{.*}}: i8):
// CHECK-NEXT:        %[[RHS:.*]] = arith.trunci %[[SCALAR]] : i64 to i8
// CHECK-NEXT:        %[[DIV:.*]] = arith.divui %[[IN]], %[[RHS]] : i8
// CHECK-NEXT:        linalg.yield %[[DIV]] : i8
func.func @elementwise_div_scalar_mode_floor_unsigned(%arg0: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],ui8> {
  %int3 = torch.constant.int 3
  %str = torch.constant.str "floor"
  %0 = torch.aten.div.Scalar_mode %arg0, %int3, %str : !torch.vtensor<[?],ui8>, !torch.int, !torch.str -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_div_scalar_mode_trunc_signed_i8(
// CHECK:           %[[SCALAR:.*]] = arith.constant -3 : i64
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: i8, %{{.*}}: i8):
// CHECK-NEXT:        %[[RHS:.*]] = arith.trunci %[[SCALAR]] : i64 to i8
// CHECK-NEXT:        %[[DIV:.*]] = arith.divsi %[[IN]], %[[RHS]] : i8
// CHECK-NEXT:        linalg.yield %[[DIV]] : i8
func.func @elementwise_div_scalar_mode_trunc_signed_i8(%arg0: !torch.vtensor<[?],si8>) -> !torch.vtensor<[?],si8> {
  %int-3 = torch.constant.int -3
  %str = torch.constant.str "trunc"
  %0 = torch.aten.div.Scalar_mode %arg0, %int-3, %str : !torch.vtensor<[?],si8>, !torch.int, !torch.str -> !torch.vtensor<[?],si8>
  return %0 : !torch.vtensor<[?],si8>
}

// -----

// The FX importer turns the scalar divisor of torch.div into a 0-d tensor.
// CHECK-LABEL:   func.func @elementwise_div_tensor_mode_floor_unsigned_by_0d_si64(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i64, %{{.*}}: i8):
// CHECK-NEXT:        %[[RHS_I8:.*]] = arith.trunci %[[RHS]] : i64 to i8
// CHECK-NEXT:        %[[DIV:.*]] = arith.divui %[[LHS]], %[[RHS_I8]] : i8
// CHECK-NEXT:        linalg.yield %[[DIV]] : i8
func.func @elementwise_div_tensor_mode_floor_unsigned_by_0d_si64(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[],si64>) -> !torch.vtensor<[?],ui8> {
  %str = torch.constant.str "floor"
  %0 = torch.aten.div.Tensor_mode %arg0, %arg1, %str : !torch.vtensor<[?],ui8>, !torch.vtensor<[],si64>, !torch.str -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}
// -----

// CHECK-LABEL:   func.func @elementwise_div_tensor_unsigned_by_0d_si64(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:[^:]*]]: i8, %[[RHS:[^:]*]]: i64, %{{.*}}: i8):
// CHECK-NEXT:        %[[RHS_I8:.*]] = arith.trunci %[[RHS]] : i64 to i8
// CHECK-NEXT:        %[[DIV:.*]] = arith.divui %[[LHS]], %[[RHS_I8]] : i8
// CHECK-NEXT:        linalg.yield %[[DIV]] : i8
func.func @elementwise_div_tensor_unsigned_by_0d_si64(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[],si64>) -> !torch.vtensor<[?],ui8> {
  %0 = torch.aten.div.Tensor %arg0, %arg1 : !torch.vtensor<[?],ui8>, !torch.vtensor<[],si64> -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_gt_scalar_unsigned(
// CHECK:           %[[C:.*]] = arith.constant 250 : i64
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: i8, %{{.*}}: i1):
// CHECK-NEXT:        %[[C_I8:.*]] = arith.trunci %[[C]] : i64 to i8
// CHECK-NEXT:        %[[CMP:.*]] = arith.cmpi ugt, %[[IN]], %[[C_I8]] : i8
// CHECK-NEXT:        linalg.yield %[[CMP]] : i1
func.func @elementwise_gt_scalar_unsigned(%arg0: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],i1> {
  %int250 = torch.constant.int 250
  %0 = torch.aten.gt.Scalar %arg0, %int250 : !torch.vtensor<[?],ui8>, !torch.int -> !torch.vtensor<[?],i1>
  return %0 : !torch.vtensor<[?],i1>
}

// -----

// CHECK-LABEL:   func.func @elementwise_gt_scalar_bool_negative(
// CHECK:           %[[C:.*]] = arith.constant -1 : i64
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: i1, %{{.*}}: i1):
// CHECK-NEXT:        %[[IN_I64:.*]] = arith.extui %[[IN]] : i1 to i64
// CHECK-NEXT:        %[[CMP:.*]] = arith.cmpi sgt, %[[IN_I64]], %[[C]] : i64
// CHECK-NEXT:        linalg.yield %[[CMP]] : i1
func.func @elementwise_gt_scalar_bool_negative(%arg0: !torch.vtensor<[?],i1>) -> !torch.vtensor<[?],i1> {
  %int-1 = torch.constant.int -1
  %0 = torch.aten.gt.Scalar %arg0, %int-1 : !torch.vtensor<[?],i1>, !torch.int -> !torch.vtensor<[?],i1>
  return %0 : !torch.vtensor<[?],i1>
}

// -----

// CHECK-LABEL:   func.func @elementwise_eq_scalar_signed_i8(
// CHECK:           %[[C:.*]] = arith.constant 300 : i64
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: i8, %{{.*}}: i1):
// CHECK-NEXT:        %[[C_I8:.*]] = arith.trunci %[[C]] : i64 to i8
// CHECK-NEXT:        %[[CMP:.*]] = arith.cmpi eq, %[[IN]], %[[C_I8]] : i8
// CHECK-NEXT:        linalg.yield %[[CMP]] : i1
func.func @elementwise_eq_scalar_signed_i8(%arg0: !torch.vtensor<[?],si8>) -> !torch.vtensor<[?],i1> {
  %int300 = torch.constant.int 300
  %0 = torch.aten.eq.Scalar %arg0, %int300 : !torch.vtensor<[?],si8>, !torch.int -> !torch.vtensor<[?],i1>
  return %0 : !torch.vtensor<[?],i1>
}

// -----

// CHECK-LABEL:   func.func @elementwise_lt_float_scalar_unsigned(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: i8, %{{.*}}: i1):
// CHECK-NEXT:        %[[IN_F:.*]] = arith.uitofp %[[IN]] : i8 to f64
// CHECK-NEXT:        %[[CMP:.*]] = arith.cmpf olt, %[[IN_F]], %{{.*}} : f64
func.func @elementwise_lt_float_scalar_unsigned(%arg0: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],i1> {
  %float = torch.constant.float 2.505000e+02
  %0 = torch.aten.lt.Scalar %arg0, %float : !torch.vtensor<[?],ui8>, !torch.float -> !torch.vtensor<[?],i1>
  return %0 : !torch.vtensor<[?],i1>
}

// -----

// CHECK-LABEL:   func.func @elementwise_gt_tensor_unsigned_by_signed_i16(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i16, %{{.*}}: i1):
// CHECK-NEXT:        %[[LHS_I16:.*]] = arith.extui %[[LHS]] : i8 to i16
// CHECK-NEXT:        %[[CMP:.*]] = arith.cmpi sgt, %[[LHS_I16]], %[[RHS]] : i16
func.func @elementwise_gt_tensor_unsigned_by_signed_i16(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[?],si16>) -> !torch.vtensor<[?],i1> {
  %0 = torch.aten.gt.Tensor %arg0, %arg1 : !torch.vtensor<[?],ui8>, !torch.vtensor<[?],si16> -> !torch.vtensor<[?],i1>
  return %0 : !torch.vtensor<[?],i1>
}

// -----

// CHECK-LABEL:   func.func @elementwise_gt_tensor_unsigned_by_signed_i8(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i8, %{{.*}}: i1):
// CHECK-NEXT:        %[[LHS_I16:.*]] = arith.extui %[[LHS]] : i8 to i16
// CHECK-NEXT:        %[[RHS_I16:.*]] = arith.extsi %[[RHS]] : i8 to i16
// CHECK-NEXT:        %[[CMP:.*]] = arith.cmpi sgt, %[[LHS_I16]], %[[RHS_I16]] : i16
func.func @elementwise_gt_tensor_unsigned_by_signed_i8(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[?],si8>) -> !torch.vtensor<[?],i1> {
  %0 = torch.aten.gt.Tensor %arg0, %arg1 : !torch.vtensor<[?],ui8>, !torch.vtensor<[?],si8> -> !torch.vtensor<[?],i1>
  return %0 : !torch.vtensor<[?],i1>
}

// -----

// CHECK-LABEL:   func.func @elementwise_gt_tensor_signed_by_unsigned_i8(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i8, %{{.*}}: i1):
// CHECK-NEXT:        %[[LHS_I16:.*]] = arith.extsi %[[LHS]] : i8 to i16
// CHECK-NEXT:        %[[RHS_I16:.*]] = arith.extui %[[RHS]] : i8 to i16
// CHECK-NEXT:        %[[CMP:.*]] = arith.cmpi sgt, %[[LHS_I16]], %[[RHS_I16]] : i16
func.func @elementwise_gt_tensor_signed_by_unsigned_i8(%arg0: !torch.vtensor<[?],si8>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],i1> {
  %0 = torch.aten.gt.Tensor %arg0, %arg1 : !torch.vtensor<[?],si8>, !torch.vtensor<[?],ui8> -> !torch.vtensor<[?],i1>
  return %0 : !torch.vtensor<[?],i1>
}

// -----

// CHECK-LABEL:   func.func @elementwise_gt_tensor_unsigned_by_0d_signed(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i64, %{{.*}}: i1):
// CHECK-NEXT:        %[[RHS_I8:.*]] = arith.trunci %[[RHS]] : i64 to i8
// CHECK-NEXT:        %[[CMP:.*]] = arith.cmpi ugt, %[[LHS]], %[[RHS_I8]] : i8
func.func @elementwise_gt_tensor_unsigned_by_0d_signed(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[],si64>) -> !torch.vtensor<[?],i1> {
  %0 = torch.aten.gt.Tensor %arg0, %arg1 : !torch.vtensor<[?],ui8>, !torch.vtensor<[],si64> -> !torch.vtensor<[?],i1>
  return %0 : !torch.vtensor<[?],i1>
}

// -----

// CHECK-LABEL:   func.func @elementwise_lt_tensor_0d_signed_by_unsigned(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i64, %[[RHS:.*]]: i8, %{{.*}}: i1):
// CHECK-NEXT:        %[[LHS_I8:.*]] = arith.trunci %[[LHS]] : i64 to i8
// CHECK-NEXT:        %[[CMP:.*]] = arith.cmpi ult, %[[LHS_I8]], %[[RHS]] : i8
func.func @elementwise_lt_tensor_0d_signed_by_unsigned(%arg0: !torch.vtensor<[],si64>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],i1> {
  %0 = torch.aten.lt.Tensor %arg0, %arg1 : !torch.vtensor<[],si64>, !torch.vtensor<[?],ui8> -> !torch.vtensor<[?],i1>
  return %0 : !torch.vtensor<[?],i1>
}

// -----

// CHECK-LABEL:   func.func @elementwise_lt_tensor_bool_by_unsigned(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i1, %[[RHS:.*]]: i8, %{{.*}}: i1):
// CHECK-NEXT:        %[[LHS_I8:.*]] = arith.extui %[[LHS]] : i1 to i8
// CHECK-NEXT:        %[[CMP:.*]] = arith.cmpi ult, %[[LHS_I8]], %[[RHS]] : i8
func.func @elementwise_lt_tensor_bool_by_unsigned(%arg0: !torch.vtensor<[?],i1>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],i1> {
  %0 = torch.aten.lt.Tensor %arg0, %arg1 : !torch.vtensor<[?],i1>, !torch.vtensor<[?],ui8> -> !torch.vtensor<[?],i1>
  return %0 : !torch.vtensor<[?],i1>
}

// -----

// CHECK-LABEL:   func.func @elementwise_lt_tensor_bool_by_signed_i32(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i1, %[[RHS:.*]]: i32, %{{.*}}: i1):
// CHECK-NEXT:        %[[LHS_I32:.*]] = arith.extui %[[LHS]] : i1 to i32
// CHECK-NEXT:        %[[CMP:.*]] = arith.cmpi slt, %[[LHS_I32]], %[[RHS]] : i32
func.func @elementwise_lt_tensor_bool_by_signed_i32(%arg0: !torch.vtensor<[?],i1>, %arg1: !torch.vtensor<[?],si32>) -> !torch.vtensor<[?],i1> {
  %0 = torch.aten.lt.Tensor %arg0, %arg1 : !torch.vtensor<[?],i1>, !torch.vtensor<[?],si32> -> !torch.vtensor<[?],i1>
  return %0 : !torch.vtensor<[?],i1>
}

// -----

// CHECK-LABEL:   func.func @elementwise_ge_tensor_float_by_unsigned(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: f32, %[[RHS:.*]]: i8, %{{.*}}: i1):
// CHECK-NEXT:        %[[RHS_F:.*]] = arith.uitofp %[[RHS]] : i8 to f32
// CHECK-NEXT:        %[[CMP:.*]] = arith.cmpf oge, %[[LHS]], %[[RHS_F]] : f32
func.func @elementwise_ge_tensor_float_by_unsigned(%arg0: !torch.vtensor<[?],f32>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],i1> {
  %0 = torch.aten.ge.Tensor %arg0, %arg1 : !torch.vtensor<[?],f32>, !torch.vtensor<[?],ui8> -> !torch.vtensor<[?],i1>
  return %0 : !torch.vtensor<[?],i1>
}

// -----

// CHECK-LABEL:   func.func @elementwise_remainder_scalar_unsigned(
// CHECK:           %[[C:.*]] = arith.constant 7 : i64
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: i8, %{{.*}}: i8):
// CHECK-NEXT:        %[[C_I8:.*]] = arith.trunci %[[C]] : i64 to i8
// CHECK-NEXT:        %[[REM:.*]] = arith.remui %[[IN]], %[[C_I8]] : i8
// CHECK-NEXT:        linalg.yield %[[REM]] : i8
func.func @elementwise_remainder_scalar_unsigned(%arg0: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],ui8> {
  %int7 = torch.constant.int 7
  %0 = torch.aten.remainder.Scalar %arg0, %int7 : !torch.vtensor<[?],ui8>, !torch.int -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_remainder_scalar_signed_i8(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: i8, %{{.*}}: i8):
// CHECK-NEXT:        %[[C_I8:.*]] = arith.trunci %{{.*}} : i64 to i8
// CHECK-NEXT:        %[[REM:.*]] = arith.remsi %[[IN]], %[[C_I8]] : i8
// CHECK:             arith.select
func.func @elementwise_remainder_scalar_signed_i8(%arg0: !torch.vtensor<[?],si8>) -> !torch.vtensor<[?],si8> {
  %int7 = torch.constant.int 7
  %0 = torch.aten.remainder.Scalar %arg0, %int7 : !torch.vtensor<[?],si8>, !torch.int -> !torch.vtensor<[?],si8>
  return %0 : !torch.vtensor<[?],si8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_remainder_tensor_unsigned(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i8, %{{.*}}: i8):
// CHECK-NEXT:        %[[REM:.*]] = arith.remui %[[LHS]], %[[RHS]] : i8
// CHECK-NEXT:        linalg.yield %[[REM]] : i8
func.func @elementwise_remainder_tensor_unsigned(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],ui8> {
  %0 = torch.aten.remainder.Tensor %arg0, %arg1 : !torch.vtensor<[?],ui8>, !torch.vtensor<[?],ui8> -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_threshold_unsigned(
// CHECK-DAG:       %[[C130:.*]] = arith.constant 130 : i64
// CHECK-DAG:       %[[C7:.*]] = arith.constant 7 : i64
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: i8, %{{.*}}: i8):
// CHECK-NEXT:        %[[THRESHOLD:.*]] = arith.trunci %[[C130]] : i64 to i8
// CHECK-NEXT:        %[[VALUE:.*]] = arith.trunci %[[C7]] : i64 to i8
// CHECK-NEXT:        %[[CMP:.*]] = arith.cmpi ule, %[[IN]], %[[THRESHOLD]] : i8
// CHECK-NEXT:        %[[SEL:.*]] = arith.select %[[CMP]], %[[VALUE]], %[[IN]] : i8
func.func @elementwise_threshold_unsigned(%arg0: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],ui8> {
  %int130 = torch.constant.int 130
  %int7 = torch.constant.int 7
  %0 = torch.aten.threshold %arg0, %int130, %int7 : !torch.vtensor<[?],ui8>, !torch.int, !torch.int -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_threshold_signed_i8(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: i8, %{{.*}}: i8):
// CHECK:             %[[CMP:.*]] = arith.cmpi sle, %[[IN]], %{{.*}} : i8
func.func @elementwise_threshold_signed_i8(%arg0: !torch.vtensor<[?],si8>) -> !torch.vtensor<[?],si8> {
  %int5 = torch.constant.int 5
  %int0 = torch.constant.int 0
  %0 = torch.aten.threshold %arg0, %int5, %int0 : !torch.vtensor<[?],si8>, !torch.int, !torch.int -> !torch.vtensor<[?],si8>
  return %0 : !torch.vtensor<[?],si8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_threshold_backward_unsigned(
// CHECK:           %[[C130:.*]] = arith.constant 130 : i64
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[GRAD:.*]]: i8, %[[SELF:.*]]: i8, %{{.*}}: i8):
// CHECK-NEXT:        %[[THRESHOLD:.*]] = arith.trunci %[[C130]] : i64 to i8
// CHECK:             %[[CMP:.*]] = arith.cmpi ule, %[[SELF]], %[[THRESHOLD]] : i8
func.func @elementwise_threshold_backward_unsigned(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],ui8> {
  %int130 = torch.constant.int 130
  %0 = torch.aten.threshold_backward %arg0, %arg1, %int130 : !torch.vtensor<[?],ui8>, !torch.vtensor<[?],ui8>, !torch.int -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_div_tensor_mode_floor_signed_i8(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:[^:]*]]: i8, %[[RHS:[^:]*]]: i8, %{{.*}}: i8):
// CHECK:             %[[LHS_F:.*]] = arith.sitofp %[[LHS]] : i8 to f64
// CHECK-NEXT:        %[[RHS_F:.*]] = arith.sitofp %[[RHS]] : i8 to f64
// CHECK-NEXT:        %[[DIV:.*]] = arith.divf %[[LHS_F]], %[[RHS_F]] : f64
// CHECK-NEXT:        %[[FLOOR:.*]] = math.floor %[[DIV]] : f64
// CHECK-NEXT:        %[[OUT:.*]] = arith.fptosi %[[FLOOR]] : f64 to i8
// CHECK-NEXT:        linalg.yield %[[OUT]] : i8
func.func @elementwise_div_tensor_mode_floor_signed_i8(%arg0: !torch.vtensor<[?],si8>, %arg1: !torch.vtensor<[?],si8>) -> !torch.vtensor<[?],si8> {
  %str = torch.constant.str "floor"
  %0 = torch.aten.div.Tensor_mode %arg0, %arg1, %str : !torch.vtensor<[?],si8>, !torch.vtensor<[?],si8>, !torch.str -> !torch.vtensor<[?],si8>
  return %0 : !torch.vtensor<[?],si8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_to_dtype_f32_to_ui8(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: f32, %{{.*}}: i8):
// CHECK-NEXT:        %[[WIDE:.*]] = arith.fptosi %[[IN]] : f32 to i64
// CHECK-NEXT:        %[[OUT:.*]] = arith.trunci %[[WIDE]] : i64 to i8
// CHECK-NEXT:        linalg.yield %[[OUT]] : i8
func.func @elementwise_to_dtype_f32_to_ui8(%arg0: !torch.vtensor<[?],f32>) -> !torch.vtensor<[?],ui8> {
  %int0 = torch.constant.int 0
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.to.dtype %arg0, %int0, %false, %false, %none : !torch.vtensor<[?],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}

// -----

// CHECK-LABEL:   func.func @elementwise_to_dtype_f32_to_ui16(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: f32, %{{.*}}: i16):
// CHECK-NEXT:        %[[WIDE:.*]] = arith.fptosi %[[IN]] : f32 to i64
// CHECK-NEXT:        %[[OUT:.*]] = arith.trunci %[[WIDE]] : i64 to i16
// CHECK-NEXT:        linalg.yield %[[OUT]] : i16
func.func @elementwise_to_dtype_f32_to_ui16(%arg0: !torch.vtensor<[?],f32>) -> !torch.vtensor<[?],ui16> {
  %int27 = torch.constant.int 27
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.to.dtype %arg0, %int27, %false, %false, %none : !torch.vtensor<[?],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[?],ui16>
  return %0 : !torch.vtensor<[?],ui16>
}

// -----

// CHECK-LABEL:   func.func @elementwise_to_dtype_f32_to_ui64(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: f32, %{{.*}}: i64):
// CHECK-NEXT:        %[[OUT:.*]] = arith.fptoui %[[IN]] : f32 to i64
// CHECK-NEXT:        linalg.yield %[[OUT]] : i64
func.func @elementwise_to_dtype_f32_to_ui64(%arg0: !torch.vtensor<[?],f32>) -> !torch.vtensor<[?],ui64> {
  %int29 = torch.constant.int 29
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.to.dtype %arg0, %int29, %false, %false, %none : !torch.vtensor<[?],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[?],ui64>
  return %0 : !torch.vtensor<[?],ui64>
}

// -----

// CHECK-LABEL:   func.func @elementwise_maximum_ui8_si16(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i16, %{{.*}}: i16):
// CHECK-NEXT:        %[[EXT:.*]] = arith.extui %[[LHS]] : i8 to i16
// CHECK-NEXT:        %[[PRED:.*]] = arith.cmpi sgt, %[[EXT]], %[[RHS]] : i16
// CHECK-NEXT:        arith.select %[[PRED]], %[[EXT]], %[[RHS]] : i16
func.func @elementwise_maximum_ui8_si16(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[?],si16>) -> !torch.vtensor<[?],si16> {
  %0 = torch.aten.maximum %arg0, %arg1 : !torch.vtensor<[?],ui8>, !torch.vtensor<[?],si16> -> !torch.vtensor<[?],si16>
  return %0 : !torch.vtensor<[?],si16>
}

// -----

// CHECK-LABEL:   func.func @elementwise_minimum_ui8_si16(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i16, %{{.*}}: i16):
// CHECK-NEXT:        %[[EXT:.*]] = arith.extui %[[LHS]] : i8 to i16
// CHECK-NEXT:        %[[PRED:.*]] = arith.cmpi slt, %[[EXT]], %[[RHS]] : i16
// CHECK-NEXT:        arith.select %[[PRED]], %[[EXT]], %[[RHS]] : i16
func.func @elementwise_minimum_ui8_si16(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[?],si16>) -> !torch.vtensor<[?],si16> {
  %0 = torch.aten.minimum %arg0, %arg1 : !torch.vtensor<[?],ui8>, !torch.vtensor<[?],si16> -> !torch.vtensor<[?],si16>
  return %0 : !torch.vtensor<[?],si16>
}

// -----

// CHECK-LABEL:   func.func @elementwise_maximum_f32(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: f32, %[[RHS:.*]]: f32, %{{.*}}: f32):
// CHECK-NEXT:        %[[RES:.*]] = arith.maximumf %[[LHS]], %[[RHS]] : f32
// CHECK-NEXT:        linalg.yield %[[RES]] : f32
func.func @elementwise_maximum_f32(%arg0: !torch.vtensor<[?],f32>, %arg1: !torch.vtensor<[?],f32>) -> !torch.vtensor<[?],f32> {
  %0 = torch.aten.maximum %arg0, %arg1 : !torch.vtensor<[?],f32>, !torch.vtensor<[?],f32> -> !torch.vtensor<[?],f32>
  return %0 : !torch.vtensor<[?],f32>
}

// -----

// CHECK-LABEL:   func.func @elementwise_minimum_f32(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[LHS:.*]]: f32, %[[RHS:.*]]: f32, %{{.*}}: f32):
// CHECK-NEXT:        %[[RES:.*]] = arith.minimumf %[[LHS]], %[[RHS]] : f32
// CHECK-NEXT:        linalg.yield %[[RES]] : f32
func.func @elementwise_minimum_f32(%arg0: !torch.vtensor<[?],f32>, %arg1: !torch.vtensor<[?],f32>) -> !torch.vtensor<[?],f32> {
  %0 = torch.aten.minimum %arg0, %arg1 : !torch.vtensor<[?],f32>, !torch.vtensor<[?],f32> -> !torch.vtensor<[?],f32>
  return %0 : !torch.vtensor<[?],f32>
}

// -----

// CHECK-LABEL:   func.func @elementwise_clamp_tensor_ui8(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[SELF:.*]]: i8, %[[MIN:.*]]: i8, %[[MAX:.*]]: i8, %{{.*}}: i8):
// CHECK-NEXT:        %[[LT:.*]] = arith.cmpi ult, %[[SELF]], %[[MIN]] : i8
// CHECK-NEXT:        %[[LO:.*]] = arith.select %[[LT]], %[[MIN]], %[[SELF]] : i8
// CHECK-NEXT:        %[[GT:.*]] = arith.cmpi ugt, %[[LO]], %[[MAX]] : i8
// CHECK-NEXT:        arith.select %[[GT]], %[[MAX]], %[[LO]] : i8
func.func @elementwise_clamp_tensor_ui8(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[?],ui8>, %arg2: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],ui8> {
  %0 = torch.aten.clamp.Tensor %arg0, %arg1, %arg2 : !torch.vtensor<[?],ui8>, !torch.vtensor<[?],ui8>, !torch.vtensor<[?],ui8> -> !torch.vtensor<[?],ui8>
  return %0 : !torch.vtensor<[?],ui8>
}

// -----

// The ui8 self is zero-extended to the si16 result type, and the compares are
// signed.
// CHECK-LABEL:   func.func @elementwise_clamp_tensor_ui8_si16(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[SELF:.*]]: i8, %[[MIN:.*]]: i16, %[[MAX:.*]]: i16, %{{.*}}: i16):
// CHECK-NEXT:        %[[EXT:.*]] = arith.extui %[[SELF]] : i8 to i16
// CHECK-NEXT:        %[[LT:.*]] = arith.cmpi slt, %[[EXT]], %[[MIN]] : i16
// CHECK-NEXT:        %[[LO:.*]] = arith.select %[[LT]], %[[MIN]], %[[EXT]] : i16
// CHECK-NEXT:        %[[GT:.*]] = arith.cmpi sgt, %[[LO]], %[[MAX]] : i16
// CHECK-NEXT:        arith.select %[[GT]], %[[MAX]], %[[LO]] : i16
func.func @elementwise_clamp_tensor_ui8_si16(%arg0: !torch.vtensor<[?],ui8>, %arg1: !torch.vtensor<[1],si16>, %arg2: !torch.vtensor<[1],si16>) -> !torch.vtensor<[?],si16> {
  %0 = torch.aten.clamp.Tensor %arg0, %arg1, %arg2 : !torch.vtensor<[?],ui8>, !torch.vtensor<[1],si16>, !torch.vtensor<[1],si16> -> !torch.vtensor<[?],si16>
  return %0 : !torch.vtensor<[?],si16>
}

// -----

// CHECK-LABEL:   func.func @elementwise_user_attrs(
// CHECK:           linalg.generic {{.*}} attrs = {mlir.user = [{domain_lower = -1.000000e+00 : f64}]}
// CHECK:           tensor.cast
// CHECK-NOT:         other.attr
func.func @elementwise_user_attrs(%arg0: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32> {
  %0 = torch.aten.tanh %arg0 {mlir.user = [{domain_lower = -1.0 : f64}], other.attr = 1 : i64} : !torch.vtensor<[3],f32> -> !torch.vtensor<[3],f32>
  return %0 : !torch.vtensor<[3],f32>
}

// -----

// An annotated op whose result only feeds another converted op (here
// `add -> relu`) must keep its annotation; only the annotated value's
// producer is tagged, not the downstream relu.
// CHECK-LABEL:   func.func @intermediate_user_attrs(
// CHECK:           linalg.generic {{.*}} attrs =  {mlir.user = [{domain_lower = -1.000000e+00 : f64}]}
// CHECK:             arith.addf
// CHECK-NOT:       mlir.user
// CHECK:           arith.cmpf ugt
// CHECK-NOT:       mlir.user
// CHECK:           return
func.func @intermediate_user_attrs(%arg0: !torch.vtensor<[1,4],f32>, %arg1: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[1,4],f32> {
  %int1 = torch.constant.int 1
  %0 = torch.aten.add.Tensor %arg0, %arg1, %int1 {mlir.user = [{domain_lower = -1.0 : f64}]} : !torch.vtensor<[1,4],f32>, !torch.vtensor<[1,4],f32>, !torch.int -> !torch.vtensor<[1,4],f32>
  %1 = torch.aten.relu %0 : !torch.vtensor<[1,4],f32> -> !torch.vtensor<[1,4],f32>
  return %1 : !torch.vtensor<[1,4],f32>
}
