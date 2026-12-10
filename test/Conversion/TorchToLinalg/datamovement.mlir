// RUN: torch-mlir-opt <%s -convert-torch-to-linalg -canonicalize -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL:   func.func @torch.aten.permute(
// CHECK-SAME:                                  %[[VAL_0:.*]]: !torch.vtensor<[64,32,16,8,4],f32>) -> !torch.vtensor<[64,8,4,32,16],f32> {
// CHECK:           %[[VAL_1:.*]] = torch_c.to_builtin_tensor %[[VAL_0]] : !torch.vtensor<[64,32,16,8,4],f32> -> tensor<64x32x16x8x4xf32>
// CHECK:           %[[VAL_2:.*]] = tensor.empty() : tensor<64x8x4x32x16xf32>
// CHECK:           %[[VAL_3:.*]] = linalg.transpose ins(%[[VAL_1]] : tensor<64x32x16x8x4xf32>) outs(%[[VAL_2]] : tensor<64x8x4x32x16xf32>) permutation = [0, 3, 4, 1, 2]
// CHECK:           %[[VAL_4:.*]] = torch_c.from_builtin_tensor %[[VAL_3]] : tensor<64x8x4x32x16xf32> -> !torch.vtensor<[64,8,4,32,16],f32>
// CHECK:           return %[[VAL_4]] : !torch.vtensor<[64,8,4,32,16],f32>
// CHECK:         }
func.func @torch.aten.permute(%arg0: !torch.vtensor<[64,32,16,8,4],f32>) -> !torch.vtensor<[64,8,4,32,16],f32> {
  %int0 = torch.constant.int 0
  %int3 = torch.constant.int 3
  %int4 = torch.constant.int 4
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %0 = torch.prim.ListConstruct %int0, %int3, %int4, %int1, %int2 : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.permute %arg0, %0 : !torch.vtensor<[64,32,16,8,4],f32>, !torch.list<int> -> !torch.vtensor<[64,8,4,32,16],f32>
  return %1 : !torch.vtensor<[64,8,4,32,16],f32>
}

// -----

// CHECK-LABEL:   func.func @torch.aten.permute$rank0(
// CHECK-SAME:                                        %[[VAL_0:.*]]: !torch.vtensor<[],f32>) -> !torch.vtensor<[],f32> {
// CHECK:           %[[VAL_1:.*]] = torch_c.to_builtin_tensor %[[VAL_0]] : !torch.vtensor<[],f32> -> tensor<f32>
// CHECK:           %[[VAL_2:.*]] = torch_c.from_builtin_tensor %[[VAL_1]] : tensor<f32> -> !torch.vtensor<[],f32>
// CHECK:           return %[[VAL_2]] : !torch.vtensor<[],f32>
// CHECK:         }
func.func @torch.aten.permute$rank0(%arg0: !torch.vtensor<[],f32>) -> !torch.vtensor<[],f32> {
  %0 = torch.prim.ListConstruct  : () -> !torch.list<int>
  %1 = torch.aten.permute %arg0, %0 : !torch.vtensor<[],f32>, !torch.list<int> -> !torch.vtensor<[],f32>
  return %1 : !torch.vtensor<[],f32>
}

// -----

// CHECK: #[[$INPUT_MAP:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
// CHECK-LABEL:   func.func @torch.aten.reflection_pad2d(
// CHECK-SAME:                                           %[[VAL_0:.*]]: !torch.vtensor<[1,1,4,4],f32>) -> !torch.vtensor<[1,1,8,9],f32> {
// CHECK:           %[[CST0:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_1:.*]] = arith.constant 0.000000e+00 : f32
// CHECK:           %[[VAL_2:.*]] = arith.constant 2 : index
// CHECK:           %[[VAL_3:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_4:.*]] = torch_c.to_builtin_tensor %[[VAL_0]] : !torch.vtensor<[1,1,4,4],f32> -> tensor<1x1x4x4xf32>
// CHECK:           %[[VAL_5:.*]] = tensor.empty() : tensor<1x1x8x9xf32>
// CHECK:           %[[VAL_6:.*]] = linalg.fill ins(%[[VAL_1]] : f32) outs(%[[VAL_5]] : tensor<1x1x8x9xf32>) -> tensor<1x1x8x9xf32>
// CHECK:           %[[VAL_7:.*]] = tensor.extract_slice %[[VAL_4]][0, 0, 1, 1] [1, 1, 2, 2] [1, 1, 1, 1] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
// CHECK:           %[[VAL_8:.*]] = tensor.extract_slice %[[VAL_4]][0, 0, 1, 1] [1, 1, 2, 2] [1, 1, 1, 1] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
// CHECK:           %[[VAL_9:.*]] = tensor.extract_slice %[[VAL_4]][0, 0, 1, 1] [1, 1, 2, 2] [1, 1, 1, 1] : tensor<1x1x4x4xf32> to tensor<1x1x2x2xf32>
// CHECK:           %[[VAL_10:.*]] = linalg.generic {indexing_maps = [#[[$INPUT_MAP]], #[[$INPUT_MAP]]], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%[[VAL_9]] : tensor<1x1x2x2xf32>) outs(%[[VAL_8]] : tensor<1x1x2x2xf32>) {
// CHECK:           ^bb0(%[[VAL_11:.*]]: f32, %[[VAL_12:.*]]: f32):
// CHECK:             %[[VAL_15:.*]] = linalg.index 2 : index
// CHECK:             %[[VAL_16:.*]] = linalg.index 3 : index
// CHECK:             %[[VAL_17:.*]] = arith.subi %[[VAL_3]], %[[VAL_16]] : index
// CHECK:             %[[VAL_18:.*]] = arith.subi %[[VAL_3]], %[[VAL_15]] : index
// CHECK:             %[[VAL_19:.*]] = tensor.extract %[[VAL_7]]{{\[}}%[[CST0]], %[[CST0]], %[[VAL_18]], %[[VAL_17]]] : tensor<1x1x2x2xf32>
// CHECK:             linalg.yield %[[VAL_19]] : f32
// CHECK:           } -> tensor<1x1x2x2xf32>
// CHECK:           %[[VAL_20:.*]] = tensor.insert_slice %[[VAL_10]] into %[[VAL_6]][0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1] : tensor<1x1x2x2xf32> into tensor<1x1x8x9xf32>
// CHECK-COUNT-8:   linalg.generic
// CHECK:           %[[VAL_123:.*]] = tensor.insert_slice
// CHECK:           %[[VAL_124:.*]] = torch_c.from_builtin_tensor %[[VAL_123]] : tensor<1x1x8x9xf32> -> !torch.vtensor<[1,1,8,9],f32>
// CHECK:           return %[[VAL_124]] : !torch.vtensor<[1,1,8,9],f32>
// CHECK:         }

func.func @torch.aten.reflection_pad2d(%arg0: !torch.vtensor<[1,1,4,4],f32>) -> !torch.vtensor<[1,1,8,9],f32>  {
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %0 = torch.prim.ListConstruct %int2, %int3, %int2, %int2 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.reflection_pad2d %arg0, %0 : !torch.vtensor<[1,1,4,4],f32>, !torch.list<int> -> !torch.vtensor<[1,1,8,9],f32>
  return %1 : !torch.vtensor<[1,1,8,9],f32>
}

// -----

// CHECK-LABEL:   func.func @torch.aten.transpose.int$dynamic_dims(
// CHECK-SAME:                                                      %[[VAL_0:.*]]: !torch.vtensor<[1,56,56,96],f32>) -> !torch.vtensor<[?,?,?,?,?,?],f32> {
// CHECK:           %[[VAL_1:.*]] = torch_c.to_builtin_tensor %[[VAL_0]] : !torch.vtensor<[1,56,56,96],f32> -> tensor<1x56x56x96xf32>
// CHECK:           %[[VAL_9:.*]] = tensor.expand_shape %[[VAL_1]] {{\[\[}}0], [1, 2], [3, 4], [5]] output_shape [1, 8, 7, 8, 7, 96] : tensor<1x56x56x96xf32> into tensor<1x8x7x8x7x96xf32>
// CHECK:           %[[EMPTY:.*]] = tensor.empty() : tensor<1x8x8x7x7x96xf32>
// CHECK:           %[[TRANSPOSE:.*]] = linalg.transpose ins(%[[VAL_9]] {{.*}} outs(%[[EMPTY]] {{.*}} permutation = [0, 1, 3, 2, 4, 5]
// CHECK:           %[[RESULT_CAST:.*]] = tensor.cast %[[TRANSPOSE]] : tensor<1x8x8x7x7x96xf32> to tensor<?x?x?x?x?x?xf32>
// CHECK:           %[[VAL_10:.*]] = torch_c.from_builtin_tensor %[[RESULT_CAST]] : tensor<?x?x?x?x?x?xf32> -> !torch.vtensor<[?,?,?,?,?,?],f32>
// CHECK:           return %[[VAL_10]] : !torch.vtensor<[?,?,?,?,?,?],f32>
// CHECK:         }
func.func @torch.aten.transpose.int$dynamic_dims(%arg0: !torch.vtensor<[1,56,56,96],f32>) -> !torch.vtensor<[?,?,?,?,?,?],f32> {
  %int1 = torch.constant.int 1
  %int8 = torch.constant.int 8
  %int7 = torch.constant.int 7
  %int96 = torch.constant.int 96
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %0 = torch.prim.ListConstruct %int1, %int8, %int7, %int8, %int7, %int96 : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.view %arg0, %0 : !torch.vtensor<[1,56,56,96],f32>, !torch.list<int> -> !torch.vtensor<[?,?,?,?,?,?],f32>
  %2 = torch.aten.transpose.int %1, %int2, %int3 : !torch.vtensor<[?,?,?,?,?,?],f32>, !torch.int, !torch.int -> !torch.vtensor<[?,?,?,?,?,?],f32>
  return %2 : !torch.vtensor<[?,?,?,?,?,?],f32>
}

// -----

// CHECK-LABEL:   func.func @aten.unflatten.int$dynamic_input_dim(
// CHECK-SAME:                                        %[[VAL_0:.*]]: !torch.vtensor<[1,?,96],f32>) -> !torch.vtensor<[1,56,56,96],f32> {
// CHECK:           %[[VAL_1:.*]] = torch_c.to_builtin_tensor %[[VAL_0]] : !torch.vtensor<[1,?,96],f32> -> tensor<1x?x96xf32>
// CHECK:           %[[VAL_2:.*]] = tensor.cast %[[VAL_1]] : tensor<1x?x96xf32> to tensor<1x3136x96xf32>
// CHECK:           %[[VAL_3:.*]] = tensor.expand_shape %[[VAL_2]] {{\[\[}}0], [1, 2], [3]] output_shape [1, 56, 56, 96] : tensor<1x3136x96xf32> into tensor<1x56x56x96xf32>
// CHECK:           %[[VAL_4:.*]] = torch_c.from_builtin_tensor %[[VAL_3]] : tensor<1x56x56x96xf32> -> !torch.vtensor<[1,56,56,96],f32>
// CHECK:           return %[[VAL_4]] : !torch.vtensor<[1,56,56,96],f32>
// CHECK:         }
func.func @aten.unflatten.int$dynamic_input_dim(%arg0: !torch.vtensor<[1,?,96],f32>) -> !torch.vtensor<[1,56,56,96],f32> {
  %int1 = torch.constant.int 1
  %int56 = torch.constant.int 56
  %129 = torch.prim.ListConstruct %int56, %int56 : (!torch.int, !torch.int) -> !torch.list<int>
  %130 = torch.aten.unflatten.int %arg0, %int1, %129 : !torch.vtensor<[1,?,96],f32>, !torch.int, !torch.list<int> -> !torch.vtensor<[1,56,56,96],f32>
  return %130 : !torch.vtensor<[1,56,56,96],f32>
}

// -----

// CHECK-LABEL:   func.func @aten.permute$identity_permutation(
// CHECK-SAME:                                        %[[VAL_0:.*]]: !torch.vtensor<[64,32,16,8,4],f32>) -> !torch.vtensor<[64,32,16,8,4],f32> {
// CHECK:           %[[VAL_1:.*]] = torch_c.to_builtin_tensor %[[VAL_0]] : !torch.vtensor<[64,32,16,8,4],f32> -> tensor<64x32x16x8x4xf32>
// CHECK:           %[[VAL_2:.*]] = torch_c.from_builtin_tensor %[[VAL_1]] : tensor<64x32x16x8x4xf32> -> !torch.vtensor<[64,32,16,8,4],f32>
// CHECK:           return %[[VAL_2]] : !torch.vtensor<[64,32,16,8,4],f32>
// CHECK:         }
func.func @aten.permute$identity_permutation(%arg0: !torch.vtensor<[64,32,16,8,4],f32>) -> !torch.vtensor<[64,32,16,8,4],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %int4 = torch.constant.int 4
  %0 = torch.prim.ListConstruct %int0, %int1, %int2, %int3, %int4 : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.permute %arg0, %0 : !torch.vtensor<[64,32,16,8,4],f32>, !torch.list<int> -> !torch.vtensor<[64,32,16,8,4],f32>
  return %1 : !torch.vtensor<[64,32,16,8,4],f32>
}

// -----

// CHECK-LABEL:   func.func @torch.aten.slice$end_int64_max_dynamic(
// CHECK-SAME:                  %[[ARG0:.*]]: !torch.vtensor<[4,?],f32>
// CHECK-DAG:       %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:       %[[T:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[4,?],f32> -> tensor<4x?xf32>
// CHECK:           %[[DIM:.*]] = tensor.dim %[[T]], %[[C1]] : tensor<4x?xf32>
// COM: No INT64_MAX sentinel is materialized: the end resolves to %[[DIM]], so
// COM: the slice extent is computed as (dim - start) directly off the queried
// COM: dim, with no min(INT64_MAX, dim) clamp in between.
// CHECK-NOT:       9223372036854775807
// CHECK:           arith.subi %[[DIM]], %{{.*}} : index
// CHECK:           %[[SLICE:.*]] = tensor.extract_slice %[[T]][0, %{{.*}}] [4, %{{.*}}] [1, 1] : tensor<4x?xf32> to tensor<4x?xf32>
// CHECK:           torch_c.from_builtin_tensor %[[SLICE]]
func.func @torch.aten.slice$end_int64_max_dynamic(%arg0: !torch.vtensor<[4,?],f32>) -> !torch.vtensor<[4,?],f32> {
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %intmax = torch.constant.int 9223372036854775807
  %0 = torch.aten.slice.Tensor %arg0, %int1, %int2, %intmax, %int1 : !torch.vtensor<[4,?],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4,?],f32>
  return %0 : !torch.vtensor<[4,?],f32>
}

// -----

// Same INT64_MAX end sentinel, but with step=2: the end still resolves to the
// dim (no sentinel constant), and the strided size is (dim - start) floor-div
// step.
// CHECK-LABEL:   func.func @torch.aten.slice$end_int64_max_dynamic_step2(
// CHECK-SAME:                  %[[ARG0:.*]]: !torch.vtensor<[4,?],f32>
// CHECK-DAG:       %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:       %[[T:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[4,?],f32> -> tensor<4x?xf32>
// CHECK:           %[[DIM:.*]] = tensor.dim %[[T]], %[[C1]] : tensor<4x?xf32>
// CHECK-NOT:       9223372036854775807
// CHECK:           %[[LEN:.*]] = arith.subi %[[DIM]], %{{.*}} : index
// CHECK:           arith.floordivsi %{{.*}}, %{{.*}} : index
// CHECK:           tensor.extract_slice %[[T]][0, %{{.*}}] [4, %{{.*}}] [1, 2] : tensor<4x?xf32> to tensor<4x?xf32>
func.func @torch.aten.slice$end_int64_max_dynamic_step2(%arg0: !torch.vtensor<[4,?],f32>) -> !torch.vtensor<[4,?],f32> {
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %intmax = torch.constant.int 9223372036854775807
  %0 = torch.aten.slice.Tensor %arg0, %int1, %int2, %intmax, %int2 : !torch.vtensor<[4,?],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4,?],f32>
  return %0 : !torch.vtensor<[4,?],f32>
}

// -----

// CHECK-LABEL:   func.func @torch.aten.slice.Tensor$negative_step(
// CHECK-SAME:                                                     %[[ARG0:.*]]: !torch.vtensor<[10],f32>) -> !torch.vtensor<[9],f32> {
// CHECK:           %[[VAL_1:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[10],f32> -> tensor<10xf32>
// CHECK:           %[[VAL_4:.*]] = linalg.generic
// CHECK:           %[[VAL_5:.*]] = tensor.extract_slice %[[VAL_4]][0] [9] [1] : tensor<10xf32> to tensor<9xf32>
// CHECK:           %[[VAL_6:.*]] = torch_c.from_builtin_tensor %[[VAL_5]] : tensor<9xf32> -> !torch.vtensor<[9],f32>
// CHECK:           return %[[VAL_6]] : !torch.vtensor<[9],f32>
// CHECK:         }
func.func @torch.aten.slice.Tensor$negative_step(%arg0: !torch.vtensor<[10],f32>) -> !torch.vtensor<[9],f32> {
  %int0 = torch.constant.int 0
  %int9 = torch.constant.int 9
  %int_neg1 = torch.constant.int -1
  %0 = torch.aten.slice.Tensor %arg0, %int0, %int9, %int0, %int_neg1 : !torch.vtensor<[10],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[9],f32>
  return %0 : !torch.vtensor<[9],f32>
}

// -----

// Verify that diag_embed with non-zero offset clamps the extract index
// to prevent out-of-bounds access on the input tensor.

// CHECK-LABEL:   func.func @torch.aten.diag_embed$positive_offset(
// CHECK:           %[[C2:.*]] = arith.constant 2 : index
// CHECK:           %[[CLAMPED:.*]] = arith.minui %{{.*}}, %[[C2]] : index
// CHECK:           %[[EXTRACTED:.*]] = tensor.extract %{{.*}}[%[[CLAMPED]]] : tensor<3xf32>
func.func @torch.aten.diag_embed$positive_offset(%arg0: !torch.vtensor<[3],f32>) -> !torch.vtensor<[4,4],f32> {
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %int_neg1 = torch.constant.int -1
  %0 = torch.aten.diag_embed %arg0, %int1, %int0, %int_neg1 : !torch.vtensor<[3],f32>, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4,4],f32>
  return %0 : !torch.vtensor<[4,4],f32>
}

// -----

// Dynamic sizes in one broadcast dim of the index tensors must match.
// CHECK-LABEL:   func.func @torch.aten.index.Tensor_hacked_twin$dynamic_indices(
// CHECK:           %[[DIM0:.*]] = tensor.dim %{{.*}}, %{{.*}} : tensor<?xi64>
// CHECK:           %[[DIM1:.*]] = tensor.dim %{{.*}}, %{{.*}} : tensor<?xi64>
// CHECK:           %[[EQ:.*]] = arith.cmpi eq, %[[DIM0]], %[[DIM1]] : index
// CHECK:           cf.assert %[[EQ]], "mismatched size for broadcast"
// CHECK:           %[[EMPTY:.*]] = tensor.empty(%[[DIM0]]) : tensor<?xf32>
// CHECK:           linalg.generic {{.*}} outs(%[[EMPTY]] : tensor<?xf32>)
func.func @torch.aten.index.Tensor_hacked_twin$dynamic_indices(%arg0: !torch.vtensor<[6,5],f32>, %arg1: !torch.vtensor<[?],si64>, %arg2: !torch.vtensor<[?],si64>) -> !torch.vtensor<[?],f32> {
  %0 = torch.prim.ListConstruct %arg1, %arg2 : (!torch.vtensor<[?],si64>, !torch.vtensor<[?],si64>) -> !torch.list<vtensor>
  %1 = torch.aten.index.Tensor_hacked_twin %arg0, %0 : !torch.vtensor<[6,5],f32>, !torch.list<vtensor> -> !torch.vtensor<[?],f32>
  return %1 : !torch.vtensor<[?],f32>
}

// -----

// A dynamic result dim takes its size from the static index sizes.
// CHECK-LABEL:   func.func @torch.aten.index.Tensor_hacked_twin$static_indices_dynamic_result(
// CHECK:           tensor.empty() : tensor<3xf32>
// CHECK:           linalg.generic
func.func @torch.aten.index.Tensor_hacked_twin$static_indices_dynamic_result(%arg0: !torch.vtensor<[6,5],f32>, %arg1: !torch.vtensor<[3],si64>, %arg2: !torch.vtensor<[3],si64>) -> !torch.vtensor<[?],f32> {
  %0 = torch.prim.ListConstruct %arg1, %arg2 : (!torch.vtensor<[3],si64>, !torch.vtensor<[3],si64>) -> !torch.list<vtensor>
  %1 = torch.aten.index.Tensor_hacked_twin %arg0, %0 : !torch.vtensor<[6,5],f32>, !torch.list<vtensor> -> !torch.vtensor<[?],f32>
  return %1 : !torch.vtensor<[?],f32>
}

// -----

// A static result dim is the broadcast size, and the dynamic index size must
// match it, e.g. the true count of an expanded bool mask.
// CHECK-LABEL:   func.func @torch.aten.index.Tensor_hacked_twin$static_result_dynamic_indices(
// CHECK-DAG:       %[[C3:.*]] = arith.constant 3 : index
// CHECK:           %[[DIM0:.*]] = tensor.dim %{{.*}}, %{{.*}} : tensor<?xi64>
// CHECK:           %[[EQ0:.*]] = arith.cmpi eq, %[[DIM0]], %[[C3]] : index
// CHECK:           cf.assert %[[EQ0]], "mismatched size for broadcast"
// CHECK:           %[[DIM1:.*]] = tensor.dim %{{.*}}, %{{.*}} : tensor<?xi64>
// CHECK:           %[[EQ1:.*]] = arith.cmpi eq, %[[DIM1]], %[[C3]] : index
// CHECK:           cf.assert %[[EQ1]], "mismatched size for broadcast"
// CHECK:           tensor.empty() : tensor<3xf32>
func.func @torch.aten.index.Tensor_hacked_twin$static_result_dynamic_indices(%arg0: !torch.vtensor<[6,5],f32>, %arg1: !torch.vtensor<[?],si64>, %arg2: !torch.vtensor<[?],si64>) -> !torch.vtensor<[3],f32> {
  %0 = torch.prim.ListConstruct %arg1, %arg2 : (!torch.vtensor<[?],si64>, !torch.vtensor<[?],si64>) -> !torch.list<vtensor>
  %1 = torch.aten.index.Tensor_hacked_twin %arg0, %0 : !torch.vtensor<[6,5],f32>, !torch.list<vtensor> -> !torch.vtensor<[3],f32>
  return %1 : !torch.vtensor<[3],f32>
}

// -----

// Strict symbolic shapes guarantee matching sizes, so no check is emitted.
// CHECK-LABEL:   func.func @torch.aten.index.Tensor_hacked_twin$strict_dynamic_indices(
// CHECK-NOT:       cf.assert
// CHECK:           %[[DIM0:.*]] = tensor.dim %{{.*}}, %{{.*}} : tensor<?xi64>
// CHECK-NOT:       cf.assert
// CHECK:           tensor.empty(%[[DIM0]]) : tensor<?xf32>
// CHECK-NOT:       cf.assert
// CHECK:           linalg.generic
func.func @torch.aten.index.Tensor_hacked_twin$strict_dynamic_indices(%arg0: !torch.vtensor<[6,5],f32>, %arg1: !torch.vtensor<[?],si64>, %arg2: !torch.vtensor<[?],si64>) -> !torch.vtensor<[?],f32> attributes {torch.assume_strict_symbolic_shapes} {
  %0 = torch.prim.ListConstruct %arg1, %arg2 : (!torch.vtensor<[?],si64>, !torch.vtensor<[?],si64>) -> !torch.list<vtensor>
  %1 = torch.aten.index.Tensor_hacked_twin %arg0, %0 : !torch.vtensor<[6,5],f32>, !torch.list<vtensor> -> !torch.vtensor<[?],f32>
  return %1 : !torch.vtensor<[?],f32>
}

// -----

// A bool index is rejected: masks are expanded into integer indices only when
// aten.index.Tensor is decomposed.
func.func @torch.aten.index.Tensor_hacked_twin$no_convert$bool_index(%arg0: !torch.vtensor<[6,5],f32>, %arg1: !torch.vtensor<[6],i1>) -> !torch.vtensor<[?,5],f32> {
  %0 = torch.prim.ListConstruct %arg1 : (!torch.vtensor<[6],i1>) -> !torch.list<vtensor>
  // expected-error @+1 {{failed to legalize operation 'torch.aten.index.Tensor_hacked_twin'}}
  %1 = torch.aten.index.Tensor_hacked_twin %arg0, %0 : !torch.vtensor<[6,5],f32>, !torch.list<vtensor> -> !torch.vtensor<[?,5],f32>
  return %1 : !torch.vtensor<[?,5],f32>
}

// -----

// An si32 index is sign-extended so that negative indices wrap.
// CHECK-LABEL:   func.func @torch.aten.index.Tensor_hacked_twin$si32_index(
// CHECK:           linalg.generic
// CHECK:           ^bb0(%[[IN:.*]]: i32, %{{.*}}: f32):
// CHECK:             %[[EXT:.*]] = arith.extsi %[[IN]] : i32 to i64
// CHECK:             arith.cmpi slt, %[[EXT]], %{{.*}} : i64
func.func @torch.aten.index.Tensor_hacked_twin$si32_index(%arg0: !torch.vtensor<[6,5],f32>, %arg1: !torch.vtensor<[3],si32>) -> !torch.vtensor<[3,5],f32> {
  %0 = torch.prim.ListConstruct %arg1 : (!torch.vtensor<[3],si32>) -> !torch.list<vtensor>
  %1 = torch.aten.index.Tensor_hacked_twin %arg0, %0 : !torch.vtensor<[6,5],f32>, !torch.list<vtensor> -> !torch.vtensor<[3,5],f32>
  return %1 : !torch.vtensor<[3,5],f32>
}

// -----

// Static index sizes 3 and 4 do not broadcast, which PyTorch rejects.
func.func @torch.aten.index.Tensor_hacked_twin$no_convert$mismatched_index_sizes(%arg0: !torch.vtensor<[6,5],f32>, %arg1: !torch.vtensor<[3],si64>, %arg2: !torch.vtensor<[4],si64>) -> !torch.vtensor<[?],f32> {
  %0 = torch.prim.ListConstruct %arg1, %arg2 : (!torch.vtensor<[3],si64>, !torch.vtensor<[4],si64>) -> !torch.list<vtensor>
  // expected-error @+1 {{failed to legalize operation 'torch.aten.index.Tensor_hacked_twin'}}
  %1 = torch.aten.index.Tensor_hacked_twin %arg0, %0 : !torch.vtensor<[6,5],f32>, !torch.list<vtensor> -> !torch.vtensor<[?],f32>
  return %1 : !torch.vtensor<[?],f32>
}

// -----

// More indices than input dims, which PyTorch rejects.
func.func @torch.aten.index.Tensor_hacked_twin$no_convert$too_many_indices(%arg0: !torch.vtensor<[6,5],f32>, %arg1: !torch.vtensor<[3],si64>) -> !torch.vtensor<[3],f32> {
  %0 = torch.prim.ListConstruct %arg1, %arg1, %arg1 : (!torch.vtensor<[3],si64>, !torch.vtensor<[3],si64>, !torch.vtensor<[3],si64>) -> !torch.list<vtensor>
  // expected-error @+1 {{failed to legalize operation 'torch.aten.index.Tensor_hacked_twin'}}
  %1 = torch.aten.index.Tensor_hacked_twin %arg0, %0 : !torch.vtensor<[6,5],f32>, !torch.list<vtensor> -> !torch.vtensor<[3],f32>
  return %1 : !torch.vtensor<[3],f32>
}

// -----

// A size of 1 broadcasts to 0, so an empty index next to a one-element index
// selects no element.
// CHECK-LABEL:   func.func @torch.aten.index.Tensor_hacked_twin$empty_index(
// CHECK:           %[[EMPTY:.*]] = tensor.empty() : tensor<0xf32>
// CHECK:           linalg.generic {{.*}} ins(%{{.*}}, %{{.*}} : tensor<0xi64>, tensor<1xi64>) outs(%[[EMPTY]] : tensor<0xf32>)
func.func @torch.aten.index.Tensor_hacked_twin$empty_index(%arg0: !torch.vtensor<[6,5],f32>, %arg1: !torch.vtensor<[0],si64>, %arg2: !torch.vtensor<[1],si64>) -> !torch.vtensor<[?],f32> {
  %0 = torch.prim.ListConstruct %arg1, %arg2 : (!torch.vtensor<[0],si64>, !torch.vtensor<[1],si64>) -> !torch.list<vtensor>
  %1 = torch.aten.index.Tensor_hacked_twin %arg0, %0 : !torch.vtensor<[6,5],f32>, !torch.list<vtensor> -> !torch.vtensor<[?],f32>
  return %1 : !torch.vtensor<[?],f32>
}
