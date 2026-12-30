// RUN: torch-mlir-opt -torch-decompose-complex-ops -split-input-file %s | FileCheck %s

// CHECK-LABEL:   func.func @rms_norm_zero_extent
// CHECK-SAME:      (%[[ARG0:.*]]: !torch.vtensor<[0,1],f32>, {{.*}})
// CHECK-NOT:       torch.aten.square
// CHECK-NOT:       torch.aten.pow.Tensor_Scalar
// CHECK-NOT:       torch.aten.mul.Tensor
// CHECK:           return %[[ARG0]]
func.func @rms_norm_zero_extent(%arg0: !torch.vtensor<[0,1],f32>, %arg1: !torch.vtensor<[1],f32>) -> !torch.vtensor<[0,1],f32> {
  %int1 = torch.constant.int 1
  %shape = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %none = torch.constant.none
  %0 = torch.aten.rms_norm %arg0, %shape, %arg1, %none : !torch.vtensor<[0,1],f32>, !torch.list<int>, !torch.vtensor<[1],f32>, !torch.none -> !torch.vtensor<[0,1],f32>
  return %0 : !torch.vtensor<[0,1],f32>
}

// -----

// CHECK-LABEL:   func.func @rms_norm_zero_extent_bad_normalized_shape
// CHECK:           %[[RMS:.*]] = torch.aten.rms_norm
// CHECK:           return %[[RMS]]
func.func @rms_norm_zero_extent_bad_normalized_shape(%arg0: !torch.vtensor<[0,2],f32>, %arg1: !torch.vtensor<[1],f32>) -> !torch.vtensor<[0,2],f32> {
  %int1 = torch.constant.int 1
  %shape = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %none = torch.constant.none
  %0 = torch.aten.rms_norm %arg0, %shape, %arg1, %none : !torch.vtensor<[0,2],f32>, !torch.list<int>, !torch.vtensor<[1],f32>, !torch.none -> !torch.vtensor<[0,2],f32>
  return %0 : !torch.vtensor<[0,2],f32>
}

// -----

// CHECK-LABEL:   func.func @rms_norm_zero_extent_unknown_weight_shape
// CHECK-SAME:      (%[[ARG0:.*]]: !torch.vtensor<[0,1],f32>, {{.*}})
// CHECK-NOT:       torch.aten.rms_norm
// CHECK:           return %[[ARG0]]
func.func @rms_norm_zero_extent_unknown_weight_shape(%arg0: !torch.vtensor<[0,1],f32>, %arg1: !torch.vtensor<*,f32>) -> !torch.vtensor<[0,1],f32> {
  %int1 = torch.constant.int 1
  %shape = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %none = torch.constant.none
  %0 = torch.aten.rms_norm %arg0, %shape, %arg1, %none : !torch.vtensor<[0,1],f32>, !torch.list<int>, !torch.vtensor<*,f32>, !torch.none -> !torch.vtensor<[0,1],f32>
  return %0 : !torch.vtensor<[0,1],f32>
}

// -----

// CHECK-LABEL:   func.func @rms_norm_zero_extent_unsupported_dtype
// CHECK:           %[[RMS:.*]] = torch.aten.rms_norm
// CHECK:           return %[[RMS]]
func.func @rms_norm_zero_extent_unsupported_dtype(%arg0: !torch.vtensor<[0,1],si64>, %arg1: !torch.vtensor<[1],si64>) -> !torch.vtensor<[0,1],si64> {
  %int1 = torch.constant.int 1
  %shape = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %none = torch.constant.none
  %0 = torch.aten.rms_norm %arg0, %shape, %arg1, %none : !torch.vtensor<[0,1],si64>, !torch.list<int>, !torch.vtensor<[1],si64>, !torch.none -> !torch.vtensor<[0,1],si64>
  return %0 : !torch.vtensor<[0,1],si64>
}

// -----

// CHECK-LABEL: func.func @gather_scalar_f32(
// CHECK-SAME: %[[INPUT:.*]]: !torch.vtensor<[],f32>, %[[INDEX:.*]]: !torch.vtensor<[],si64>)
// CHECK-DAG: %[[ZERO:.*]] = torch.constant.int 0{{$}}
// CHECK-DAG: %[[FALSE:.*]] = torch.constant.bool false
// CHECK-DAG: %[[INPUT_1D:.*]] = torch.aten.unsqueeze %[[INPUT]], %[[ZERO]] : !torch.vtensor<[],f32>, !torch.int -> !torch.vtensor<[1],f32>
// CHECK-DAG: %[[INDEX_1D:.*]] = torch.aten.unsqueeze %[[INDEX]], %[[ZERO]] : !torch.vtensor<[],si64>, !torch.int -> !torch.vtensor<[1],si64>
// CHECK: %[[GATHER:.*]] = torch.aten.gather %[[INPUT_1D]], %[[ZERO]], %[[INDEX_1D]], %[[FALSE]] : !torch.vtensor<[1],f32>, !torch.int, !torch.vtensor<[1],si64>, !torch.bool -> !torch.vtensor<[1],f32>
// CHECK: %[[RESULT:.*]] = torch.aten.squeeze.dim %[[GATHER]], %[[ZERO]] : !torch.vtensor<[1],f32>, !torch.int -> !torch.vtensor<[],f32>
// CHECK: return %[[RESULT]] : !torch.vtensor<[],f32>
func.func @gather_scalar_f32(%input: !torch.vtensor<[],f32>, %index: !torch.vtensor<[],si64>) -> !torch.vtensor<[],f32> {
  %zero = torch.constant.int 0
  %false = torch.constant.bool false
  %result = torch.aten.gather %input, %zero, %index, %false : !torch.vtensor<[],f32>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f32>
  return %result : !torch.vtensor<[],f32>
}

// -----

// CHECK-LABEL: func.func @gather_scalar_negative_dim_f16(
// CHECK-SAME: %[[INPUT:.*]]: !torch.vtensor<[],f16>, %[[INDEX:.*]]: !torch.vtensor<[],si64>)
// CHECK-DAG: %[[ZERO:.*]] = torch.constant.int 0{{$}}
// CHECK-DAG: %[[FALSE:.*]] = torch.constant.bool false
// CHECK-DAG: %[[INPUT_1D:.*]] = torch.aten.unsqueeze %[[INPUT]], %[[ZERO]] : !torch.vtensor<[],f16>, !torch.int -> !torch.vtensor<[1],f16>
// CHECK-DAG: %[[INDEX_1D:.*]] = torch.aten.unsqueeze %[[INDEX]], %[[ZERO]] : !torch.vtensor<[],si64>, !torch.int -> !torch.vtensor<[1],si64>
// CHECK: %[[GATHER:.*]] = torch.aten.gather %[[INPUT_1D]], %[[ZERO]], %[[INDEX_1D]], %[[FALSE]] : !torch.vtensor<[1],f16>, !torch.int, !torch.vtensor<[1],si64>, !torch.bool -> !torch.vtensor<[1],f16>
// CHECK: %[[RESULT:.*]] = torch.aten.squeeze.dim %[[GATHER]], %[[ZERO]] : !torch.vtensor<[1],f16>, !torch.int -> !torch.vtensor<[],f16>
// CHECK: return %[[RESULT]] : !torch.vtensor<[],f16>
func.func @gather_scalar_negative_dim_f16(%input: !torch.vtensor<[],f16>, %index: !torch.vtensor<[],si64>) -> !torch.vtensor<[],f16> {
  %minus_one = torch.constant.int -1
  %false = torch.constant.bool false
  %result = torch.aten.gather %input, %minus_one, %index, %false : !torch.vtensor<[],f16>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f16>
  return %result : !torch.vtensor<[],f16>
}

// -----

// CHECK-LABEL: func.func @gather_scalar_bf16(
// CHECK-SAME: %[[INPUT:.*]]: !torch.vtensor<[],bf16>, %[[INDEX:.*]]: !torch.vtensor<[],si64>)
// CHECK-DAG: %[[ZERO:.*]] = torch.constant.int 0{{$}}
// CHECK-DAG: %[[FALSE:.*]] = torch.constant.bool false
// CHECK-DAG: %[[INPUT_1D:.*]] = torch.aten.unsqueeze %[[INPUT]], %[[ZERO]] : !torch.vtensor<[],bf16>, !torch.int -> !torch.vtensor<[1],bf16>
// CHECK-DAG: %[[INDEX_1D:.*]] = torch.aten.unsqueeze %[[INDEX]], %[[ZERO]] : !torch.vtensor<[],si64>, !torch.int -> !torch.vtensor<[1],si64>
// CHECK: %[[GATHER:.*]] = torch.aten.gather %[[INPUT_1D]], %[[ZERO]], %[[INDEX_1D]], %[[FALSE]] : !torch.vtensor<[1],bf16>, !torch.int, !torch.vtensor<[1],si64>, !torch.bool -> !torch.vtensor<[1],bf16>
// CHECK: %[[RESULT:.*]] = torch.aten.squeeze.dim %[[GATHER]], %[[ZERO]] : !torch.vtensor<[1],bf16>, !torch.int -> !torch.vtensor<[],bf16>
// CHECK: return %[[RESULT]] : !torch.vtensor<[],bf16>
func.func @gather_scalar_bf16(%input: !torch.vtensor<[],bf16>, %index: !torch.vtensor<[],si64>) -> !torch.vtensor<[],bf16> {
  %zero = torch.constant.int 0
  %false = torch.constant.bool false
  %result = torch.aten.gather %input, %zero, %index, %false : !torch.vtensor<[],bf16>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],bf16>
  return %result : !torch.vtensor<[],bf16>
}

// -----

// CHECK-LABEL: func.func @gather_scalar_invalid_or_unknown_dim(
// CHECK-SAME: %[[INPUT:.*]]: !torch.vtensor<[],f32>, %[[INDEX:.*]]: !torch.vtensor<[],si64>, %[[DIM:.*]]: !torch.int)
// CHECK-DAG: %[[ONE:.*]] = torch.constant.int 1{{$}}
// CHECK-DAG: %[[MINUS_TWO:.*]] = torch.constant.int -2{{$}}
// CHECK-DAG: %[[FALSE:.*]] = torch.constant.bool false
// CHECK: %[[POSITIVE:.*]] = torch.aten.gather %[[INPUT]], %[[ONE]], %[[INDEX]], %[[FALSE]] : !torch.vtensor<[],f32>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f32>
// CHECK: %[[NEGATIVE:.*]] = torch.aten.gather %[[INPUT]], %[[MINUS_TWO]], %[[INDEX]], %[[FALSE]] : !torch.vtensor<[],f32>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f32>
// CHECK: %[[UNKNOWN:.*]] = torch.aten.gather %[[INPUT]], %[[DIM]], %[[INDEX]], %[[FALSE]] : !torch.vtensor<[],f32>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f32>
// CHECK: return %[[POSITIVE]], %[[NEGATIVE]], %[[UNKNOWN]] : !torch.vtensor<[],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[],f32>
func.func @gather_scalar_invalid_or_unknown_dim(%input: !torch.vtensor<[],f32>, %index: !torch.vtensor<[],si64>, %dim: !torch.int) -> (!torch.vtensor<[],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[],f32>) {
  %one = torch.constant.int 1
  %minus_two = torch.constant.int -2
  %false = torch.constant.bool false
  %0 = torch.aten.gather %input, %one, %index, %false : !torch.vtensor<[],f32>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f32>
  %1 = torch.aten.gather %input, %minus_two, %index, %false : !torch.vtensor<[],f32>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f32>
  %2 = torch.aten.gather %input, %dim, %index, %false : !torch.vtensor<[],f32>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f32>
  return %0, %1, %2 : !torch.vtensor<[],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[],f32>
}

// -----

// CHECK-LABEL: func.func @gather_nonscalar_operands(
// CHECK-SAME: %[[SCALAR:.*]]: !torch.vtensor<[],f32>, %[[VECTOR:.*]]: !torch.vtensor<[3],f32>, %[[SCALAR_INDEX:.*]]: !torch.vtensor<[],si64>, %[[VECTOR_INDEX:.*]]: !torch.vtensor<[1],si64>)
// CHECK-DAG: %[[ZERO:.*]] = torch.constant.int 0{{$}}
// CHECK-DAG: %[[FALSE:.*]] = torch.constant.bool false
// CHECK: %[[SCALAR_INPUT:.*]] = torch.aten.gather %[[SCALAR]], %[[ZERO]], %[[VECTOR_INDEX]], %[[FALSE]] : !torch.vtensor<[],f32>, !torch.int, !torch.vtensor<[1],si64>, !torch.bool -> !torch.vtensor<[1],f32>
// CHECK: %[[SCALAR_INDEX_RESULT:.*]] = torch.aten.gather %[[VECTOR]], %[[ZERO]], %[[SCALAR_INDEX]], %[[FALSE]] : !torch.vtensor<[3],f32>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f32>
// CHECK: %[[VECTOR_RESULT:.*]] = torch.aten.gather %[[VECTOR]], %[[ZERO]], %[[VECTOR_INDEX]], %[[FALSE]] : !torch.vtensor<[3],f32>, !torch.int, !torch.vtensor<[1],si64>, !torch.bool -> !torch.vtensor<[1],f32>
// CHECK: return %[[SCALAR_INPUT]], %[[SCALAR_INDEX_RESULT]], %[[VECTOR_RESULT]] : !torch.vtensor<[1],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[1],f32>
func.func @gather_nonscalar_operands(%scalar: !torch.vtensor<[],f32>, %vector: !torch.vtensor<[3],f32>, %scalar_index: !torch.vtensor<[],si64>, %vector_index: !torch.vtensor<[1],si64>) -> (!torch.vtensor<[1],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[1],f32>) {
  %zero = torch.constant.int 0
  %false = torch.constant.bool false
  %0 = torch.aten.gather %scalar, %zero, %vector_index, %false : !torch.vtensor<[],f32>, !torch.int, !torch.vtensor<[1],si64>, !torch.bool -> !torch.vtensor<[1],f32>
  %1 = torch.aten.gather %vector, %zero, %scalar_index, %false : !torch.vtensor<[3],f32>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f32>
  %2 = torch.aten.gather %vector, %zero, %vector_index, %false : !torch.vtensor<[3],f32>, !torch.int, !torch.vtensor<[1],si64>, !torch.bool -> !torch.vtensor<[1],f32>
  return %0, %1, %2 : !torch.vtensor<[1],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[1],f32>
}

// -----

// CHECK-LABEL: func.func @gather_unknown_rank(
// CHECK-SAME: %[[INPUT:.*]]: !torch.vtensor<*,f32>, %[[INDEX:.*]]: !torch.vtensor<[],si64>)
// CHECK-DAG: %[[ZERO:.*]] = torch.constant.int 0{{$}}
// CHECK-DAG: %[[FALSE:.*]] = torch.constant.bool false
// CHECK: %[[RESULT:.*]] = torch.aten.gather %[[INPUT]], %[[ZERO]], %[[INDEX]], %[[FALSE]] : !torch.vtensor<*,f32>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f32>
// CHECK: return %[[RESULT]] : !torch.vtensor<[],f32>
func.func @gather_unknown_rank(%input: !torch.vtensor<*,f32>, %index: !torch.vtensor<[],si64>) -> !torch.vtensor<[],f32> {
  %zero = torch.constant.int 0
  %false = torch.constant.bool false
  %result = torch.aten.gather %input, %zero, %index, %false : !torch.vtensor<*,f32>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f32>
  return %result : !torch.vtensor<[],f32>
}

// -----

// CHECK-LABEL: func.func @gather_scalar_mismatched_result_type(
// CHECK-SAME: %[[INPUT:.*]]: !torch.vtensor<[],f32>, %[[INDEX:.*]]: !torch.vtensor<[],si64>)
// CHECK-DAG: %[[ZERO:.*]] = torch.constant.int 0{{$}}
// CHECK-DAG: %[[FALSE:.*]] = torch.constant.bool false
// CHECK: %[[RESULT:.*]] = torch.aten.gather %[[INPUT]], %[[ZERO]], %[[INDEX]], %[[FALSE]] : !torch.vtensor<[],f32>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f16>
// CHECK: return %[[RESULT]] : !torch.vtensor<[],f16>
func.func @gather_scalar_mismatched_result_type(%input: !torch.vtensor<[],f32>, %index: !torch.vtensor<[],si64>) -> !torch.vtensor<[],f16> {
  %zero = torch.constant.int 0
  %false = torch.constant.bool false
  %result = torch.aten.gather %input, %zero, %index, %false : !torch.vtensor<[],f32>, !torch.int, !torch.vtensor<[],si64>, !torch.bool -> !torch.vtensor<[],f16>
  return %result : !torch.vtensor<[],f16>
}

// -----

// CHECK-LABEL: func.func @repeat_interleave_tensor
// CHECK:         %[[REPEATS:.*]] = torch.aten.to.dtype %arg0{{.*}} -> !torch.vtensor<[2],si64>
// CHECK:         %[[CUMSUM:.*]] = torch.aten.cumsum %[[REPEATS]]
// CHECK:         %[[POSITIONS:.*]] = torch.aten.arange.start_step
// CHECK:         %[[CUMSUM_COLUMN:.*]] = torch.aten.unsqueeze %[[CUMSUM]]
// CHECK:         %[[POSITIONS_ROW:.*]] = torch.aten.unsqueeze %[[POSITIONS]]
// CHECK:         %[[COMPARISON:.*]] = torch.aten.ge.Tensor %[[POSITIONS_ROW]], %[[CUMSUM_COLUMN]]
// CHECK:         %[[COMPARISON_I64:.*]] = torch.aten.to.dtype %[[COMPARISON]]{{.*}} -> !torch.vtensor<[2,200],si64>
// CHECK:         %[[RESULT_I64:.*]] = torch.aten.sum.dim_IntList %[[COMPARISON_I64]]{{.*}} -> !torch.vtensor<[200],si64>
// CHECK:         %[[RESULT:.*]] = torch.aten.to.dtype %[[RESULT_I64]]{{.*}} -> !torch.vtensor<[200],si32>
// CHECK:         return %[[RESULT]]
func.func @repeat_interleave_tensor(%arg0: !torch.vtensor<[2],si32>) -> !torch.vtensor<[200],si32> {
  %int200 = torch.constant.int 200
  %0 = torch.aten.repeat_interleave.Tensor %arg0, %int200 : !torch.vtensor<[2],si32>, !torch.int -> !torch.vtensor<[200],si32>
  return %0 : !torch.vtensor<[200],si32>
}

// -----

// CHECK-LABEL: func.func @repeat_interleave_tensor_int64
// CHECK:         %[[RESULT:.*]] = torch.aten.sum.dim_IntList
// CHECK-NOT:     torch.aten.to.dtype %[[RESULT]]
// CHECK:         return %[[RESULT]] : !torch.vtensor<[6],si64>
func.func @repeat_interleave_tensor_int64(%arg0: !torch.vtensor<[4],si64>) -> !torch.vtensor<[6],si64> {
  %int6 = torch.constant.int 6
  %0 = torch.aten.repeat_interleave.Tensor %arg0, %int6 : !torch.vtensor<[4],si64>, !torch.int -> !torch.vtensor<[6],si64>
  return %0 : !torch.vtensor<[6],si64>
}

// -----

// CHECK-LABEL: func.func @repeat_interleave_tensor_unsupported_dtype
// CHECK-SAME: (%[[ARG0:.*]]: !torch.vtensor<[2],si8>) -> !torch.vtensor<[200],si8>
// CHECK: %[[OUTPUT_SIZE:.*]] = torch.constant.int 200
// CHECK: %[[RESULT:.*]] = torch.aten.repeat_interleave.Tensor %[[ARG0]], %[[OUTPUT_SIZE]] : !torch.vtensor<[2],si8>, !torch.int -> !torch.vtensor<[200],si8>
// CHECK: return %[[RESULT]] : !torch.vtensor<[200],si8>
func.func @repeat_interleave_tensor_unsupported_dtype(%arg0: !torch.vtensor<[2],si8>) -> !torch.vtensor<[200],si8> {
  %int200 = torch.constant.int 200
  %0 = torch.aten.repeat_interleave.Tensor %arg0, %int200 : !torch.vtensor<[2],si8>, !torch.int -> !torch.vtensor<[200],si8>
  return %0 : !torch.vtensor<[200],si8>
}

// -----

// CHECK-LABEL: func.func @repeat_interleave_tensor_nonconstant_output_size
// CHECK-SAME: (%[[ARG0:.*]]: !torch.vtensor<[4],si32>, %[[OUTPUT_SIZE:.*]]: !torch.int) -> !torch.vtensor<[6],si32>
// CHECK: %[[RESULT:.*]] = torch.aten.repeat_interleave.Tensor %[[ARG0]], %[[OUTPUT_SIZE]] : !torch.vtensor<[4],si32>, !torch.int -> !torch.vtensor<[6],si32>
// CHECK: return %[[RESULT]] : !torch.vtensor<[6],si32>
func.func @repeat_interleave_tensor_nonconstant_output_size(%arg0: !torch.vtensor<[4],si32>, %arg1: !torch.int) -> !torch.vtensor<[6],si32> {
  %0 = torch.aten.repeat_interleave.Tensor %arg0, %arg1 : !torch.vtensor<[4],si32>, !torch.int -> !torch.vtensor<[6],si32>
  return %0 : !torch.vtensor<[6],si32>
}

// -----

// CHECK-LABEL: func.func @repeat_interleave_tensor_none_output_size
// CHECK-SAME: (%[[ARG0:.*]]: !torch.vtensor<[4],si32>) -> !torch.vtensor<[6],si32>
// CHECK: %[[NONE:.*]] = torch.constant.none
// CHECK: %[[RESULT:.*]] = torch.aten.repeat_interleave.Tensor %[[ARG0]], %[[NONE]] : !torch.vtensor<[4],si32>, !torch.none -> !torch.vtensor<[6],si32>
// CHECK: return %[[RESULT]] : !torch.vtensor<[6],si32>
func.func @repeat_interleave_tensor_none_output_size(%arg0: !torch.vtensor<[4],si32>) -> !torch.vtensor<[6],si32> {
  %none = torch.constant.none
  %0 = torch.aten.repeat_interleave.Tensor %arg0, %none : !torch.vtensor<[4],si32>, !torch.none -> !torch.vtensor<[6],si32>
  return %0 : !torch.vtensor<[6],si32>
}

// -----

// CHECK-LABEL: func.func @repeat_interleave_tensor_oversized_intermediate
// CHECK-SAME: (%[[ARG0:.*]]: !torch.vtensor<[1025],si32>) -> !torch.vtensor<[1024],si32>
// CHECK: %[[OUTPUT_SIZE:.*]] = torch.constant.int 1024
// CHECK: %[[RESULT:.*]] = torch.aten.repeat_interleave.Tensor %[[ARG0]], %[[OUTPUT_SIZE]] : !torch.vtensor<[1025],si32>, !torch.int -> !torch.vtensor<[1024],si32>
// CHECK: return %[[RESULT]] : !torch.vtensor<[1024],si32>
func.func @repeat_interleave_tensor_oversized_intermediate(%arg0: !torch.vtensor<[1025],si32>) -> !torch.vtensor<[1024],si32> {
  %int1024 = torch.constant.int 1024
  %0 = torch.aten.repeat_interleave.Tensor %arg0, %int1024 : !torch.vtensor<[1025],si32>, !torch.int -> !torch.vtensor<[1024],si32>
  return %0 : !torch.vtensor<[1024],si32>
}

// -----

// Regression test: any dynamic input dimension must make the flattened
// intermediate shape dynamic.
// CHECK-LABEL: func.func @nonzero_dynamic_flattened_shape
// CHECK:         %[[FLATTEN:.*]] = torch.aten.view %arg0
// CHECK-SAME:      -> !torch.vtensor<[?],i1>
// CHECK:         %[[DIM1:.*]] = torch.aten.size.int %arg0
// CHECK:         %[[DIM2:.*]] = torch.aten.size.int %arg0
// CHECK:         %[[SHAPE_LIST:.*]] = torch.prim.ListConstruct %{{.*}}, %[[DIM1]], %[[DIM2]], %{{.*}}
// CHECK:         %[[SHAPE:.*]] = torch.aten.tensor %[[SHAPE_LIST]]
// CHECK:         %[[DIVIDED:.*]] = torch.aten.div.Tensor_mode
// CHECK:         %[[RESULT:.*]] = torch.aten.remainder.Tensor %[[DIVIDED]], %[[SHAPE]]
// CHECK:         return %[[RESULT]]
func.func @nonzero_dynamic_flattened_shape(%arg0: !torch.vtensor<[2,?,?,4],i1>) -> !torch.vtensor<[?,4],si64> {
  %0 = torch.aten.nonzero %arg0 : !torch.vtensor<[2,?,?,4],i1> -> !torch.vtensor<[?,4],si64>
  return %0 : !torch.vtensor<[?,4],si64>
}

// -----

// CHECK-LABEL:   func.func @matmul_no_decompose
// CHECK:           torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[?,?,?,?,?],f32>, !torch.vtensor<[?,?,?],f32> -> !torch.tensor
func.func @matmul_no_decompose(%arg0: !torch.vtensor<[?,?,?,?,?],f32>, %arg1: !torch.vtensor<[?,?,?],f32>) -> !torch.tensor {
  %0 = torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[?,?,?,?,?],f32>, !torch.vtensor<[?,?,?],f32> -> !torch.tensor
  return %0 : !torch.tensor
}


// -----

// CHECK-LABEL:   func.func @matmul_decompose_2d
// CHECK:           torch.aten.mm %arg0, %arg1 : !torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],f32> -> !torch.tensor
func.func @matmul_decompose_2d(%arg0: !torch.vtensor<[?,?],f32>, %arg1: !torch.vtensor<[?,?],f32>) -> !torch.tensor {
  %0 = torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],f32> -> !torch.tensor
  return %0 : !torch.tensor
}

// -----
// CHECK-LABEL:   func.func @matmul_no_decompose_3d_dynamic(
// CHECK:           torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[?,?,?],f32>, !torch.vtensor<[?,?,?],f32> -> !torch.tensor
func.func @matmul_no_decompose_3d_dynamic(%arg0: !torch.vtensor<[?,?,?],f32>, %arg1: !torch.vtensor<[?,?,?],f32>) -> !torch.tensor {
  %0 = torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[?,?,?],f32>, !torch.vtensor<[?,?,?],f32> -> !torch.tensor
  return %0 : !torch.tensor
}

// -----
// CHECK-LABEL:   func.func @matmul_decompose_3d_static(
// CHECK:           torch.aten.bmm %arg0, %arg1 : !torch.vtensor<[4,?,?],f32>, !torch.vtensor<[4,?,?],f32> -> !torch.tensor
func.func @matmul_decompose_3d_static(%arg0: !torch.vtensor<[4,?,?],f32>, %arg1: !torch.vtensor<[4,?,?],f32>) -> !torch.tensor {
  %0 = torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[4,?,?],f32>, !torch.vtensor<[4,?,?],f32> -> !torch.tensor
  return %0 : !torch.tensor
}

// -----
// CHECK-LABEL:   func.func @matmul_no_decompose_3d_broadcast(
// CHECK:           torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[4,?,?],f32>, !torch.vtensor<[1,?,?],f32> -> !torch.tensor
func.func @matmul_no_decompose_3d_broadcast(%arg0: !torch.vtensor<[4,?,?],f32>, %arg1: !torch.vtensor<[1,?,?],f32>) -> !torch.tensor {
  %0 = torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[4,?,?],f32>, !torch.vtensor<[1,?,?],f32> -> !torch.tensor
  return %0 : !torch.tensor
}

// -----
// CHECK-LABEL: func.func @max_dim_scalar(
// CHECK-SAME: %[[INPUT:[^:]+]]: !torch.vtensor<[],f32>
// CHECK-NEXT: %[[ZERO:.*]] = torch.vtensor.literal(dense<0> : tensor<si64>) : !torch.vtensor<[],si64>
// CHECK-NEXT: return %[[INPUT]], %[[ZERO]] : !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
func.func @max_dim_scalar(%arg0: !torch.vtensor<[],f32>) -> (!torch.vtensor<[],f32>, !torch.vtensor<[],si64>) {
  %dim = torch.constant.int 0
  %keepdim = torch.constant.bool false
  %values, %indices = torch.aten.max.dim %arg0, %dim, %keepdim : !torch.vtensor<[],f32>, !torch.int, !torch.bool -> !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
  return %values, %indices : !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
}

// -----

// CHECK-LABEL: func.func @max_dim_scalar_negative_dim(
// CHECK-SAME: %[[INPUT:[^:]+]]: !torch.vtensor<[],f32>
// CHECK-NEXT: %[[ZERO:.*]] = torch.vtensor.literal(dense<0> : tensor<si64>) : !torch.vtensor<[],si64>
// CHECK-NEXT: return %[[INPUT]], %[[ZERO]] : !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
func.func @max_dim_scalar_negative_dim(%arg0: !torch.vtensor<[],f32>) -> (!torch.vtensor<[],f32>, !torch.vtensor<[],si64>) {
  %dim = torch.constant.int -1
  %keepdim = torch.constant.bool false
  %values, %indices = torch.aten.max.dim %arg0, %dim, %keepdim : !torch.vtensor<[],f32>, !torch.int, !torch.bool -> !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
  return %values, %indices : !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
}

// -----

// CHECK-LABEL: func.func @max_dim_scalar_f16_keepdim(
// CHECK-SAME: %[[INPUT:[^:]+]]: !torch.vtensor<[],f16>
// CHECK-NEXT: %[[ZERO:.*]] = torch.vtensor.literal(dense<0> : tensor<si64>) : !torch.vtensor<[],si64>
// CHECK-NEXT: return %[[INPUT]], %[[ZERO]] : !torch.vtensor<[],f16>, !torch.vtensor<[],si64>
func.func @max_dim_scalar_f16_keepdim(%arg0: !torch.vtensor<[],f16>) -> (!torch.vtensor<[],f16>, !torch.vtensor<[],si64>) {
  %dim = torch.constant.int -1
  %keepdim = torch.constant.bool true
  %values, %indices = torch.aten.max.dim %arg0, %dim, %keepdim : !torch.vtensor<[],f16>, !torch.int, !torch.bool -> !torch.vtensor<[],f16>, !torch.vtensor<[],si64>
  return %values, %indices : !torch.vtensor<[],f16>, !torch.vtensor<[],si64>
}

// -----

// CHECK-LABEL: func.func @max_dim_scalar_bf16_keepdim(
// CHECK-SAME: %[[INPUT:[^:]+]]: !torch.vtensor<[],bf16>
// CHECK-NEXT: %[[ZERO:.*]] = torch.vtensor.literal(dense<0> : tensor<si64>) : !torch.vtensor<[],si64>
// CHECK-NEXT: return %[[INPUT]], %[[ZERO]] : !torch.vtensor<[],bf16>, !torch.vtensor<[],si64>
func.func @max_dim_scalar_bf16_keepdim(%arg0: !torch.vtensor<[],bf16>) -> (!torch.vtensor<[],bf16>, !torch.vtensor<[],si64>) {
  %dim = torch.constant.int 0
  %keepdim = torch.constant.bool true
  %values, %indices = torch.aten.max.dim %arg0, %dim, %keepdim : !torch.vtensor<[],bf16>, !torch.int, !torch.bool -> !torch.vtensor<[],bf16>, !torch.vtensor<[],si64>
  return %values, %indices : !torch.vtensor<[],bf16>, !torch.vtensor<[],si64>
}

// -----

// CHECK-LABEL: func.func @max_dim_scalar_invalid_dim(
// CHECK-SAME: %[[INPUT:[^:]+]]: !torch.vtensor<[],f32>
// CHECK-DAG: %[[DIM:.*]] = torch.constant.int 1{{$}}
// CHECK-DAG: %[[KEEPDIM:.*]] = torch.constant.bool false{{$}}
// CHECK: %[[VALUES:.*]], %[[INDICES:.*]] = torch.aten.max.dim %[[INPUT]], %[[DIM]], %[[KEEPDIM]] : !torch.vtensor<[],f32>, !torch.int, !torch.bool -> !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
// CHECK-NEXT: return %[[VALUES]], %[[INDICES]] : !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
func.func @max_dim_scalar_invalid_dim(%arg0: !torch.vtensor<[],f32>) -> (!torch.vtensor<[],f32>, !torch.vtensor<[],si64>) {
  %dim = torch.constant.int 1
  %keepdim = torch.constant.bool false
  %values, %indices = torch.aten.max.dim %arg0, %dim, %keepdim : !torch.vtensor<[],f32>, !torch.int, !torch.bool -> !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
  return %values, %indices : !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
}

// -----

// CHECK-LABEL: func.func @max_dim_scalar_dynamic_dim(
// CHECK-SAME: %[[INPUT:[^:]+]]: !torch.vtensor<[],f32>, %[[DIM:[^:]+]]: !torch.int
// CHECK: %[[KEEPDIM:.*]] = torch.constant.bool false{{$}}
// CHECK: %[[VALUES:.*]], %[[INDICES:.*]] = torch.aten.max.dim %[[INPUT]], %[[DIM]], %[[KEEPDIM]] : !torch.vtensor<[],f32>, !torch.int, !torch.bool -> !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
// CHECK-NEXT: return %[[VALUES]], %[[INDICES]] : !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
func.func @max_dim_scalar_dynamic_dim(%arg0: !torch.vtensor<[],f32>, %arg1: !torch.int) -> (!torch.vtensor<[],f32>, !torch.vtensor<[],si64>) {
  %keepdim = torch.constant.bool false
  %values, %indices = torch.aten.max.dim %arg0, %arg1, %keepdim : !torch.vtensor<[],f32>, !torch.int, !torch.bool -> !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
  return %values, %indices : !torch.vtensor<[],f32>, !torch.vtensor<[],si64>
}

// -----

// CHECK-LABEL: func.func @max_dim_scalar_complex(
// CHECK-SAME: %[[INPUT:[^:]+]]: !torch.vtensor<[],complex<f32>>
// CHECK-DAG: %[[DIM:.*]] = torch.constant.int 0{{$}}
// CHECK-DAG: %[[KEEPDIM:.*]] = torch.constant.bool false{{$}}
// CHECK: %[[VALUES:.*]], %[[INDICES:.*]] = torch.aten.max.dim %[[INPUT]], %[[DIM]], %[[KEEPDIM]] : !torch.vtensor<[],complex<f32>>, !torch.int, !torch.bool -> !torch.vtensor<[],complex<f32>>, !torch.vtensor<[],si64>
// CHECK-NEXT: return %[[VALUES]], %[[INDICES]] : !torch.vtensor<[],complex<f32>>, !torch.vtensor<[],si64>
func.func @max_dim_scalar_complex(%arg0: !torch.vtensor<[],complex<f32>>) -> (!torch.vtensor<[],complex<f32>>, !torch.vtensor<[],si64>) {
  %dim = torch.constant.int 0
  %keepdim = torch.constant.bool false
  %values, %indices = torch.aten.max.dim %arg0, %dim, %keepdim : !torch.vtensor<[],complex<f32>>, !torch.int, !torch.bool -> !torch.vtensor<[],complex<f32>>, !torch.vtensor<[],si64>
  return %values, %indices : !torch.vtensor<[],complex<f32>>, !torch.vtensor<[],si64>
}

// -----

// CHECK-LABEL: func.func @argmax_rank_1
// CHECK:         %[[I0:.*]] = torch.constant.int 0
// CHECK:         %[[FALSE:.*]] = torch.constant.bool false
// CHECK:         %[[VALUES:.*]], %[[INDICES:.*]] = torch.aten.max.dim %arg0, %[[I0]], %[[FALSE]] : !torch.vtensor<[20],si32>, !torch.int, !torch.bool -> !torch.vtensor<[],si32>, !torch.vtensor<[],si64>
// CHECK:         return %[[INDICES]] : !torch.vtensor<[],si64>
func.func @argmax_rank_1(%arg0: !torch.vtensor<[20],si32>) -> !torch.vtensor<[],si64> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %7 = torch.aten.argmax %arg0, %none, %false : !torch.vtensor<[20],si32>, !torch.none, !torch.bool -> !torch.vtensor<[],si64>
    return %7 : !torch.vtensor<[],si64>
}

// -----
// CHECK-LABEL:  func.func @torch.aten.type_as$basic(
// CHECK-SAME:                                %[[ARG_0:.*]]: !torch.tensor, %[[ARG_1:.*]]: !torch.tensor) -> !torch.tensor {
// CHECK-DAG:      %[[FALSE:.*]] = torch.constant.bool false
// CHECK-DAG:      %[[NONE:.*]] = torch.constant.none
// CHECK:          %[[DTYPE:.*]] = torch.prim.dtype %[[ARG_1]] : !torch.tensor -> !torch.int
// CHECK:          %[[VAR:.*]] = torch.aten.to.dtype %[[ARG_0]], %[[DTYPE]], %[[FALSE]], %[[FALSE]], %[[NONE]] : !torch.tensor, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.tensor
// CHECK:          return %[[VAR]] : !torch.tensor
func.func @torch.aten.type_as$basic(%arg0: !torch.tensor, %arg1: !torch.tensor) -> !torch.tensor {
  %0 = torch.aten.type_as %arg0, %arg1 : !torch.tensor, !torch.tensor -> !torch.tensor
  return %0 : !torch.tensor
}

// -----

// CHECK-LABEL:   func.func @torch.aten.type_as$fold(
// CHECK-SAME:                                 %[[ARG_0:.*]]: !torch.tensor<[?],f16>, %[[ARG_1:.*]]: !torch.tensor<[?,?],f16>) -> !torch.tensor<[?],f16> {
// CHECK:           return %[[ARG_0]] : !torch.tensor<[?],f16>
func.func @torch.aten.type_as$fold(%arg0: !torch.tensor<[?], f16>, %arg1: !torch.tensor<[?,?],f16>) -> !torch.tensor<[?],f16> {
  %0 = torch.aten.type_as %arg0, %arg1 : !torch.tensor<[?], f16>, !torch.tensor<[?,?],f16> -> !torch.tensor<[?], f16>
  return %0 : !torch.tensor<[?], f16>
}

// -----

// CHECK-LABEL:   func.func @torch.aten.one_hot$fold(
// CHECK-SAME:                                 %[[ARG_0:.*]]: !torch.vtensor<[3],si64>, %arg1: !torch.int) -> !torch.vtensor<[3,?],si64> {
// CHECK:           %[[FALSE:.*]] = torch.constant.bool false
// CHECK:           %[[INT4:.*]] = torch.constant.int 4
// CHECK:           %[[NONE:.*]] = torch.constant.none
// CHECK:           %[[INT0:.*]] = torch.constant.int 0
// CHECK:           %[[INT1:.*]] = torch.constant.int 1
// CHECK:           %[[ARANGE:.*]] = torch.aten.arange.start_step %[[INT0]], %arg1, %[[INT1]], %[[NONE]], %[[NONE]], %[[NONE]], %[[NONE]] : !torch.int, !torch.int, !torch.int, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[?],si64>
// CHECK:           %[[UNSQUEEZE:.*]] = torch.aten.unsqueeze %[[ARG_0]], %[[INT1]] : !torch.vtensor<[3],si64>, !torch.int -> !torch.vtensor<[3,1],si64>
// CHECK:           %[[EQ:.*]] = torch.aten.eq.Tensor %[[UNSQUEEZE]], %[[ARANGE]] : !torch.vtensor<[3,1],si64>, !torch.vtensor<[?],si64> -> !torch.vtensor<[3,?],i1>
// CHECK:           %[[RESULT:.*]] = torch.aten.to.dtype %[[EQ]], %[[INT4]], %[[FALSE]], %[[FALSE]], %[[NONE]] : !torch.vtensor<[3,?],i1>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[3,?],si64>
// CHECK:           return %[[RESULT:.*]] : !torch.vtensor<[3,?],si64>
func.func @torch.aten.one_hot$fold(%arg0: !torch.vtensor<[3],si64>, %arg1: !torch.int) -> !torch.vtensor<[3,?],si64> {
  %0 = torch.aten.one_hot %arg0, %arg1 : !torch.vtensor<[3],si64>, !torch.int -> !torch.vtensor<[3,?],si64>
  return %0 : !torch.vtensor<[3,?],si64>
}

// -----

// CHECK-LABEL:   func.func @torch.aten._fake_quantize_per_tensor_affine_cachemask_tensor_qparams(
// CHECK-SAME:                                 %[[ARG_0:.*]]: !torch.vtensor<[?,?,?,?],f32>, %[[ARG_1:.*]]: !torch.vtensor<[1],f32>,
// CHECK-SAME:                                 %[[ARG_2:.*]]: !torch.vtensor<[1],si32>, %[[ARG_3:.*]]: !torch.vtensor<[1],si64>) -> !torch.vtensor<[?,?,?,?],f32> {
// CHECK:           %[[CONST1:.*]] = torch.constant.int 127
// CHECK:           %[[CONST2:.*]] = torch.constant.int -128
// CHECK:           %[[RESULT:.*]] = torch.aten.fake_quantize_per_tensor_affine.tensor_qparams %[[ARG_0]], %[[ARG_1]], %[[ARG_2]], %[[CONST2]], %[[CONST1]] : !torch.vtensor<[?,?,?,?],f32>, !torch.vtensor<[1],f32>, !torch.vtensor<[1],si32>, !torch.int, !torch.int -> !torch.vtensor<[?,?,?,?],f32>
// CHECK:           return %[[RESULT]] : !torch.vtensor<[?,?,?,?],f32>
func.func @torch.aten._fake_quantize_per_tensor_affine_cachemask_tensor_qparams(%arg0: !torch.vtensor<[?,?,?,?],f32>, %arg1: !torch.vtensor<[1],f32>, %arg2: !torch.vtensor<[1],si32>, %arg3: !torch.vtensor<[1],si64>) -> !torch.vtensor<[?,?,?,?],f32> {
  %int127 = torch.constant.int 127
  %int-128 = torch.constant.int -128
  %0:2 = torch.aten._fake_quantize_per_tensor_affine_cachemask_tensor_qparams %arg0, %arg1, %arg2, %arg3, %int-128, %int127 : !torch.vtensor<[?,?,?,?],f32>, !torch.vtensor<[1],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si64>, !torch.int, !torch.int -> !torch.vtensor<[?,?,?,?],f32>, !torch.vtensor<[?,?,?,?],i1>
  return %0#0 : !torch.vtensor<[?,?,?,?],f32>
}

// -----

// CHECK-LABEL:   func.func @torch.aten.fake_quantize_per_channel_affine_cachemask(
// CHECK-SAME:                                 %[[ARG_0:.*]]: !torch.vtensor<[?,?,?,?],f32>, %[[ARG_1:.*]]: !torch.vtensor<[?],f32>,
// CHECK-SAME:                                 %[[ARG_2:.*]]: !torch.vtensor<[?],si32>) -> !torch.vtensor<[?,?,?,?],f32> {
// CHECK:           %[[CONST0:.*]] = torch.constant.int 0
// CHECK:           %[[CONST1:.*]] = torch.constant.int 127
// CHECK:           %[[CONST2:.*]] = torch.constant.int -128
// CHECK:           %[[RESULT:.*]] = torch.aten.fake_quantize_per_channel_affine %[[ARG_0]], %[[ARG_1]], %[[ARG_2]], %[[CONST0]], %[[CONST2]], %[[CONST1]] : !torch.vtensor<[?,?,?,?],f32>, !torch.vtensor<[?],f32>, !torch.vtensor<[?],si32>, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?,?,?,?],f32>
// CHECK:           return %[[RESULT]] : !torch.vtensor<[?,?,?,?],f32>
func.func @torch.aten.fake_quantize_per_channel_affine_cachemask(%arg0: !torch.vtensor<[?,?,?,?],f32>, %arg1: !torch.vtensor<[?],f32>, %arg2: !torch.vtensor<[?],si32>) -> !torch.vtensor<[?,?,?,?],f32> {
  %int0 = torch.constant.int 0
  %int127 = torch.constant.int 127
  %int-128 = torch.constant.int -128
  %0:2 = torch.aten.fake_quantize_per_channel_affine_cachemask %arg0, %arg1, %arg2, %int0, %int-128, %int127 : !torch.vtensor<[?,?,?,?],f32>, !torch.vtensor<[?],f32>, !torch.vtensor<[?],si32>, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?,?,?,?],f32>, !torch.vtensor<[?,?,?,?],i1>
  return %0#0 : !torch.vtensor<[?,?,?,?],f32>
}

// -----

// CHECK-LABEL: test_einsum_inner_prod
func.func @test_einsum_inner_prod(%arg0: !torch.vtensor<[5],f64>, %arg1: !torch.vtensor<[5],f64>) -> !torch.vtensor<[],f64> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 17 : si64} {
  // CHECK-DAG:  %[[INT5:.+]] = torch.constant.int 5
  // CHECK-DAG:  %[[INT1:.+]] = torch.constant.int 1
  // CHECK-DAG:  %[[INT0:.+]] = torch.constant.int 0
  // CHECK:  %[[LHS_LIST:.+]] = torch.prim.ListConstruct %[[INT0]]
  // CHECK:  %[[LHS_PERM:.+]] = torch.aten.permute %arg0, %[[LHS_LIST]]
  // CHECK:  %[[RHS_LIST:.+]] = torch.prim.ListConstruct %[[INT0]]
  // CHECK:  %[[RHS_PERM:.+]] = torch.aten.permute %arg1, %[[RHS_LIST]]
  // CHECK:  %[[LHS_SHP:.+]] = torch.prim.ListConstruct %[[INT1]], %[[INT1]], %[[INT5]]
  // CHECK:  %[[LHS_VIEW:.+]] = torch.aten.view %[[LHS_PERM]], %[[LHS_SHP]]
  // CHECK:  %[[RHS_SHP:.+]] = torch.prim.ListConstruct %[[INT1]], %[[INT5]], %[[INT1]]
  // CHECK:  %[[RHS_VIEW:.+]] = torch.aten.view %[[RHS_PERM]], %[[RHS_SHP]]
  // CHECK:  %[[BMM:.+]] = torch.aten.bmm %[[LHS_VIEW]], %[[RHS_VIEW]]
  // CHECK:  %[[EMPTY:.+]] = torch.prim.ListConstruct  : () -> !torch.list<int>
  // CHECK:  %[[OUT_VIEW:.+]] = torch.aten.view %[[BMM]], %[[EMPTY]]
  // CHECK:  %[[EMPTY:.+]] = torch.prim.ListConstruct  : () -> !torch.list<int>
  // CHECK:  %[[OUT_PERM:.+]] = torch.aten.permute %[[OUT_VIEW]], %[[EMPTY]]
  // CHECK:  return %[[OUT_PERM]]
  %0 = torch.prim.ListConstruct %arg0, %arg1 : (!torch.vtensor<[5],f64>, !torch.vtensor<[5],f64>) -> !torch.list<vtensor>
  %str = torch.constant.str "i,i"
  %none_0 = torch.constant.none
  %1 = torch.aten.einsum %str, %0, %none_0 : !torch.str, !torch.list<vtensor>, !torch.none -> !torch.vtensor<[],f64>
  return %1 : !torch.vtensor<[],f64>
}

// -----

// CHECK-LABEL: test_aten_bilinear_decompose
func.func @test_aten_bilinear_decompose(%arg0: !torch.vtensor<[6,2],f32>, %arg1: !torch.vtensor<[6,3],f32>, %arg2: !torch.vtensor<[4,2,3],f32>, %arg3: !torch.vtensor<[4],f32>) -> !torch.vtensor<[6,4],f32> {
  // CHECK-DAG:  %[[NONE:.+]] = torch.constant.none
  // CHECK-DAG:  %[[FALSE:.+]] = torch.constant.bool false
  // CHECK-DAG:  %[[INT2:.+]] = torch.constant.int 2
  // CHECK-DAG:  %[[INT0:.+]] = torch.constant.int 0
  // CHECK-DAG:  %[[INT3:.+]] = torch.constant.int 3
  // CHECK-DAG:  %[[INT1:.+]] = torch.constant.int 1
  // CHECK:  %[[EXPAND0:.+]] = torch.aten.unsqueeze %arg0, %[[INT1]]
  // CHECK:  %[[EXPAND1:.+]] = torch.aten.unsqueeze %[[EXPAND0]], %[[INT3]]
  // CHECK:  %[[EXPAND2:.+]] = torch.aten.unsqueeze %arg2, %[[INT0]]
  // CHECK:  %[[EXPAND3:.+]] = torch.aten.unsqueeze %arg1, %[[INT1]]
  // CHECK:  %[[EXPAND4:.+]] = torch.aten.unsqueeze %[[EXPAND3]], %[[INT2]]
  // CHECK:  %[[MUL1:.+]] = torch.aten.mul.Tensor %[[EXPAND1]], %[[EXPAND2]]
  // CHECK:  %[[MUL2:.+]] = torch.aten.mul.Tensor %[[MUL1]], %[[EXPAND4]]
  // CHECK:  %[[LIST1:.+]] = torch.prim.ListConstruct %[[INT3]]
  // CHECK:  %[[SUM1:.+]] = torch.aten.sum.dim_IntList %[[MUL2]], %[[LIST1]], %[[FALSE]], %[[NONE]]
  // CHECK:  %[[LIST2:.+]] = torch.prim.ListConstruct %[[INT2]]
  // CHECK:  %[[SUM2:.+]] = torch.aten.sum.dim_IntList %[[SUM1]], %[[LIST2]], %[[FALSE]], %[[NONE]]
  // CHECK:  %[[OUT:.+]] = torch.aten.add.Tensor %[[SUM2]], %arg3, %[[INT1]]
  // CHECK:  return %[[OUT]]
  %0 = torch.aten.bilinear %arg0, %arg1, %arg2, %arg3 : !torch.vtensor<[6,2],f32>, !torch.vtensor<[6,3],f32>, !torch.vtensor<[4,2,3],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[6,4],f32>
  return %0 : !torch.vtensor<[6,4],f32>
}

// -----

// CHECK-LABEL: test_aten_bilinear_decompose_no_bias
func.func @test_aten_bilinear_decompose_no_bias(%arg0: !torch.vtensor<[6,2],f32>, %arg1: !torch.vtensor<[6,3],f32>, %arg2: !torch.vtensor<[4,2,3],f32>) -> !torch.vtensor<[6,4],f32> {
  // CHECK-DAG:  %[[NONE:.+]] = torch.constant.none
  // CHECK-DAG:  %[[FALSE:.+]] = torch.constant.bool false
  // CHECK-DAG:  %[[INT2:.+]] = torch.constant.int 2
  // CHECK-DAG:  %[[INT0:.+]] = torch.constant.int 0
  // CHECK-DAG:  %[[INT3:.+]] = torch.constant.int 3
  // CHECK-DAG:  %[[INT1:.+]] = torch.constant.int 1
  // CHECK:  %[[EXPAND0:.+]] = torch.aten.unsqueeze %arg0, %[[INT1]]
  // CHECK:  %[[EXPAND1:.+]] = torch.aten.unsqueeze %[[EXPAND0]], %[[INT3]]
  // CHECK:  %[[EXPAND2:.+]] = torch.aten.unsqueeze %arg2, %[[INT0]]
  // CHECK:  %[[EXPAND3:.+]] = torch.aten.unsqueeze %arg1, %[[INT1]]
  // CHECK:  %[[EXPAND4:.+]] = torch.aten.unsqueeze %[[EXPAND3]], %[[INT2]]
  // CHECK:  %[[MUL1:.+]] = torch.aten.mul.Tensor %[[EXPAND1]], %[[EXPAND2]]
  // CHECK:  %[[MUL2:.+]] = torch.aten.mul.Tensor %[[MUL1]], %[[EXPAND4]]
  // CHECK:  %[[LIST1:.+]] = torch.prim.ListConstruct %[[INT3]]
  // CHECK:  %[[SUM1:.+]] = torch.aten.sum.dim_IntList %[[MUL2]], %[[LIST1]], %[[FALSE]], %[[NONE]]
  // CHECK:  %[[LIST2:.+]] = torch.prim.ListConstruct %[[INT2]]
  // CHECK:  %[[SUM2:.+]] = torch.aten.sum.dim_IntList %[[SUM1]], %[[LIST2]], %[[FALSE]], %[[NONE]]
  // CHECK-NOT: torch.aten.add.Tensor
  // CHECK:  return %[[SUM2]]
  %none = torch.constant.none
  %0 = torch.aten.bilinear %arg0, %arg1, %arg2, %none : !torch.vtensor<[6,2],f32>, !torch.vtensor<[6,3],f32>, !torch.vtensor<[4,2,3],f32>, !torch.none -> !torch.vtensor<[6,4],f32>
  return %0 : !torch.vtensor<[6,4],f32>
}

// -----

// CHECK:   func.func @torch.aten.fmod_int(%[[ARG0:.+]]: !torch.vtensor<[?],si32>, %[[ARG1:.+]]: !torch.vtensor<[1],si32>) -> !torch.vtensor<[?],si32> {
// CHECK:     %[[FLOAT1:.+]] = torch.constant.float 1.000000e+00
// CHECK:     %[[V0:.+]] = torch.aten.div.Tensor %[[ARG0]], %[[ARG1]] : !torch.vtensor<[?],si32>, !torch.vtensor<[1],si32> -> !torch.vtensor<[?],si32>
// CHECK:     %[[V1:.+]] = torch.aten.mul.Tensor %[[V0]], %[[ARG1]] : !torch.vtensor<[?],si32>, !torch.vtensor<[1],si32> -> !torch.vtensor<[?],si32>
// CHECK:     %[[V2:.+]] = torch.aten.sub.Tensor %[[ARG0]], %[[V1]], %[[FLOAT1]] : !torch.vtensor<[?],si32>, !torch.vtensor<[?],si32>, !torch.float -> !torch.vtensor<[?],si32>
// CHECK:     return %[[V2]] : !torch.vtensor<[?],si32>
func.func @torch.aten.fmod_int(%arg0: !torch.vtensor<[?],si32>, %arg1: !torch.vtensor<[1],si32>) -> !torch.vtensor<[?],si32> {
    %0 = torch.aten.fmod.Tensor %arg0, %arg1 : !torch.vtensor<[?],si32>, !torch.vtensor<[1],si32> -> !torch.vtensor<[?],si32>
    return %0 : !torch.vtensor<[?],si32>
}

// -----

// CHECK:   func.func @torch.aten.fmod_float(%[[ARG0:.+]]: !torch.vtensor<[?],f16>, %[[ARG1:.+]]: !torch.vtensor<[1],f16>) -> !torch.vtensor<[?],f16> {
// CHECK:     %[[FLOAT1:.+]] = torch.constant.float 1.000000e+00
// CHECK:     %[[V0:.+]] = torch.vtensor.literal(dense<-1.0{{.*}}> : tensor<f16>) : !torch.vtensor<[],f16>
// CHECK:     %[[V1:.+]] = torch.vtensor.literal(dense<0.0{{.*}}> : tensor<f16>) : !torch.vtensor<[],f16>
// CHECK:     %[[V2:.+]] = torch.vtensor.literal(dense<1.0{{.*}}> : tensor<f16>) : !torch.vtensor<[],f16>
// CHECK:     %[[INT0:.+]] = torch.constant.int 0
// CHECK:     %[[V3:.+]] = torch.aten.div.Tensor %[[ARG0]], %[[ARG1]] : !torch.vtensor<[?],f16>, !torch.vtensor<[1],f16> -> !torch.vtensor<[?],f16>
// CHECK:     %[[V4:.+]] = torch.aten.gt.Scalar %[[V3]], %[[INT0]] : !torch.vtensor<[?],f16>, !torch.int -> !torch.vtensor<[?],i1>
// CHECK:     %[[V5:.+]] = torch.aten.lt.Scalar %[[V3]], %[[INT0]] : !torch.vtensor<[?],f16>, !torch.int -> !torch.vtensor<[?],i1>
// CHECK:     %[[V8:.+]] = torch.aten.where.self %[[V4]], %[[V2]], %[[V1]] : !torch.vtensor<[?],i1>, !torch.vtensor<[],f16>, !torch.vtensor<[],f16> -> !torch.vtensor<[?],f16>
// CHECK:     %[[V10:.+]] = torch.aten.where.self %[[V5]], %[[V0]], %[[V8]] : !torch.vtensor<[?],i1>, !torch.vtensor<[],f16>, !torch.vtensor<[?],f16> -> !torch.vtensor<[?],f16>
// CHECK:     %[[V11:.+]] = torch.aten.abs %[[V3]] : !torch.vtensor<[?],f16> -> !torch.vtensor<[?],f16>
// CHECK:     %[[V12:.+]] = torch.aten.floor %[[V11]] : !torch.vtensor<[?],f16> -> !torch.vtensor<[?],f16>
// CHECK:     %[[V13:.+]] = torch.aten.mul.Tensor %[[V10]], %[[V12]] : !torch.vtensor<[?],f16>, !torch.vtensor<[?],f16> -> !torch.vtensor<[?],f16>
// CHECK:     %[[V14:.+]] = torch.aten.mul.Tensor %[[V13]], %[[ARG1]] : !torch.vtensor<[?],f16>, !torch.vtensor<[1],f16> -> !torch.vtensor<[?],f16>
// CHECK:     %[[V15:.+]] = torch.aten.sub.Tensor %[[ARG0]], %[[V14]], %[[FLOAT1]] : !torch.vtensor<[?],f16>, !torch.vtensor<[?],f16>, !torch.float -> !torch.vtensor<[?],f16>
// CHECK:     return %[[V15]] : !torch.vtensor<[?],f16>
func.func @torch.aten.fmod_float(%arg0: !torch.vtensor<[?],f16>, %arg1: !torch.vtensor<[1],f16>) -> !torch.vtensor<[?],f16> {
    %0 = torch.aten.fmod.Tensor %arg0, %arg1 : !torch.vtensor<[?],f16>, !torch.vtensor<[1],f16> -> !torch.vtensor<[?],f16>
    return %0 : !torch.vtensor<[?],f16>
}

// -----

// CHECK-LABEL:   func.func @torch.aten.fft_rfft$2d_last_dim(
// CHECK-SAME:           %arg0: !torch.vtensor<[16,9],f32>) -> !torch.vtensor<[16,5],complex<f32>> {
// CHECK-DAG:         %[[INT2:.*]] = torch.constant.int 2
// CHECK-DAG:         %[[INT5:.*]] = torch.constant.int 5
// CHECK-DAG:         %[[INT16:.*]] = torch.constant.int 16
// CHECK:             %[[VAR0:.*]] = torch.vtensor.literal(dense<{{.*}}> : tensor<9x10xf32>) : !torch.vtensor<[9,10],f32>
// CHECK:             %[[VAR1:.*]] = torch.aten.mm %arg0, %[[VAR0]] : !torch.vtensor<[16,9],f32>, !torch.vtensor<[9,10],f32> -> !torch.vtensor<[16,10],f32>
// CHECK:             %[[VAR2:.*]] = torch.prim.ListConstruct %[[INT16]], %[[INT5]], %[[INT2]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR3:.*]] = torch.aten.view %[[VAR1]], %[[VAR2]] : !torch.vtensor<[16,10],f32>, !torch.list<int> -> !torch.vtensor<[16,5,2],f32>
// CHECK:             %[[VAR4:.*]] = torch.aten.view_as_complex %[[VAR3]] : !torch.vtensor<[16,5,2],f32> -> !torch.vtensor<[16,5],complex<f32>>
// CHECK:             return %[[VAR4]] : !torch.vtensor<[16,5],complex<f32>>
func.func @torch.aten.fft_rfft$2d_last_dim(%arg0: !torch.vtensor<[16,9],f32>) -> !torch.vtensor<[16,5],complex<f32>> {
  %int-1 = torch.constant.int -1
  %none = torch.constant.none
  %out = torch.aten.fft_rfft %arg0, %none, %int-1, %none : !torch.vtensor<[16,9],f32>, !torch.none, !torch.int, !torch.none -> !torch.vtensor<[16,5],complex<f32>>
  return %out : !torch.vtensor<[16,5],complex<f32>>
}

// -----

// CHECK-LABEL: func.func @sdpa_decomposes_single_head(
// CHECK:         %[[KEY_T:.*]] = torch.aten.transpose.int %arg1
// CHECK:         %[[KEY_VIEW:.*]] = torch.aten.view %[[KEY_T]]
// CHECK:         %[[SCORES:.*]] = torch.aten.bmm %arg0, %[[KEY_VIEW]]
// CHECK:         %[[SCORES_VIEW:.*]] = torch.aten.view %[[SCORES]]
// CHECK:         %[[SCALED:.*]] = torch.aten.mul.Scalar %[[SCORES_VIEW]]
// CHECK:         %[[MAX:.*]], %[[INDICES:.*]] = torch.aten.max.dim %[[SCALED]]
// CHECK:         %[[CENTERED:.*]] = torch.aten.sub.Tensor %[[SCALED]], %[[MAX]]
// CHECK:         %[[EXP:.*]] = torch.aten.exp %[[CENTERED]]
// CHECK:         %[[SUM_DIM:.*]] = torch.prim.ListConstruct
// CHECK:         %[[DENOM:.*]] = torch.aten.sum.dim_IntList %[[EXP]], %[[SUM_DIM]]
// CHECK:         %[[SOFTMAX:.*]] = torch.aten.div.Tensor %[[EXP]], %[[DENOM]]
// CHECK:         %[[RESULT:.*]] = torch.aten.bmm %[[SOFTMAX]], %arg2
// CHECK:         return %[[RESULT]] : !torch.vtensor<[1,4,8],f32>
func.func @sdpa_decomposes_single_head(
    %query: !torch.vtensor<[1,4,8],f32>,
    %key: !torch.vtensor<[1,4,8],f32>,
    %value: !torch.vtensor<[1,4,8],f32>) -> !torch.vtensor<[1,4,8],f32> {
  %none = torch.constant.none
  %zero = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %result = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %zero, %false, %none, %false :
    !torch.vtensor<[1,4,8],f32>, !torch.vtensor<[1,4,8],f32>, !torch.vtensor<[1,4,8],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,4,8],f32>
  return %result : !torch.vtensor<[1,4,8],f32>
}

// -----

// CHECK-LABEL: func.func @sdpa_keeps_mask(
// CHECK:         torch.aten.scaled_dot_product_attention %arg0, %arg1, %arg2, %[[MASK:.*]]
// CHECK:         return %[[RES:.*]] : !torch.vtensor<[1,4,8],f32>
func.func @sdpa_keeps_mask(
    %query: !torch.vtensor<[1,4,8],f32>,
    %key: !torch.vtensor<[1,4,8],f32>,
    %value: !torch.vtensor<[1,4,8],f32>) -> !torch.vtensor<[1,4,8],f32> {
  %mask = torch.vtensor.literal(dense<0.0> : tensor<1x4x4xf32>) : !torch.vtensor<[1,4,4],f32>
  %zero = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %none = torch.constant.none
  %result = torch.aten.scaled_dot_product_attention %query, %key, %value, %mask, %zero, %false, %none, %false :
    !torch.vtensor<[1,4,8],f32>, !torch.vtensor<[1,4,8],f32>, !torch.vtensor<[1,4,8],f32>, !torch.vtensor<[1,4,4],f32>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,4,8],f32>
  return %result : !torch.vtensor<[1,4,8],f32>
}

// -----

// CHECK-LABEL: func.func @sdpa_keeps_dropout(
// CHECK:         torch.aten.scaled_dot_product_attention %arg0, %arg1, %arg2, %[[NONE:.*]], %[[P:.*]]
// CHECK:         return %[[RES:.*]] : !torch.vtensor<[1,4,8],f32>
func.func @sdpa_keeps_dropout(
    %query: !torch.vtensor<[1,4,8],f32>,
    %key: !torch.vtensor<[1,4,8],f32>,
    %value: !torch.vtensor<[1,4,8],f32>) -> !torch.vtensor<[1,4,8],f32> {
  %none = torch.constant.none
  %p = torch.constant.float 1.000000e-01
  %false = torch.constant.bool false
  %result = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %p, %false, %none, %false :
    !torch.vtensor<[1,4,8],f32>, !torch.vtensor<[1,4,8],f32>, !torch.vtensor<[1,4,8],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,4,8],f32>
  return %result : !torch.vtensor<[1,4,8],f32>
}

// -----

// CHECK-LABEL:   func.func @torch.aten.fft_rfft$2d_first_dim(
// CHECK-SAME:           %arg0: !torch.vtensor<[36,23],f32>) -> !torch.vtensor<[19,23],complex<f32>> {
// CHECK-DAG:         %[[INT2:.*]] = torch.constant.int 2
// CHECK-DAG:         %[[INT19:.*]] = torch.constant.int 19
// CHECK-DAG:         %[[INT23:.*]] = torch.constant.int 23
// CHECK-DAG:             %[[VAR0:.*]] = torch.vtensor.literal(dense<{{.*}}> : tensor<36x38xf32>) : !torch.vtensor<[36,38],f32>
// CHECK-DAG:         %[[INT0:.*]] = torch.constant.int 0
// CHECK-DAG:         %[[INT1:.*]] = torch.constant.int 1
// CHECK:             %[[VAR1:.*]] = torch.aten.transpose.int %arg0, %[[INT0]], %[[INT1]] : !torch.vtensor<[36,23],f32>, !torch.int, !torch.int -> !torch.vtensor<[23,36],f32>
// CHECK:             %[[VAR2:.*]] = torch.aten.mm %[[VAR1]], %[[VAR0]] : !torch.vtensor<[23,36],f32>, !torch.vtensor<[36,38],f32> -> !torch.vtensor<[23,38],f32>
// CHECK:             %[[VAR3:.*]] = torch.prim.ListConstruct %[[INT23]], %[[INT19]], %[[INT2]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR4:.*]] = torch.aten.view %[[VAR2]], %[[VAR3]] : !torch.vtensor<[23,38],f32>, !torch.list<int> -> !torch.vtensor<[23,19,2],f32>
// CHECK:             %[[VAR5:.*]] = torch.aten.view_as_complex %[[VAR4]] : !torch.vtensor<[23,19,2],f32> -> !torch.vtensor<[23,19],complex<f32>>
// CHECK:             %[[VAR6:.*]] = torch.aten.transpose.int %[[VAR5]], %[[INT0]], %[[INT1]] : !torch.vtensor<[23,19],complex<f32>>, !torch.int, !torch.int -> !torch.vtensor<[19,23],complex<f32>>
// CHECK:             return %[[VAR6]] : !torch.vtensor<[19,23],complex<f32>>
func.func @torch.aten.fft_rfft$2d_first_dim(%arg0: !torch.vtensor<[36,23],f32>) -> !torch.vtensor<[19,23],complex<f32>> {
  %int0 = torch.constant.int 0
  %none = torch.constant.none
  %out = torch.aten.fft_rfft %arg0, %none, %int0, %none : !torch.vtensor<[36,23],f32>, !torch.none, !torch.int, !torch.none -> !torch.vtensor<[19,23],complex<f32>>
  return %out : !torch.vtensor<[19,23],complex<f32>>
}

// -----

// CHECK-LABEL:   func.func @torch.aten.sym_constrain_range_for_size(
// CHECK-SAME:                                                       %[[VAL_0:.*]]: !torch.int) -> !torch.int {
// CHECK:           %[[VAL_1:.*]] = torch.constant.int 7
// CHECK:           %[[VAL_2:.*]] = torch.constant.int 0
// CHECK:           %[[VAL_3:.*]] = torch.constant.none
// CHECK:           torch.aten.sym_constrain_range %[[VAL_0]], %[[VAL_2]], %[[VAL_3]] : !torch.int, !torch.int, !torch.none
// CHECK:           torch.aten.sym_constrain_range %[[VAL_0]], %[[VAL_2]], %[[VAL_1]] : !torch.int, !torch.int, !torch.int
// CHECK:           return %[[VAL_0]] : !torch.int
// CHECK:         }
func.func @torch.aten.sym_constrain_range_for_size(%arg0: !torch.int) -> !torch.int {
  %int7 = torch.constant.int 7
  %int0 = torch.constant.int 0
  %none = torch.constant.none
  torch.aten.sym_constrain_range_for_size %arg0, %none, %none : !torch.int, !torch.none, !torch.none
  torch.aten.sym_constrain_range_for_size %arg0, %int0, %int7 : !torch.int, !torch.int, !torch.int
  return %arg0 : !torch.int
}

// -----

// CHECK-LABEL:   func.func @torch.aten._assert_scalar(
// CHECK-SAME:                                         %[[VAL_0:.*]]: !torch.int) -> !torch.int {
// CHECK:           %[[VAL_1:.*]] = torch.constant.int 2
// CHECK:           %[[VAL_2:.*]] = torch.constant.int 3
// CHECK:           %[[VAL_3:.*]] = torch.aten.ge.int %[[VAL_0]], %[[VAL_2]] : !torch.int, !torch.int -> !torch.bool
// CHECK:           %[[VAL_4:.*]] = torch.aten.Int.bool %[[VAL_3]] : !torch.bool -> !torch.int
// CHECK:           %[[VAL_5:.*]] = torch.aten.Bool.int %[[VAL_4]] : !torch.int -> !torch.bool
// CHECK:           torch.runtime.assert %[[VAL_5]], "Runtime assertion failed for expression u0 >= 3 on node 'ge_1'"
// CHECK:           %[[VAL_6:.*]] = torch.aten.gt.int %[[VAL_0]], %[[VAL_1]] : !torch.int, !torch.int -> !torch.bool
// CHECK:           %[[VAL_7:.*]] = torch.aten.Int.bool %[[VAL_6]] : !torch.bool -> !torch.int
// CHECK:           %[[VAL_8:.*]] = torch.aten.Bool.int %[[VAL_7]] : !torch.int -> !torch.bool
// CHECK:           torch.runtime.assert %[[VAL_8]], "Runtime assertion failed for expression 2 < u0 on node 'gt_1'"
// CHECK:           return %[[VAL_0]] : !torch.int
// CHECK:         }
func.func @torch.aten._assert_scalar(%arg0: !torch.int) -> !torch.int {
  %str = torch.constant.str "Runtime assertion failed for expression 2 < u0 on node 'gt_1'"
  %int2 = torch.constant.int 2
  %str_0 = torch.constant.str "Runtime assertion failed for expression u0 >= 3 on node 'ge_1'"
  %int3 = torch.constant.int 3
  %0 = torch.aten.ge.int %arg0, %int3 : !torch.int, !torch.int -> !torch.bool
  %1 = torch.aten.Int.bool %0 : !torch.bool -> !torch.int
  torch.aten._assert_scalar %1, %str_0 : !torch.int, !torch.str
  %2 = torch.aten.gt.int %arg0, %int2 : !torch.int, !torch.int -> !torch.bool
  %3 = torch.aten.Int.bool %2 : !torch.bool -> !torch.int
  torch.aten._assert_scalar %3, %str : !torch.int, !torch.str
  return %arg0 : !torch.int
}

// -----

// CHECK-LABEL:   func.func @convolution_backward_none_result(
// CHECK-SAME:                                                %[[VAL_0:.*]]: !torch.vtensor<[1,1,3,3],f32>, %[[VAL_1:.*]]: !torch.vtensor<[1,1,5,5],f32>,
// CHECK-SAME:                                                %[[VAL_2:.*]]: !torch.vtensor<[1,1,3,3],f32>,
// CHECK-SAME:                                                %[[VAL_3:.*]]: !torch.vtensor<[],f32>) -> (!torch.vtensor<[1,1,3,3],f32>, !torch.vtensor<[1],f32>) {
func.func @convolution_backward_none_result(%arg0: !torch.vtensor<[1,1,3,3],f32>, %arg1: !torch.vtensor<[1,1,5,5],f32>, %arg2: !torch.vtensor<[1,1,3,3],f32>, %arg3: !torch.vtensor<[],f32>) -> (!torch.vtensor<[1,1,3,3],f32>, !torch.vtensor<[1],f32>) {
  // CHECK:           %[[VAL_4:.*]] = torch.constant.int 3
  // CHECK:           %[[VAL_5:.*]] = torch.constant.int 2
  // CHECK:           %[[VAL_6:.*]] = torch.constant.none
  // CHECK:           %[[VAL_7:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_8:.*]] = torch.constant.bool false
  // CHECK:           %[[VAL_9:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_10:.*]] = torch.prim.ListConstruct %[[VAL_9]], %[[VAL_9]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK:           %[[VAL_11:.*]] = torch.prim.ListConstruct %[[VAL_7]], %[[VAL_7]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK:           %[[VAL_12:.*]] = torch.aten.transpose.int %[[VAL_1]], %[[VAL_7]], %[[VAL_9]] : !torch.vtensor<[1,1,5,5],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,1,5,5],f32>
  // CHECK:           %[[VAL_13:.*]] = torch.aten.transpose.int %[[VAL_0]], %[[VAL_7]], %[[VAL_9]] : !torch.vtensor<[1,1,3,3],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,1,3,3],f32>
  // CHECK:           %[[VAL_14:.*]] = torch.aten.convolution %[[VAL_12]], %[[VAL_13]], %[[VAL_6]], %[[VAL_10]], %[[VAL_11]], %[[VAL_10]], %[[VAL_8]], %[[VAL_11]], %[[VAL_9]] : !torch.vtensor<[1,1,5,5],f32>, !torch.vtensor<[1,1,3,3],f32>, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[1,1,3,3],f32>
  // CHECK:           %[[VAL_15:.*]] = torch.aten.transpose.int %[[VAL_14]], %[[VAL_7]], %[[VAL_9]] : !torch.vtensor<[1,1,3,3],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,1,3,3],f32>
  // CHECK:           %[[VAL_16:.*]] = torch.prim.ListConstruct %[[VAL_7]], %[[VAL_5]], %[[VAL_4]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK:           %[[VAL_17:.*]] = torch.aten.sum.dim_IntList %[[VAL_0]], %[[VAL_16]], %[[VAL_8]], %[[VAL_6]] : !torch.vtensor<[1,1,3,3],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[1],f32>
  // CHECK:           return %[[VAL_15]], %[[VAL_17]] : !torch.vtensor<[1,1,3,3],f32>, !torch.vtensor<[1],f32>
  %true = torch.constant.bool true
  %int0 = torch.constant.int 0
  %false = torch.constant.bool false
  %int1 = torch.constant.int 1
  %0 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %false, %true, %true : (!torch.bool, !torch.bool, !torch.bool) -> !torch.list<bool>
  %result0, %result1, %result2 = torch.aten.convolution_backward %arg0, %arg1, %arg2, %0, %1, %2, %1, %false, %2, %int1, %3 : !torch.vtensor<[1,1,3,3],f32>, !torch.vtensor<[1,1,5,5],f32>, !torch.vtensor<[1,1,3,3],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int, !torch.list<bool> -> !torch.none, !torch.vtensor<[1,1,3,3],f32>, !torch.vtensor<[1],f32>
  return %result1, %result2 : !torch.vtensor<[1,1,3,3],f32>, !torch.vtensor<[1],f32>
}

// -----
// CHECK-LABEL:   func.func @emptyLikeNoneDtype(
// CHECK-SAME:                    %[[ARG0:.*]]: !torch.vtensor<[200,200,26],f64>) -> !torch.vtensor<[200,200,26],f64>  {
// CHECK:           %[[DTYPE:.*]] = torch.constant.int 7
// CHECK:           %[[NONE:.*]] = torch.constant.none
// CHECK:           %[[FALSE:.*]] = torch.constant.bool false
// CHECK:           %[[C200:.*]] = torch.constant.int 200
// CHECK:           %[[C26:.*]] = torch.constant.int 26
// CHECK:           %[[LIST:.*]] = torch.prim.ListConstruct %[[C200]], %[[C200]], %[[C26]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:           %[[MEM_FMT:.*]] = torch.aten.empty.memory_format %[[LIST]], %[[DTYPE]], %[[NONE]], %[[NONE]], %[[FALSE]], %[[NONE]] : !torch.list<int>, !torch.int, !torch.none, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[200,200,26],f64>
func.func @emptyLikeNoneDtype(%arg0: !torch.vtensor<[200,200,26],f64>) -> !torch.vtensor<[200,200,26],f64> {
    %none = torch.constant.none
    %none_0 = torch.constant.none
    %none_1 = torch.constant.none
    %false = torch.constant.bool false
    %none_2 = torch.constant.none
    %0 = torch.aten.empty_like %arg0, %none, %none_0, %none_1, %false, %none_2 : !torch.vtensor<[200,200,26],f64>, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[200,200,26],f64>
    return %0 : !torch.vtensor<[200,200,26],f64>
}

// -----
// CHECK-LABEL:   func.func @randNoneDtype(
// CHECK-SAME:                           %[[ARG0:.*]]: !torch.vtensor<[200,200,26],f64>) -> !torch.vtensor<[200,200,26],f64> {
// CHECK:           %[[DTYPE:.*]] = torch.constant.int 7
// CHECK:           %[[C1:.*]] = torch.constant.float 1.000000e+00
// CHECK:           %[[C0:.*]] = torch.constant.float 0.000000e+00
// CHECK:           %[[FALSE:.*]] = torch.constant.bool false
// CHECK:           %[[NONE:.*]] = torch.constant.none
// CHECK:           %[[C200:.*]] = torch.constant.int 200
// CHECK:           %[[C26:.*]] = torch.constant.int 26
// CHECK:           %[[LIST:.*]] = torch.prim.ListConstruct %[[C200]], %[[C200]], %[[C26]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:           %[[CPU:.*]] = torch.constant.device "cpu"
// CHECK:           %[[MEM_FMT:.*]] = torch.aten.empty.memory_format %[[LIST]], %[[DTYPE]], %[[NONE]], %[[CPU]], %[[FALSE]], %[[NONE]] : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool, !torch.none -> !torch.vtensor<[200,200,26],f64>
// CHECK:           %[[UNIFORM:.*]] = torch.aten.uniform %[[MEM_FMT]], %[[C0]], %[[C1]], %[[NONE]] : !torch.vtensor<[200,200,26],f64>, !torch.float, !torch.float, !torch.none -> !torch.vtensor<[200,200,26],f64>
// CHECK:           return %[[UNIFORM]] : !torch.vtensor<[200,200,26],f64>
func.func @randNoneDtype(%arg0: !torch.vtensor<[200,200,26],f64>) -> !torch.vtensor<[200,200,26],f64> {
    %int200 = torch.constant.int 200
    %int200_0 = torch.constant.int 200
    %int26 = torch.constant.int 26
    %0 = torch.prim.ListConstruct %int200, %int200_0, %int26 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %none = torch.constant.none
    %none_1 = torch.constant.none
    %cpu = torch.constant.device "cpu"
    %false = torch.constant.bool false
    %1 = torch.aten.rand %0, %none, %none_1, %cpu, %false : !torch.list<int>, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[200,200,26],f64>
    return %1 : !torch.vtensor<[200,200,26],f64>
  }

// -----


// CHECK-LABEL:   func.func @torch.aten.stft.center_1D(
// CHECK-SAME:           %arg0: !torch.vtensor<[40],f32>, %arg1: !torch.vtensor<[4],f32>) -> !torch.vtensor<[3,37],complex<f32>> {
// CHECK-DAG:         %[[TRUE:.*]] = torch.constant.bool true
// CHECK-DAG:         %[[INT9:.*]] = torch.constant.int 9
// CHECK-DAG:         %[[INT4:.*]] = torch.constant.int 4
// CHECK-DAG:         %[[INT0:.*]] = torch.constant.int 0
// CHECK-DAG:         %[[INTM1:.*]] = torch.constant.int -1
// CHECK-DAG:         %[[INT1:.*]] = torch.constant.int 1
// CHECK-DAG:         %[[NONE:.*]] = torch.constant.none
// CHECK-DAG:         %float0.000000e00 = torch.constant.float 0.000000e+00
// CHECK-DAG:         %[[INT40:.*]] = torch.constant.int 40
// CHECK-DAG:         %[[INT37:.*]] = torch.constant.int 37
// CHECK-DAG:         %[[INT3:.*]] = torch.constant.int 3
// CHECK:             %[[VAR0:.*]] = torch.prim.ListConstruct %[[INT3]], %[[INT37]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR1:.*]] = torch.aten.empty.memory_format %[[VAR0]], %[[INT9]], %[[NONE]], %[[NONE]], %[[NONE]], %[[NONE]] : !torch.list<int>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[3,37],complex<f32>>
// CHECK:             %[[VAR2:.*]] = torch.prim.Loop %[[INT37]], %[[TRUE]], init(%[[VAR1]]) {
// CHECK:             ^bb0(%arg2: !torch.int, %arg3: !torch.vtensor<[3,37],complex<f32>>):
// CHECK:               %[[VAR3:.*]] = torch.aten.add.int %arg2, %[[INT4]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR4:.*]] = torch.prim.min.int %[[VAR3]], %[[INT40]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR5:.*]] = torch.aten.sub.int %[[VAR4]], %arg2 : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR6:.*]] = torch.aten.sub.int %[[INT4]], %[[VAR5]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR7:.*]] = torch.aten.add.int %arg2, %[[VAR5]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR8:.*]] = torch.aten.slice.Tensor %arg0, %[[INTM1]], %arg2, %[[VAR7]], %[[INT1]] : !torch.vtensor<[40],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?],f32>
// CHECK:               %[[VAR9:.*]] = torch.prim.ListConstruct %[[INT0]], %[[VAR6]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:               %[[VAR10:.*]] = torch.aten.constant_pad_nd %[[VAR8]], %[[VAR9]], %float0.000000e00 : !torch.vtensor<[?],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[?],f32>
// CHECK:               %[[VAR11:.*]] = torch.tensor_static_info_cast %[[VAR10]] : !torch.vtensor<[?],f32> to !torch.vtensor<[4],f32>
// CHECK:               %[[VAR12:.*]] = torch.aten.mul.Tensor %[[VAR11]], %arg1 : !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
// CHECK:               %[[VAR13:.*]] = torch.aten.fft_fft %[[VAR12]], %[[NONE]], %[[INTM1]], %[[NONE]] : !torch.vtensor<[4],f32>, !torch.none, !torch.int, !torch.none -> !torch.vtensor<[3],complex<f32>>
// CHECK:               %[[VAR14:.*]] = torch.aten.unsqueeze %[[VAR13]], %[[INTM1]] : !torch.vtensor<[3],complex<f32>>, !torch.int -> !torch.vtensor<[3,1],complex<f32>>
// CHECK:               %[[VAR15:.*]] = torch.aten.slice_scatter %arg3, %[[VAR14]], %[[INTM1]], %arg2, %[[NONE]], %[[INT1]] : !torch.vtensor<[3,37],complex<f32>>, !torch.vtensor<[3,1],complex<f32>>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[3,37],complex<f32>>
// CHECK:               torch.prim.Loop.condition %[[TRUE]], iter(%[[VAR15]] : !torch.vtensor<[3,37],complex<f32>>)
// CHECK:             } : (!torch.int, !torch.bool, !torch.vtensor<[3,37],complex<f32>>) -> !torch.vtensor<[3,37],complex<f32>>
// CHECK:             return %[[VAR2]] : !torch.vtensor<[3,37],complex<f32>>
func.func @torch.aten.stft.center_1D(%arg0: !torch.vtensor<[40],f32>, %arg1: !torch.vtensor<[4],f32>) -> !torch.vtensor<[3,37],complex<f32>> {
  %padmode = torch.constant.str "reflect"
  %nfft = torch.constant.int 4
  %hoplen = torch.constant.int 1
  %winlen = torch.constant.int 4
  %cstfalse = torch.constant.bool false
  %csttrue = torch.constant.bool true
  %0 = torch.aten.stft.center %arg0, %nfft, %hoplen, %winlen, %arg1, %cstfalse, %padmode, %cstfalse, %cstfalse, %csttrue, %cstfalse : !torch.vtensor<[40],f32>, !torch.int, !torch.int, !torch.int, !torch.vtensor<[4],f32>, !torch.bool, !torch.str, !torch.bool, !torch.bool, !torch.bool, !torch.bool -> !torch.vtensor<[3,37],complex<f32>>
  return %0 : !torch.vtensor<[3,37],complex<f32>>
}


// -----


// CHECK-LABEL:   func.func @torch.aten.stft.center_1D_unk_sig_len(
// CHECK-SAME:           %arg0: !torch.vtensor<[?],f32>, %arg1: !torch.vtensor<[10],f32>) -> !torch.vtensor<[6,?],complex<f32>> {
// CHECK-DAG:         %[[TRUE:.*]] = torch.constant.bool true
// CHECK-DAG:         %[[INT9:.*]] = torch.constant.int 9
// CHECK-DAG:         %[[INT6:.*]] = torch.constant.int 6
// CHECK-DAG:         %[[INT10:.*]] = torch.constant.int 10
// CHECK-DAG:         %[[INT1:.*]] = torch.constant.int 1
// CHECK-DAG:         %[[INT0:.*]] = torch.constant.int 0
// CHECK-DAG:         %[[INTM1:.*]] = torch.constant.int -1
// CHECK-DAG:         %[[NONE:.*]] = torch.constant.none
// CHECK-DAG:         %float0.000000e00 = torch.constant.float 0.000000e+00
// CHECK:             %[[VAR0:.*]] = torch.aten.size.int %arg0, %[[INTM1]] : !torch.vtensor<[?],f32>, !torch.int -> !torch.int
// CHECK:             %[[VAR1:.*]] = torch.aten.sub.int %[[VAR0]], %[[INT10]] : !torch.int, !torch.int -> !torch.int
// CHECK:             %[[VAR2:.*]] = torch.aten.floordiv.int %[[VAR1]], %[[INT1]] : !torch.int, !torch.int -> !torch.int
// CHECK:             %[[VAR3:.*]] = torch.aten.add.int %[[INT1]], %[[VAR2]] : !torch.int, !torch.int -> !torch.int
// CHECK:             %[[VAR4:.*]] = torch.prim.ListConstruct %[[INT6]], %[[VAR3]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR5:.*]] = torch.aten.empty.memory_format %[[VAR4]], %[[INT9]], %[[NONE]], %[[NONE]], %[[NONE]], %[[NONE]] : !torch.list<int>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[6,?],complex<f32>>
// CHECK:             %[[VAR6:.*]] = torch.prim.Loop %[[VAR3]], %[[TRUE]], init(%[[VAR5]]) {
// CHECK:             ^bb0(%arg2: !torch.int, %arg3: !torch.vtensor<[6,?],complex<f32>>):
// CHECK:               %[[VAR7:.*]] = torch.aten.add.int %arg2, %[[INT10]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR8:.*]] = torch.prim.min.int %[[VAR7]], %[[VAR0]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR9:.*]] = torch.aten.sub.int %[[VAR8]], %arg2 : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR10:.*]] = torch.aten.sub.int %[[INT10]], %[[VAR9]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR11:.*]] = torch.aten.add.int %arg2, %[[VAR9]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR12:.*]] = torch.aten.slice.Tensor %arg0, %[[INTM1]], %arg2, %[[VAR11]], %[[INT1]] : !torch.vtensor<[?],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?],f32>
// CHECK:               %[[VAR13:.*]] = torch.prim.ListConstruct %[[INT0]], %[[VAR10]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:               %[[VAR14:.*]] = torch.aten.constant_pad_nd %[[VAR12]], %[[VAR13]], %float0.000000e00 : !torch.vtensor<[?],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[?],f32>
// CHECK:               %[[VAR15:.*]] = torch.tensor_static_info_cast %[[VAR14]] : !torch.vtensor<[?],f32> to !torch.vtensor<[10],f32>
// CHECK:               %[[VAR16:.*]] = torch.aten.mul.Tensor %[[VAR15]], %arg1 : !torch.vtensor<[10],f32>, !torch.vtensor<[10],f32> -> !torch.vtensor<[10],f32>
// CHECK:               %[[VAR17:.*]] = torch.aten.fft_fft %[[VAR16]], %[[NONE]], %[[INTM1]], %[[NONE]] : !torch.vtensor<[10],f32>, !torch.none, !torch.int, !torch.none -> !torch.vtensor<[6],complex<f32>>
// CHECK:               %[[VAR18:.*]] = torch.aten.unsqueeze %[[VAR17]], %[[INTM1]] : !torch.vtensor<[6],complex<f32>>, !torch.int -> !torch.vtensor<[6,1],complex<f32>>
// CHECK:               %[[VAR19:.*]] = torch.aten.slice_scatter %arg3, %[[VAR18]], %[[INTM1]], %arg2, %[[NONE]], %[[INT1]] : !torch.vtensor<[6,?],complex<f32>>, !torch.vtensor<[6,1],complex<f32>>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[6,?],complex<f32>>
// CHECK:               torch.prim.Loop.condition %[[TRUE]], iter(%[[VAR19]] : !torch.vtensor<[6,?],complex<f32>>)
// CHECK:             } : (!torch.int, !torch.bool, !torch.vtensor<[6,?],complex<f32>>) -> !torch.vtensor<[6,?],complex<f32>>
// CHECK:             return %[[VAR6]] : !torch.vtensor<[6,?],complex<f32>>
func.func @torch.aten.stft.center_1D_unk_sig_len(%arg0: !torch.vtensor<[?],f32>, %arg1: !torch.vtensor<[10],f32>) -> !torch.vtensor<[6,?],complex<f32>> {
  %padmode = torch.constant.str "reflect"
  %nfft = torch.constant.int 10
  %hoplen = torch.constant.int 1
  %winlen = torch.constant.int 10
  %cstfalse = torch.constant.bool false
  %csttrue = torch.constant.bool true
  %0 = torch.aten.stft.center %arg0, %nfft, %hoplen, %winlen, %arg1, %cstfalse, %padmode, %cstfalse, %cstfalse, %csttrue, %cstfalse : !torch.vtensor<[?],f32>, !torch.int, !torch.int, !torch.int, !torch.vtensor<[10],f32>, !torch.bool, !torch.str, !torch.bool, !torch.bool, !torch.bool, !torch.bool -> !torch.vtensor<[6,?],complex<f32>>
  return %0 : !torch.vtensor<[6,?],complex<f32>>
}


// -----


// CHECK-LABEL:   func.func @torch.aten.stft.center_2D(
// CHECK-SAME:           %arg0: !torch.vtensor<[4,46],f32>, %arg1: !torch.vtensor<[7],f32>) -> !torch.vtensor<[4,4,40],complex<f32>> {
// CHECK-DAG:         %[[TRUE:.*]] = torch.constant.bool true
// CHECK-DAG:         %[[INT9:.*]] = torch.constant.int 9
// CHECK-DAG:         %[[INT4:.*]] = torch.constant.int 4
// CHECK-DAG:         %[[INT7:.*]] = torch.constant.int 7
// CHECK-DAG:         %[[INT0:.*]] = torch.constant.int 0
// CHECK-DAG:         %[[INTM1:.*]] = torch.constant.int -1
// CHECK-DAG:         %[[INT1:.*]] = torch.constant.int 1
// CHECK-DAG:         %[[NONE:.*]] = torch.constant.none
// CHECK-DAG:         %float0.000000e00 = torch.constant.float 0.000000e+00
// CHECK-DAG:         %[[INT46:.*]] = torch.constant.int 46
// CHECK-DAG:         %[[INT40:.*]] = torch.constant.int 40
// CHECK:             %[[VAR0:.*]] = torch.prim.ListConstruct %[[INT1]], %[[INT7]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR1:.*]] = torch.aten.view %arg1, %[[VAR0]] : !torch.vtensor<[7],f32>, !torch.list<int> -> !torch.vtensor<[1,7],f32>
// CHECK:             %[[VAR2:.*]] = torch.prim.ListConstruct %[[INT4]], %[[INT4]], %[[INT40]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR3:.*]] = torch.aten.empty.memory_format %[[VAR2]], %[[INT9]], %[[NONE]], %[[NONE]], %[[NONE]], %[[NONE]] : !torch.list<int>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[4,4,40],complex<f32>>
// CHECK:             %[[VAR4:.*]] = torch.prim.Loop %[[INT40]], %[[TRUE]], init(%[[VAR3]]) {
// CHECK:             ^bb0(%arg2: !torch.int, %arg3: !torch.vtensor<[4,4,40],complex<f32>>):
// CHECK:               %[[VAR5:.*]] = torch.aten.add.int %arg2, %[[INT7]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR6:.*]] = torch.prim.min.int %[[VAR5]], %[[INT46]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR7:.*]] = torch.aten.sub.int %[[VAR6]], %arg2 : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR8:.*]] = torch.aten.sub.int %[[INT7]], %[[VAR7]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR9:.*]] = torch.aten.add.int %arg2, %[[VAR7]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR10:.*]] = torch.aten.slice.Tensor %arg0, %[[INTM1]], %arg2, %[[VAR9]], %[[INT1]] : !torch.vtensor<[4,46],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4,?],f32>
// CHECK:               %[[VAR11:.*]] = torch.prim.ListConstruct %[[INT0]], %[[VAR8]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:               %[[VAR12:.*]] = torch.aten.constant_pad_nd %[[VAR10]], %[[VAR11]], %float0.000000e00 : !torch.vtensor<[4,?],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[4,?],f32>
// CHECK:               %[[VAR13:.*]] = torch.tensor_static_info_cast %[[VAR12]] : !torch.vtensor<[4,?],f32> to !torch.vtensor<[4,7],f32>
// CHECK:               %[[VAR14:.*]] = torch.aten.mul.Tensor %[[VAR13]], %[[VAR1]] : !torch.vtensor<[4,7],f32>, !torch.vtensor<[1,7],f32> -> !torch.vtensor<[4,7],f32>
// CHECK:               %[[VAR15:.*]] = torch.aten.fft_fft %[[VAR14]], %[[NONE]], %[[INTM1]], %[[NONE]] : !torch.vtensor<[4,7],f32>, !torch.none, !torch.int, !torch.none -> !torch.vtensor<[4,4],complex<f32>>
// CHECK:               %[[VAR16:.*]] = torch.aten.unsqueeze %[[VAR15]], %[[INTM1]] : !torch.vtensor<[4,4],complex<f32>>, !torch.int -> !torch.vtensor<[4,4,1],complex<f32>>
// CHECK:               %[[VAR17:.*]] = torch.aten.slice_scatter %arg3, %[[VAR16]], %[[INTM1]], %arg2, %[[NONE]], %[[INT1]] : !torch.vtensor<[4,4,40],complex<f32>>, !torch.vtensor<[4,4,1],complex<f32>>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[4,4,40],complex<f32>>
// CHECK:               torch.prim.Loop.condition %[[TRUE]], iter(%[[VAR17]] : !torch.vtensor<[4,4,40],complex<f32>>)
// CHECK:             } : (!torch.int, !torch.bool, !torch.vtensor<[4,4,40],complex<f32>>) -> !torch.vtensor<[4,4,40],complex<f32>>
// CHECK:             return %[[VAR4]] : !torch.vtensor<[4,4,40],complex<f32>>
func.func @torch.aten.stft.center_2D(%arg0: !torch.vtensor<[4,46],f32>, %arg1: !torch.vtensor<[7],f32>) -> !torch.vtensor<[4,4,40],complex<f32>> {
  %padmode = torch.constant.str "reflect"
  %nfft = torch.constant.int 7
  %hoplen = torch.constant.int 1
  %winlen = torch.constant.int 7
  %cstfalse = torch.constant.bool false
  %csttrue = torch.constant.bool true
  %0 = torch.aten.stft.center %arg0, %nfft, %hoplen, %winlen, %arg1, %cstfalse, %padmode, %cstfalse, %cstfalse, %csttrue, %cstfalse : !torch.vtensor<[4,46],f32>, !torch.int, !torch.int, !torch.int, !torch.vtensor<[7],f32>, !torch.bool, !torch.str, !torch.bool, !torch.bool, !torch.bool, !torch.bool -> !torch.vtensor<[4,4,40],complex<f32>>
  return %0 : !torch.vtensor<[4,4,40],complex<f32>>
}


// -----


// CHECK-LABEL:   func.func @torch.aten.stft.center_2D_win_unk_size(
// CHECK-SAME:           %arg0: !torch.vtensor<[3,38],f32>, %arg1: !torch.vtensor<[?],f32>) -> !torch.vtensor<[3,4,32],complex<f32>> {
// CHECK-DAG:         %[[TRUE:.*]] = torch.constant.bool true
// CHECK-DAG:         %[[INT9:.*]] = torch.constant.int 9
// CHECK-DAG:         %[[INT3:.*]] = torch.constant.int 3
// CHECK-DAG:         %[[INT4:.*]] = torch.constant.int 4
// CHECK-DAG:         %[[INT32:.*]] = torch.constant.int 32
// CHECK-DAG:         %[[INT38:.*]] = torch.constant.int 38
// CHECK-DAG:         %float0.000000e00 = torch.constant.float 0.000000e+00
// CHECK-DAG:         %[[NONE:.*]] = torch.constant.none
// CHECK-DAG:         %[[INT1:.*]] = torch.constant.int 1
// CHECK-DAG:         %[[INTM1:.*]] = torch.constant.int -1
// CHECK-DAG:         %[[INT6:.*]] = torch.constant.int 6
// CHECK-DAG:         %[[INT7:.*]] = torch.constant.int 7
// CHECK-DAG:         %[[INT0:.*]] = torch.constant.int 0
// CHECK:             %[[VAR0:.*]] = torch.aten.size.int %arg1, %[[INT0]] : !torch.vtensor<[?],f32>, !torch.int -> !torch.int
// CHECK:             %[[VAR1:.*]] = torch.aten.eq.int %[[VAR0]], %[[INT6]] : !torch.int, !torch.int -> !torch.bool
// CHECK:             torch.runtime.assert %[[VAR1]], "window size should be equal to win_length"
// CHECK:             %[[VAR2:.*]] = torch.prim.ListConstruct %[[INT0]], %[[INT1]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR3:.*]] = torch.aten.constant_pad_nd %arg1, %[[VAR2]], %float0.000000e00 : !torch.vtensor<[?],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[7],f32>
// CHECK:             %[[VAR4:.*]] = torch.prim.ListConstruct %[[INT1]], %[[INT7]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR5:.*]] = torch.aten.view %[[VAR3]], %[[VAR4]] : !torch.vtensor<[7],f32>, !torch.list<int> -> !torch.vtensor<[1,7],f32>
// CHECK:             %[[VAR6:.*]] = torch.prim.ListConstruct %[[INT3]], %[[INT4]], %[[INT32]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR7:.*]] = torch.aten.empty.memory_format %[[VAR6]], %[[INT9]], %[[NONE]], %[[NONE]], %[[NONE]], %[[NONE]] : !torch.list<int>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[3,4,32],complex<f32>>
// CHECK:             %[[VAR8:.*]] = torch.prim.Loop %[[INT32]], %[[TRUE]], init(%[[VAR7]]) {
// CHECK:             ^bb0(%arg2: !torch.int, %arg3: !torch.vtensor<[3,4,32],complex<f32>>):
// CHECK:               %[[VAR9:.*]] = torch.aten.add.int %arg2, %[[INT7]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR10:.*]] = torch.prim.min.int %[[VAR9]], %[[INT38]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR11:.*]] = torch.aten.sub.int %[[VAR10]], %arg2 : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR12:.*]] = torch.aten.sub.int %[[INT7]], %[[VAR11]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR13:.*]] = torch.aten.add.int %arg2, %[[VAR11]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR14:.*]] = torch.aten.slice.Tensor %arg0, %[[INTM1]], %arg2, %[[VAR13]], %[[INT1]] : !torch.vtensor<[3,38],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[3,?],f32>
// CHECK:               %[[VAR15:.*]] = torch.prim.ListConstruct %[[INT0]], %[[VAR12]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:               %[[VAR16:.*]] = torch.aten.constant_pad_nd %[[VAR14]], %[[VAR15]], %float0.000000e00 : !torch.vtensor<[3,?],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[3,?],f32>
// CHECK:               %[[VAR17:.*]] = torch.tensor_static_info_cast %[[VAR16]] : !torch.vtensor<[3,?],f32> to !torch.vtensor<[3,7],f32>
// CHECK:               %[[VAR18:.*]] = torch.aten.mul.Tensor %[[VAR17]], %[[VAR5]] : !torch.vtensor<[3,7],f32>, !torch.vtensor<[1,7],f32> -> !torch.vtensor<[3,7],f32>
// CHECK:               %[[VAR19:.*]] = torch.aten.fft_fft %[[VAR18]], %[[NONE]], %[[INTM1]], %[[NONE]] : !torch.vtensor<[3,7],f32>, !torch.none, !torch.int, !torch.none -> !torch.vtensor<[3,4],complex<f32>>
// CHECK:               %[[VAR20:.*]] = torch.aten.unsqueeze %[[VAR19]], %[[INTM1]] : !torch.vtensor<[3,4],complex<f32>>, !torch.int -> !torch.vtensor<[3,4,1],complex<f32>>
// CHECK:               %[[VAR21:.*]] = torch.aten.slice_scatter %arg3, %[[VAR20]], %[[INTM1]], %arg2, %[[NONE]], %[[INT1]] : !torch.vtensor<[3,4,32],complex<f32>>, !torch.vtensor<[3,4,1],complex<f32>>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[3,4,32],complex<f32>>
// CHECK:               torch.prim.Loop.condition %[[TRUE]], iter(%[[VAR21]] : !torch.vtensor<[3,4,32],complex<f32>>)
// CHECK:             } : (!torch.int, !torch.bool, !torch.vtensor<[3,4,32],complex<f32>>) -> !torch.vtensor<[3,4,32],complex<f32>>
// CHECK:             return %[[VAR8]] : !torch.vtensor<[3,4,32],complex<f32>>
func.func @torch.aten.stft.center_2D_win_unk_size(%arg0: !torch.vtensor<[3,38],f32>, %arg1: !torch.vtensor<[?],f32>) -> !torch.vtensor<[3,4,32],complex<f32>> {
  %padmode = torch.constant.str "reflect"
  %nfft = torch.constant.int 7
  %hoplen = torch.constant.int 1
  %winlen = torch.constant.int 6
  %cstfalse = torch.constant.bool false
  %csttrue = torch.constant.bool true
  %0 = torch.aten.stft.center %arg0, %nfft, %hoplen, %winlen, %arg1, %cstfalse, %padmode, %cstfalse, %cstfalse, %csttrue, %cstfalse : !torch.vtensor<[3,38],f32>, !torch.int, !torch.int, !torch.int, !torch.vtensor<[?],f32>, !torch.bool, !torch.str, !torch.bool, !torch.bool, !torch.bool, !torch.bool -> !torch.vtensor<[3,4,32],complex<f32>>
  return %0 : !torch.vtensor<[3,4,32],complex<f32>>
}


// -----


// CHECK-LABEL:   func.func @torch.aten.stft.center_2D_no_window(
// CHECK-SAME:           %arg0: !torch.vtensor<[2,32],f32>) -> !torch.vtensor<[2,5,25],complex<f32>> {
// CHECK-DAG:         %[[TRUE:.*]] = torch.constant.bool true
// CHECK-DAG:         %[[INT9:.*]] = torch.constant.int 9
// CHECK-DAG:         %[[INT8:.*]] = torch.constant.int 8
// CHECK-DAG:         %[[INT0:.*]] = torch.constant.int 0
// CHECK-DAG:         %[[INTM1:.*]] = torch.constant.int -1
// CHECK-DAG:         %[[INT1:.*]] = torch.constant.int 1
// CHECK-DAG:         %[[NONE:.*]] = torch.constant.none
// CHECK-DAG:         %float0.000000e00 = torch.constant.float 0.000000e+00
// CHECK-DAG:         %[[INT32:.*]] = torch.constant.int 32
// CHECK-DAG:         %[[INT25:.*]] = torch.constant.int 25
// CHECK-DAG:         %[[INT5:.*]] = torch.constant.int 5
// CHECK-DAG:         %[[INT2:.*]] = torch.constant.int 2
// CHECK:             %[[VAR0:.*]] = torch.prim.ListConstruct %[[INT2]], %[[INT5]], %[[INT25]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR1:.*]] = torch.aten.empty.memory_format %[[VAR0]], %[[INT9]], %[[NONE]], %[[NONE]], %[[NONE]], %[[NONE]] : !torch.list<int>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2,5,25],complex<f32>>
// CHECK:             %[[VAR2:.*]] = torch.prim.Loop %[[INT25]], %[[TRUE]], init(%[[VAR1]]) {
// CHECK:             ^bb0(%arg1: !torch.int, %arg2: !torch.vtensor<[2,5,25],complex<f32>>):
// CHECK:               %[[VAR3:.*]] = torch.aten.add.int %arg1, %[[INT8]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR4:.*]] = torch.prim.min.int %[[VAR3]], %[[INT32]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR5:.*]] = torch.aten.sub.int %[[VAR4]], %arg1 : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR6:.*]] = torch.aten.sub.int %[[INT8]], %[[VAR5]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR7:.*]] = torch.aten.add.int %arg1, %[[VAR5]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR8:.*]] = torch.aten.slice.Tensor %arg0, %[[INTM1]], %arg1, %[[VAR7]], %[[INT1]] : !torch.vtensor<[2,32],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,?],f32>
// CHECK:               %[[VAR9:.*]] = torch.prim.ListConstruct %[[INT0]], %[[VAR6]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:               %[[VAR10:.*]] = torch.aten.constant_pad_nd %[[VAR8]], %[[VAR9]], %float0.000000e00 : !torch.vtensor<[2,?],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[2,?],f32>
// CHECK:               %[[VAR11:.*]] = torch.tensor_static_info_cast %[[VAR10]] : !torch.vtensor<[2,?],f32> to !torch.vtensor<[2,8],f32>
// CHECK:               %[[VAR12:.*]] = torch.aten.fft_fft %[[VAR11]], %[[NONE]], %[[INTM1]], %[[NONE]] : !torch.vtensor<[2,8],f32>, !torch.none, !torch.int, !torch.none -> !torch.vtensor<[2,5],complex<f32>>
// CHECK:               %[[VAR13:.*]] = torch.aten.unsqueeze %[[VAR12]], %[[INTM1]] : !torch.vtensor<[2,5],complex<f32>>, !torch.int -> !torch.vtensor<[2,5,1],complex<f32>>
// CHECK:               %[[VAR14:.*]] = torch.aten.slice_scatter %arg2, %[[VAR13]], %[[INTM1]], %arg1, %[[NONE]], %[[INT1]] : !torch.vtensor<[2,5,25],complex<f32>>, !torch.vtensor<[2,5,1],complex<f32>>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[2,5,25],complex<f32>>
// CHECK:               torch.prim.Loop.condition %[[TRUE]], iter(%[[VAR14]] : !torch.vtensor<[2,5,25],complex<f32>>)
// CHECK:             } : (!torch.int, !torch.bool, !torch.vtensor<[2,5,25],complex<f32>>) -> !torch.vtensor<[2,5,25],complex<f32>>
// CHECK:             return %[[VAR2]] : !torch.vtensor<[2,5,25],complex<f32>>
func.func @torch.aten.stft.center_2D_no_window(%arg0: !torch.vtensor<[2,32],f32>) -> !torch.vtensor<[2,5,25],complex<f32>> {
  %padmode = torch.constant.str "reflect"
  %nfft = torch.constant.int 8
  %hoplen = torch.constant.int 1
  %cstfalse = torch.constant.bool false
  %csttrue = torch.constant.bool true
  %cstnone = torch.constant.none
  %0 = torch.aten.stft.center %arg0, %nfft, %hoplen, %cstnone, %cstnone, %cstfalse, %padmode, %cstfalse, %cstfalse, %csttrue, %cstfalse : !torch.vtensor<[2,32],f32>, !torch.int, !torch.int, !torch.none, !torch.none, !torch.bool, !torch.str, !torch.bool, !torch.bool, !torch.bool, !torch.bool -> !torch.vtensor<[2,5,25],complex<f32>>
  return %0 : !torch.vtensor<[2,5,25],complex<f32>>
}


// -----


// CHECK-LABEL:   func.func @torch.aten.stft.center_2D_hop_length_2(
// CHECK-SAME:           %arg0: !torch.vtensor<[2,61],f32>, %arg1: !torch.vtensor<[8],f32>) -> !torch.vtensor<[2,5,27],complex<f32>> {
// CHECK-DAG:         %[[TRUE:.*]] = torch.constant.bool true
// CHECK-DAG:         %[[INT9:.*]] = torch.constant.int 9
// CHECK-DAG:         %[[INT5:.*]] = torch.constant.int 5
// CHECK-DAG:         %[[INT8:.*]] = torch.constant.int 8
// CHECK-DAG:         %[[INT2:.*]] = torch.constant.int 2
// CHECK-DAG:         %[[INT0:.*]] = torch.constant.int 0
// CHECK-DAG:         %[[INTM1:.*]] = torch.constant.int -1
// CHECK-DAG:         %[[INT1:.*]] = torch.constant.int 1
// CHECK-DAG:         %[[NONE:.*]] = torch.constant.none
// CHECK-DAG:         %float0.000000e00 = torch.constant.float 0.000000e+00
// CHECK-DAG:         %[[INT61:.*]] = torch.constant.int 61
// CHECK-DAG:         %[[INT27:.*]] = torch.constant.int 27
// CHECK:             %[[VAR0:.*]] = torch.prim.ListConstruct %[[INT1]], %[[INT8]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR1:.*]] = torch.aten.view %arg1, %[[VAR0]] : !torch.vtensor<[8],f32>, !torch.list<int> -> !torch.vtensor<[1,8],f32>
// CHECK:             %[[VAR2:.*]] = torch.prim.ListConstruct %[[INT2]], %[[INT5]], %[[INT27]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR3:.*]] = torch.aten.empty.memory_format %[[VAR2]], %[[INT9]], %[[NONE]], %[[NONE]], %[[NONE]], %[[NONE]] : !torch.list<int>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2,5,27],complex<f32>>
// CHECK:             %[[VAR4:.*]] = torch.prim.Loop %[[INT27]], %[[TRUE]], init(%[[VAR3]]) {
// CHECK:             ^bb0(%arg2: !torch.int, %arg3: !torch.vtensor<[2,5,27],complex<f32>>):
// CHECK:               %[[VAR5:.*]] = torch.aten.mul.int %arg2, %[[INT2]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR6:.*]] = torch.aten.add.int %[[VAR5]], %[[INT8]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR7:.*]] = torch.prim.min.int %[[VAR6]], %[[INT61]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR8:.*]] = torch.aten.sub.int %[[VAR7]], %[[VAR5]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR9:.*]] = torch.aten.sub.int %[[INT8]], %[[VAR8]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR10:.*]] = torch.aten.add.int %[[VAR5]], %[[VAR8]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR11:.*]] = torch.aten.slice.Tensor %arg0, %[[INTM1]], %[[VAR5]], %[[VAR10]], %[[INT1]] : !torch.vtensor<[2,61],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,?],f32>
// CHECK:               %[[VAR12:.*]] = torch.prim.ListConstruct %[[INT0]], %[[VAR9]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:               %[[VAR13:.*]] = torch.aten.constant_pad_nd %[[VAR11]], %[[VAR12]], %float0.000000e00 : !torch.vtensor<[2,?],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[2,?],f32>
// CHECK:               %[[VAR14:.*]] = torch.tensor_static_info_cast %[[VAR13]] : !torch.vtensor<[2,?],f32> to !torch.vtensor<[2,8],f32>
// CHECK:               %[[VAR15:.*]] = torch.aten.mul.Tensor %[[VAR14]], %[[VAR1]] : !torch.vtensor<[2,8],f32>, !torch.vtensor<[1,8],f32> -> !torch.vtensor<[2,8],f32>
// CHECK:               %[[VAR16:.*]] = torch.aten.fft_fft %[[VAR15]], %[[NONE]], %[[INTM1]], %[[NONE]] : !torch.vtensor<[2,8],f32>, !torch.none, !torch.int, !torch.none -> !torch.vtensor<[2,5],complex<f32>>
// CHECK:               %[[VAR17:.*]] = torch.aten.unsqueeze %[[VAR16]], %[[INTM1]] : !torch.vtensor<[2,5],complex<f32>>, !torch.int -> !torch.vtensor<[2,5,1],complex<f32>>
// CHECK:               %[[VAR18:.*]] = torch.aten.slice_scatter %arg3, %[[VAR17]], %[[INTM1]], %arg2, %[[NONE]], %[[INT1]] : !torch.vtensor<[2,5,27],complex<f32>>, !torch.vtensor<[2,5,1],complex<f32>>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[2,5,27],complex<f32>>
// CHECK:               torch.prim.Loop.condition %[[TRUE]], iter(%[[VAR18]] : !torch.vtensor<[2,5,27],complex<f32>>)
// CHECK:             } : (!torch.int, !torch.bool, !torch.vtensor<[2,5,27],complex<f32>>) -> !torch.vtensor<[2,5,27],complex<f32>>
// CHECK:             return %[[VAR4]] : !torch.vtensor<[2,5,27],complex<f32>>
func.func @torch.aten.stft.center_2D_hop_length_2(%arg0: !torch.vtensor<[2,61],f32>, %arg1: !torch.vtensor<[8],f32>) -> !torch.vtensor<[2,5,27],complex<f32>> {
  %padmode = torch.constant.str "reflect"
  %nfft = torch.constant.int 8
  %hoplen = torch.constant.int 2
  %winlen = torch.constant.int 8
  %cstfalse = torch.constant.bool false
  %csttrue = torch.constant.bool true
  %0 = torch.aten.stft.center %arg0, %nfft, %hoplen, %winlen, %arg1, %cstfalse, %padmode, %cstfalse, %cstfalse, %csttrue, %cstfalse : !torch.vtensor<[2,61],f32>, !torch.int, !torch.int, !torch.int, !torch.vtensor<[8],f32>, !torch.bool, !torch.str, !torch.bool, !torch.bool, !torch.bool, !torch.bool -> !torch.vtensor<[2,5,27],complex<f32>>
  return %0 : !torch.vtensor<[2,5,27],complex<f32>>
}


// -----


// CHECK-LABEL:   func.func @torch.aten.stft.center_2D_window_pad_left(
// CHECK-SAME:           %arg0: !torch.vtensor<[2,68],f32>, %arg1: !torch.vtensor<[6],f32>) -> !torch.vtensor<[2,4,31],complex<f32>> {
// CHECK-DAG:         %[[TRUE:.*]] = torch.constant.bool true
// CHECK-DAG:         %[[INT9:.*]] = torch.constant.int 9
// CHECK-DAG:         %[[INT4:.*]] = torch.constant.int 4
// CHECK-DAG:         %[[INT7:.*]] = torch.constant.int 7
// CHECK-DAG:         %[[INT2:.*]] = torch.constant.int 2
// CHECK-DAG:         %[[INT0:.*]] = torch.constant.int 0
// CHECK-DAG:         %[[INTM1:.*]] = torch.constant.int -1
// CHECK-DAG:         %[[INT1:.*]] = torch.constant.int 1
// CHECK-DAG:         %[[NONE:.*]] = torch.constant.none
// CHECK-DAG:         %float0.000000e00 = torch.constant.float 0.000000e+00
// CHECK-DAG:         %[[INT68:.*]] = torch.constant.int 68
// CHECK-DAG:         %[[INT31:.*]] = torch.constant.int 31
// CHECK:             %[[VAR0:.*]] = torch.prim.ListConstruct %[[INT0]], %[[INT1]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR1:.*]] = torch.aten.constant_pad_nd %arg1, %[[VAR0]], %float0.000000e00 : !torch.vtensor<[6],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[7],f32>
// CHECK:             %[[VAR2:.*]] = torch.prim.ListConstruct %[[INT1]], %[[INT7]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR3:.*]] = torch.aten.view %[[VAR1]], %[[VAR2]] : !torch.vtensor<[7],f32>, !torch.list<int> -> !torch.vtensor<[1,7],f32>
// CHECK:             %[[VAR4:.*]] = torch.prim.ListConstruct %[[INT2]], %[[INT4]], %[[INT31]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR5:.*]] = torch.aten.empty.memory_format %[[VAR4]], %[[INT9]], %[[NONE]], %[[NONE]], %[[NONE]], %[[NONE]] : !torch.list<int>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2,4,31],complex<f32>>
// CHECK:             %[[VAR6:.*]] = torch.prim.Loop %[[INT31]], %[[TRUE]], init(%[[VAR5]]) {
// CHECK:             ^bb0(%arg2: !torch.int, %arg3: !torch.vtensor<[2,4,31],complex<f32>>):
// CHECK:               %[[VAR7:.*]] = torch.aten.mul.int %arg2, %[[INT2]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR8:.*]] = torch.aten.add.int %[[VAR7]], %[[INT7]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR9:.*]] = torch.prim.min.int %[[VAR8]], %[[INT68]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR10:.*]] = torch.aten.sub.int %[[VAR9]], %[[VAR7]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR11:.*]] = torch.aten.sub.int %[[INT7]], %[[VAR10]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR12:.*]] = torch.aten.add.int %[[VAR7]], %[[VAR10]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR13:.*]] = torch.aten.slice.Tensor %arg0, %[[INTM1]], %[[VAR7]], %[[VAR12]], %[[INT1]] : !torch.vtensor<[2,68],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,?],f32>
// CHECK:               %[[VAR14:.*]] = torch.prim.ListConstruct %[[INT0]], %[[VAR11]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:               %[[VAR15:.*]] = torch.aten.constant_pad_nd %[[VAR13]], %[[VAR14]], %float0.000000e00 : !torch.vtensor<[2,?],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[2,?],f32>
// CHECK:               %[[VAR16:.*]] = torch.tensor_static_info_cast %[[VAR15]] : !torch.vtensor<[2,?],f32> to !torch.vtensor<[2,7],f32>
// CHECK:               %[[VAR17:.*]] = torch.aten.mul.Tensor %[[VAR16]], %[[VAR3]] : !torch.vtensor<[2,7],f32>, !torch.vtensor<[1,7],f32> -> !torch.vtensor<[2,7],f32>
// CHECK:               %[[VAR18:.*]] = torch.aten.fft_fft %[[VAR17]], %[[NONE]], %[[INTM1]], %[[NONE]] : !torch.vtensor<[2,7],f32>, !torch.none, !torch.int, !torch.none -> !torch.vtensor<[2,4],complex<f32>>
// CHECK:               %[[VAR19:.*]] = torch.aten.unsqueeze %[[VAR18]], %[[INTM1]] : !torch.vtensor<[2,4],complex<f32>>, !torch.int -> !torch.vtensor<[2,4,1],complex<f32>>
// CHECK:               %[[VAR20:.*]] = torch.aten.slice_scatter %arg3, %[[VAR19]], %[[INTM1]], %arg2, %[[NONE]], %[[INT1]] : !torch.vtensor<[2,4,31],complex<f32>>, !torch.vtensor<[2,4,1],complex<f32>>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[2,4,31],complex<f32>>
// CHECK:               torch.prim.Loop.condition %[[TRUE]], iter(%[[VAR20]] : !torch.vtensor<[2,4,31],complex<f32>>)
// CHECK:             } : (!torch.int, !torch.bool, !torch.vtensor<[2,4,31],complex<f32>>) -> !torch.vtensor<[2,4,31],complex<f32>>
// CHECK:             return %[[VAR6]] : !torch.vtensor<[2,4,31],complex<f32>>
func.func @torch.aten.stft.center_2D_window_pad_left(%arg0: !torch.vtensor<[2,68],f32>, %arg1: !torch.vtensor<[6],f32>) -> !torch.vtensor<[2,4,31],complex<f32>> {
  %padmode = torch.constant.str "reflect"
  %nfft = torch.constant.int 7
  %hoplen = torch.constant.int 2
  %winlen = torch.constant.int 6
  %cstfalse = torch.constant.bool false
  %csttrue = torch.constant.bool true
  %0 = torch.aten.stft.center %arg0, %nfft, %hoplen, %winlen, %arg1, %cstfalse, %padmode, %cstfalse, %cstfalse, %csttrue, %cstfalse : !torch.vtensor<[2,68],f32>, !torch.int, !torch.int, !torch.int, !torch.vtensor<[6],f32>, !torch.bool, !torch.str, !torch.bool, !torch.bool, !torch.bool, !torch.bool -> !torch.vtensor<[2,4,31],complex<f32>>
  return %0 : !torch.vtensor<[2,4,31],complex<f32>>
}


// -----


// CHECK-LABEL:   func.func @torch.aten.stft.center_2D_hop_length_3_window_pad_both(
// CHECK-SAME:           %arg0: !torch.vtensor<[3,90],f32>, %arg1: !torch.vtensor<[8],f32>) -> !torch.vtensor<[3,6,27],complex<f32>> {
// CHECK-DAG:         %[[TRUE:.*]] = torch.constant.bool true
// CHECK-DAG:         %[[INT9:.*]] = torch.constant.int 9
// CHECK-DAG:         %[[INT6:.*]] = torch.constant.int 6
// CHECK-DAG:         %[[INT10:.*]] = torch.constant.int 10
// CHECK-DAG:         %[[INT3:.*]] = torch.constant.int 3
// CHECK-DAG:         %[[INT0:.*]] = torch.constant.int 0
// CHECK-DAG:         %[[INTM1:.*]] = torch.constant.int -1
// CHECK-DAG:         %[[INT1:.*]] = torch.constant.int 1
// CHECK-DAG:         %[[NONE:.*]] = torch.constant.none
// CHECK-DAG:         %float0.000000e00 = torch.constant.float 0.000000e+00
// CHECK-DAG:         %[[INT90:.*]] = torch.constant.int 90
// CHECK-DAG:         %[[INT27:.*]] = torch.constant.int 27
// CHECK:             %[[VAR0:.*]] = torch.prim.ListConstruct %[[INT1]], %[[INT1]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR1:.*]] = torch.aten.constant_pad_nd %arg1, %[[VAR0]], %float0.000000e00 : !torch.vtensor<[8],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[10],f32>
// CHECK:             %[[VAR2:.*]] = torch.prim.ListConstruct %[[INT1]], %[[INT10]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR3:.*]] = torch.aten.view %[[VAR1]], %[[VAR2]] : !torch.vtensor<[10],f32>, !torch.list<int> -> !torch.vtensor<[1,10],f32>
// CHECK:             %[[VAR4:.*]] = torch.prim.ListConstruct %[[INT3]], %[[INT6]], %[[INT27]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:             %[[VAR5:.*]] = torch.aten.empty.memory_format %[[VAR4]], %[[INT9]], %[[NONE]], %[[NONE]], %[[NONE]], %[[NONE]] : !torch.list<int>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[3,6,27],complex<f32>>
// CHECK:             %[[VAR6:.*]] = torch.prim.Loop %[[INT27]], %[[TRUE]], init(%[[VAR5]]) {
// CHECK:             ^bb0(%arg2: !torch.int, %arg3: !torch.vtensor<[3,6,27],complex<f32>>):
// CHECK:               %[[VAR7:.*]] = torch.aten.mul.int %arg2, %[[INT3]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR8:.*]] = torch.aten.add.int %[[VAR7]], %[[INT10]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR9:.*]] = torch.prim.min.int %[[VAR8]], %[[INT90]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR10:.*]] = torch.aten.sub.int %[[VAR9]], %[[VAR7]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR11:.*]] = torch.aten.sub.int %[[INT10]], %[[VAR10]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR12:.*]] = torch.aten.add.int %[[VAR7]], %[[VAR10]] : !torch.int, !torch.int -> !torch.int
// CHECK:               %[[VAR13:.*]] = torch.aten.slice.Tensor %arg0, %[[INTM1]], %[[VAR7]], %[[VAR12]], %[[INT1]] : !torch.vtensor<[3,90],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[3,?],f32>
// CHECK:               %[[VAR14:.*]] = torch.prim.ListConstruct %[[INT0]], %[[VAR11]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:               %[[VAR15:.*]] = torch.aten.constant_pad_nd %[[VAR13]], %[[VAR14]], %float0.000000e00 : !torch.vtensor<[3,?],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[3,?],f32>
// CHECK:               %[[VAR16:.*]] = torch.tensor_static_info_cast %[[VAR15]] : !torch.vtensor<[3,?],f32> to !torch.vtensor<[3,10],f32>
// CHECK:               %[[VAR17:.*]] = torch.aten.mul.Tensor %[[VAR16]], %[[VAR3]] : !torch.vtensor<[3,10],f32>, !torch.vtensor<[1,10],f32> -> !torch.vtensor<[3,10],f32>
// CHECK:               %[[VAR18:.*]] = torch.aten.fft_fft %[[VAR17]], %[[NONE]], %[[INTM1]], %[[NONE]] : !torch.vtensor<[3,10],f32>, !torch.none, !torch.int, !torch.none -> !torch.vtensor<[3,6],complex<f32>>
// CHECK:               %[[VAR19:.*]] = torch.aten.unsqueeze %[[VAR18]], %[[INTM1]] : !torch.vtensor<[3,6],complex<f32>>, !torch.int -> !torch.vtensor<[3,6,1],complex<f32>>
// CHECK:               %[[VAR20:.*]] = torch.aten.slice_scatter %arg3, %[[VAR19]], %[[INTM1]], %arg2, %[[NONE]], %[[INT1]] : !torch.vtensor<[3,6,27],complex<f32>>, !torch.vtensor<[3,6,1],complex<f32>>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[3,6,27],complex<f32>>
// CHECK:               torch.prim.Loop.condition %[[TRUE]], iter(%[[VAR20]] : !torch.vtensor<[3,6,27],complex<f32>>)
// CHECK:             } : (!torch.int, !torch.bool, !torch.vtensor<[3,6,27],complex<f32>>) -> !torch.vtensor<[3,6,27],complex<f32>>
// CHECK:             return %[[VAR6]] : !torch.vtensor<[3,6,27],complex<f32>>
func.func @torch.aten.stft.center_2D_hop_length_3_window_pad_both(%arg0: !torch.vtensor<[3,90],f32>, %arg1: !torch.vtensor<[8],f32>) -> !torch.vtensor<[3,6,27],complex<f32>> {
  %padmode = torch.constant.str "reflect"
  %nfft = torch.constant.int 10
  %hoplen = torch.constant.int 3
  %winlen = torch.constant.int 8
  %cstfalse = torch.constant.bool false
  %csttrue = torch.constant.bool true
  %0 = torch.aten.stft.center %arg0, %nfft, %hoplen, %winlen, %arg1, %cstfalse, %padmode, %cstfalse, %cstfalse, %csttrue, %cstfalse : !torch.vtensor<[3,90],f32>, !torch.int, !torch.int, !torch.int, !torch.vtensor<[8],f32>, !torch.bool, !torch.str, !torch.bool, !torch.bool, !torch.bool, !torch.bool -> !torch.vtensor<[3,6,27],complex<f32>>
  return %0 : !torch.vtensor<[3,6,27],complex<f32>>
}


// -----


// CHECK-LABEL: func.func @batch_norm_fp16_opmath
// CHECK-COUNT-5: torch.aten.to.dtype
// CHECK-NOT: torch.aten.to.dtype
// CHECK: torch.aten.rsqrt {{.*}} -> !torch.vtensor<[1,2,1],f32>
// CHECK: %[[RESULT:.*]] = torch.aten.to.dtype {{.*}} -> !torch.vtensor<[2,2,3],f16>
// CHECK: return %[[RESULT]] : !torch.vtensor<[2,2,3],f16>
func.func @batch_norm_fp16_opmath(
    %input: !torch.vtensor<[2,2,3],f16>,
    %weight: !torch.vtensor<[2],f16>,
    %bias: !torch.vtensor<[2],f16>,
    %running_mean: !torch.vtensor<[2],f16>,
    %running_var: !torch.vtensor<[2],f16>)
    -> !torch.vtensor<[2,2,3],f16> {
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %momentum = torch.constant.float 1.000000e-01
  %eps = torch.constant.float 5.000000e-01
  %0 = torch.aten.batch_norm %input, %weight, %bias, %running_mean, %running_var, %false, %momentum, %eps, %true : !torch.vtensor<[2,2,3],f16>, !torch.vtensor<[2],f16>, !torch.vtensor<[2],f16>, !torch.vtensor<[2],f16>, !torch.vtensor<[2],f16>, !torch.bool, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<[2,2,3],f16>
  return %0 : !torch.vtensor<[2,2,3],f16>
}

// -----

// CHECK-LABEL:  func.func @native_layer_norm(
// CHECK-SAME:          %[[ARG0:.*]]: !torch.vtensor<[1,56,56,96],f32>, %[[ARG1:.*]]: !torch.list<int>, %[[ARG2:.*]]: !torch.vtensor<[96],f32>, %[[ARG3:.*]]: !torch.vtensor<[96],f32>, %[[ARG4:.*]]: !torch.float) -> (!torch.vtensor<[1,56,56,96],f32>, !torch.vtensor<[1,56,56,1],f32>, !torch.vtensor<[1,56,56,1],f32>) {
// CHECK-DAG:      %[[INT96:.*]] = torch.constant.int 96
// CHECK-DAG:      %[[INT56:.*]] = torch.constant.int 56
// CHECK-DAG:      %[[NONE:.*]] = torch.constant.none
// CHECK-DAG:      %[[TRUE:.*]] = torch.constant.bool true
// CHECK-DAG:      %[[INT1:.*]] = torch.constant.int 1
// CHECK:          %[[VAR0:.*]] = torch.prim.ListConstruct  : () -> !torch.list<int>
// CHECK:          %[[VAR1:.*]] = torch.aten.sum.dim_IntList %[[ARG0]], %[[VAR0]], %[[TRUE]], %[[NONE]] : !torch.vtensor<[1,56,56,96],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[1,56,56,1],f32>
// CHECK:          %[[VAR2:.*]] = torch.aten.numel %[[ARG0]] : !torch.vtensor<[1,56,56,96],f32> -> !torch.int
// CHECK:          %[[VAR3:.*]] = torch.aten.div.Scalar %[[VAR1]], %[[VAR2]] : !torch.vtensor<[1,56,56,1],f32>, !torch.int -> !torch.vtensor<[1,56,56,1],f32>
// CHECK:          %[[VAR4:.*]] = torch.prim.ListConstruct %int1, %int56, %int56, %int96 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:          %[[VAR5:.*]] = torch.aten.broadcast_to %[[VAR3]], %[[VAR4]] : !torch.vtensor<[1,56,56,1],f32>, !torch.list<int> -> !torch.vtensor<[1,56,56,96],f32>
// CHECK:          %[[VAR6:.*]] = torch.aten.sub.Tensor %[[ARG0]], %[[VAR5]], %int1 : !torch.vtensor<[1,56,56,96],f32>, !torch.vtensor<[1,56,56,96],f32>, !torch.int -> !torch.vtensor<[1,56,56,96],f32>
// CHECK:          %[[VAR7:.*]] = torch.aten.mul.Tensor %[[VAR6]], %[[VAR6]] : !torch.vtensor<[1,56,56,96],f32>, !torch.vtensor<[1,56,56,96],f32> -> !torch.vtensor<[1,56,56,96],f32>
// CHECK:          %[[VAR8:.*]] = torch.aten.sum.dim_IntList %[[VAR7]], %0, %true, %none : !torch.vtensor<[1,56,56,96],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[1,56,56,1],f32>
// CHECK:          %[[VAR9:.*]] = torch.aten.numel %7 : !torch.vtensor<[1,56,56,96],f32> -> !torch.int
// CHECK:          %[[VAR10:.*]] = torch.aten.div.Scalar %[[VAR8]], %[[VAR9]] : !torch.vtensor<[1,56,56,1],f32>, !torch.int -> !torch.vtensor<[1,56,56,1],f32>
// CHECK:          %[[VAR11:.*]] = torch.aten.add.Scalar %[[VAR10]], %[[ARG4]], %int1 : !torch.vtensor<[1,56,56,1],f32>, !torch.float, !torch.int -> !torch.vtensor<[1,56,56,1],f32>
// CHECK:          %[[VAR12:.*]] = torch.aten.rsqrt %[[VAR11]] : !torch.vtensor<[1,56,56,1],f32> -> !torch.vtensor<[1,56,56,1],f32>
// CHECK:          %[[VAR13:.*]] = torch.prim.ListConstruct %int1, %int56, %int56, %int96 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:          %[[VAR14:.*]] = torch.aten.broadcast_to %[[VAR12]], %[[VAR13]] : !torch.vtensor<[1,56,56,1],f32>, !torch.list<int> -> !torch.vtensor<[1,56,56,96],f32>
// CHECK:          %[[VAR15:.*]] = torch.aten.mul.Tensor %[[VAR6]], %[[VAR14]] : !torch.vtensor<[1,56,56,96],f32>, !torch.vtensor<[1,56,56,96],f32> -> !torch.vtensor<[1,56,56,96],f32>
// CHECK:          %[[VAR16:.*]] = torch.aten.mul.Tensor %[[VAR15]], %[[ARG2]] : !torch.vtensor<[1,56,56,96],f32>, !torch.vtensor<[96],f32> -> !torch.vtensor<[1,56,56,96],f32>
// CHECK:          %[[VAR17:.*]] = torch.aten.add.Tensor %[[VAR16]], %[[ARG3]], %int1 : !torch.vtensor<[1,56,56,96],f32>, !torch.vtensor<[96],f32>, !torch.int -> !torch.vtensor<[1,56,56,96],f32>
// CHECK:          return %[[VAR17]], %[[VAR3]], %[[VAR12]] : !torch.vtensor<[1,56,56,96],f32>, !torch.vtensor<[1,56,56,1],f32>, !torch.vtensor<[1,56,56,1],f32>
func.func @native_layer_norm(%input: !torch.vtensor<[1,56,56,96],f32>, %normalized_shape: !torch.list<int>, %weight: !torch.vtensor<[96],f32>, %bias: !torch.vtensor<[96],f32>, %eps: !torch.float) -> (!torch.vtensor<[1,56,56,96],f32>, !torch.vtensor<[1,56,56,1],f32>, !torch.vtensor<[1,56,56,1],f32>) {
  %result, %mean, %rstd = torch.aten.native_layer_norm %input, %normalized_shape, %weight, %bias, %eps : !torch.vtensor<[1,56,56,96],f32>, !torch.list<int>, !torch.vtensor<[96],f32>, !torch.vtensor<[96],f32>, !torch.float -> !torch.vtensor<[1,56,56,96],f32>, !torch.vtensor<[1,56,56,1],f32>, !torch.vtensor<[1,56,56,1],f32>
  return %result, %mean, %rstd : !torch.vtensor<[1,56,56,96],f32>, !torch.vtensor<[1,56,56,1],f32>, !torch.vtensor<[1,56,56,1],f32>
}


// -----


// CHECK-LABEL:  func.func @native_layer_norm_mixed_dtypes(
// CHECK-SAME:          %[[ARG0:.*]]: !torch.vtensor<[1,56,56,96],bf16>, %[[ARG1:.*]]: !torch.list<int>, %[[ARG2:.*]]: !torch.vtensor<[96],bf16>, %[[ARG3:.*]]: !torch.vtensor<[96],bf16>, %[[ARG4:.*]]: !torch.float) -> (!torch.vtensor<[1,56,56,96],bf16>, !torch.vtensor<[1,56,56,1],f32>, !torch.vtensor<[1,56,56,1],f32>) {
// CHECK-DAG:      %[[INT96:.*]] = torch.constant.int 96
// CHECK-DAG:      %[[INT56:.*]] = torch.constant.int 56
// CHECK-DAG:      %[[INT15:.*]] = torch.constant.int 15
// CHECK-DAG:      %[[FALSE:.*]] = torch.constant.bool false
// CHECK-DAG:      %[[NONE:.*]] = torch.constant.none
// CHECK-DAG:      %[[TRUE:.*]] = torch.constant.bool true
// CHECK-DAG:      %[[INT1:.*]] = torch.constant.int 1
// CHECK:          %[[VAR0:.*]] = torch.prim.ListConstruct  : () -> !torch.list<int>
// CHECK:          %[[VAR1:.*]] = torch.aten.sum.dim_IntList %[[ARG0]], %[[VAR0]], %[[TRUE]], %[[NONE]] : !torch.vtensor<[1,56,56,96],bf16>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[1,56,56,1],f32>
// CHECK:          %[[VAR2:.*]] = torch.aten.numel %[[ARG0]] : !torch.vtensor<[1,56,56,96],bf16> -> !torch.int
// CHECK:          %[[VAR3:.*]] = torch.aten.div.Scalar %[[VAR1]], %[[VAR2]] : !torch.vtensor<[1,56,56,1],f32>, !torch.int -> !torch.vtensor<[1,56,56,1],f32>
// CHECK:          %[[VAR4:.*]] = torch.aten.to.dtype %[[VAR3]], %[[INT15]], %[[FALSE]], %[[FALSE]], %[[NONE]] : !torch.vtensor<[1,56,56,1],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,56,56,1],bf16>
// CHECK:          %[[VAR5:.*]] = torch.prim.ListConstruct %int1, %int56, %int56, %int96 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:          %[[VAR6:.*]] = torch.aten.broadcast_to %[[VAR4]], %[[VAR5]] : !torch.vtensor<[1,56,56,1],bf16>, !torch.list<int> -> !torch.vtensor<[1,56,56,96],bf16>
// CHECK:          %[[VAR7:.*]] = torch.aten.sub.Tensor %[[ARG0]], %[[VAR6]], %int1 : !torch.vtensor<[1,56,56,96],bf16>, !torch.vtensor<[1,56,56,96],bf16>, !torch.int -> !torch.vtensor<[1,56,56,96],bf16>
// CHECK:          %[[VAR8:.*]] = torch.aten.mul.Tensor %[[VAR7]], %[[VAR7]] : !torch.vtensor<[1,56,56,96],bf16>, !torch.vtensor<[1,56,56,96],bf16> -> !torch.vtensor<[1,56,56,96],bf16>
// CHECK:          %[[VAR9:.*]] = torch.aten.sum.dim_IntList %[[VAR8]], %0, %true, %none : !torch.vtensor<[1,56,56,96],bf16>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[1,56,56,1],f32>
// CHECK:          %[[VAR10:.*]] = torch.aten.numel %8 : !torch.vtensor<[1,56,56,96],bf16> -> !torch.int
// CHECK:          %[[VAR11:.*]] = torch.aten.div.Scalar %[[VAR9]], %[[VAR10]] : !torch.vtensor<[1,56,56,1],f32>, !torch.int -> !torch.vtensor<[1,56,56,1],f32>
// CHECK:          %[[VAR12:.*]] = torch.aten.add.Scalar %[[VAR11]], %[[ARG4]], %int1 : !torch.vtensor<[1,56,56,1],f32>, !torch.float, !torch.int -> !torch.vtensor<[1,56,56,1],f32>
// CHECK:          %[[VAR13:.*]] = torch.aten.rsqrt %[[VAR12]] : !torch.vtensor<[1,56,56,1],f32> -> !torch.vtensor<[1,56,56,1],f32>
// CHECK:          %[[VAR14:.*]] = torch.aten.to.dtype %[[VAR13]], %[[INT15]], %[[FALSE]], %[[FALSE]], %[[NONE]] : !torch.vtensor<[1,56,56,1],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,56,56,1],bf16>
// CHECK:          %[[VAR15:.*]] = torch.prim.ListConstruct %int1, %int56, %int56, %int96 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:          %[[VAR16:.*]] = torch.aten.broadcast_to %[[VAR14]], %[[VAR15]] : !torch.vtensor<[1,56,56,1],bf16>, !torch.list<int> -> !torch.vtensor<[1,56,56,96],bf16>
// CHECK:          %[[VAR17:.*]] = torch.aten.mul.Tensor %[[VAR7]], %[[VAR16]] : !torch.vtensor<[1,56,56,96],bf16>, !torch.vtensor<[1,56,56,96],bf16> -> !torch.vtensor<[1,56,56,96],bf16>
// CHECK:          %[[VAR18:.*]] = torch.aten.mul.Tensor %[[VAR17]], %[[ARG2]] : !torch.vtensor<[1,56,56,96],bf16>, !torch.vtensor<[96],bf16> -> !torch.vtensor<[1,56,56,96],bf16>
// CHECK:          %[[VAR19:.*]] = torch.aten.add.Tensor %[[VAR18]], %[[ARG3]], %int1 : !torch.vtensor<[1,56,56,96],bf16>, !torch.vtensor<[96],bf16>, !torch.int -> !torch.vtensor<[1,56,56,96],bf16>
// CHECK:          return %[[VAR19]], %[[VAR3]], %[[VAR13]] : !torch.vtensor<[1,56,56,96],bf16>, !torch.vtensor<[1,56,56,1],f32>, !torch.vtensor<[1,56,56,1],f32>
func.func @native_layer_norm_mixed_dtypes(%input: !torch.vtensor<[1,56,56,96],bf16>, %normalized_shape: !torch.list<int>, %weight: !torch.vtensor<[96],bf16>, %bias: !torch.vtensor<[96],bf16>, %eps: !torch.float) -> (!torch.vtensor<[1,56,56,96],bf16>, !torch.vtensor<[1,56,56,1],f32>, !torch.vtensor<[1,56,56,1],f32>) {
  %result, %mean, %rstd = torch.aten.native_layer_norm %input, %normalized_shape, %weight, %bias, %eps : !torch.vtensor<[1,56,56,96],bf16>, !torch.list<int>, !torch.vtensor<[96],bf16>, !torch.vtensor<[96],bf16>, !torch.float -> !torch.vtensor<[1,56,56,96],bf16>, !torch.vtensor<[1,56,56,1],f32>, !torch.vtensor<[1,56,56,1],f32>
  return %result, %mean, %rstd : !torch.vtensor<[1,56,56,96],bf16>, !torch.vtensor<[1,56,56,1],f32>, !torch.vtensor<[1,56,56,1],f32>
}

// -----

// InstanceNorm (fp16): spatial mean and variance use an f32 accumulator.
// CHECK-LABEL:  func.func @instance_norm_fp16(
// CHECK-SAME:          %[[ARG0:.*]]: !torch.vtensor<[1,2,4,4],f16>, %[[ARG1:.*]]: !torch.vtensor<[2],f16>, %[[ARG2:.*]]: !torch.vtensor<[2],f16>) -> !torch.vtensor<[1,2,4,4],f16> {
// CHECK-NOT: torch.aten.instance_norm
// CHECK-DAG:      %[[C6:.*]] = torch.constant.int 6
// CHECK-DAG:      %[[FALSE:.*]] = torch.constant.bool false
// CHECK-DAG:      %[[NONE:.*]] = torch.constant.none
// CHECK-DAG:      %[[C5:.*]] = torch.constant.int 5
// CHECK-DAG:      %[[C_HW:.*]] = torch.constant.int 16
// CHECK-DAG:      %[[C1:.*]] = torch.constant.int 1
// CHECK-DAG:      %[[C2:.*]] = torch.constant.int 2
// CHECK-DAG:      %[[C3:.*]] = torch.constant.int 3
// CHECK-DAG:      %[[C4:.*]] = torch.constant.int 4
// CHECK-DAG:      %[[C0:.*]] = torch.constant.int 0
// CHECK-DAG:      %[[TRUE:.*]] = torch.constant.bool true
// CHECK-DAG:      %[[EPS:.*]] = torch.constant.float 1.000000e-05
// CHECK:          %[[IN_F32:.*]] = torch.aten.to.dtype %[[ARG0]], %[[C6]], %[[FALSE]], %[[FALSE]], %[[NONE]] : !torch.vtensor<[1,2,4,4],f16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,2,4,4],f32>
// CHECK:          %[[W_F32:.*]] = torch.aten.to.dtype %[[ARG1]], %[[C6]], %[[FALSE]], %[[FALSE]], %[[NONE]] : !torch.vtensor<[2],f16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2],f32>
// CHECK:          %[[B_F32:.*]] = torch.aten.to.dtype %[[ARG2]], %[[C6]], %[[FALSE]], %[[FALSE]], %[[NONE]] : !torch.vtensor<[2],f16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2],f32>
// CHECK:          %[[DIMS:.*]] = torch.prim.ListConstruct %[[C2]], %[[C3]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK:          %[[SUM_MEAN:.*]] = torch.aten.sum.dim_IntList %[[IN_F32]], %[[DIMS]], %[[TRUE]], %[[NONE]] : !torch.vtensor<[1,2,4,4],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[MEAN:.*]] = torch.aten.div.Scalar %[[SUM_MEAN]], %[[C_HW]] : !torch.vtensor<[1,2,1,1],f32>, !torch.int -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[SHAPE444_0:.*]] = torch.prim.ListConstruct %[[C1]], %[[C2]], %[[C4]], %[[C4]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:          %[[MEAN_BC:.*]] = torch.aten.broadcast_to %[[MEAN]], %[[SHAPE444_0]] : !torch.vtensor<[1,2,1,1],f32>, !torch.list<int> -> !torch.vtensor<[1,2,4,4],f32>
// CHECK:          %[[CENTERED:.*]] = torch.aten.sub.Tensor %[[IN_F32]], %[[MEAN_BC]], %[[C1]] : !torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[1,2,4,4],f32>, !torch.int -> !torch.vtensor<[1,2,4,4],f32>
// CHECK:          %[[SQ:.*]] = torch.aten.mul.Tensor %[[CENTERED]], %[[CENTERED]] : !torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[1,2,4,4],f32> -> !torch.vtensor<[1,2,4,4],f32>
// CHECK:          %[[VAR_SUM:.*]] = torch.aten.sum.dim_IntList %[[SQ]], %[[DIMS]], %[[TRUE]], %[[NONE]] : !torch.vtensor<[1,2,4,4],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[VAR:.*]] = torch.aten.div.Scalar %[[VAR_SUM]], %[[C_HW]] : !torch.vtensor<[1,2,1,1],f32>, !torch.int -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[VAR_EPS:.*]] = torch.aten.add.Scalar %[[VAR]], %[[EPS]], %[[C1]] : !torch.vtensor<[1,2,1,1],f32>, !torch.float, !torch.int -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[RSQRT:.*]] = torch.aten.rsqrt %[[VAR_EPS]] : !torch.vtensor<[1,2,1,1],f32> -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[SHAPE444_1:.*]] = torch.prim.ListConstruct %[[C1]], %[[C2]], %[[C4]], %[[C4]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:          %[[RSQRT_BC:.*]] = torch.aten.broadcast_to %[[RSQRT]], %[[SHAPE444_1]] : !torch.vtensor<[1,2,1,1],f32>, !torch.list<int> -> !torch.vtensor<[1,2,4,4],f32>
// CHECK:          %[[NORM:.*]] = torch.aten.mul.Tensor %[[CENTERED]], %[[RSQRT_BC]] : !torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[1,2,4,4],f32> -> !torch.vtensor<[1,2,4,4],f32>
// CHECK:          %[[W_U0:.*]] = torch.aten.unsqueeze %[[W_F32]], %[[C0]] : !torch.vtensor<[2],f32>, !torch.int -> !torch.vtensor<[1,2],f32>
// CHECK:          %[[W_U1:.*]] = torch.aten.unsqueeze %[[W_U0]], %[[C2]] : !torch.vtensor<[1,2],f32>, !torch.int -> !torch.vtensor<[1,2,1],f32>
// CHECK:          %[[W_U2:.*]] = torch.aten.unsqueeze %[[W_U1]], %[[C3]] : !torch.vtensor<[1,2,1],f32>, !torch.int -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[SHAPE444_W:.*]] = torch.prim.ListConstruct %[[C1]], %[[C2]], %[[C4]], %[[C4]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:          %[[WEIGHT_BC:.*]] = torch.aten.broadcast_to %[[W_U2]], %[[SHAPE444_W]] : !torch.vtensor<[1,2,1,1],f32>, !torch.list<int> -> !torch.vtensor<[1,2,4,4],f32>
// CHECK:          %[[B_U0:.*]] = torch.aten.unsqueeze %[[B_F32]], %[[C0]] : !torch.vtensor<[2],f32>, !torch.int -> !torch.vtensor<[1,2],f32>
// CHECK:          %[[B_U1:.*]] = torch.aten.unsqueeze %[[B_U0]], %[[C2]] : !torch.vtensor<[1,2],f32>, !torch.int -> !torch.vtensor<[1,2,1],f32>
// CHECK:          %[[B_U2:.*]] = torch.aten.unsqueeze %[[B_U1]], %[[C3]] : !torch.vtensor<[1,2,1],f32>, !torch.int -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[SHAPE444_B:.*]] = torch.prim.ListConstruct %[[C1]], %[[C2]], %[[C4]], %[[C4]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:          %[[BIAS_BC:.*]] = torch.aten.broadcast_to %[[B_U2]], %[[SHAPE444_B]] : !torch.vtensor<[1,2,1,1],f32>, !torch.list<int> -> !torch.vtensor<[1,2,4,4],f32>
// CHECK:          %[[SCALED:.*]] = torch.aten.mul.Tensor %[[NORM]], %[[WEIGHT_BC]] : !torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[1,2,4,4],f32> -> !torch.vtensor<[1,2,4,4],f32>
// CHECK:          %[[BIASED:.*]] = torch.aten.add.Tensor %[[SCALED]], %[[BIAS_BC]], %[[C1]] : !torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[1,2,4,4],f32>, !torch.int -> !torch.vtensor<[1,2,4,4],f32>
// CHECK:          %[[OUT:.*]] = torch.aten.to.dtype %[[BIASED]], %[[C5]], %[[FALSE]], %[[FALSE]], %[[NONE]] : !torch.vtensor<[1,2,4,4],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,2,4,4],f16>
// CHECK:          return %[[OUT]] : !torch.vtensor<[1,2,4,4],f16>
func.func @instance_norm_fp16(%arg0: !torch.vtensor<[1,2,4,4],f16>, %arg1: !torch.vtensor<[2],f16>, %arg2: !torch.vtensor<[2],f16>) -> !torch.vtensor<[1,2,4,4],f16> {
  %none = torch.constant.none
  %true = torch.constant.bool true
  %false = torch.constant.bool false
  %eps = torch.constant.float 1.000000e-05
  %mom = torch.constant.float 0.000000e+00
  %0 = torch.aten.instance_norm %arg0, %arg1, %arg2, %none, %none, %true, %mom, %eps, %false : !torch.vtensor<[1,2,4,4],f16>, !torch.vtensor<[2],f16>, !torch.vtensor<[2],f16>, !torch.none, !torch.none, !torch.bool, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<[1,2,4,4],f16>
  return %0 : !torch.vtensor<[1,2,4,4],f16>
}

// -----

// The mean and the variance divide by the runtime spatial size, and the
// weight and bias broadcast to the runtime input shape.
// CHECK-LABEL:  func.func @instance_norm_dynamic_spatial(
// CHECK-SAME:          %[[INPUT:.*]]: !torch.vtensor<[1,2,?,?],f32>, %[[WEIGHT:.*]]: !torch.vtensor<[2],f32>, %[[BIAS:.*]]: !torch.vtensor<[2],f32>)
// CHECK-DAG:      %[[C0:.*]] = torch.constant.int 0
// CHECK-DAG:      %[[C1:.*]] = torch.constant.int 1
// CHECK-DAG:      %[[C2:.*]] = torch.constant.int 2
// CHECK-DAG:      %[[C3:.*]] = torch.constant.int 3
// CHECK-DAG:      %[[NONE:.*]] = torch.constant.none
// CHECK-DAG:      %[[TRUE:.*]] = torch.constant.bool true
// CHECK-DAG:      %[[EPS:.*]] = torch.constant.float 1.000000e-05
// CHECK:          %[[DIMS:.*]] = torch.prim.ListConstruct %[[C2]], %[[C3]] :
// CHECK:          %[[MEAN_SUM:.*]] = torch.aten.sum.dim_IntList %[[INPUT]], %[[DIMS]], %[[TRUE]], %[[NONE]] :
// CHECK:          %[[MEAN_H:.*]] = torch.aten.size.int %[[INPUT]], %[[C2]] :
// CHECK:          %[[MEAN_W:.*]] = torch.aten.size.int %[[INPUT]], %[[C3]] :
// CHECK:          %[[MEAN_HW:.*]] = torch.aten.mul.int %[[MEAN_H]], %[[MEAN_W]] :
// CHECK:          %[[MEAN:.*]] = torch.aten.div.Scalar %[[MEAN_SUM]], %[[MEAN_HW]] :
// CHECK:          %[[MEAN_BC_H:.*]] = torch.aten.size.int %[[INPUT]], %[[C2]] :
// CHECK:          %[[MEAN_BC_W:.*]] = torch.aten.size.int %[[INPUT]], %[[C3]] :
// CHECK:          %[[MEAN_SHAPE:.*]] = torch.prim.ListConstruct %[[C1]], %[[C2]], %[[MEAN_BC_H]], %[[MEAN_BC_W]] :
// CHECK:          %[[MEAN_BC:.*]] = torch.aten.broadcast_to %[[MEAN]], %[[MEAN_SHAPE]] :
// CHECK:          %[[CENTERED:.*]] = torch.aten.sub.Tensor %[[INPUT]], %[[MEAN_BC]], %[[C1]] :
// CHECK:          %[[SQUARE:.*]] = torch.aten.mul.Tensor %[[CENTERED]], %[[CENTERED]] :
// CHECK:          %[[VAR_SUM:.*]] = torch.aten.sum.dim_IntList %[[SQUARE]], %[[DIMS]], %[[TRUE]], %[[NONE]] :
// CHECK:          %[[VAR_H:.*]] = torch.aten.size.int %[[SQUARE]], %[[C2]] :
// CHECK:          %[[VAR_W:.*]] = torch.aten.size.int %[[SQUARE]], %[[C3]] :
// CHECK:          %[[VAR_HW:.*]] = torch.aten.mul.int %[[VAR_H]], %[[VAR_W]] :
// CHECK:          %[[VAR:.*]] = torch.aten.div.Scalar %[[VAR_SUM]], %[[VAR_HW]] :
// CHECK:          %[[VAR_EPS:.*]] = torch.aten.add.Scalar %[[VAR]], %[[EPS]], %[[C1]] :
// CHECK:          %[[RSQRT:.*]] = torch.aten.rsqrt %[[VAR_EPS]] :
// CHECK:          %[[RSQRT_BC_H:.*]] = torch.aten.size.int %[[INPUT]], %[[C2]] :
// CHECK:          %[[RSQRT_BC_W:.*]] = torch.aten.size.int %[[INPUT]], %[[C3]] :
// CHECK:          %[[RSQRT_SHAPE:.*]] = torch.prim.ListConstruct %[[C1]], %[[C2]], %[[RSQRT_BC_H]], %[[RSQRT_BC_W]] :
// CHECK:          %[[RSQRT_BC:.*]] = torch.aten.broadcast_to %[[RSQRT]], %[[RSQRT_SHAPE]] :
// CHECK:          %[[NORM:.*]] = torch.aten.mul.Tensor %[[CENTERED]], %[[RSQRT_BC]] :
// CHECK:          %[[W_U0:.*]] = torch.aten.unsqueeze %[[WEIGHT]], %[[C0]] :
// CHECK:          %[[W_U1:.*]] = torch.aten.unsqueeze %[[W_U0]], %[[C2]] :
// CHECK:          %[[W_U2:.*]] = torch.aten.unsqueeze %[[W_U1]], %[[C3]] : !torch.vtensor<[1,2,1],f32>, !torch.int -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[W_BC_H:.*]] = torch.aten.size.int %[[INPUT]], %[[C2]] :
// CHECK:          %[[W_BC_W:.*]] = torch.aten.size.int %[[INPUT]], %[[C3]] :
// CHECK:          %[[W_SHAPE:.*]] = torch.prim.ListConstruct %[[C1]], %[[C2]], %[[W_BC_H]], %[[W_BC_W]] :
// CHECK:          %[[WEIGHT_BC:.*]] = torch.aten.broadcast_to %[[W_U2]], %[[W_SHAPE]] :
// CHECK:          %[[B_U0:.*]] = torch.aten.unsqueeze %[[BIAS]], %[[C0]] :
// CHECK:          %[[B_U1:.*]] = torch.aten.unsqueeze %[[B_U0]], %[[C2]] :
// CHECK:          %[[B_U2:.*]] = torch.aten.unsqueeze %[[B_U1]], %[[C3]] : !torch.vtensor<[1,2,1],f32>, !torch.int -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[B_BC_H:.*]] = torch.aten.size.int %[[INPUT]], %[[C2]] :
// CHECK:          %[[B_BC_W:.*]] = torch.aten.size.int %[[INPUT]], %[[C3]] :
// CHECK:          %[[B_SHAPE:.*]] = torch.prim.ListConstruct %[[C1]], %[[C2]], %[[B_BC_H]], %[[B_BC_W]] :
// CHECK:          %[[BIAS_BC:.*]] = torch.aten.broadcast_to %[[B_U2]], %[[B_SHAPE]] :
// CHECK:          %[[SCALED:.*]] = torch.aten.mul.Tensor %[[NORM]], %[[WEIGHT_BC]] :
// CHECK:          %[[BIASED:.*]] = torch.aten.add.Tensor %[[SCALED]], %[[BIAS_BC]], %[[C1]] :
// CHECK-NEXT:     return %[[BIASED]] : !torch.vtensor<[1,2,?,?],f32>
func.func @instance_norm_dynamic_spatial(%arg0: !torch.vtensor<[1,2,?,?],f32>, %arg1: !torch.vtensor<[2],f32>, %arg2: !torch.vtensor<[2],f32>) -> !torch.vtensor<[1,2,?,?],f32> {
  %none = torch.constant.none
  %true = torch.constant.bool true
  %false = torch.constant.bool false
  %eps = torch.constant.float 1.000000e-05
  %mom = torch.constant.float 0.000000e+00
  %0 = torch.aten.instance_norm %arg0, %arg1, %arg2, %none, %none, %true, %mom, %eps, %false : !torch.vtensor<[1,2,?,?],f32>, !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>, !torch.none, !torch.none, !torch.bool, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<[1,2,?,?],f32>
  return %0 : !torch.vtensor<[1,2,?,?],f32>
}

// -----

// InstanceNorm without weight and bias returns the normalized input.
// CHECK-LABEL:  func.func @instance_norm_without_affine(
// CHECK:          %[[CENTERED:.*]] = torch.aten.sub.Tensor
// CHECK:          %[[RSQRT:.*]] = torch.aten.rsqrt
// CHECK:          %[[RSQRT_BC:.*]] = torch.aten.broadcast_to %[[RSQRT]]
// CHECK:          %[[NORM:.*]] = torch.aten.mul.Tensor %[[CENTERED]], %[[RSQRT_BC]] :
// CHECK-NEXT:     return %[[NORM]] : !torch.vtensor<[1,2,4,4],f32>
func.func @instance_norm_without_affine(%arg0: !torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,4,4],f32> {
  %none = torch.constant.none
  %true = torch.constant.bool true
  %false = torch.constant.bool false
  %eps = torch.constant.float 1.000000e-05
  %mom = torch.constant.float 0.000000e+00
  %0 = torch.aten.instance_norm %arg0, %none, %none, %none, %none, %true, %mom, %eps, %false : !torch.vtensor<[1,2,4,4],f32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<[1,2,4,4],f32>
  return %0 : !torch.vtensor<[1,2,4,4],f32>
}

// -----

// InstanceNorm with use_input_stats=false is batch_norm in inference mode.
// CHECK-LABEL:  func.func @instance_norm_running_stats(
// CHECK-SAME:          %[[INPUT:.*]]: !torch.vtensor<[1,2,4,4],f32>, %[[WEIGHT:.*]]: !torch.vtensor<[2],f32>, %[[BIAS:.*]]: !torch.vtensor<[2],f32>, %[[MEAN:.*]]: !torch.vtensor<[2],f32>, %[[VAR:.*]]: !torch.vtensor<[2],f32>)
// CHECK-DAG:      %[[C0:.*]] = torch.constant.int 0
// CHECK-DAG:      %[[C1:.*]] = torch.constant.int 1
// CHECK-DAG:      %[[C2:.*]] = torch.constant.int 2
// CHECK-DAG:      %[[C3:.*]] = torch.constant.int 3
// CHECK-DAG:      %[[EPS:.*]] = torch.constant.float 1.000000e-05
// CHECK:          %[[MEAN_U0:.*]] = torch.aten.unsqueeze %[[MEAN]], %[[C0]] :
// CHECK:          %[[MEAN_U1:.*]] = torch.aten.unsqueeze %[[MEAN_U0]], %[[C2]] :
// CHECK:          %[[MEAN_BC:.*]] = torch.aten.unsqueeze %[[MEAN_U1]], %[[C3]] : !torch.vtensor<[1,2,1],f32>, !torch.int -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[VAR_U0:.*]] = torch.aten.unsqueeze %[[VAR]], %[[C0]] :
// CHECK:          %[[VAR_U1:.*]] = torch.aten.unsqueeze %[[VAR_U0]], %[[C2]] :
// CHECK:          %[[VAR_BC:.*]] = torch.aten.unsqueeze %[[VAR_U1]], %[[C3]] : !torch.vtensor<[1,2,1],f32>, !torch.int -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[VAR_EPS:.*]] = torch.aten.add.Scalar %[[VAR_BC]], %[[EPS]], %[[C1]] :
// CHECK:          %[[RSQRT:.*]] = torch.aten.rsqrt %[[VAR_EPS]] : !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[CENTERED:.*]] = torch.aten.sub.Tensor %[[INPUT]], %[[MEAN_BC]], %[[C1]] :
// CHECK:          %[[NORM:.*]] = torch.aten.mul.Tensor %[[CENTERED]], %[[RSQRT]] :
// CHECK:          %[[W_U0:.*]] = torch.aten.unsqueeze %[[WEIGHT]], %[[C0]] :
// CHECK:          %[[W_U1:.*]] = torch.aten.unsqueeze %[[W_U0]], %[[C2]] :
// CHECK:          %[[W_BC:.*]] = torch.aten.unsqueeze %[[W_U1]], %[[C3]] : !torch.vtensor<[1,2,1],f32>, !torch.int -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[SCALED:.*]] = torch.aten.mul.Tensor %[[NORM]], %[[W_BC]] :
// CHECK:          %[[B_U0:.*]] = torch.aten.unsqueeze %[[BIAS]], %[[C0]] :
// CHECK:          %[[B_U1:.*]] = torch.aten.unsqueeze %[[B_U0]], %[[C2]] :
// CHECK:          %[[B_BC:.*]] = torch.aten.unsqueeze %[[B_U1]], %[[C3]] : !torch.vtensor<[1,2,1],f32>, !torch.int -> !torch.vtensor<[1,2,1,1],f32>
// CHECK:          %[[BIASED:.*]] = torch.aten.add.Tensor %[[SCALED]], %[[B_BC]], %[[C1]] :
// CHECK-NEXT:     return %[[BIASED]] : !torch.vtensor<[1,2,4,4],f32>
func.func @instance_norm_running_stats(%arg0: !torch.vtensor<[1,2,4,4],f32>, %arg1: !torch.vtensor<[2],f32>, %arg2: !torch.vtensor<[2],f32>, %arg3: !torch.vtensor<[2],f32>, %arg4: !torch.vtensor<[2],f32>) -> !torch.vtensor<[1,2,4,4],f32> {
  %false = torch.constant.bool false
  %eps = torch.constant.float 1.000000e-05
  %mom = torch.constant.float 1.000000e-01
  %0 = torch.aten.instance_norm %arg0, %arg1, %arg2, %arg3, %arg4, %false, %mom, %eps, %false : !torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>, !torch.bool, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<[1,2,4,4],f32>
  return %0 : !torch.vtensor<[1,2,4,4],f32>
}

// -----

// InstanceNorm of an input without sizes is not decomposed.
// CHECK-LABEL:  func.func @instance_norm_no_decompose_unranked(
// CHECK:          torch.aten.instance_norm
func.func @instance_norm_no_decompose_unranked(%arg0: !torch.vtensor<*,f32>) -> !torch.vtensor<*,f32> {
  %none = torch.constant.none
  %true = torch.constant.bool true
  %false = torch.constant.bool false
  %eps = torch.constant.float 1.000000e-05
  %mom = torch.constant.float 0.000000e+00
  %0 = torch.aten.instance_norm %arg0, %none, %none, %none, %none, %true, %mom, %eps, %false : !torch.vtensor<*,f32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<*,f32>
  return %0 : !torch.vtensor<*,f32>
}

// -----

// InstanceNorm with an optional weight is not decomposed.
// CHECK-LABEL:  func.func @instance_norm_no_decompose_optional_weight(
// CHECK:          torch.aten.instance_norm
func.func @instance_norm_no_decompose_optional_weight(%arg0: !torch.vtensor<[1,2,4,4],f32>, %arg1: !torch.vtensor<[2],f32>) -> !torch.vtensor<[1,2,4,4],f32> {
  %none = torch.constant.none
  %true = torch.constant.bool true
  %false = torch.constant.bool false
  %eps = torch.constant.float 1.000000e-05
  %mom = torch.constant.float 0.000000e+00
  %weight = torch.derefine %arg1 : !torch.vtensor<[2],f32> to !torch.optional<vtensor<[2],f32>>
  %0 = torch.aten.instance_norm %arg0, %weight, %none, %none, %none, %true, %mom, %eps, %false : !torch.vtensor<[1,2,4,4],f32>, !torch.optional<vtensor<[2],f32>>, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<[1,2,4,4],f32>
  return %0 : !torch.vtensor<[1,2,4,4],f32>
}

// -----

// InstanceNorm with a 0-d weight is not decomposed.
// CHECK-LABEL:  func.func @instance_norm_no_decompose_0d_weight(
// CHECK:          torch.aten.instance_norm
func.func @instance_norm_no_decompose_0d_weight(%arg0: !torch.vtensor<[1,2,4,4],f32>, %arg1: !torch.vtensor<[],f32>) -> !torch.vtensor<[1,2,4,4],f32> {
  %none = torch.constant.none
  %true = torch.constant.bool true
  %false = torch.constant.bool false
  %eps = torch.constant.float 1.000000e-05
  %mom = torch.constant.float 0.000000e+00
  %0 = torch.aten.instance_norm %arg0, %arg1, %none, %none, %none, %true, %mom, %eps, %false : !torch.vtensor<[1,2,4,4],f32>, !torch.vtensor<[],f32>, !torch.none, !torch.none, !torch.none, !torch.bool, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<[1,2,4,4],f32>
  return %0 : !torch.vtensor<[1,2,4,4],f32>
}

// -----

// InstanceNorm with an optional running_mean is not decomposed.
// CHECK-LABEL:  func.func @instance_norm_no_decompose_optional_running_mean(
// CHECK:          torch.aten.instance_norm
func.func @instance_norm_no_decompose_optional_running_mean(%arg0: !torch.vtensor<[1,2,4,4],f32>, %arg1: !torch.vtensor<[2],f32>, %arg2: !torch.vtensor<[2],f32>) -> !torch.vtensor<[1,2,4,4],f32> {
  %none = torch.constant.none
  %false = torch.constant.bool false
  %eps = torch.constant.float 1.000000e-05
  %mom = torch.constant.float 1.000000e-01
  %mean = torch.derefine %arg1 : !torch.vtensor<[2],f32> to !torch.optional<vtensor<[2],f32>>
  %0 = torch.aten.instance_norm %arg0, %none, %none, %mean, %arg2, %false, %mom, %eps, %false : !torch.vtensor<[1,2,4,4],f32>, !torch.none, !torch.none, !torch.optional<vtensor<[2],f32>>, !torch.vtensor<[2],f32>, !torch.bool, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<[1,2,4,4],f32>
  return %0 : !torch.vtensor<[1,2,4,4],f32>
}

// -----

// CHECK-LABEL: func @pixel_unshuffle_static
// CHECK-DAG: %[[C2:.*]] = torch.constant.int 2
// CHECK-DAG: %[[C0:.*]] = torch.constant.int 0
// CHECK-DAG: %[[C1:.*]] = torch.constant.int 1
// CHECK-DAG: %[[C3:.*]] = torch.constant.int 3
// CHECK-DAG: %[[C4:.*]] = torch.constant.int 4
// CHECK-DAG: %[[C5:.*]] = torch.constant.int 5
// CHECK: %[[PERMLIST:.*]] = torch.prim.ListConstruct  %[[C0]], %[[C1]], %[[C3]], %[[C5]], %[[C2]], %[[C4]] : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK: %[[EXPAND1:.*]] = torch.prims.split_dim %[[ARG0]], %[[C2]], %[[C2]] : !torch.vtensor<[1,8,4,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,8,2,2,4],f32>
// CHECK: %[[EXPAND2:.*]] = torch.prims.split_dim %[[EXPAND1]], %[[C4]], %[[C2]] : !torch.vtensor<[1,8,2,2,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,8,2,2,2,2],f32>
// CHECK: %[[PERMUTE:.*]] = torch.aten.permute %[[EXPAND2]], %[[PERMLIST]] : !torch.vtensor<[1,8,2,2,2,2],f32>, !torch.list<int> -> !torch.vtensor<[1,8,2,2,2,2],f32>
// CHECK: %[[COLLAPSE:.*]] = torch.prims.collapse %[[PERMUTE]], %[[C1]], %[[C3]] : !torch.vtensor<[1,8,2,2,2,2],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,32,2,2],f32>
// CHECK: return %[[COLLAPSE]] : !torch.vtensor<[1,32,2,2],f32>
func.func @pixel_unshuffle_static(%arg0: !torch.vtensor<[1,8,4,4],f32>) -> !torch.vtensor<[1,32,2,2],f32> attributes {torch.assume_strict_symbolic_shapes} {
  %int2 = torch.constant.int 2
  %0 = torch.aten.pixel_unshuffle %arg0, %int2 : !torch.vtensor<[1,8,4,4],f32>, !torch.int -> !torch.vtensor<[1,32,2,2],f32>
  return %0 : !torch.vtensor<[1,32,2,2],f32>
}


// -----


// CHECK-LABEL: func @pixel_unshuffle_fulldynamic
// CHECK-DAG: %[[C2:.*]] = torch.constant.int 2
// CHECK-DAG: %[[C0:.*]] = torch.constant.int 0
// CHECK-DAG: %[[C1:.*]] = torch.constant.int 1
// CHECK-DAG: %[[C3:.*]] = torch.constant.int 3
// CHECK-DAG: %[[C4:.*]] = torch.constant.int 4
// CHECK-DAG: %[[C5:.*]] = torch.constant.int 5
// CHECK: %[[INC:.*]] = torch.aten.size.int %[[ARG0]], %[[C1]] : !torch.vtensor<[?,?,?,?],f32>, !torch.int -> !torch.int
// CHECK: %[[INH:.*]] = torch.aten.size.int %[[ARG0]], %[[C2]] : !torch.vtensor<[?,?,?,?],f32>, !torch.int -> !torch.int
// CHECK: %[[INW:.*]] = torch.aten.size.int %[[ARG0]], %[[C3]] : !torch.vtensor<[?,?,?,?],f32>, !torch.int -> !torch.int
// CHECK: %[[OUTC:.*]] = torch.aten.mul.int %[[INC]], %[[C4]] : !torch.int, !torch.int -> !torch.int
// CHECK: %[[OUTH:.*]] = torch.aten.floordiv.int %[[INH]], %[[C2]] : !torch.int, !torch.int -> !torch.int
// CHECK: %[[OUTW:.*]] = torch.aten.floordiv.int %[[INW]], %[[C2]] : !torch.int, !torch.int -> !torch.int
// CHECK: %[[SIZE0:.*]] = torch.aten.size.int %[[ARG0]], %[[C0]] : !torch.vtensor<[?,?,?,?],f32>, !torch.int -> !torch.int
// CHECK: %[[PERMLIST:.*]] = torch.prim.ListConstruct  %[[C0]], %[[C1]], %[[C3]], %[[C5]], %[[C2]], %[[C4]] : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK: %[[EXPAND1:.*]] = torch.prims.split_dim %[[ARG0]], %[[C2]], %[[OUTH]] : !torch.vtensor<[?,?,?,?],f32>, !torch.int, !torch.int -> !torch.vtensor<[?,?,?,2,?],f32>
// CHECK: %[[EXPAND2:.*]] = torch.prims.split_dim %[[EXPAND1]], %[[C4]], %[[OUTW]] : !torch.vtensor<[?,?,?,2,?],f32>, !torch.int, !torch.int -> !torch.vtensor<[?,?,?,2,?,2],f32>
// CHECK: %[[PERMUTE:.*]] = torch.aten.permute %[[EXPAND2]], %[[PERMLIST]] : !torch.vtensor<[?,?,?,2,?,2],f32>, !torch.list<int> -> !torch.vtensor<[?,?,2,2,?,?],f32>
// CHECK: %[[COLLAPSE:.*]] = torch.prims.collapse %[[PERMUTE]], %[[C1]], %[[C3]] : !torch.vtensor<[?,?,2,2,?,?],f32>, !torch.int, !torch.int -> !torch.vtensor<[?,?,?,?],f32>
// CHECK: return %[[COLLAPSE]] : !torch.vtensor<[?,?,?,?],f32>
func.func @pixel_unshuffle_fulldynamic(%arg0: !torch.vtensor<[?,?,?,?],f32>) -> !torch.vtensor<[?,?,?,?],f32> attributes {torch.assume_strict_symbolic_shapes} {
	%int2 = torch.constant.int 2
	%0 = torch.aten.pixel_unshuffle %arg0, %int2 : !torch.vtensor<[?,?,?,?],f32>, !torch.int -> !torch.vtensor<[?,?,?,?],f32>
	return %0 : !torch.vtensor<[?,?,?,?],f32>
}


// -----


// CHECK-LABEL: func.func @torch.aten.broadcast_tensors
// CHECK-SAME: (%[[ARG0:.*]]: !torch.vtensor<[1,3],f32>
// CHECK-SAME: %[[ARG1:.*]]: !torch.vtensor<[2,1],f32>
// CHECK-DAG: %[[INT2:.*]] = torch.constant.int 2
// CHECK-DAG: %[[INT3:.*]] = torch.constant.int 3
// CHECK-DAG: %[[TRUE:.*]] = torch.constant.bool true
// CHECK: torch.runtime.assert %[[TRUE]], "tensors are not broadcast compatible"
// CHECK: torch.runtime.assert %[[TRUE]], "tensors are not broadcast compatible"
// CHECK: %[[SHAPE:.*]] = torch.prim.ListConstruct %[[INT2]], %[[INT3]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK: %[[B0:.*]] = torch.aten.broadcast_to %[[ARG0]], %[[SHAPE]] : !torch.vtensor<[1,3],f32>, !torch.list<int> -> !torch.vtensor<[2,3],f32>
// CHECK: %[[B1:.*]] = torch.aten.broadcast_to %[[ARG1]], %[[SHAPE]] : !torch.vtensor<[2,1],f32>, !torch.list<int> -> !torch.vtensor<[2,3],f32>
// CHECK: %[[LIST:.*]] = torch.prim.ListConstruct %[[B0]], %[[B1]] : (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) -> !torch.list<vtensor<[2,3],f32>>
// CHECK: return %[[LIST]] : !torch.list<vtensor<[2,3],f32>>
func.func @torch.aten.broadcast_tensors(%arg0: !torch.vtensor<[1,3],f32>, %arg1: !torch.vtensor<[2,1],f32>) -> !torch.list<vtensor<[2,3], f32>>  {
  %0 = torch.prim.ListConstruct %arg0, %arg1 : (!torch.vtensor<[1,3],f32>, !torch.vtensor<[2,1],f32>) -> !torch.list<vtensor>
  %1 = torch.aten.broadcast_tensors %0 : !torch.list<vtensor> -> !torch.list<vtensor<[2,3],f32>>
  return %1 : !torch.list<vtensor<[2,3],f32>>
}

// -----

// A size of 1 broadcasts to 0.
// CHECK-LABEL: func.func @torch.aten.broadcast_tensors$empty
// CHECK-SAME: (%[[ARG0:.*]]: !torch.vtensor<[1,3],f32>
// CHECK-SAME: %[[ARG1:.*]]: !torch.vtensor<[0,1],f32>
// CHECK-DAG: %[[INT0:.*]] = torch.constant.int 0
// CHECK-DAG: %[[INT3:.*]] = torch.constant.int 3
// CHECK-DAG: %[[TRUE:.*]] = torch.constant.bool true
// CHECK: torch.runtime.assert %[[TRUE]], "tensors are not broadcast compatible"
// CHECK: torch.runtime.assert %[[TRUE]], "tensors are not broadcast compatible"
// CHECK: %[[SHAPE:.*]] = torch.prim.ListConstruct %[[INT0]], %[[INT3]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK: %[[B0:.*]] = torch.aten.broadcast_to %[[ARG0]], %[[SHAPE]] : !torch.vtensor<[1,3],f32>, !torch.list<int> -> !torch.vtensor<[0,3],f32>
// CHECK: %[[B1:.*]] = torch.aten.broadcast_to %[[ARG1]], %[[SHAPE]] : !torch.vtensor<[0,1],f32>, !torch.list<int> -> !torch.vtensor<[0,3],f32>
func.func @torch.aten.broadcast_tensors$empty(%arg0: !torch.vtensor<[1,3],f32>, %arg1: !torch.vtensor<[0,1],f32>) -> !torch.list<vtensor<[0,3], f32>>  {
  %0 = torch.prim.ListConstruct %arg0, %arg1 : (!torch.vtensor<[1,3],f32>, !torch.vtensor<[0,1],f32>) -> !torch.list<vtensor>
  %1 = torch.aten.broadcast_tensors %0 : !torch.list<vtensor> -> !torch.list<vtensor<[0,3],f32>>
  return %1 : !torch.list<vtensor<[0,3],f32>>
}

// -----

// A known size other than 1 gives the broadcast size, also after a dynamic size,
// which must then be that size or 1. The results are more static than the
// declared type and are cast to it.
// CHECK-LABEL: func.func @torch.aten.broadcast_tensors$dynamic_then_static
// CHECK-SAME: (%[[ARG0:.*]]: !torch.vtensor<[?,3],f32>
// CHECK-SAME: %[[ARG1:.*]]: !torch.vtensor<[5,1],f32>
// CHECK-DAG: %[[INT5:.*]] = torch.constant.int 5
// CHECK-DAG: %[[INT1:.*]] = torch.constant.int 1
// CHECK-DAG: %[[INT3:.*]] = torch.constant.int 3
// CHECK: %[[SIZE:.*]] = torch.aten.size.int %[[ARG0]]
// CHECK: torch.aten.eq.int %[[SIZE]], %[[INT5]]
// CHECK: torch.aten.eq.int %[[SIZE]], %[[INT1]]
// CHECK: %[[SHAPE:.*]] = torch.prim.ListConstruct %[[INT5]], %[[INT3]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK: %[[B0:.*]] = torch.aten.broadcast_to %[[ARG0]], %[[SHAPE]] : !torch.vtensor<[?,3],f32>, !torch.list<int> -> !torch.vtensor<[5,3],f32>
// CHECK: %[[C0:.*]] = torch.tensor_static_info_cast %[[B0]] : !torch.vtensor<[5,3],f32> to !torch.vtensor<[?,3],f32>
// CHECK: %[[B1:.*]] = torch.aten.broadcast_to %[[ARG1]], %[[SHAPE]] : !torch.vtensor<[5,1],f32>, !torch.list<int> -> !torch.vtensor<[5,3],f32>
// CHECK: %[[C1:.*]] = torch.tensor_static_info_cast %[[B1]] : !torch.vtensor<[5,3],f32> to !torch.vtensor<[?,3],f32>
// CHECK: %[[LIST:.*]] = torch.prim.ListConstruct %[[C0]], %[[C1]] : (!torch.vtensor<[?,3],f32>, !torch.vtensor<[?,3],f32>) -> !torch.list<vtensor<[?,3],f32>>
// CHECK: return %[[LIST]]
func.func @torch.aten.broadcast_tensors$dynamic_then_static(%arg0: !torch.vtensor<[?,3],f32>, %arg1: !torch.vtensor<[5,1],f32>) -> !torch.list<vtensor<[?,3],f32>> {
  %0 = torch.prim.ListConstruct %arg0, %arg1 : (!torch.vtensor<[?,3],f32>, !torch.vtensor<[5,1],f32>) -> !torch.list<vtensor>
  %1 = torch.aten.broadcast_tensors %0 : !torch.list<vtensor> -> !torch.list<vtensor<[?,3],f32>>
  return %1 : !torch.list<vtensor<[?,3],f32>>
}

// -----

// With a known size of 1 the dynamic size gives the broadcast size. With a
// known size other than 1 that size gives it.
// CHECK-LABEL: func.func @torch.aten.broadcast_tensors$static_then_dynamic
// CHECK-SAME: (%[[ARG0:.*]]: !torch.vtensor<[1,5],f32>
// CHECK-SAME: %[[ARG1:.*]]: !torch.vtensor<[?,?],f32>
// CHECK-DAG: %[[INT0:.*]] = torch.constant.int 0
// CHECK-DAG: %[[INT5:.*]] = torch.constant.int 5
// CHECK: %[[SIZE:.*]] = torch.aten.size.int %[[ARG1]], %[[INT0]]
// CHECK: %[[SHAPE:.*]] = torch.prim.ListConstruct %[[SIZE]], %[[INT5]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK: torch.aten.broadcast_to %[[ARG0]], %[[SHAPE]] : !torch.vtensor<[1,5],f32>, !torch.list<int> -> !torch.vtensor<[?,5],f32>
// CHECK: torch.aten.broadcast_to %[[ARG1]], %[[SHAPE]] : !torch.vtensor<[?,?],f32>, !torch.list<int> -> !torch.vtensor<[?,5],f32>
func.func @torch.aten.broadcast_tensors$static_then_dynamic(%arg0: !torch.vtensor<[1,5],f32>, %arg1: !torch.vtensor<[?,?],f32>) -> !torch.list<vtensor<[?,5],f32>> {
  %0 = torch.prim.ListConstruct %arg0, %arg1 : (!torch.vtensor<[1,5],f32>, !torch.vtensor<[?,?],f32>) -> !torch.list<vtensor>
  %1 = torch.aten.broadcast_tensors %0 : !torch.list<vtensor> -> !torch.list<vtensor<[?,5],f32>>
  return %1 : !torch.list<vtensor<[?,5],f32>>
}

// -----

// The products are more static than the declared type, so the result is cast to
// it.
// CHECK-LABEL: func.func @torch.aten._trilinear$dynamic_then_static
// CHECK-SAME: (%[[ARG0:.*]]: !torch.vtensor<[?,3],f32>
// CHECK-SAME: %[[ARG1:.*]]: !torch.vtensor<[5,3],f32>
// CHECK-SAME: %[[ARG2:.*]]: !torch.vtensor<[1,3],f32>
// CHECK: %[[MUL0:.*]] = torch.aten.mul.Tensor %[[ARG0]], %[[ARG1]] : !torch.vtensor<[?,3],f32>, !torch.vtensor<[5,3],f32> -> !torch.vtensor<[5,3],f32>
// CHECK: %[[MUL1:.*]] = torch.aten.mul.Tensor %[[MUL0]], %[[ARG2]] : !torch.vtensor<[5,3],f32>, !torch.vtensor<[1,3],f32> -> !torch.vtensor<[5,3],f32>
// CHECK: %[[CAST:.*]] = torch.tensor_static_info_cast %[[MUL1]] : !torch.vtensor<[5,3],f32> to !torch.vtensor<[?,3],f32>
// CHECK: return %[[CAST]]
func.func @torch.aten._trilinear$dynamic_then_static(%arg0: !torch.vtensor<[?,3],f32>, %arg1: !torch.vtensor<[5,3],f32>, %arg2: !torch.vtensor<[1,3],f32>) -> !torch.vtensor<[?,3],f32> {
  %none = torch.prim.ListConstruct : () -> !torch.list<int>
  %int1 = torch.constant.int 1
  %0 = torch.aten._trilinear %arg0, %arg1, %arg2, %none, %none, %none, %none, %int1 : !torch.vtensor<[?,3],f32>, !torch.vtensor<[5,3],f32>, !torch.vtensor<[1,3],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.int -> !torch.vtensor<[?,3],f32>
  return %0 : !torch.vtensor<[?,3],f32>
}

// -----

// CHECK-LABEL: func @channel_shuffle
func.func @channel_shuffle(%arg0: !torch.vtensor<[1,8,4,4],f32>) -> !torch.vtensor<[1,8,4,4],f32> attributes {torch.assume_strict_symbolic_shapes} {
  %int4 = torch.constant.int 4
  // CHECK-DAG: %[[C2:.*]] = torch.constant.int 2
  // CHECK-DAG: %[[C0:.*]] = torch.constant.int 0
  // CHECK-DAG: %[[C1:.*]] = torch.constant.int 1
  // CHECK-DAG: %[[C3:.*]] = torch.constant.int 3
  // CHECK-DAG: %[[C4:.*]] = torch.constant.int 4
  // CHECK: %[[PERMLIST:.*]] = torch.prim.ListConstruct  %[[C0]], %[[C2]], %[[C1]], %[[C3]], %[[C4]] : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[EXPAND:.*]] = torch.prims.split_dim %[[ARG0]], %[[C1]], %[[C2]] : !torch.vtensor<[1,8,4,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,4,2,4,4],f32>
  // CHECK: %[[PERMUTE:.*]] = torch.aten.permute %[[EXPAND]], %[[PERMLIST]] : !torch.vtensor<[1,4,2,4,4],f32>, !torch.list<int> -> !torch.vtensor<[1,2,4,4,4],f32>
  // CHECK: %[[COLLAPSE:.*]] = torch.prims.collapse %[[PERMUTE]], %[[C1]], %[[C2]] : !torch.vtensor<[1,2,4,4,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,8,4,4],f32>
  // CHECK: return %[[COLLAPSE]] : !torch.vtensor<[1,8,4,4],f32>
  %0 = torch.aten.channel_shuffle %arg0, %int4 : !torch.vtensor<[1,8,4,4],f32>, !torch.int -> !torch.vtensor<[1,8,4,4],f32>
  return %0 : !torch.vtensor<[1,8,4,4],f32>
}

// -----

// CHECK-LABEL: func.func @torch.aten.mish$f8E8M0FNU
// CHECK:         %[[ONE:.*]] = torch.constant.float 1.000000e+00
// CHECK:         %[[THRESHOLD:.*]] = torch.constant.float 2.000000e+01
// CHECK:         %[[SCALED:.*]] = torch.aten.mul.Scalar %arg0, %[[ONE]]
// CHECK:         %[[ABS:.*]] = torch.aten.abs %[[SCALED]]
// CHECK:         %[[NEG:.*]] = torch.aten.neg %[[ABS]]
// CHECK:         %[[EXP:.*]] = torch.aten.exp %[[NEG]]
// CHECK:         %[[LOG1P:.*]] = torch.aten.log1p %[[EXP]]
// CHECK:         %[[RELU:.*]] = torch.aten.relu %[[SCALED]]
// CHECK:         %[[SUM:.*]] = torch.aten.add.Tensor %[[RELU]], %[[LOG1P]]
// CHECK:         %[[SOFTPLUS:.*]] = torch.aten.div.Scalar %[[SUM]], %[[ONE]]
// CHECK:         %[[GT:.*]] = torch.aten.gt.Scalar %[[SCALED]], %[[THRESHOLD]]
// CHECK:         %[[SOFTPLUS_STABLE:.*]] = torch.aten.where.self %[[GT]], %arg0, %[[SOFTPLUS]]
// CHECK:         %[[TANH:.*]] = torch.aten.tanh %[[SOFTPLUS_STABLE]]
// CHECK:         %[[MUL:.*]] = torch.aten.mul.Tensor %arg0, %[[TANH]]
// CHECK:         return %[[MUL]]
func.func @torch.aten.mish$f8E8M0FNU(%arg0: !torch.vtensor<[2,3],f8E8M0FNU>) -> !torch.vtensor<[2,3],f8E8M0FNU> {
  %0 = torch.aten.mish %arg0 : !torch.vtensor<[2,3],f8E8M0FNU> -> !torch.vtensor<[2,3],f8E8M0FNU>
  return %0 : !torch.vtensor<[2,3],f8E8M0FNU>
}

// -----

// CHECK-LABEL: func.func @repeat_mixed_dims_broadcast_singletons
// CHECK-SAME: (%[[ARG0:.*]]: !torch.vtensor<[1,2,1],f32>) -> !torch.vtensor<[3,8,5],f32>
// CHECK-DAG: %[[CNEG1:.*]] = torch.constant.int -1
// CHECK-DAG: %[[C1:.*]] = torch.constant.int 1
// CHECK-DAG: %[[C2:.*]] = torch.constant.int 2
// CHECK-DAG: %[[C3:.*]] = torch.constant.int 3
// CHECK-DAG: %[[C4:.*]] = torch.constant.int 4
// CHECK-DAG: %[[C5:.*]] = torch.constant.int 5
// CHECK: %[[UNSQUEEZE:.*]] = torch.aten.unsqueeze %[[ARG0]], %[[C1]] : !torch.vtensor<[1,2,1],f32>, !torch.int -> !torch.vtensor<[1,1,2,1],f32>
// CHECK: %[[SHAPE:.*]] = torch.prim.ListConstruct %[[C3]], %[[C4]], %[[C2]], %[[C5]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK: %[[BROADCAST:.*]] = torch.aten.broadcast_to %[[UNSQUEEZE]], %[[SHAPE]] : !torch.vtensor<[1,1,2,1],f32>, !torch.list<int> -> !torch.vtensor<[3,4,2,5],f32>
// CHECK: %[[VIEW_SHAPE:.*]] = torch.prim.ListConstruct %[[C3]], %[[CNEG1]], %[[C5]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK: %[[VIEW:.*]] = torch.aten.view %[[BROADCAST]], %[[VIEW_SHAPE]] : !torch.vtensor<[3,4,2,5],f32>, !torch.list<int> -> !torch.vtensor<[3,8,5],f32>
// CHECK: return %[[VIEW]] : !torch.vtensor<[3,8,5],f32>
func.func @repeat_mixed_dims_broadcast_singletons(%arg0: !torch.vtensor<[1,2,1],f32>) -> !torch.vtensor<[3,8,5],f32> {
  %int3 = torch.constant.int 3
  %int4 = torch.constant.int 4
  %int5 = torch.constant.int 5
  %0 = torch.prim.ListConstruct %int3, %int4, %int5 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.repeat %arg0, %0 : !torch.vtensor<[1,2,1],f32>, !torch.list<int> -> !torch.vtensor<[3,8,5],f32>
  return %1 : !torch.vtensor<[3,8,5],f32>
}

// -----

// CHECK-LABEL: func @repeat_broadcasts_static_singleton_dims
func.func @repeat_broadcasts_static_singleton_dims(%arg0: !torch.vtensor<[1,1,6,1,4,4],f32>) -> !torch.vtensor<[4,1,6,2500,4,4],f32> {
  %int4 = torch.constant.int 4
  %int1 = torch.constant.int 1
  %int2500 = torch.constant.int 2500
  // CHECK-DAG: %[[C4:.*]] = torch.constant.int 4
  // CHECK-DAG: %[[C2500:.*]] = torch.constant.int 2500
  // CHECK-DAG: %[[C1:.*]] = torch.constant.int 1
  // CHECK-DAG: %[[C6:.*]] = torch.constant.int 6
  // CHECK: %[[SHAPE:.*]] = torch.prim.ListConstruct %[[C4]], %[[C1]], %[[C6]], %[[C2500]], %[[C4]], %[[C4]] : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK-NOT: torch.aten.unsqueeze
  // CHECK-NOT: torch.aten.flatten
  // CHECK: %[[BROADCAST:.*]] = torch.aten.broadcast_to %arg0, %[[SHAPE]] : !torch.vtensor<[1,1,6,1,4,4],f32>, !torch.list<int> -> !torch.vtensor<[4,1,6,2500,4,4],f32>
  // CHECK: return %[[BROADCAST]] : !torch.vtensor<[4,1,6,2500,4,4],f32>
  %repeats = torch.prim.ListConstruct %int4, %int1, %int1, %int2500, %int1, %int1 : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %0 = torch.aten.repeat %arg0, %repeats : !torch.vtensor<[1,1,6,1,4,4],f32>, !torch.list<int> -> !torch.vtensor<[4,1,6,2500,4,4],f32>
  return %0 : !torch.vtensor<[4,1,6,2500,4,4],f32>
}

// -----

// CHECK-LABEL: func.func @mean_dim_scalar
// CHECK-SAME: (%[[ARG0:.*]]: !torch.vtensor<[],f32>) -> !torch.vtensor<[],f32>
// CHECK: %[[ONE:.*]] = torch.constant.int 1
// CHECK-NOT: torch.aten.size.int
// CHECK: %[[SUM:.*]] = torch.aten.sum.dim_IntList %[[ARG0]]
// CHECK-NOT: torch.aten.size.int
// CHECK: %[[DIV:.*]] = torch.aten.div.Scalar %[[SUM]], %[[ONE]]
// CHECK: return %[[DIV]] : !torch.vtensor<[],f32>
func.func @mean_dim_scalar(%arg0: !torch.vtensor<[],f32>) -> !torch.vtensor<[],f32> {
  %dim = torch.constant.int 0
  %dims = torch.prim.ListConstruct %dim : (!torch.int) -> !torch.list<int>
  %keepdim = torch.constant.bool false
  %dtype = torch.constant.none
  %0 = torch.aten.mean.dim %arg0, %dims, %keepdim, %dtype : !torch.vtensor<[],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
  return %0 : !torch.vtensor<[],f32>
}

// -----

// CHECK-LABEL: func.func @mean_dim_scalar_negative_dim
// CHECK-SAME: (%[[ARG0:.*]]: !torch.vtensor<[],f32>) -> !torch.vtensor<[],f32>
// CHECK: %[[ONE:.*]] = torch.constant.int 1
// CHECK-NOT: torch.aten.size.int
// CHECK: %[[SUM:.*]] = torch.aten.sum.dim_IntList %[[ARG0]]
// CHECK-NOT: torch.aten.size.int
// CHECK: %[[DIV:.*]] = torch.aten.div.Scalar %[[SUM]], %[[ONE]]
// CHECK: return %[[DIV]] : !torch.vtensor<[],f32>
func.func @mean_dim_scalar_negative_dim(%arg0: !torch.vtensor<[],f32>) -> !torch.vtensor<[],f32> {
  %dim = torch.constant.int -1
  %dims = torch.prim.ListConstruct %dim : (!torch.int) -> !torch.list<int>
  %keepdim = torch.constant.bool false
  %dtype = torch.constant.none
  %0 = torch.aten.mean.dim %arg0, %dims, %keepdim, %dtype : !torch.vtensor<[],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
  return %0 : !torch.vtensor<[],f32>
 }

// -----

// CHECK-LABEL: func.func @torch.aten.diag_1d
// CHECK: %[[OFFSET:.*]] = torch.constant.int 0
// CHECK: %[[DIM1:.*]] = torch.constant.int -2
// CHECK: %[[DIM2:.*]] = torch.constant.int -1
// CHECK: %[[RESULT:.*]] = torch.aten.diag_embed %arg0, %[[OFFSET]], %[[DIM1]], %[[DIM2]] : !torch.vtensor<[3],f32>, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[3,3],f32>
// CHECK: return %[[RESULT]]
func.func @torch.aten.diag_1d(%arg0: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3,3],f32> {
  %int0 = torch.constant.int 0
  %0 = torch.aten.diag %arg0, %int0 : !torch.vtensor<[3],f32>, !torch.int -> !torch.vtensor<[3,3],f32>
  return %0 : !torch.vtensor<[3,3],f32>
}

// -----

// CHECK-LABEL: func.func @torch.aten.diag_2d
// CHECK: %[[ZERO:.*]] = torch.constant.int 0
// CHECK: %[[DIM2:.*]] = torch.constant.int 1
// CHECK: %[[RESULT:.*]] = torch.aten.diagonal %arg0, %[[ZERO]], %[[ZERO]], %[[DIM2]] : !torch.vtensor<[3,4],f32>, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[3],f32>
// CHECK: return %[[RESULT]]
func.func @torch.aten.diag_2d(%arg0: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3],f32> {
  %int0 = torch.constant.int 0
  %0 = torch.aten.diag %arg0, %int0 : !torch.vtensor<[3,4],f32>, !torch.int -> !torch.vtensor<[3],f32>
  return %0 : !torch.vtensor<[3],f32>
}

// -----

// CHECK-LABEL: func.func @test_nms_coordinate_normalization
// CHECK: %[[LOW:.*]]    = torch.aten.slice.Tensor %arg0, %int1, %int0, %int2, %int1 : !torch.vtensor<[6,4],f32>, {{.*}} -> !torch.vtensor<[6,2],f32>
// CHECK: %[[HIGH:.*]]   = torch.aten.slice.Tensor %arg0, %int1, %int2, %int4, %int1 : !torch.vtensor<[6,4],f32>, {{.*}} -> !torch.vtensor<[6,2],f32>
// CHECK: %[[ALOW:.*]]   = torch.aten.minimum %[[LOW]], %[[HIGH]] : !torch.vtensor<[6,2],f32>, !torch.vtensor<[6,2],f32> -> !torch.vtensor<[6,2],f32>
// CHECK: %[[AHIGH:.*]]  = torch.aten.maximum %[[LOW]], %[[HIGH]] : !torch.vtensor<[6,2],f32>, !torch.vtensor<[6,2],f32> -> !torch.vtensor<[6,2],f32>
// CHECK: %[[DIST:.*]]     = torch.aten.sub.Tensor %[[AHIGH]], %[[ALOW]], {{.*}} -> !torch.vtensor<[6,2],f32>
// CHECK: %[[AREA:.*]]     = torch.aten.prod.dim_int %[[DIST]], {{.*}} -> !torch.vtensor<[6],f32>
// CHECK: %[[CURBOX:.*]]   = torch.aten.slice.Tensor %arg0, %int0, %[[IDX1:[0-9]+]], %[[IDX1END:[0-9]+]], {{.*}} -> !torch.vtensor<[1,4],f32>
// CHECK: %[[P1:.*]]       = torch.aten.slice.Tensor %[[CURBOX]], %int1, %int0, %int2, %int1 : !torch.vtensor<[1,4],f32>, {{.*}} -> !torch.vtensor<[1,2],f32>
// CHECK: %[[P2:.*]]       = torch.aten.slice.Tensor %[[CURBOX]], %int1, %int2, %int4, %int1 : !torch.vtensor<[1,4],f32>, {{.*}} -> !torch.vtensor<[1,2],f32>
// CHECK: %[[CLOW:.*]]     = torch.aten.minimum %[[P1]], %[[P2]] : !torch.vtensor<[1,2],f32>, !torch.vtensor<[1,2],f32> -> !torch.vtensor<[1,2],f32>
// CHECK: %[[CHIGH:.*]]    = torch.aten.maximum %[[P1]], %[[P2]] : !torch.vtensor<[1,2],f32>, !torch.vtensor<[1,2],f32> -> !torch.vtensor<[1,2],f32>
// CHECK: %[[ILOW:.*]]     = torch.aten.maximum %[[ALOW]], %[[CLOW]] : !torch.vtensor<[6,2],f32>, !torch.vtensor<[1,2],f32> -> !torch.vtensor<[6,2],f32>
// CHECK: %[[IHIGH:.*]]    = torch.aten.minimum %[[AHIGH]], %[[CHIGH]] : !torch.vtensor<[6,2],f32>, !torch.vtensor<[1,2],f32> -> !torch.vtensor<[6,2],f32>
// CHECK: %[[IDIST:.*]]    = torch.aten.sub.Tensor %[[IHIGH]], %[[ILOW]], {{.*}} -> !torch.vtensor<[6,2],f32>
// CHECK: %[[ICLAMP:.*]]   = torch.aten.maximum %[[IDIST]], {{.*}} -> !torch.vtensor<[6,2],f32>
// CHECK: %[[INTER:.*]]    = torch.aten.prod.dim_int %[[ICLAMP]], {{.*}} -> !torch.vtensor<[6],f32>
// CHECK: torch.aten.slice.Tensor %[[AREA]], %int0, %[[IDX1]], %[[IDX1END]], {{.*}} -> !torch.vtensor<[1],f32>
// CHECK: torch.aten.div.Tensor %[[INTER]], {{.*}} -> !torch.vtensor<[6],f32>
func.func @test_nms_coordinate_normalization(%arg0: !torch.vtensor<[6,4],f32>, %arg1: !torch.vtensor<[6],f32>) -> !torch.vtensor<[6],si64> {
  %iou_threshold = torch.constant.float 0.5
  %0 = torch.torchvision.nms %arg0, %arg1, %iou_threshold : !torch.vtensor<[6,4],f32>, !torch.vtensor<[6],f32>, !torch.float -> !torch.vtensor<[6],si64>
  return %0 : !torch.vtensor<[6],si64>
}

// -----

// Rank-2 bool mask: nonzero is decomposed into cumsum+scatter_add+slice, then
// the [N,2] result is split into two [N] index tensors (one per dimension) via
// slice+squeeze pairs.  hacked_twin receives a list of 2 integer index tensors.
// CHECK-LABEL: func.func @rank2_bool_mask(
// CHECK:         torch.aten.cumsum
// CHECK:         torch.aten.scatter_add
// CHECK:         [[COL0:%.*]] = torch.aten.squeeze.dim
// CHECK:         [[COL1:%.*]] = torch.aten.squeeze.dim
// CHECK:         [[LIST:%.*]] = torch.prim.ListConstruct [[COL0]], [[COL1]] : (!torch.vtensor<[?],si64>, !torch.vtensor<[?],si64>)
// CHECK-NOT:     torch.aten.index_put
// CHECK:         torch.aten.index_put.hacked_twin {{.*}}, [[LIST]]
func.func @rank2_bool_mask(%input: !torch.vtensor<[4,4],f32>,
                           %mask: !torch.vtensor<[4,4],i1>,
                           %vals: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4,4],f32> {
  %false = torch.constant.bool false
  %indices = torch.prim.ListConstruct %mask
      : (!torch.vtensor<[4,4],i1>) -> !torch.list<optional<vtensor<[4,4],i1>>>
  %result = torch.aten.index_put %input, %indices, %vals, %false
      : !torch.vtensor<[4,4],f32>, !torch.list<optional<vtensor<[4,4],i1>>>,
        !torch.vtensor<[4],f32>, !torch.bool -> !torch.vtensor<[4,4],f32>
  return %result : !torch.vtensor<[4,4],f32>
}

// -----

// Mask dimension mismatch: mask[0]=3 but input[0]=4, so the decomposition
// should bail and leave the op unconverted.
// CHECK-LABEL: func.func @bool_mask_dim_mismatch(
// CHECK-NOT:     torch.aten.nonzero
// CHECK:         torch.aten.index_put
func.func @bool_mask_dim_mismatch(%input: !torch.vtensor<[4,4],f32>,
                                   %mask: !torch.vtensor<[3,4],i1>,
                                   %vals: !torch.vtensor<[12],f32>) -> !torch.vtensor<[4,4],f32> {
  %false = torch.constant.bool false
  %indices = torch.prim.ListConstruct %mask
      : (!torch.vtensor<[3,4],i1>) -> !torch.list<optional<vtensor<[3,4],i1>>>
  %result = torch.aten.index_put %input, %indices, %vals, %false
      : !torch.vtensor<[4,4],f32>, !torch.list<optional<vtensor<[3,4],i1>>>,
        !torch.vtensor<[12],f32>, !torch.bool -> !torch.vtensor<[4,4],f32>
  return %result : !torch.vtensor<[4,4],f32>
}

// -----

// Mixed integer and bool indices: the bool slot is expanded to an integer index
// tensor; the integer slot is passed through unchanged.
// CHECK-LABEL: func.func @mixed_int_and_bool(
// CHECK:         torch.aten.cumsum
// CHECK:         torch.aten.scatter_add
// CHECK:         torch.aten.slice.Tensor
// CHECK:         [[EXPANDED:%.*]] = torch.aten.view
// CHECK:         [[LIST:%.*]] = torch.prim.ListConstruct %arg1, [[EXPANDED]] : (!torch.vtensor<[3],si64>, !torch.vtensor<[?],si64>)
// CHECK-NOT:     torch.aten.index_put
// CHECK:         torch.aten.index_put.hacked_twin {{.*}}, [[LIST]]
func.func @mixed_int_and_bool(%input: !torch.vtensor<[5,5],f32>,
                               %idx: !torch.vtensor<[3],si64>,
                               %mask: !torch.vtensor<[5],i1>,
                               %values: !torch.vtensor<[3],f32>) -> !torch.vtensor<[5,5],f32> {
  %false = torch.constant.bool false
  %indices = torch.prim.ListConstruct %idx, %mask
      : (!torch.vtensor<[3],si64>, !torch.vtensor<[5],i1>) -> !torch.list<optional<vtensor>>
  %result = torch.aten.index_put %input, %indices, %values, %false
      : !torch.vtensor<[5,5],f32>, !torch.list<optional<vtensor>>, !torch.vtensor<[3],f32>, !torch.bool
      -> !torch.vtensor<[5,5],f32>
  return %result : !torch.vtensor<[5,5],f32>
}

// -----

// CHECK-LABEL: func.func @addbmm
// CHECK-DAG:     %[[HALF:.*]] = torch.constant.float 5.000000e-01
// CHECK-DAG:     %[[ALPHA:.*]] = torch.constant.float 2.000000e+00
// CHECK-DAG:     %[[ZERO:.*]] = torch.constant.int 0
// CHECK-DAG:     %[[ONE:.*]] = torch.constant.int 1
// CHECK-DAG:     %[[TWO:.*]] = torch.constant.int 2
// CHECK:         %[[PERMUTED:.*]] = torch.aten.permute %arg1,
// CHECK:         %[[LHS:.*]] = torch.prims.collapse %[[PERMUTED]], %[[ONE]], %[[TWO]]
// CHECK:         %[[RHS:.*]] = torch.prims.collapse %arg2, %[[ZERO]], %[[ONE]]
// CHECK:         %[[CONTRACTION:.*]] = torch.aten.mm %[[LHS]], %[[RHS]]
// CHECK:         %[[SCALED_INPUT:.*]] = torch.aten.mul.Scalar %arg0, %[[HALF]]
// CHECK:         %[[RESULT:.*]] = torch.aten.add.Tensor %[[SCALED_INPUT]], %[[CONTRACTION]], %[[ALPHA]]
// CHECK:         return %[[RESULT]]
func.func @addbmm(%arg0: !torch.vtensor<[2,7],f32>, %arg1: !torch.vtensor<[5,2,9],f32>, %arg2: !torch.vtensor<[5,9,7],f32>) -> !torch.vtensor<[2,7],f32> {
  %float0_5 = torch.constant.float 5.000000e-01
  %float2 = torch.constant.float 2.000000e+00
  %0 = torch.aten.addbmm %arg0, %arg1, %arg2, %float0_5, %float2 : !torch.vtensor<[2,7],f32>, !torch.vtensor<[5,2,9],f32>, !torch.vtensor<[5,9,7],f32>, !torch.float, !torch.float -> !torch.vtensor<[2,7],f32>
  return %0 : !torch.vtensor<[2,7],f32>
}

// -----

// CHECK-LABEL: func.func @addbmm_beta_zero
// CHECK-NOT:     torch.aten.mul.Scalar %arg0
// CHECK:         %[[PERMUTED:.*]] = torch.aten.permute %arg1,
// CHECK:         %[[LHS:.*]] = torch.prims.collapse %[[PERMUTED]],
// CHECK:         %[[RHS:.*]] = torch.prims.collapse %arg2,
// CHECK:         %[[CONTRACTION:.*]] = torch.aten.mm %[[LHS]], %[[RHS]]
// CHECK:         %[[RESULT:.*]] = torch.aten.mul.Scalar %[[CONTRACTION]], %{{.*}}
// CHECK:         return %[[RESULT]]
func.func @addbmm_beta_zero(%arg0: !torch.vtensor<[2,7],f32>, %arg1: !torch.vtensor<[5,2,9],f32>, %arg2: !torch.vtensor<[5,9,7],f32>) -> !torch.vtensor<[2,7],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %float2 = torch.constant.float 2.000000e+00
  %0 = torch.aten.addbmm %arg0, %arg1, %arg2, %float0, %float2 : !torch.vtensor<[2,7],f32>, !torch.vtensor<[5,2,9],f32>, !torch.vtensor<[5,9,7],f32>, !torch.float, !torch.float -> !torch.vtensor<[2,7],f32>
  return %0 : !torch.vtensor<[2,7],f32>
}

// -----

// CHECK-LABEL: func.func @addbmm_f16
// CHECK-SAME: (%[[ARG0:.*]]: !torch.vtensor<[2,7],f16>, %[[ARG1:.*]]: !torch.vtensor<[5,2,9],f16>, %[[ARG2:.*]]: !torch.vtensor<[5,9,7],f16>) -> !torch.vtensor<[2,7],f16>
// CHECK-DAG: %[[BETA:.*]] = torch.constant.float 5.000000e-01
// CHECK-DAG: %[[ALPHA:.*]] = torch.constant.float 2.000000e+00
// CHECK: %[[RESULT:.*]] = torch.aten.addbmm %[[ARG0]], %[[ARG1]], %[[ARG2]], %[[BETA]], %[[ALPHA]] : !torch.vtensor<[2,7],f16>, !torch.vtensor<[5,2,9],f16>, !torch.vtensor<[5,9,7],f16>, !torch.float, !torch.float -> !torch.vtensor<[2,7],f16>
// CHECK: return %[[RESULT]] : !torch.vtensor<[2,7],f16>
func.func @addbmm_f16(%arg0: !torch.vtensor<[2,7],f16>, %arg1: !torch.vtensor<[5,2,9],f16>, %arg2: !torch.vtensor<[5,9,7],f16>) -> !torch.vtensor<[2,7],f16> {
  %float0_5 = torch.constant.float 5.000000e-01
  %float2 = torch.constant.float 2.000000e+00
  %0 = torch.aten.addbmm %arg0, %arg1, %arg2, %float0_5, %float2 : !torch.vtensor<[2,7],f16>, !torch.vtensor<[5,2,9],f16>, !torch.vtensor<[5,9,7],f16>, !torch.float, !torch.float -> !torch.vtensor<[2,7],f16>
  return %0 : !torch.vtensor<[2,7],f16>
}

// -----

// CHECK-LABEL: func.func @addbmm_zero_batch
// CHECK:         %[[PERMUTED:.*]] = torch.aten.permute %arg1,
// CHECK:         %[[LHS:.*]] = torch.prims.collapse %[[PERMUTED]], {{.*}} : !torch.vtensor<[2,0,9],f32>, !torch.int, !torch.int -> !torch.vtensor<[2,0],f32>
// CHECK:         %[[RHS:.*]] = torch.prims.collapse %arg2, {{.*}} : !torch.vtensor<[0,9,7],f32>, !torch.int, !torch.int -> !torch.vtensor<[0,7],f32>
// CHECK:         %[[CONTRACTION:.*]] = torch.aten.mm %[[LHS]], %[[RHS]]
// CHECK:         return
func.func @addbmm_zero_batch(%arg0: !torch.vtensor<[2,7],f32>, %arg1: !torch.vtensor<[0,2,9],f32>, %arg2: !torch.vtensor<[0,9,7],f32>) -> !torch.vtensor<[2,7],f32> {
  %float1 = torch.constant.float 1.000000e+00
  %0 = torch.aten.addbmm %arg0, %arg1, %arg2, %float1, %float1 : !torch.vtensor<[2,7],f32>, !torch.vtensor<[0,2,9],f32>, !torch.vtensor<[0,9,7],f32>, !torch.float, !torch.float -> !torch.vtensor<[2,7],f32>
  return %0 : !torch.vtensor<[2,7],f32>
}

// -----

// ord = +inf: linalg_vector_norm decomposes to abs + amax (amax then further
// decomposes to max.dim within the same pass run).
// CHECK-LABEL: func.func @torch.aten.linalg_vector_norm$pos_inf(
// CHECK:         %[[ABS:.*]] = torch.aten.abs %arg0
// CHECK:         torch.aten.max.dim %[[ABS]]
// CHECK-NOT:     torch.aten.linalg_vector_norm
func.func @torch.aten.linalg_vector_norm$pos_inf(%arg0: !torch.vtensor<[5],f32>) -> !torch.vtensor<[],f32> {
  %ord = torch.constant.float 0x7FF0000000000000
  %dim = torch.constant.none
  %keepdim = torch.constant.bool false
  %dtype = torch.constant.none
  %0 = torch.aten.linalg_vector_norm %arg0, %ord, %dim, %keepdim, %dtype : !torch.vtensor<[5],f32>, !torch.float, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
  return %0 : !torch.vtensor<[],f32>
}

// -----

// ord = -inf: linalg_vector_norm decomposes to abs + amin (amin then further
// decomposes to min.dim within the same pass run).
// CHECK-LABEL: func.func @torch.aten.linalg_vector_norm$neg_inf(
// CHECK:         %[[ABS:.*]] = torch.aten.abs %arg0
// CHECK:         torch.aten.min.dim %[[ABS]]
// CHECK-NOT:     torch.aten.linalg_vector_norm
func.func @torch.aten.linalg_vector_norm$neg_inf(%arg0: !torch.vtensor<[5],f32>) -> !torch.vtensor<[],f32> {
  %ord = torch.constant.float 0xFFF0000000000000
  %dim = torch.constant.none
  %keepdim = torch.constant.bool false
  %dtype = torch.constant.none
  %0 = torch.aten.linalg_vector_norm %arg0, %ord, %dim, %keepdim, %dtype : !torch.vtensor<[5],f32>, !torch.float, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
  return %0 : !torch.vtensor<[],f32>
}

// -----

// Scalars accept dim 0, dim -1, and an empty dimension list. keepdim does
// not add a dimension to a scalar result.
// CHECK-LABEL: func.func @scalar_amin_amax(
// CHECK-SAME: %[[F32:.*]]: !torch.vtensor<[],f32>, %[[F16:.*]]: !torch.vtensor<[],f16>, %[[BF16:.*]]: !torch.vtensor<[],bf16>)
// CHECK-NOT: torch.aten.amin
// CHECK-NOT: torch.aten.amax
// CHECK: return %[[F32]], %[[F16]], %[[BF16]], %[[BF16]]
func.func @scalar_amin_amax(%arg0: !torch.vtensor<[],f32>, %arg1: !torch.vtensor<[],f16>, %arg2: !torch.vtensor<[],bf16>) -> (!torch.vtensor<[],f32>, !torch.vtensor<[],f16>, !torch.vtensor<[],bf16>, !torch.vtensor<[],bf16>) {
  %zero = torch.constant.int 0
  %minus_one = torch.constant.int -1
  %dim_zero = torch.prim.ListConstruct %zero : (!torch.int) -> !torch.list<int>
  %dim_minus_one = torch.prim.ListConstruct %minus_one : (!torch.int) -> !torch.list<int>
  %empty = torch.prim.ListConstruct : () -> !torch.list<int>
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %0 = torch.aten.amin %arg0, %dim_zero, %false : !torch.vtensor<[],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],f32>
  %1 = torch.aten.amax %arg1, %dim_minus_one, %true : !torch.vtensor<[],f16>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],f16>
  %2 = torch.aten.amin %arg2, %empty, %true : !torch.vtensor<[],bf16>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],bf16>
  %3 = torch.aten.amax %arg2, %empty, %false : !torch.vtensor<[],bf16>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],bf16>
  return %0, %1, %2, %3 : !torch.vtensor<[],f32>, !torch.vtensor<[],f16>, !torch.vtensor<[],bf16>, !torch.vtensor<[],bf16>
}

// -----

// Invalid axes and repeated scalar dimensions must not become identities.
// CHECK-LABEL: func.func @scalar_amin_amax_invalid_dims(
// CHECK-SAME: %[[INPUT:.*]]: !torch.vtensor<[],f32>)
// CHECK-DAG: %[[ONE:.*]] = torch.constant.int 1{{$}}
// CHECK-DAG: %[[MINUS_TWO:.*]] = torch.constant.int -2{{$}}
// CHECK-DAG: %[[ZERO:.*]] = torch.constant.int 0{{$}}
// CHECK-DAG: %[[MINUS_ONE:.*]] = torch.constant.int -1{{$}}
// CHECK-DAG: %[[FALSE:.*]] = torch.constant.bool false
// CHECK-DAG: %[[TOO_LARGE:.*]] = torch.prim.ListConstruct %[[ONE]] : (!torch.int) -> !torch.list<int>
// CHECK-DAG: %[[TOO_SMALL:.*]] = torch.prim.ListConstruct %[[MINUS_TWO]] : (!torch.int) -> !torch.list<int>
// CHECK-DAG: %[[DUPLICATE_DIMS:.*]] = torch.prim.ListConstruct %[[ZERO]], %[[ZERO]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK-DAG: %[[ALIASED_DIMS:.*]] = torch.prim.ListConstruct %[[ZERO]], %[[MINUS_ONE]] : (!torch.int, !torch.int) -> !torch.list<int>
// CHECK: %[[MIN:.*]] = torch.aten.amin %[[INPUT]], %[[TOO_LARGE]], %[[FALSE]] : !torch.vtensor<[],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],f32>
// CHECK: %[[MAX:.*]] = torch.aten.amax %[[INPUT]], %[[TOO_SMALL]], %[[FALSE]] : !torch.vtensor<[],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],f32>
// CHECK: %[[DUPLICATE:.*]] = torch.aten.amin %[[INPUT]], %[[DUPLICATE_DIMS]], %[[FALSE]] : !torch.vtensor<[],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],f32>
// CHECK: %[[ALIASED:.*]] = torch.aten.amax %[[INPUT]], %[[ALIASED_DIMS]], %[[FALSE]] : !torch.vtensor<[],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],f32>
// CHECK: return %[[MIN]], %[[MAX]], %[[DUPLICATE]], %[[ALIASED]] : !torch.vtensor<[],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[],f32>
func.func @scalar_amin_amax_invalid_dims(%arg0: !torch.vtensor<[],f32>) -> (!torch.vtensor<[],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[],f32>) {
  %one = torch.constant.int 1
  %minus_two = torch.constant.int -2
  %zero = torch.constant.int 0
  %minus_one = torch.constant.int -1
  %too_large = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
  %too_small = torch.prim.ListConstruct %minus_two : (!torch.int) -> !torch.list<int>
  %duplicate = torch.prim.ListConstruct %zero, %zero : (!torch.int, !torch.int) -> !torch.list<int>
  %aliased = torch.prim.ListConstruct %zero, %minus_one : (!torch.int, !torch.int) -> !torch.list<int>
  %false = torch.constant.bool false
  %0 = torch.aten.amin %arg0, %too_large, %false : !torch.vtensor<[],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],f32>
  %1 = torch.aten.amax %arg0, %too_small, %false : !torch.vtensor<[],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],f32>
  %2 = torch.aten.amin %arg0, %duplicate, %false : !torch.vtensor<[],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],f32>
  %3 = torch.aten.amax %arg0, %aliased, %false : !torch.vtensor<[],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],f32>
  return %0, %1, %2, %3 : !torch.vtensor<[],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[],f32>
}

// -----

// CHECK-LABEL: func.func @scalar_amin_unknown_dim(
// CHECK-SAME: %[[INPUT:.*]]: !torch.vtensor<[],f32>, %[[DIMS:.*]]: !torch.list<int>)
// CHECK: %[[FALSE:.*]] = torch.constant.bool false
// CHECK: %[[MIN:.*]] = torch.aten.amin %[[INPUT]], %[[DIMS]], %[[FALSE]] : !torch.vtensor<[],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],f32>
// CHECK: return %[[MIN]] : !torch.vtensor<[],f32>
func.func @scalar_amin_unknown_dim(%arg0: !torch.vtensor<[],f32>, %dim: !torch.list<int>) -> !torch.vtensor<[],f32> {
  %false = torch.constant.bool false
  %0 = torch.aten.amin %arg0, %dim, %false : !torch.vtensor<[],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[],f32>
  return %0 : !torch.vtensor<[],f32>
}

// -----

// Non-scalar reductions still select values along their specified dimensions.
// CHECK-LABEL: func.func @nonscalar_amin_amax(
// CHECK: %[[MIN:.*]], %{{.*}} = torch.aten.min.dim
// CHECK: %[[MAX:.*]], %{{.*}} = torch.aten.max.dim
// CHECK: return %[[MIN]], %[[MAX]]
func.func @nonscalar_amin_amax(%arg0: !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[2,1],f32>) {
  %one = torch.constant.int 1
  %dim = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %0 = torch.aten.amin %arg0, %dim, %false : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[2],f32>
  %1 = torch.aten.amax %arg0, %dim, %true : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[2,1],f32>
  return %0, %1 : !torch.vtensor<[2],f32>, !torch.vtensor<[2,1],f32>
}

// -----

// Scalar infinite norms become abs, not the unmodified scalar input.
// CHECK-LABEL: func.func @scalar_infinite_vector_norm(
// CHECK: %[[NEG_ABS:.*]] = torch.aten.abs %arg0
// CHECK: %[[POS_ABS:.*]] = torch.aten.abs %arg1
// CHECK-NOT: torch.aten.amin
// CHECK-NOT: torch.aten.amax
// CHECK-NOT: torch.aten.linalg_vector_norm
// CHECK: return %[[NEG_ABS]], %[[POS_ABS]]
func.func @scalar_infinite_vector_norm(%arg0: !torch.vtensor<[],f32>, %arg1: !torch.vtensor<[],bf16>) -> (!torch.vtensor<[],f32>, !torch.vtensor<[],bf16>) {
  %neg_inf = torch.constant.float 0xFFF0000000000000
  %pos_inf = torch.constant.float 0x7FF0000000000000
  %zero = torch.constant.int 0
  %minus_one = torch.constant.int -1
  %dim_zero = torch.prim.ListConstruct %zero : (!torch.int) -> !torch.list<int>
  %dim_minus_one = torch.prim.ListConstruct %minus_one : (!torch.int) -> !torch.list<int>
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  %0 = torch.aten.linalg_vector_norm %arg0, %neg_inf, %dim_zero, %false, %none : !torch.vtensor<[],f32>, !torch.float, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
  %1 = torch.aten.linalg_vector_norm %arg1, %pos_inf, %dim_minus_one, %true, %none : !torch.vtensor<[],bf16>, !torch.float, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[],bf16>
  return %0, %1 : !torch.vtensor<[],f32>, !torch.vtensor<[],bf16>
}

// -----

// ord = 0: linalg_vector_norm decomposes to the count of nonzeros,
// sum(|x| != 0), via abs + ne.Scalar + sum.dim_IntList.
// CHECK-LABEL: func.func @torch.aten.linalg_vector_norm$zero(
// CHECK:         %[[ABS:.*]] = torch.aten.abs %arg0
// CHECK:         %[[NE:.*]] = torch.aten.ne.Scalar %[[ABS]]
// CHECK:         torch.aten.sum.dim_IntList %[[NE]]
// CHECK-NOT:     torch.aten.linalg_vector_norm
func.func @torch.aten.linalg_vector_norm$zero(%arg0: !torch.vtensor<[5],f32>) -> !torch.vtensor<[],f32> {
  %ord = torch.constant.float 0.0
  %dim = torch.constant.none
  %keepdim = torch.constant.bool false
  %dtype = torch.constant.none
  %0 = torch.aten.linalg_vector_norm %arg0, %ord, %dim, %keepdim, %dtype : !torch.vtensor<[5],f32>, !torch.float, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
  return %0 : !torch.vtensor<[],f32>
}

// -----

// ord is a Scalar, so an integer ord = 0 imports as a torch.constant.int; it
// must still take the count-of-nonzeros decomposition.
// CHECK-LABEL: func.func @torch.aten.linalg_vector_norm$zero_int(
// CHECK:         %[[ABS:.*]] = torch.aten.abs %arg0
// CHECK:         %[[NE:.*]] = torch.aten.ne.Scalar %[[ABS]]
// CHECK:         torch.aten.sum.dim_IntList %[[NE]]
// CHECK-NOT:     torch.aten.linalg_vector_norm
func.func @torch.aten.linalg_vector_norm$zero_int(%arg0: !torch.vtensor<[5],f32>) -> !torch.vtensor<[],f32> {
  %ord = torch.constant.int 0
  %dim = torch.constant.none
  %keepdim = torch.constant.bool false
  %dtype = torch.constant.none
  %0 = torch.aten.linalg_vector_norm %arg0, %ord, %dim, %keepdim, %dtype : !torch.vtensor<[5],f32>, !torch.int, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
  return %0 : !torch.vtensor<[],f32>
}

// -----

// Finite ord is left untouched by decomposition (lowered by the backends).
// CHECK-LABEL: func.func @torch.aten.linalg_vector_norm$finite(
// CHECK:         torch.aten.linalg_vector_norm
func.func @torch.aten.linalg_vector_norm$finite(%arg0: !torch.vtensor<[5],f32>) -> !torch.vtensor<[],f32> {
  %ord = torch.constant.float 3.0
  %dim = torch.constant.none
  %keepdim = torch.constant.bool false
  %dtype = torch.constant.none
  %0 = torch.aten.linalg_vector_norm %arg0, %ord, %dim, %keepdim, %dtype : !torch.vtensor<[5],f32>, !torch.float, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
  return %0 : !torch.vtensor<[],f32>
}

// -----

// ord = +inf with an explicit dim and keepdim = true: the reduced dim is
// carried through to max.dim (which keeps it as size-1), so the result keeps
// the input rank.
// CHECK-LABEL: func.func @torch.aten.linalg_vector_norm$pos_inf_dim_keepdim(
// CHECK:         %[[ABS:.*]] = torch.aten.abs %arg0
// CHECK:         torch.aten.max.dim %[[ABS]], %{{.*}}, %true
// CHECK-NOT:     torch.aten.linalg_vector_norm
func.func @torch.aten.linalg_vector_norm$pos_inf_dim_keepdim(%arg0: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,1],f32> {
  %ord = torch.constant.float 0x7FF0000000000000
  %d = torch.constant.int 1
  %dim = torch.prim.ListConstruct %d : (!torch.int) -> !torch.list<int>
  %keepdim = torch.constant.bool true
  %dtype = torch.constant.none
  %0 = torch.aten.linalg_vector_norm %arg0, %ord, %dim, %keepdim, %dtype : !torch.vtensor<[3,4],f32>, !torch.float, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[3,1],f32>
  return %0 : !torch.vtensor<[3,1],f32>
}

// -----

// ord = 0 with an explicit dim and keepdim = true: the dim list and keepdim are
// forwarded to sum.dim_IntList, so the count of nonzeros keeps the reduced dim
// as size-1.
// CHECK-LABEL: func.func @torch.aten.linalg_vector_norm$zero_dim_keepdim(
// CHECK:         %[[ABS:.*]] = torch.aten.abs %arg0
// CHECK:         %[[NE:.*]] = torch.aten.ne.Scalar %[[ABS]]
// CHECK:         torch.aten.sum.dim_IntList %[[NE]], %{{.*}}, %true
// CHECK-NOT:     torch.aten.linalg_vector_norm
func.func @torch.aten.linalg_vector_norm$zero_dim_keepdim(%arg0: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,1],f32> {
  %ord = torch.constant.float 0.0
  %d = torch.constant.int 1
  %dim = torch.prim.ListConstruct %d : (!torch.int) -> !torch.list<int>
  %keepdim = torch.constant.bool true
  %dtype = torch.constant.none
  %0 = torch.aten.linalg_vector_norm %arg0, %ord, %dim, %keepdim, %dtype : !torch.vtensor<[3,4],f32>, !torch.float, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[3,1],f32>
  return %0 : !torch.vtensor<[3,1],f32>
}

// -----

// logaddexp is decomposed to the numerically stable form
//   max(a, b) + log1p(exp(-|a - b|))
// rather than the naive log(exp(a) + exp(b)) (which overflows to +inf in fp32
// once a or b exceeds ~88). Only ever exponentiating -|a - b| <= 0 avoids this.
// When a == b == +/-inf the diff is NaN, so an inf-mask on max(a, b) selects
// that infinity (matching PyTorch) instead of returning NaN.
// CHECK-LABEL: func.func @torch.aten.logaddexp(
// CHECK-SAME:      %[[A:.*]]: !torch.vtensor<[3,4],f32>, %[[B:.*]]: !torch.vtensor<[3,4],f32>
// CHECK:         %[[SUB:.*]] = torch.aten.sub.Tensor %[[A]], %[[B]]
// CHECK:         %[[ABS:.*]] = torch.aten.abs %[[SUB]]
// CHECK:         %[[NEG:.*]] = torch.aten.neg %[[ABS]]
// CHECK:         %[[MAX:.*]] = torch.aten.maximum %[[A]], %[[B]]
// CHECK:         %[[EXP:.*]] = torch.aten.exp %[[NEG]]
// CHECK:         %[[LOG1P:.*]] = torch.aten.log1p %[[EXP]]
// CHECK:         %[[STABLE:.*]] = torch.aten.add.Tensor %[[MAX]], %[[LOG1P]]
// isinf(max) is itself decomposed within this pass to abs(max) == inf.
// CHECK:         %[[ABSMAX:.*]] = torch.aten.abs %[[MAX]]
// CHECK:         %[[ISINF:.*]] = torch.aten.eq.Scalar %[[ABSMAX]], %{{.*}}
// CHECK:         %[[RES:.*]] = torch.aten.where.self %[[ISINF]], %[[MAX]], %[[STABLE]]
// CHECK-NOT:     torch.aten.logaddexp
// CHECK:         return %[[RES]]
func.func @torch.aten.logaddexp(%arg0: !torch.vtensor<[3,4],f32>, %arg1: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32> {
  %0 = torch.aten.logaddexp %arg0, %arg1 : !torch.vtensor<[3,4],f32>, !torch.vtensor<[3,4],f32> -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// logaddexp2 uses the base-2 analogue of the stable form:
//   max(a, b) + log2(1 + 2^(-|a - b|)).
// The same inf-mask on max(a, b) selects a +/-inf input over the NaN diff.
// CHECK-LABEL: func.func @torch.aten.logaddexp2(
// CHECK-SAME:      %[[A:.*]]: !torch.vtensor<[3,4],f32>, %[[B:.*]]: !torch.vtensor<[3,4],f32>
// CHECK:         %[[SUB:.*]] = torch.aten.sub.Tensor %[[A]], %[[B]]
// CHECK:         %[[ABS:.*]] = torch.aten.abs %[[SUB]]
// CHECK:         %[[NEG:.*]] = torch.aten.neg %[[ABS]]
// CHECK:         %[[MAX:.*]] = torch.aten.maximum %[[A]], %[[B]]
// CHECK:         %[[POW:.*]] = torch.aten.pow.Scalar %{{.*}}, %[[NEG]]
// CHECK:         %[[ADD1:.*]] = torch.aten.add.Scalar %[[POW]]
// CHECK:         %[[LOG2:.*]] = torch.aten.log2 %[[ADD1]]
// CHECK:         %[[STABLE:.*]] = torch.aten.add.Tensor %[[MAX]], %[[LOG2]]
// isinf(max) is itself decomposed within this pass to abs(max) == inf.
// CHECK:         %[[ABSMAX:.*]] = torch.aten.abs %[[MAX]]
// CHECK:         %[[ISINF:.*]] = torch.aten.eq.Scalar %[[ABSMAX]], %{{.*}}
// CHECK:         %[[RES:.*]] = torch.aten.where.self %[[ISINF]], %[[MAX]], %[[STABLE]]
// CHECK-NOT:     torch.aten.logaddexp2
// CHECK:         return %[[RES]]
func.func @torch.aten.logaddexp2(%arg0: !torch.vtensor<[3,4],f32>, %arg1: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32> {
  %0 = torch.aten.logaddexp2 %arg0, %arg1 : !torch.vtensor<[3,4],f32>, !torch.vtensor<[3,4],f32> -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// softplus(x, beta, threshold) uses the numerically stable inner arm
//   (max(z, 0) + log1p(exp(-|z|))) / beta,  z = x * beta
// which only ever exponentiates -|z| <= 0. The threshold select is kept so
// the op still honors its `threshold` argument.
// CHECK-LABEL: func.func @torch.aten.softplus(
// CHECK-SAME:      %[[X:.*]]: !torch.vtensor<[3,4],f32>
// CHECK:         %[[Z:.*]] = torch.aten.mul.Scalar %[[X]], %{{.*}}
// CHECK:         %[[ABS:.*]] = torch.aten.abs %[[Z]]
// CHECK:         %[[NEG:.*]] = torch.aten.neg %[[ABS]]
// CHECK:         %[[EXP:.*]] = torch.aten.exp %[[NEG]]
// CHECK:         %[[LOG1P:.*]] = torch.aten.log1p %[[EXP]]
// CHECK:         %[[RELU:.*]] = torch.aten.relu %[[Z]]
// CHECK:         %[[SUM:.*]] = torch.aten.add.Tensor %[[RELU]], %[[LOG1P]]
// CHECK:         %[[OUT:.*]] = torch.aten.div.Scalar %[[SUM]], %{{.*}}
// CHECK:         %[[COND:.*]] = torch.aten.gt.Scalar %[[Z]], %{{.*}}
// CHECK:         %[[RES:.*]] = torch.aten.where.self %[[COND]], %[[X]], %[[OUT]]
// CHECK-NOT:     torch.aten.softplus
// CHECK:         return %[[RES]]
func.func @torch.aten.softplus(%arg0: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[3,4],f32> {
  %beta = torch.constant.int 1
  %threshold = torch.constant.int 20
  %0 = torch.aten.softplus %arg0, %beta, %threshold : !torch.vtensor<[3,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// Decompose quantized_decomposed.quantize_per_tensor.tensor into the
// scalar-qparam quantize_per_tensor form by extracting scale/zp with
// aten.item.
// CHECK-LABEL: func.func @decompose_quantize_per_tensor_tensor(
// CHECK-SAME:    %[[INPUT:[^:,]+]]: !torch.vtensor<[4,8],f32>,
// CHECK-SAME:    %[[SCALE:[^:,]+]]: !torch.vtensor<[],f32>,
// CHECK-SAME:    %[[ZP:[^:,]+]]: !torch.vtensor<[],si32>
// CHECK-DAG:   %[[SCALE_V:.*]] = torch.aten.item %[[SCALE]]
// CHECK-DAG:   %[[ZP_V:.*]] = torch.aten.item %[[ZP]]
// CHECK:       %[[OUT:.*]] = torch.quantized_decomposed.quantize_per_tensor
// CHECK-SAME:    %[[INPUT]], %[[SCALE_V]], %[[ZP_V]]
// CHECK-NOT:   torch.quantized_decomposed.quantize_per_tensor.tensor
// CHECK:       return %[[OUT]]
func.func @decompose_quantize_per_tensor_tensor(
    %input: !torch.vtensor<[4,8],f32>,
    %scale: !torch.vtensor<[],f32>,
    %zp: !torch.vtensor<[],si32>)
    -> !torch.vtensor<[4,8],si8> {
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %out = torch.quantized_decomposed.quantize_per_tensor.tensor
      %input, %scale, %zp, %qmin, %qmax, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[],si32>,
        !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4,8],si8>
  return %out : !torch.vtensor<[4,8],si8>
}

// -----

// Decompose quantized_decomposed.quantize_per_tensor.tensor2 into the
// scalar-qparam quantize_per_tensor form (qmin/qmax are also 0-d tensors).
// CHECK-LABEL: func.func @decompose_quantize_per_tensor_tensor2(
// CHECK-SAME:    %[[INPUT:[^:,]+]]: !torch.vtensor<[4,8],f32>,
// CHECK-SAME:    %[[SCALE:[^:,]+]]: !torch.vtensor<[],f32>,
// CHECK-SAME:    %[[ZP:[^:,]+]]: !torch.vtensor<[],si32>,
// CHECK-SAME:    %[[QMIN:[^:,]+]]: !torch.vtensor<[],si32>,
// CHECK-SAME:    %[[QMAX:[^:,]+]]: !torch.vtensor<[],si32>
// CHECK-DAG:   %[[SCALE_V:.*]] = torch.aten.item %[[SCALE]]
// CHECK-DAG:   %[[ZP_V:.*]] = torch.aten.item %[[ZP]]
// CHECK-DAG:   %[[QMIN_V:.*]] = torch.aten.item %[[QMIN]]
// CHECK-DAG:   %[[QMAX_V:.*]] = torch.aten.item %[[QMAX]]
// CHECK:       %[[OUT:.*]] = torch.quantized_decomposed.quantize_per_tensor
// CHECK-SAME:    %[[INPUT]], %[[SCALE_V]], %[[ZP_V]], %[[QMIN_V]], %[[QMAX_V]]
// CHECK-NOT:   torch.quantized_decomposed.quantize_per_tensor.tensor2
// CHECK:       return %[[OUT]]
func.func @decompose_quantize_per_tensor_tensor2(
    %input: !torch.vtensor<[4,8],f32>,
    %scale: !torch.vtensor<[],f32>,
    %zp: !torch.vtensor<[],si32>,
    %qmin_t: !torch.vtensor<[],si32>,
    %qmax_t: !torch.vtensor<[],si32>)
    -> !torch.vtensor<[4,8],si8> {
  %dtype = torch.constant.int 1
  %out = torch.quantized_decomposed.quantize_per_tensor.tensor2
      %input, %scale, %zp, %qmin_t, %qmax_t, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.vtensor<[],f32>, !torch.vtensor<[],si32>,
        !torch.vtensor<[],si32>, !torch.vtensor<[],si32>, !torch.int -> !torch.vtensor<[4,8],si8>
  return %out : !torch.vtensor<[4,8],si8>
}

// -----

// Decompose quantized_decomposed.dequantize_per_tensor.tensor into the
// scalar-qparam dequantize_per_tensor form.
// CHECK-LABEL: func.func @decompose_dequantize_per_tensor_tensor(
// CHECK-SAME:    %[[INPUT:[^:,]+]]: !torch.vtensor<[4,8],si8>,
// CHECK-SAME:    %[[SCALE:[^:,]+]]: !torch.vtensor<[],f32>,
// CHECK-SAME:    %[[ZP:[^:,]+]]: !torch.vtensor<[],si32>
// CHECK-DAG:   %[[SCALE_V:.*]] = torch.aten.item %[[SCALE]]
// CHECK-DAG:   %[[ZP_V:.*]] = torch.aten.item %[[ZP]]
// CHECK:       %[[OUT:.*]] = torch.quantized_decomposed.dequantize_per_tensor
// CHECK-SAME:    %[[INPUT]], %[[SCALE_V]], %[[ZP_V]]
// CHECK-NOT:   torch.quantized_decomposed.dequantize_per_tensor.tensor
// CHECK:       return %[[OUT]]
func.func @decompose_dequantize_per_tensor_tensor(
    %input: !torch.vtensor<[4,8],si8>,
    %scale: !torch.vtensor<[],f32>,
    %zp: !torch.vtensor<[],si32>)
    -> !torch.vtensor<[4,8],f32> {
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %od = torch.derefine %none : !torch.none to !torch.optional<int>
  %out = torch.quantized_decomposed.dequantize_per_tensor.tensor
      %input, %scale, %zp, %qmin, %qmax, %dtype, %od
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si32>,
        !torch.int, !torch.int, !torch.int, !torch.optional<int> -> !torch.vtensor<[4,8],f32>
  return %out : !torch.vtensor<[4,8],f32>
}

// -----

// Decompose quantized_decomposed.dequantize_per_tensor.tensor2 into the
// scalar-qparam dequantize_per_tensor form
// CHECK-LABEL: func.func @decompose_dequantize_per_tensor_tensor2(
// CHECK-SAME:    %[[INPUT:[^:,]+]]: !torch.vtensor<[4,8],si8>,
// CHECK-SAME:    %[[SCALE:[^:,]+]]: !torch.vtensor<[],f32>,
// CHECK-SAME:    %[[ZP:[^:,]+]]: !torch.vtensor<[],si32>,
// CHECK-SAME:    %[[QMIN:[^:,]+]]: !torch.vtensor<[],si32>,
// CHECK-SAME:    %[[QMAX:[^:,]+]]: !torch.vtensor<[],si32>
// CHECK-DAG:   %[[SCALE_V:.*]] = torch.aten.item %[[SCALE]]
// CHECK-DAG:   %[[ZP_V:.*]] = torch.aten.item %[[ZP]]
// CHECK-DAG:   %[[QMIN_V:.*]] = torch.aten.item %[[QMIN]]
// CHECK-DAG:   %[[QMAX_V:.*]] = torch.aten.item %[[QMAX]]
// CHECK:       %[[OUT:.*]] = torch.quantized_decomposed.dequantize_per_tensor
// CHECK-SAME:    %[[INPUT]], %[[SCALE_V]], %[[ZP_V]], %[[QMIN_V]], %[[QMAX_V]]
// CHECK-NOT:   torch.quantized_decomposed.dequantize_per_tensor.tensor2
// CHECK:       return %[[OUT]]
func.func @decompose_dequantize_per_tensor_tensor2(
    %input: !torch.vtensor<[4,8],si8>,
    %scale: !torch.vtensor<[],f32>,
    %zp: !torch.vtensor<[],si32>,
    %qmin_t: !torch.vtensor<[],si32>,
    %qmax_t: !torch.vtensor<[],si32>)
    -> !torch.vtensor<[4,8],f32> {
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %od = torch.derefine %none : !torch.none to !torch.optional<int>
  %out = torch.quantized_decomposed.dequantize_per_tensor.tensor2
      %input, %scale, %zp, %qmin_t, %qmax_t, %dtype, %od
      : !torch.vtensor<[4,8],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si32>,
        !torch.vtensor<[],si32>, !torch.vtensor<[],si32>, !torch.int, !torch.optional<int>
        -> !torch.vtensor<[4,8],f32>
  return %out : !torch.vtensor<[4,8],f32>
}

// -----

// quantize_per_tensor.tensor with f16 input and unsigned ui8 output. The
// decomposition is identical regardless of dtypes.
// CHECK-LABEL: func.func @quantize_per_tensor_tensor_f16_ui8(
// CHECK-SAME:    %[[INPUT:[^:,]+]]: !torch.vtensor<[4,8],f16>,
// CHECK-SAME:    %[[SCALE:[^:,]+]]: !torch.vtensor<[],f16>,
// CHECK-SAME:    %[[ZP:[^:,]+]]: !torch.vtensor<[],si32>
// CHECK-DAG:   %[[SCALE_V:.*]] = torch.aten.item %[[SCALE]]
// CHECK-DAG:   %[[ZP_V:.*]] = torch.aten.item %[[ZP]]
// CHECK:       %[[OUT:.*]] = torch.quantized_decomposed.quantize_per_tensor
// CHECK-SAME:    %[[INPUT]], %[[SCALE_V]], %[[ZP_V]]
// CHECK-NOT:   torch.quantized_decomposed.quantize_per_tensor.tensor
// CHECK:       return %[[OUT]]
func.func @quantize_per_tensor_tensor_f16_ui8(
    %input: !torch.vtensor<[4,8],f16>,
    %scale: !torch.vtensor<[],f16>,
    %zp: !torch.vtensor<[],si32>)
    -> !torch.vtensor<[4,8],ui8> {
  %qmin = torch.constant.int 0
  %qmax = torch.constant.int 255
  %dtype = torch.constant.int 0
  %out = torch.quantized_decomposed.quantize_per_tensor.tensor
      %input, %scale, %zp, %qmin, %qmax, %dtype
      : !torch.vtensor<[4,8],f16>, !torch.vtensor<[],f16>, !torch.vtensor<[],si32>,
        !torch.int, !torch.int, !torch.int -> !torch.vtensor<[4,8],ui8>
  return %out : !torch.vtensor<[4,8],ui8>
}

// -----

// quantize_per_tensor.tensor2 with f16 input, ui8 output, tensor qmin/qmax:
// all four 0-d qparam tensors are extracted with aten.item.
// CHECK-LABEL: func.func @quantize_per_tensor_tensor2_f16_ui8(
// CHECK-SAME:    %[[INPUT:[^:,]+]]: !torch.vtensor<[2,4],f16>,
// CHECK-SAME:    %[[SCALE:[^:,]+]]: !torch.vtensor<[],f16>,
// CHECK-SAME:    %[[ZP:[^:,]+]]: !torch.vtensor<[],si32>,
// CHECK-SAME:    %[[QMIN:[^:,]+]]: !torch.vtensor<[],si32>,
// CHECK-SAME:    %[[QMAX:[^:,]+]]: !torch.vtensor<[],si32>
// CHECK-DAG:   %[[SCALE_V:.*]] = torch.aten.item %[[SCALE]]
// CHECK-DAG:   %[[ZP_V:.*]] = torch.aten.item %[[ZP]]
// CHECK-DAG:   %[[QMIN_V:.*]] = torch.aten.item %[[QMIN]]
// CHECK-DAG:   %[[QMAX_V:.*]] = torch.aten.item %[[QMAX]]
// CHECK:       %[[OUT:.*]] = torch.quantized_decomposed.quantize_per_tensor
// CHECK-SAME:    %[[INPUT]], %[[SCALE_V]], %[[ZP_V]], %[[QMIN_V]], %[[QMAX_V]]
// CHECK-NOT:   torch.quantized_decomposed.quantize_per_tensor.tensor2
// CHECK:       return %[[OUT]]
func.func @quantize_per_tensor_tensor2_f16_ui8(
    %input: !torch.vtensor<[2,4],f16>,
    %scale: !torch.vtensor<[],f16>,
    %zp: !torch.vtensor<[],si32>,
    %qmin_t: !torch.vtensor<[],si32>,
    %qmax_t: !torch.vtensor<[],si32>)
    -> !torch.vtensor<[2,4],ui8> {
  %dtype = torch.constant.int 0
  %out = torch.quantized_decomposed.quantize_per_tensor.tensor2
      %input, %scale, %zp, %qmin_t, %qmax_t, %dtype
      : !torch.vtensor<[2,4],f16>, !torch.vtensor<[],f16>, !torch.vtensor<[],si32>,
        !torch.vtensor<[],si32>, !torch.vtensor<[],si32>, !torch.int -> !torch.vtensor<[2,4],ui8>
  return %out : !torch.vtensor<[2,4],ui8>
}

// -----

// dequantize_per_tensor.tensor with unsigned ui8 input -> f32 output.
// CHECK-LABEL: func.func @dequantize_per_tensor_tensor_ui8(
// CHECK-SAME:    %[[INPUT:[^:,]+]]: !torch.vtensor<[4,8],ui8>,
// CHECK-SAME:    %[[SCALE:[^:,]+]]: !torch.vtensor<[],f32>,
// CHECK-SAME:    %[[ZP:[^:,]+]]: !torch.vtensor<[],si32>
// CHECK-DAG:   %[[SCALE_V:.*]] = torch.aten.item %[[SCALE]]
// CHECK-DAG:   %[[ZP_V:.*]] = torch.aten.item %[[ZP]]
// CHECK:       %[[OUT:.*]] = torch.quantized_decomposed.dequantize_per_tensor
// CHECK-SAME:    %[[INPUT]], %[[SCALE_V]], %[[ZP_V]]
// CHECK-NOT:   torch.quantized_decomposed.dequantize_per_tensor.tensor
// CHECK:       return %[[OUT]]
func.func @dequantize_per_tensor_tensor_ui8(
    %input: !torch.vtensor<[4,8],ui8>,
    %scale: !torch.vtensor<[],f32>,
    %zp: !torch.vtensor<[],si32>)
    -> !torch.vtensor<[4,8],f32> {
  %qmin = torch.constant.int 0
  %qmax = torch.constant.int 255
  %dtype = torch.constant.int 0
  %none = torch.constant.none
  %od = torch.derefine %none : !torch.none to !torch.optional<int>
  %out = torch.quantized_decomposed.dequantize_per_tensor.tensor
      %input, %scale, %zp, %qmin, %qmax, %dtype, %od
      : !torch.vtensor<[4,8],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si32>,
        !torch.int, !torch.int, !torch.int, !torch.optional<int> -> !torch.vtensor<[4,8],f32>
  return %out : !torch.vtensor<[4,8],f32>
}

// -----

// dequantize_per_tensor.tensor2 with ui8 input and tensor qmin/qmax: all four
// 0-d qparam tensors are extracted with aten.item.
// CHECK-LABEL: func.func @dequantize_per_tensor_tensor2_ui8(
// CHECK-SAME:    %[[INPUT:[^:,]+]]: !torch.vtensor<[2,4],ui8>,
// CHECK-SAME:    %[[SCALE:[^:,]+]]: !torch.vtensor<[],f32>,
// CHECK-SAME:    %[[ZP:[^:,]+]]: !torch.vtensor<[],si32>,
// CHECK-SAME:    %[[QMIN:[^:,]+]]: !torch.vtensor<[],si32>,
// CHECK-SAME:    %[[QMAX:[^:,]+]]: !torch.vtensor<[],si32>
// CHECK-DAG:   %[[SCALE_V:.*]] = torch.aten.item %[[SCALE]]
// CHECK-DAG:   %[[ZP_V:.*]] = torch.aten.item %[[ZP]]
// CHECK-DAG:   %[[QMIN_V:.*]] = torch.aten.item %[[QMIN]]
// CHECK-DAG:   %[[QMAX_V:.*]] = torch.aten.item %[[QMAX]]
// CHECK:       %[[OUT:.*]] = torch.quantized_decomposed.dequantize_per_tensor
// CHECK-SAME:    %[[INPUT]], %[[SCALE_V]], %[[ZP_V]], %[[QMIN_V]], %[[QMAX_V]]
// CHECK-NOT:   torch.quantized_decomposed.dequantize_per_tensor.tensor2
// CHECK:       return %[[OUT]]
func.func @dequantize_per_tensor_tensor2_ui8(
    %input: !torch.vtensor<[2,4],ui8>,
    %scale: !torch.vtensor<[],f32>,
    %zp: !torch.vtensor<[],si32>,
    %qmin_t: !torch.vtensor<[],si32>,
    %qmax_t: !torch.vtensor<[],si32>)
    -> !torch.vtensor<[2,4],f32> {
  %dtype = torch.constant.int 0
  %none = torch.constant.none
  %od = torch.derefine %none : !torch.none to !torch.optional<int>
  %out = torch.quantized_decomposed.dequantize_per_tensor.tensor2
      %input, %scale, %zp, %qmin_t, %qmax_t, %dtype, %od
      : !torch.vtensor<[2,4],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],si32>,
        !torch.vtensor<[],si32>, !torch.vtensor<[],si32>, !torch.int, !torch.optional<int>
        -> !torch.vtensor<[2,4],f32>
  return %out : !torch.vtensor<[2,4],f32>
}

// -----

// masked_scatter with a dynamic source and a self that broadcasts against mask:
// the source may be empty at runtime, so it is padded by one element to keep
// the gather in bounds, and the gathered values take the broadcast shape of
// self and mask.
// CHECK-LABEL:  func.func @masked_scatter_dynamic(
// CHECK-SAME:      %[[SELF:.*]]: !torch.vtensor<[1,3],f32>, %[[MASK:.*]]: !torch.vtensor<[?,3],i1>, %[[SOURCE:.*]]: !torch.vtensor<[?],f32>)
// CHECK-DAG:      %[[C0:.*]] = torch.constant.int 0
// CHECK-DAG:      %[[C1:.*]] = torch.constant.int 1
// CHECK-DAG:      %[[C3:.*]] = torch.constant.int 3
// CHECK:          %[[MASK_INT:.*]] = torch.aten.add.Tensor %[[MASK]], {{.*}} -> !torch.vtensor<[?,3],si64>
// CHECK:          %[[DIM0:.*]] = torch.aten.size.int %[[MASK_INT]], %[[C0]] :
// CHECK:          %[[SIZES:.*]] = torch.prim.ListConstruct %[[DIM0]], %[[C3]] :
// CHECK:          %[[CUMSUM:.*]] = torch.aten.cumsum %{{.*}}, %[[C0]]
// CHECK:          %[[SUB:.*]] = torch.aten.sub.Scalar %[[CUMSUM]], %[[C1]], %[[C1]]
// CHECK:          %[[INDEX:.*]] = torch.aten.clamp %[[SUB]], %[[C0]]
// CHECK:          %[[PAD:.*]] = torch.prim.ListConstruct %[[C0]], %[[C1]] :
// CHECK:          %[[PADDED:.*]] = torch.aten.constant_pad_nd %[[SOURCE]], %[[PAD]], %[[C0]] : {{.*}} -> !torch.vtensor<[?],f32>
// CHECK:          %[[GATHER:.*]] = torch.aten.index_select %[[PADDED]], %[[C0]], %[[INDEX]] :
// CHECK:          %[[VIEW:.*]] = torch.aten.view %[[GATHER]], %[[SIZES]] : {{.*}} -> !torch.vtensor<[?,3],f32>
// CHECK:          torch.aten.where.self %[[MASK]], %[[VIEW]], %[[SELF]] :
func.func @masked_scatter_dynamic(%self: !torch.vtensor<[1,3],f32>, %mask: !torch.vtensor<[?,3],i1>, %source: !torch.vtensor<[?],f32>) -> !torch.vtensor<[?,3],f32> {
  %0 = torch.aten.masked_scatter %self, %mask, %source : !torch.vtensor<[1,3],f32>, !torch.vtensor<[?,3],i1>, !torch.vtensor<[?],f32> -> !torch.vtensor<[?,3],f32>
  return %0 : !torch.vtensor<[?,3],f32>
}

// -----

// A static, non-empty source needs no padding, so masked_scatter gathers from
// it directly.
// CHECK-LABEL:  func.func @masked_scatter_static_source(
// CHECK-SAME:      %[[SELF:.*]]: !torch.vtensor<[2,3],f32>, %[[MASK:.*]]: !torch.vtensor<[2,3],i1>, %[[SOURCE:.*]]: !torch.vtensor<[4],f32>)
// CHECK:          %[[GATHER:.*]] = torch.aten.index_select %[[SOURCE]],
// CHECK:          %[[VIEW:.*]] = torch.aten.view %[[GATHER]],
// CHECK:          torch.aten.where.self %[[MASK]], %[[VIEW]], %[[SELF]] :
func.func @masked_scatter_static_source(%self: !torch.vtensor<[2,3],f32>, %mask: !torch.vtensor<[2,3],i1>, %source: !torch.vtensor<[4],f32>) -> !torch.vtensor<[2,3],f32> {
  %0 = torch.aten.masked_scatter %self, %mask, %source : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],i1>, !torch.vtensor<[4],f32> -> !torch.vtensor<[2,3],f32>
  return %0 : !torch.vtensor<[2,3],f32>
}

// -----

// The FX importer types the result list without sizes, so the slice types come
// from `self`. A symbolic size makes `dim` unknown, even for a static `self`.
// CHECK-LABEL:  func.func @split_with_sizes_untyped_list(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[3,5],f32>, %[[SIZE:[^:]+]]: !torch.int)
// CHECK-DAG:      %[[DIM:.*]] = torch.constant.int -1
// CHECK-DAG:      %[[C0:.*]] = torch.constant.int 0
// CHECK-DAG:      %[[C1:.*]] = torch.constant.int 1
// CHECK-DAG:      %[[C2:.*]] = torch.constant.int 2
// CHECK-DAG:      %[[C5:.*]] = torch.constant.int 5
// CHECK:          %[[FIRST:.*]] = torch.aten.slice.Tensor %[[SELF]], %[[DIM]], %[[C0]], %[[C2]], %[[C1]] : {{.*}} -> !torch.vtensor<[3,2],f32>
// CHECK:          %[[END:.*]] = torch.aten.add.int %[[C2]], %[[SIZE]]
// CHECK:          %[[SECOND:.*]] = torch.aten.slice.Tensor %[[SELF]], %[[DIM]], %[[C2]], %[[END]], %[[C1]] : {{.*}} -> !torch.vtensor<[3,?],f32>
// CHECK:          %[[MATCH:.*]] = torch.aten.eq.int %[[END]], %[[C5]]
// CHECK:          torch.runtime.assert %[[MATCH]], "split dim must be sum of split_sizes"
// CHECK:          torch.prim.ListConstruct %[[FIRST]], %[[SECOND]] : (!torch.vtensor<[3,2],f32>, !torch.vtensor<[3,?],f32>) -> !torch.list<vtensor>
func.func @split_with_sizes_untyped_list(%arg0: !torch.vtensor<[3,5],f32>, %arg1: !torch.int) -> !torch.list<vtensor> {
  %int-1 = torch.constant.int -1
  %int2 = torch.constant.int 2
  %0 = torch.prim.ListConstruct %int2, %arg1 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.split_with_sizes %arg0, %0, %int-1 : !torch.vtensor<[3,5],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor>
  return %1 : !torch.list<vtensor>
}

// -----

// CHECK-LABEL:  func.func @split_with_sizes_invalid_dim(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[3,?],f32>, %[[SIZE:[^:]+]]: !torch.int)
// CHECK:          %[[C2:.*]] = torch.constant.int 2{{$}}
// CHECK:          %[[SIZES:.*]] = torch.prim.ListConstruct %[[C2]], %[[SIZE]]
// CHECK:          %[[SPLIT:.*]] = torch.aten.split_with_sizes %[[SELF]], %[[SIZES]], %[[C2]] : !torch.vtensor<[3,?],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor>
// CHECK-NEXT:     return %[[SPLIT]]
func.func @split_with_sizes_invalid_dim(%arg0: !torch.vtensor<[3,?],f32>, %arg1: !torch.int) -> !torch.list<vtensor> {
  %int2 = torch.constant.int 2
  %0 = torch.prim.ListConstruct %int2, %arg1 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.split_with_sizes %arg0, %0, %int2 : !torch.vtensor<[3,?],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor>
  return %1 : !torch.list<vtensor>
}

// -----

// CHECK-LABEL:  func.func @split_with_sizes_negative_size(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[3,?],f32>, %[[SIZE:[^:]+]]: !torch.int)
// CHECK-DAG:      %[[DIM:.*]] = torch.constant.int -1{{$}}
// CHECK-DAG:      %[[NEG:.*]] = torch.constant.int -2{{$}}
// CHECK:          %[[SIZES:.*]] = torch.prim.ListConstruct %[[NEG]], %[[SIZE]]
// CHECK:          %[[SPLIT:.*]] = torch.aten.split_with_sizes %[[SELF]], %[[SIZES]], %[[DIM]] : !torch.vtensor<[3,?],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor>
// CHECK-NEXT:     return %[[SPLIT]]
func.func @split_with_sizes_negative_size(%arg0: !torch.vtensor<[3,?],f32>, %arg1: !torch.int) -> !torch.list<vtensor> {
  %int-1 = torch.constant.int -1
  %int-2 = torch.constant.int -2
  %0 = torch.prim.ListConstruct %int-2, %arg1 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.split_with_sizes %arg0, %0, %int-1 : !torch.vtensor<[3,?],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor>
  return %1 : !torch.list<vtensor>
}

// -----

// CHECK-LABEL:  func.func @pad_circular_trailing_zero_pads(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[3,5],f32>)
// CHECK-DAG:      %[[NONE:.*]] = torch.constant.none
// CHECK-DAG:      %[[ONE:.*]] = torch.constant.int 1
// CHECK-DAG:      %[[NEG1:.*]] = torch.constant.int -1
// CHECK-DAG:      %[[ZERO:.*]] = torch.constant.int 0
// CHECK-DAG:      %[[TWO:.*]] = torch.constant.int 2
// CHECK:          %[[LEFT:.*]] = torch.aten.slice.Tensor %[[SELF]], %[[ONE]], %[[NEG1]], %[[NONE]], %[[ONE]] : !torch.vtensor<[3,5],f32>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[3,1],f32>
// CHECK:          %[[RIGHT:.*]] = torch.aten.slice.Tensor %[[SELF]], %[[ONE]], %[[ZERO]], %[[TWO]], %[[ONE]] : !torch.vtensor<[3,5],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[3,2],f32>
// CHECK:          %[[LIST:.*]] = torch.prim.ListConstruct %[[LEFT]], %[[SELF]], %[[RIGHT]] : (!torch.vtensor<[3,1],f32>, !torch.vtensor<[3,5],f32>, !torch.vtensor<[3,2],f32>) -> !torch.list<vtensor<[3,?],f32>>
// CHECK:          %[[CAT:.*]] = torch.aten.cat %[[LIST]], %[[ONE]] : !torch.list<vtensor<[3,?],f32>>, !torch.int -> !torch.vtensor<[3,8],f32>
// CHECK:          return %[[CAT]]
func.func @pad_circular_trailing_zero_pads(%arg0: !torch.vtensor<[3,5],f32>) -> !torch.vtensor<[3,8],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %str = torch.constant.str "circular"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int1, %int2, %int0, %int0 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[3,5],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[3,8],f32>
  return %1 : !torch.vtensor<[3,8],f32>
}

// -----

// The last dim is padded first, then the dim before it. A zero pad adds no
// slice.
// CHECK-LABEL:  func.func @pad_circular_2d(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[2,3,4],f32>)
// CHECK:          %[[L2:.*]] = torch.aten.slice.Tensor %[[SELF]], {{.*}} -> !torch.vtensor<[2,3,1],f32>
// CHECK:          %[[R2:.*]] = torch.aten.slice.Tensor %[[SELF]], {{.*}} -> !torch.vtensor<[2,3,1],f32>
// CHECK:          %[[LIST2:.*]] = torch.prim.ListConstruct %[[L2]], %[[SELF]], %[[R2]]
// CHECK:          %[[CAT2:.*]] = torch.aten.cat %[[LIST2]], {{.*}} -> !torch.vtensor<[2,3,6],f32>
// CHECK:          %[[L1:.*]] = torch.aten.slice.Tensor %[[CAT2]], {{.*}} -> !torch.vtensor<[2,2,6],f32>
// CHECK-NOT:      torch.aten.slice.Tensor
// CHECK:          %[[LIST1:.*]] = torch.prim.ListConstruct %[[L1]], %[[CAT2]] :
// CHECK:          %[[CAT1:.*]] = torch.aten.cat %[[LIST1]], {{.*}} -> !torch.vtensor<[2,5,6],f32>
// CHECK:          return %[[CAT1]]
func.func @pad_circular_2d(%arg0: !torch.vtensor<[2,3,4],f32>) -> !torch.vtensor<[2,5,6],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %str = torch.constant.str "circular"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int1, %int1, %int2, %int0 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[2,3,4],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[2,5,6],f32>
  return %1 : !torch.vtensor<[2,5,6],f32>
}

// -----

// Circular mode wraps at most once, so a pad larger than the dim is not
// decomposed. The trailing (0, 0) pair must not be trimmed either: the op
// must be left unchanged.
// CHECK-LABEL:  func.func @pad_circular_pad_larger_than_dim(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[3,5],f32>)
// CHECK:          %[[PADS:.*]] = torch.prim.ListConstruct
// CHECK:          %[[PAD:.*]] = torch.aten.pad %[[SELF]], %[[PADS]]
// CHECK-NEXT:     return %[[PAD]]
func.func @pad_circular_pad_larger_than_dim(%arg0: !torch.vtensor<[3,5],f32>) -> !torch.vtensor<[3,11],f32> {
  %int0 = torch.constant.int 0
  %int6 = torch.constant.int 6
  %str = torch.constant.str "circular"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int6, %int0, %int0, %int0 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[3,5],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[3,11],f32>
  return %1 : !torch.vtensor<[3,11],f32>
}

// -----

// CHECK-LABEL:  func.func @pad_circular_non_constant_pads(
// CHECK:          torch.aten.pad
// CHECK-NOT:      torch.aten.cat
func.func @pad_circular_non_constant_pads(%arg0: !torch.vtensor<[3,5],f32>, %arg1: !torch.int) -> !torch.vtensor<[3,?],f32> {
  %int1 = torch.constant.int 1
  %str = torch.constant.str "circular"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %arg1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[3,5],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[3,?],f32>
  return %1 : !torch.vtensor<[3,?],f32>
}

// -----

// After trimming the trailing (0, 0) pair, four dims are still padded, which
// reflect mode does not support. The op must be left unchanged.
// CHECK-LABEL:  func.func @pad_reflect_trailing_zero_pads_4d(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[2,3,4,5,6],f32>)
// CHECK:          %[[PADS:.*]] = torch.prim.ListConstruct
// CHECK:          %[[PAD:.*]] = torch.aten.pad %[[SELF]], %[[PADS]]
// CHECK-NEXT:     return %[[PAD]]
func.func @pad_reflect_trailing_zero_pads_4d(%arg0: !torch.vtensor<[2,3,4,5,6],f32>) -> !torch.vtensor<[2,5,6,7,8],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %str = torch.constant.str "reflect"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int1, %int1, %int1, %int1, %int1, %int1, %int1, %int1, %int0, %int0 : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[2,3,4,5,6],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[2,5,6,7,8],f32>
  return %1 : !torch.vtensor<[2,5,6,7,8],f32>
}

// -----

// CHECK-LABEL:  func.func @pad_reflect_trailing_zero_pads_3d(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[2,3,4,5],f32>)
// CHECK:          %[[PADS:.*]] = torch.prim.ListConstruct %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:          %[[PAD:.*]] = torch.aten.reflection_pad3d %[[SELF]], %[[PADS]]
// CHECK-NEXT:     return %[[PAD]]
func.func @pad_reflect_trailing_zero_pads_3d(%arg0: !torch.vtensor<[2,3,4,5],f32>) -> !torch.vtensor<[2,5,6,7],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %str = torch.constant.str "reflect"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int1, %int1, %int1, %int1, %int1, %int1, %int0, %int0 : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[2,3,4,5],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[2,5,6,7],f32>
  return %1 : !torch.vtensor<[2,5,6,7],f32>
}

// -----

// Every pad is zero, so the pad is removed. The result type is less refined
// than the input type, so a static info cast keeps the types consistent.
// CHECK-LABEL:  func.func @pad_reflect_all_zero_pads(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[3,5],f32>)
// CHECK-NOT:      torch.aten.pad
// CHECK:          %[[CAST:.*]] = torch.tensor_static_info_cast %[[SELF]] : !torch.vtensor<[3,5],f32> to !torch.vtensor<[?,?],f32>
// CHECK-NEXT:     return %[[CAST]]
func.func @pad_reflect_all_zero_pads(%arg0: !torch.vtensor<[3,5],f32>) -> !torch.vtensor<[?,?],f32> {
  %int0 = torch.constant.int 0
  %str = torch.constant.str "reflect"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int0, %int0, %int0, %int0 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[3,5],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[?,?],f32>
  return %1 : !torch.vtensor<[?,?],f32>
}

// -----

// Only the leading pads are constant, so circular mode is not decomposed.
// CHECK-LABEL:  func.func @pad_circular_partially_constant_pads(
// CHECK:          torch.aten.pad
// CHECK-NOT:      torch.aten.cat
func.func @pad_circular_partially_constant_pads(%arg0: !torch.vtensor<[3,5],f32>, %arg1: !torch.int) -> !torch.vtensor<[?,?],f32> {
  %int1 = torch.constant.int 1
  %str = torch.constant.str "circular"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int1, %int1, %arg1, %arg1 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[3,5],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[?,?],f32>
  return %1 : !torch.vtensor<[?,?],f32>
}

// -----

// A negative pad crops the dim, and the positive pad then wraps the cropped
// dim.
// CHECK-LABEL:  func.func @pad_circular_negative_pads(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[3,5],f32>)
// CHECK:          %[[CROP:.*]] = torch.aten.slice.Tensor %[[SELF]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.vtensor<[3,5],f32>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[3,4],f32>
// CHECK:          %[[RIGHT:.*]] = torch.aten.slice.Tensor %[[CROP]], {{.*}} -> !torch.vtensor<[3,2],f32>
// CHECK:          %[[LIST:.*]] = torch.prim.ListConstruct %[[CROP]], %[[RIGHT]] :
// CHECK:          %[[CAT:.*]] = torch.aten.cat %[[LIST]], {{.*}} -> !torch.vtensor<[3,6],f32>
// CHECK:          return %[[CAT]]
func.func @pad_circular_negative_pads(%arg0: !torch.vtensor<[3,5],f32>) -> !torch.vtensor<[3,6],f32> {
  %int-1 = torch.constant.int -1
  %int2 = torch.constant.int 2
  %str = torch.constant.str "circular"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int-1, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[3,5],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[3,6],f32>
  return %1 : !torch.vtensor<[3,6],f32>
}

// -----

// CHECK-LABEL:  func.func @pad_circular_crop_only(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[3,5],f32>)
// CHECK-DAG:      %[[ONE:.*]] = torch.constant.int 1
// CHECK-DAG:      %[[NEG1:.*]] = torch.constant.int -1
// CHECK:          %[[CROP:.*]] = torch.aten.slice.Tensor %[[SELF]], %[[ONE]], %[[ONE]], %[[NEG1]], %[[ONE]] : !torch.vtensor<[3,5],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[3,3],f32>
// CHECK-NOT:      torch.aten.cat
// CHECK:          return %[[CROP]]
func.func @pad_circular_crop_only(%arg0: !torch.vtensor<[3,5],f32>) -> !torch.vtensor<[3,3],f32> {
  %int-1 = torch.constant.int -1
  %str = torch.constant.str "circular"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int-1, %int-1 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[3,5],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[3,3],f32>
  return %1 : !torch.vtensor<[3,3],f32>
}

// -----

// After cropping one element, the dim has size 4, and a pad of 5 would wrap
// more than once.
// CHECK-LABEL:  func.func @pad_circular_pad_larger_than_cropped_dim(
// CHECK:          torch.aten.pad
// CHECK-NOT:      torch.aten.cat
func.func @pad_circular_pad_larger_than_cropped_dim(%arg0: !torch.vtensor<[3,5],f32>) -> !torch.vtensor<[3,9],f32> {
  %int-1 = torch.constant.int -1
  %int5 = torch.constant.int 5
  %str = torch.constant.str "circular"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int5, %int-1 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[3,5],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[3,9],f32>
  return %1 : !torch.vtensor<[3,9],f32>
}

// -----

// The negative pads would crop six elements from a dim of size 5.
// CHECK-LABEL:  func.func @pad_circular_crop_larger_than_dim(
// CHECK:          torch.aten.pad
// CHECK-NOT:      torch.aten.slice.Tensor
func.func @pad_circular_crop_larger_than_dim(%arg0: !torch.vtensor<[3,5],f32>) -> !torch.vtensor<[3,?],f32> {
  %int-3 = torch.constant.int -3
  %str = torch.constant.str "circular"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int-3, %int-3 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[3,5],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[3,?],f32>
  return %1 : !torch.vtensor<[3,?],f32>
}

// -----

// The negative pads crop the whole dim of size 5.
// CHECK-LABEL:  func.func @pad_circular_crop_equal_to_dim(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[3,5],f32>)
// CHECK-DAG:      %[[ONE:.*]] = torch.constant.int 1
// CHECK-DAG:      %[[TWO:.*]] = torch.constant.int 2
// CHECK-DAG:      %[[NEG3:.*]] = torch.constant.int -3
// CHECK:          %[[CROP:.*]] = torch.aten.slice.Tensor %[[SELF]], %[[ONE]], %[[TWO]], %[[NEG3]], %[[ONE]] : !torch.vtensor<[3,5],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[3,0],f32>
// CHECK-NOT:      torch.aten.cat
// CHECK-NOT:      torch.aten.pad
// CHECK:          return %[[CROP]]
func.func @pad_circular_crop_equal_to_dim(%arg0: !torch.vtensor<[3,5],f32>) -> !torch.vtensor<[3,0],f32> {
  %int-2 = torch.constant.int -2
  %int-3 = torch.constant.int -3
  %str = torch.constant.str "circular"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int-2, %int-3 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[3,5],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[3,0],f32>
  return %1 : !torch.vtensor<[3,0],f32>
}

// -----

// The last dim is cropped at the start and wrapped at the end. Dim 1 is
// then wrapped at the start and cropped at the end, and its slices take
// the size of the cropped dim.
// CHECK-LABEL:  func.func @pad_circular_negative_pads_2d(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[1,3,4],f32>)
// CHECK:          %[[CROP2:.*]] = torch.aten.slice.Tensor %[[SELF]], {{.*}} -> !torch.vtensor<[1,3,3],f32>
// CHECK:          %[[R2:.*]] = torch.aten.slice.Tensor %[[CROP2]], {{.*}} -> !torch.vtensor<[1,3,2],f32>
// CHECK:          %[[LIST2:.*]] = torch.prim.ListConstruct %[[CROP2]], %[[R2]] :
// CHECK:          %[[CAT2:.*]] = torch.aten.cat %[[LIST2]], {{.*}} -> !torch.vtensor<[1,3,5],f32>
// CHECK:          %[[CROP1:.*]] = torch.aten.slice.Tensor %[[CAT2]], {{.*}} -> !torch.vtensor<[1,2,5],f32>
// CHECK:          %[[L1:.*]] = torch.aten.slice.Tensor %[[CROP1]], {{.*}} -> !torch.vtensor<[1,1,5],f32>
// CHECK:          %[[LIST1:.*]] = torch.prim.ListConstruct %[[L1]], %[[CROP1]] :
// CHECK:          %[[CAT1:.*]] = torch.aten.cat %[[LIST1]], {{.*}} -> !torch.vtensor<[1,3,5],f32>
// CHECK:          return %[[CAT1]]
func.func @pad_circular_negative_pads_2d(%arg0: !torch.vtensor<[1,3,4],f32>) -> !torch.vtensor<[1,3,5],f32> {
  %int-1 = torch.constant.int -1
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %str = torch.constant.str "circular"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int-1, %int2, %int1, %int-1 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[1,3,4],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[1,3,5],f32>
  return %1 : !torch.vtensor<[1,3,5],f32>
}

// -----

// The pads cannot be checked against a dynamic dim size, so they are assumed
// to be valid.
// CHECK-LABEL:  func.func @pad_circular_dynamic_dim(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[3,?],f32>)
// CHECK:          %[[LEFT:.*]] = torch.aten.slice.Tensor %[[SELF]], {{.*}} -> !torch.vtensor<[3,1],f32>
// CHECK:          %[[RIGHT:.*]] = torch.aten.slice.Tensor %[[SELF]], {{.*}} -> !torch.vtensor<[3,1],f32>
// CHECK:          %[[LIST:.*]] = torch.prim.ListConstruct %[[LEFT]], %[[SELF]], %[[RIGHT]] :
// CHECK:          %[[CAT:.*]] = torch.aten.cat %[[LIST]], {{.*}} -> !torch.vtensor<[3,?],f32>
// CHECK:          return %[[CAT]]
func.func @pad_circular_dynamic_dim(%arg0: !torch.vtensor<[3,?],f32>) -> !torch.vtensor<[3,?],f32> {
  %int1 = torch.constant.int 1
  %str = torch.constant.str "circular"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[3,?],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[3,?],f32>
  return %1 : !torch.vtensor<[3,?],f32>
}

// -----

// All pads are zero, so the pad is removed.
// CHECK-LABEL:  func.func @pad_reflect_all_zero_pads(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[3,5],f32>)
// CHECK-NOT:      torch.aten.pad
// CHECK:          return %[[SELF]]
func.func @pad_reflect_all_zero_pads(%arg0: !torch.vtensor<[3,5],f32>) -> !torch.vtensor<[3,5],f32> {
  %int0 = torch.constant.int 0
  %str = torch.constant.str "reflect"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int0, %int0, %int0, %int0 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[3,5],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[3,5],f32>
  return %1 : !torch.vtensor<[3,5],f32>
}

// -----

// CHECK-LABEL:  func.func @pad_reflect_empty_pads(
// CHECK-SAME:      %[[SELF:[^:]+]]: !torch.vtensor<[3,5],f32>)
// CHECK-NOT:      torch.aten.pad
// CHECK:          return %[[SELF]]
func.func @pad_reflect_empty_pads(%arg0: !torch.vtensor<[3,5],f32>) -> !torch.vtensor<[3,5],f32> {
  %str = torch.constant.str "reflect"
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct  : () -> !torch.list<int>
  %1 = torch.aten.pad %arg0, %0, %str, %none : !torch.vtensor<[3,5],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[3,5],f32>
  return %1 : !torch.vtensor<[3,5],f32>
}

// -----

// CHECK-LABEL:  func.func @_embedding_bag_no_padding(
// CHECK:          %[[NONE:.*]] = torch.constant.none
// CHECK:          torch.aten.embedding_bag.padding_idx {{.*}}, %[[NONE]] :
// CHECK-SAME:       !torch.bool, !torch.none ->
func.func @_embedding_bag_no_padding(%weight: !torch.vtensor<[10,4],f32>, %indices: !torch.vtensor<[7],si64>, %offsets: !torch.vtensor<[3],si64>) -> !torch.vtensor<[3,4],f32> {
  %false = torch.constant.bool false
  %int0 = torch.constant.int 0
  %int-1 = torch.constant.int -1
  %none = torch.constant.none
  %0:4 = torch.aten._embedding_bag %weight, %indices, %offsets, %false, %int0, %false, %none, %false, %int-1 : !torch.vtensor<[10,4],f32>, !torch.vtensor<[7],si64>, !torch.vtensor<[3],si64>, !torch.bool, !torch.int, !torch.bool, !torch.none, !torch.bool, !torch.int -> !torch.vtensor<[3,4],f32>, !torch.vtensor<[0],si64>, !torch.vtensor<[3],si64>, !torch.vtensor<[3],si64>
  return %0#0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL:  func.func @_embedding_bag_padding(
// CHECK:          %[[PAD:.*]] = torch.constant.int 2
// CHECK:          torch.aten.embedding_bag.padding_idx {{.*}}, %[[PAD]] :
// CHECK-SAME:       !torch.bool, !torch.int ->
func.func @_embedding_bag_padding(%weight: !torch.vtensor<[10,4],f32>, %indices: !torch.vtensor<[7],si64>, %offsets: !torch.vtensor<[3],si64>) -> !torch.vtensor<[3,4],f32> {
  %false = torch.constant.bool false
  %int0 = torch.constant.int 0
  %int2 = torch.constant.int 2
  %none = torch.constant.none
  %0:4 = torch.aten._embedding_bag %weight, %indices, %offsets, %false, %int0, %false, %none, %false, %int2 : !torch.vtensor<[10,4],f32>, !torch.vtensor<[7],si64>, !torch.vtensor<[3],si64>, !torch.bool, !torch.int, !torch.bool, !torch.none, !torch.bool, !torch.int -> !torch.vtensor<[3,4],f32>, !torch.vtensor<[7],si64>, !torch.vtensor<[3],si64>, !torch.vtensor<[3],si64>
  return %0#0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL:  func.func @_embedding_bag_non_const_padding(
// CHECK-NOT:      torch.aten.embedding_bag.padding_idx
// CHECK:          torch.aten._embedding_bag
// CHECK-NOT:      torch.aten.embedding_bag.padding_idx
func.func @_embedding_bag_non_const_padding(%weight: !torch.vtensor<[10,4],f32>, %indices: !torch.vtensor<[7],si64>, %offsets: !torch.vtensor<[3],si64>, %padding_idx: !torch.int) -> !torch.vtensor<[3,4],f32> {
  %false = torch.constant.bool false
  %int0 = torch.constant.int 0
  %none = torch.constant.none
  %0:4 = torch.aten._embedding_bag %weight, %indices, %offsets, %false, %int0, %false, %none, %false, %padding_idx : !torch.vtensor<[10,4],f32>, !torch.vtensor<[7],si64>, !torch.vtensor<[3],si64>, !torch.bool, !torch.int, !torch.bool, !torch.none, !torch.bool, !torch.int -> !torch.vtensor<[3,4],f32>, !torch.vtensor<[7],si64>, !torch.vtensor<[3],si64>, !torch.vtensor<[3],si64>
  return %0#0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL:  func.func @max_unpool2d_static(
// CHECK-SAME:     %[[SELF:[^:]+]]: !torch.vtensor<[2,2,2,4],f32>,
// CHECK-SAME:     %[[INDICES:[^:]+]]: !torch.vtensor<[2,2,2,4],si64>) -> !torch.vtensor<[2,2,4,8],f32> {
// CHECK-NOT:      torch.aten.max_unpool2d
// CHECK-DAG:      %[[ZEROS:.*]] = torch.vtensor.literal(dense<0.000000e+00> : tensor<2x2x32xf32>) : !torch.vtensor<[2,2,32],f32>
// CHECK-DAG:      %[[INT2:.*]] = torch.constant.int 2
// CHECK-DAG:      %[[INT4:.*]] = torch.constant.int 4
// CHECK-DAG:      %[[INT8:.*]] = torch.constant.int 8
// CHECK:          %[[IN_SHAPE:.*]] = torch.prim.ListConstruct %[[INT2]], %[[INT2]], %[[INT8]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:          %[[OUT_SHAPE:.*]] = torch.prim.ListConstruct %[[INT2]], %[[INT2]], %[[INT4]], %[[INT8]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
// CHECK:          %[[SRC_FLAT:.*]] = torch.aten.view %[[SELF]], %[[IN_SHAPE]] : !torch.vtensor<[2,2,2,4],f32>, !torch.list<int> -> !torch.vtensor<[2,2,8],f32>
// CHECK:          %[[IDX_FLAT:.*]] = torch.aten.view %[[INDICES]], %[[IN_SHAPE]] : !torch.vtensor<[2,2,2,4],si64>, !torch.list<int> -> !torch.vtensor<[2,2,8],si64>
// CHECK:          %[[SCATTER:.*]] = torch.aten.scatter.src %[[ZEROS]], %[[INT2]], %[[IDX_FLAT]], %[[SRC_FLAT]] : !torch.vtensor<[2,2,32],f32>, !torch.int, !torch.vtensor<[2,2,8],si64>, !torch.vtensor<[2,2,8],f32> -> !torch.vtensor<[2,2,32],f32>
// CHECK:          %[[RES:.*]] = torch.aten.view %[[SCATTER]], %[[OUT_SHAPE]] : !torch.vtensor<[2,2,32],f32>, !torch.list<int> -> !torch.vtensor<[2,2,4,8],f32>
// CHECK:          return %[[RES]] : !torch.vtensor<[2,2,4,8],f32>
func.func @max_unpool2d_static(%arg0: !torch.vtensor<[2,2,2,4],f32>, %arg1: !torch.vtensor<[2,2,2,4],si64>) -> !torch.vtensor<[2,2,4,8],f32> {
  %int4 = torch.constant.int 4
  %int8 = torch.constant.int 8
  %0 = torch.prim.ListConstruct %int4, %int8 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.max_unpool2d %arg0, %arg1, %0 : !torch.vtensor<[2,2,2,4],f32>, !torch.vtensor<[2,2,2,4],si64>, !torch.list<int> -> !torch.vtensor<[2,2,4,8],f32>
  return %1 : !torch.vtensor<[2,2,4,8],f32>
}

// -----

// CHECK-LABEL:  func.func @max_unpool2d_3d_input(
// CHECK-SAME:     %[[SELF:[^:]+]]: !torch.vtensor<[2,2,4],f32>,
// CHECK-SAME:     %[[INDICES:[^:]+]]: !torch.vtensor<[2,2,4],si64>) -> !torch.vtensor<[2,4,8],f32> {
// CHECK-NOT:      torch.aten.max_unpool2d
// CHECK-DAG:      %[[ZEROS:.*]] = torch.vtensor.literal(dense<0.000000e+00> : tensor<2x32xf32>) : !torch.vtensor<[2,32],f32>
// CHECK-DAG:      %[[DIM1:.*]] = torch.constant.int 1
// CHECK:          %[[SRC_FLAT:.*]] = torch.aten.view %[[SELF]], %{{.*}} : !torch.vtensor<[2,2,4],f32>, !torch.list<int> -> !torch.vtensor<[2,8],f32>
// CHECK:          %[[IDX_FLAT:.*]] = torch.aten.view %[[INDICES]], %{{.*}} : !torch.vtensor<[2,2,4],si64>, !torch.list<int> -> !torch.vtensor<[2,8],si64>
// CHECK:          %[[SCATTER:.*]] = torch.aten.scatter.src %[[ZEROS]], %[[DIM1]], %[[IDX_FLAT]], %[[SRC_FLAT]] : !torch.vtensor<[2,32],f32>, !torch.int, !torch.vtensor<[2,8],si64>, !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,32],f32>
// CHECK:          %[[RES:.*]] = torch.aten.view %[[SCATTER]], %{{.*}} : !torch.vtensor<[2,32],f32>, !torch.list<int> -> !torch.vtensor<[2,4,8],f32>
// CHECK:          return %[[RES]] : !torch.vtensor<[2,4,8],f32>
func.func @max_unpool2d_3d_input(%arg0: !torch.vtensor<[2,2,4],f32>, %arg1: !torch.vtensor<[2,2,4],si64>) -> !torch.vtensor<[2,4,8],f32> {
  %int4 = torch.constant.int 4
  %int8 = torch.constant.int 8
  %0 = torch.prim.ListConstruct %int4, %int8 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.max_unpool2d %arg0, %arg1, %0 : !torch.vtensor<[2,2,4],f32>, !torch.vtensor<[2,2,4],si64>, !torch.list<int> -> !torch.vtensor<[2,4,8],f32>
  return %1 : !torch.vtensor<[2,4,8],f32>
}

// -----

// CHECK-LABEL:  func.func @max_unpool2d_overlap_dynamic_nc(
// CHECK-SAME:     %[[SELF:[^:]+]]: !torch.vtensor<[?,?,2,6],f32>,
// CHECK-SAME:     %[[INDICES:[^:]+]]: !torch.vtensor<[?,?,2,6],si64>) -> !torch.vtensor<[?,?,3,7],f32> {
// CHECK-NOT:      torch.aten.max_unpool2d
// CHECK:          %[[D0:.*]] = torch.aten.size.int %[[SELF]], %{{.*}} : !torch.vtensor<[?,?,2,6],f32>, !torch.int -> !torch.int
// CHECK:          %[[D1:.*]] = torch.aten.size.int %[[SELF]], %{{.*}} : !torch.vtensor<[?,?,2,6],f32>, !torch.int -> !torch.int
// CHECK:          %[[SRC_FLAT:.*]] = torch.aten.view %[[SELF]], %{{.*}} : !torch.vtensor<[?,?,2,6],f32>, !torch.list<int> -> !torch.vtensor<[?,?,12],f32>
// CHECK:          %[[IDX_FLAT:.*]] = torch.aten.view %[[INDICES]], %{{.*}} : !torch.vtensor<[?,?,2,6],si64>, !torch.list<int> -> !torch.vtensor<[?,?,12],si64>
// CHECK:          %[[ZEROS:.*]] = torch.aten.zeros %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.list<int>, !torch.int, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[?,?,21],f32>
// CHECK:          %[[SCATTER:.*]] = torch.aten.scatter.src %[[ZEROS]], %{{.*}}, %[[IDX_FLAT]], %[[SRC_FLAT]] : !torch.vtensor<[?,?,21],f32>, !torch.int, !torch.vtensor<[?,?,12],si64>, !torch.vtensor<[?,?,12],f32> -> !torch.vtensor<[?,?,21],f32>
// CHECK:          %[[RES:.*]] = torch.aten.view %[[SCATTER]], %{{.*}} : !torch.vtensor<[?,?,21],f32>, !torch.list<int> -> !torch.vtensor<[?,?,3,7],f32>
// CHECK:          return %[[RES]] : !torch.vtensor<[?,?,3,7],f32>
func.func @max_unpool2d_overlap_dynamic_nc(%arg0: !torch.vtensor<[?,?,2,6],f32>, %arg1: !torch.vtensor<[?,?,2,6],si64>) -> !torch.vtensor<[?,?,3,7],f32> {
  %int3 = torch.constant.int 3
  %int7 = torch.constant.int 7
  %0 = torch.prim.ListConstruct %int3, %int7 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.max_unpool2d %arg0, %arg1, %0 : !torch.vtensor<[?,?,2,6],f32>, !torch.vtensor<[?,?,2,6],si64>, !torch.list<int> -> !torch.vtensor<[?,?,3,7],f32>
  return %1 : !torch.vtensor<[?,?,3,7],f32>
}

// -----

// CHECK-LABEL:  func.func @max_unpool3d_overlap_dynamic_nc(
// CHECK-SAME:     %[[SELF:[^:]+]]: !torch.vtensor<[?,?,2,2,4],f32>,
// CHECK-SAME:     %[[INDICES:[^:]+]]: !torch.vtensor<[?,?,2,2,4],si64>) -> !torch.vtensor<[?,?,3,4,5],f32> {
// CHECK-NOT:      torch.aten.max_unpool3d
// CHECK:          %[[SRC_FLAT:.*]] = torch.aten.view %[[SELF]], %{{.*}} : !torch.vtensor<[?,?,2,2,4],f32>, !torch.list<int> -> !torch.vtensor<[?,?,16],f32>
// CHECK:          %[[IDX_FLAT:.*]] = torch.aten.view %[[INDICES]], %{{.*}} : !torch.vtensor<[?,?,2,2,4],si64>, !torch.list<int> -> !torch.vtensor<[?,?,16],si64>
// CHECK:          %[[ZEROS:.*]] = torch.aten.zeros %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !torch.list<int>, !torch.int, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[?,?,60],f32>
// CHECK:          %[[SCATTER:.*]] = torch.aten.scatter.src %[[ZEROS]], %{{.*}}, %[[IDX_FLAT]], %[[SRC_FLAT]] : !torch.vtensor<[?,?,60],f32>, !torch.int, !torch.vtensor<[?,?,16],si64>, !torch.vtensor<[?,?,16],f32> -> !torch.vtensor<[?,?,60],f32>
// CHECK:          %[[RES:.*]] = torch.aten.view %[[SCATTER]], %{{.*}} : !torch.vtensor<[?,?,60],f32>, !torch.list<int> -> !torch.vtensor<[?,?,3,4,5],f32>
// CHECK:          return %[[RES]] : !torch.vtensor<[?,?,3,4,5],f32>
func.func @max_unpool3d_overlap_dynamic_nc(%arg0: !torch.vtensor<[?,?,2,2,4],f32>, %arg1: !torch.vtensor<[?,?,2,2,4],si64>) -> !torch.vtensor<[?,?,3,4,5],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %int4 = torch.constant.int 4
  %int5 = torch.constant.int 5
  %output_size = torch.prim.ListConstruct %int3, %int4, %int5 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int1, %int2, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0, %int0 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.max_unpool3d %arg0, %arg1, %output_size, %stride, %padding : !torch.vtensor<[?,?,2,2,4],f32>, !torch.vtensor<[?,?,2,2,4],si64>, !torch.list<int>, !torch.list<int>, !torch.list<int> -> !torch.vtensor<[?,?,3,4,5],f32>
  return %1 : !torch.vtensor<[?,?,3,4,5],f32>
}
