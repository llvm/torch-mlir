// RUN: torch-mlir-opt %s -split-input-file -verify-diagnostics -convert-torch-onnx-to-torch

// A 1-D `a` has no row dimension, so only per-tensor quantization parameters
// are allowed for it.
func.func @test_qlinearmatmul_a_1d_non_per_tensor(
    %arg0: !torch.vtensor<[4],ui8>, %arg1: !torch.vtensor<[4],f32>,
    %arg2: !torch.vtensor<[4],ui8>, %arg3: !torch.vtensor<[4,3],ui8>,
    %arg4: !torch.vtensor<[],f32>, %arg5: !torch.vtensor<[],ui8>,
    %arg6: !torch.vtensor<[],f32>, %arg7: !torch.vtensor<[],ui8>)
    -> !torch.vtensor<[3],ui8>
    attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearMatMul"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7)
      : (!torch.vtensor<[4],ui8>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],ui8>,
         !torch.vtensor<[4,3],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[3],ui8>
  return %0 : !torch.vtensor<[3],ui8>
}

// -----

// b_zero_point must have the same dtype as b.
func.func @test_qlinearmatmul_b_zp_dtype_mismatch(
    %arg0: !torch.vtensor<[2,4],ui8>, %arg1: !torch.vtensor<[],f32>,
    %arg2: !torch.vtensor<[],ui8>, %arg3: !torch.vtensor<[4,3],si8>,
    %arg4: !torch.vtensor<[3],f32>, %arg5: !torch.vtensor<[3],ui8>,
    %arg6: !torch.vtensor<[],f32>, %arg7: !torch.vtensor<[],ui8>)
    -> !torch.vtensor<[2,3],ui8>
    attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearMatMul"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7)
      : (!torch.vtensor<[2,4],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[4,3],si8>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],ui8>,
         !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,3],ui8>
  return %0 : !torch.vtensor<[2,3],ui8>
}

// -----

// A 1-D a_scale must have length M (per-row quantization of `a`), here it has
// length K.
func.func @test_qlinearmatmul_a_1d_scale_wrong_length(
    %arg0: !torch.vtensor<[2,4],ui8>, %arg1: !torch.vtensor<[4],f32>,
    %arg2: !torch.vtensor<[4],ui8>, %arg3: !torch.vtensor<[4,3],ui8>,
    %arg4: !torch.vtensor<[],f32>, %arg5: !torch.vtensor<[],ui8>,
    %arg6: !torch.vtensor<[],f32>, %arg7: !torch.vtensor<[],ui8>)
    -> !torch.vtensor<[2,3],ui8>
    attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearMatMul"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7)
      : (!torch.vtensor<[2,4],ui8>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],ui8>,
         !torch.vtensor<[4,3],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,3],ui8>
  return %0 : !torch.vtensor<[2,3],ui8>
}

// -----

// Per-element quantization parameters of `a` are not allowed by the ONNX spec.
func.func @test_qlinearmatmul_a_per_element_params(
    %arg0: !torch.vtensor<[2,4],ui8>, %arg1: !torch.vtensor<[2,4],f32>,
    %arg2: !torch.vtensor<[2,4],ui8>, %arg3: !torch.vtensor<[4,3],ui8>,
    %arg4: !torch.vtensor<[],f32>, %arg5: !torch.vtensor<[],ui8>,
    %arg6: !torch.vtensor<[],f32>, %arg7: !torch.vtensor<[],ui8>)
    -> !torch.vtensor<[2,3],ui8>
    attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearMatMul"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7)
      : (!torch.vtensor<[2,4],ui8>, !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],ui8>,
         !torch.vtensor<[4,3],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,3],ui8>
  return %0 : !torch.vtensor<[2,3],ui8>
}

// -----

// a_zero_point must have the same shape as a_scale.
func.func @test_qlinearmatmul_a_zp_shape_mismatch(
    %arg0: !torch.vtensor<[2,4],ui8>, %arg1: !torch.vtensor<[2],f32>,
    %arg2: !torch.vtensor<[2,1],ui8>, %arg3: !torch.vtensor<[4,3],ui8>,
    %arg4: !torch.vtensor<[],f32>, %arg5: !torch.vtensor<[],ui8>,
    %arg6: !torch.vtensor<[],f32>, %arg7: !torch.vtensor<[],ui8>)
    -> !torch.vtensor<[2,3],ui8>
    attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearMatMul"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7)
      : (!torch.vtensor<[2,4],ui8>, !torch.vtensor<[2],f32>, !torch.vtensor<[2,1],ui8>,
         !torch.vtensor<[4,3],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,3],ui8>
  return %0 : !torch.vtensor<[2,3],ui8>
}

// -----

// The output `y` only supports per-tensor quantization.
func.func @test_qlinearmatmul_y_not_per_tensor(
    %arg0: !torch.vtensor<[2,4],ui8>, %arg1: !torch.vtensor<[],f32>,
    %arg2: !torch.vtensor<[],ui8>, %arg3: !torch.vtensor<[4,3],ui8>,
    %arg4: !torch.vtensor<[],f32>, %arg5: !torch.vtensor<[],ui8>,
    %arg6: !torch.vtensor<[3],f32>, %arg7: !torch.vtensor<[3],ui8>)
    -> !torch.vtensor<[2,3],ui8>
    attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearMatMul"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7)
      : (!torch.vtensor<[2,4],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[4,3],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[3],f32>, !torch.vtensor<[3],ui8>) -> !torch.vtensor<[2,3],ui8>
  return %0 : !torch.vtensor<[2,3],ui8>
}

// -----

// float8 inputs (allowed by opset 21) are not supported, since the
// quantize/dequantize helpers only handle integer types. The pattern must
// fail before any IR is created.
func.func @test_qlinearmatmul_f8_input(
    %arg0: !torch.vtensor<[2,4],f8E4M3FN>, %arg1: !torch.vtensor<[],f32>,
    %arg2: !torch.vtensor<[],f8E4M3FN>, %arg3: !torch.vtensor<[4,3],ui8>,
    %arg4: !torch.vtensor<[],f32>, %arg5: !torch.vtensor<[],ui8>,
    %arg6: !torch.vtensor<[],f32>, %arg7: !torch.vtensor<[],ui8>)
    -> !torch.vtensor<[2,3],ui8>
    attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearMatMul"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7)
      : (!torch.vtensor<[2,4],f8E4M3FN>, !torch.vtensor<[],f32>, !torch.vtensor<[],f8E4M3FN>,
         !torch.vtensor<[4,3],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,3],ui8>
  return %0 : !torch.vtensor<[2,3],ui8>
}

// -----

// The declared result rank must match numpy.matmul semantics. Here `a` is 2-D
// and `b` is batched ([2,4,5] with per-batch params), so the result must have
// rank 3, but a rank-1 result is declared. This must be rejected before any IR
// is created (it used to index out of bounds when swapping the last two dims
// of the result).
func.func @test_qlinearmatmul_result_rank_mismatch(
    %arg0: !torch.vtensor<[3,4],ui8>, %arg1: !torch.vtensor<[],f32>,
    %arg2: !torch.vtensor<[],ui8>, %arg3: !torch.vtensor<[2,4,5],ui8>,
    %arg4: !torch.vtensor<[2,1,5],f32>, %arg5: !torch.vtensor<[2,1,5],ui8>,
    %arg6: !torch.vtensor<[],f32>, %arg7: !torch.vtensor<[],ui8>)
    -> !torch.vtensor<[5],ui8>
    attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearMatMul"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7)
      : (!torch.vtensor<[3,4],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[2,4,5],ui8>, !torch.vtensor<[2,1,5],f32>, !torch.vtensor<[2,1,5],ui8>,
         !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[5],ui8>
  return %0 : !torch.vtensor<[5],ui8>
}

// -----

// uint16 is not supported by the quantize/dequantize helpers, so it must be
// rejected up front instead of aborting while mapping the dtype.
func.func @test_qlinearmatmul_a_ui16(
    %arg0: !torch.vtensor<[2,4],ui16>, %arg1: !torch.vtensor<[],f32>,
    %arg2: !torch.vtensor<[],ui16>, %arg3: !torch.vtensor<[4,3],ui8>,
    %arg4: !torch.vtensor<[],f32>, %arg5: !torch.vtensor<[],ui8>,
    %arg6: !torch.vtensor<[],f32>, %arg7: !torch.vtensor<[],ui8>)
    -> !torch.vtensor<[2,3],ui8>
    attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearMatMul"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7)
      : (!torch.vtensor<[2,4],ui16>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui16>,
         !torch.vtensor<[4,3],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,3],ui8>
  return %0 : !torch.vtensor<[2,3],ui8>
}

// -----

// int64 is accepted by neither the quantize nor the dequantize helpers (the
// verifier rejects the resulting dequantize_per_tensor), so it must be
// rejected up front.
func.func @test_qlinearmatmul_a_si64(
    %arg0: !torch.vtensor<[2,4],si64>, %arg1: !torch.vtensor<[],f32>,
    %arg2: !torch.vtensor<[],si64>, %arg3: !torch.vtensor<[4,3],ui8>,
    %arg4: !torch.vtensor<[],f32>, %arg5: !torch.vtensor<[],ui8>,
    %arg6: !torch.vtensor<[],f32>, %arg7: !torch.vtensor<[],ui8>)
    -> !torch.vtensor<[2,3],ui8>
    attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearMatMul"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7)
      : (!torch.vtensor<[2,4],si64>, !torch.vtensor<[],f32>, !torch.vtensor<[],si64>,
         !torch.vtensor<[4,3],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,3],ui8>
  return %0 : !torch.vtensor<[2,3],ui8>
}

// -----

// Per-column quantization of `b` needs a static N to size the parameters, but
// N is dynamic here.
func.func @test_qlinearmatmul_b_per_column_dynamic_n(
    %arg0: !torch.vtensor<[2,4],ui8>, %arg1: !torch.vtensor<[],f32>,
    %arg2: !torch.vtensor<[],ui8>, %arg3: !torch.vtensor<[4,?],ui8>,
    %arg4: !torch.vtensor<[?],f32>, %arg5: !torch.vtensor<[?],ui8>,
    %arg6: !torch.vtensor<[],f32>, %arg7: !torch.vtensor<[],ui8>)
    -> !torch.vtensor<[2,?],ui8>
    attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearMatMul"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7)
      : (!torch.vtensor<[2,4],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[4,?],ui8>, !torch.vtensor<[?],f32>, !torch.vtensor<[?],ui8>,
         !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,?],ui8>
  return %0 : !torch.vtensor<[2,?],ui8>
}

// -----

// The quantization parameters of `b` cannot have a higher rank than `b`.
func.func @test_qlinearmatmul_b_params_rank_too_large(
    %arg0: !torch.vtensor<[2,4],ui8>, %arg1: !torch.vtensor<[],f32>,
    %arg2: !torch.vtensor<[],ui8>, %arg3: !torch.vtensor<[4,3],ui8>,
    %arg4: !torch.vtensor<[1,1,3],f32>, %arg5: !torch.vtensor<[1,1,3],ui8>,
    %arg6: !torch.vtensor<[],f32>, %arg7: !torch.vtensor<[],ui8>)
    -> !torch.vtensor<[2,3],ui8>
    attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearMatMul"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7)
      : (!torch.vtensor<[2,4],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[4,3],ui8>, !torch.vtensor<[1,1,3],f32>, !torch.vtensor<[1,1,3],ui8>,
         !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,3],ui8>
  return %0 : !torch.vtensor<[2,3],ui8>
}

// -----

// A batch dim of the `b` parameters must be 1 or equal to the batch dim of `b`
// (2), but it is 5 here.
func.func @test_qlinearmatmul_b_params_batch_mismatch(
    %arg0: !torch.vtensor<[2,2,4],ui8>, %arg1: !torch.vtensor<[],f32>,
    %arg2: !torch.vtensor<[],ui8>, %arg3: !torch.vtensor<[2,4,3],ui8>,
    %arg4: !torch.vtensor<[5,1,3],f32>, %arg5: !torch.vtensor<[5,1,3],ui8>,
    %arg6: !torch.vtensor<[],f32>, %arg7: !torch.vtensor<[],ui8>)
    -> !torch.vtensor<[2,2,3],ui8>
    attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.QLinearMatMul"(%arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7)
      : (!torch.vtensor<[2,2,4],ui8>, !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>,
         !torch.vtensor<[2,4,3],ui8>, !torch.vtensor<[5,1,3],f32>, !torch.vtensor<[5,1,3],ui8>,
         !torch.vtensor<[],f32>, !torch.vtensor<[],ui8>) -> !torch.vtensor<[2,2,3],ui8>
  return %0 : !torch.vtensor<[2,2,3],ui8>
}
