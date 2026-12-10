// RUN: torch-mlir-opt %s -split-input-file -verify-diagnostics -convert-torch-onnx-to-torch

// A 1-D a_zero_point holds one value per row of `a`, so its length must match
// the number of rows.
func.func @test_matmulinteger_lhs_zero_point_length_mismatch(
    %arg0: !torch.vtensor<[4,3],ui8>,
    %arg1: !torch.vtensor<[3,2],si8>,
    %arg2: !torch.vtensor<[3],ui8>)
    -> !torch.vtensor<[4,2],si32>
    attributes {torch.onnx_meta.opset_version = 10 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.MatMulInteger"(%arg0, %arg1, %arg2)
      : (!torch.vtensor<[4,3],ui8>, !torch.vtensor<[3,2],si8>,
         !torch.vtensor<[3],ui8>)
       -> !torch.vtensor<[4,2],si32>
  return %0 : !torch.vtensor<[4,2],si32>
}

// -----

// A 1-D b_zero_point holds one value per column of `b`, so its length must
// match the number of columns.
func.func @test_matmulinteger_rhs_zero_point_length_mismatch(
    %arg0: !torch.vtensor<[4,3],ui8>,
    %arg1: !torch.vtensor<[3,2],si8>,
    %arg2: !torch.vtensor<[],ui8>,
    %arg3: !torch.vtensor<[3],si8>)
    -> !torch.vtensor<[4,2],si32>
    attributes {torch.onnx_meta.opset_version = 10 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.MatMulInteger"(%arg0, %arg1, %arg2, %arg3)
      : (!torch.vtensor<[4,3],ui8>, !torch.vtensor<[3,2],si8>,
         !torch.vtensor<[],ui8>, !torch.vtensor<[3],si8>)
       -> !torch.vtensor<[4,2],si32>
  return %0 : !torch.vtensor<[4,2],si32>
}

// -----

// A zero point without sizes fails the match.
func.func @test_matmulinteger_unranked_zero_point(
    %arg0: !torch.vtensor<[4,3],ui8>,
    %arg1: !torch.vtensor<[3,2],si8>,
    %arg2: !torch.vtensor<*,ui8>)
    -> !torch.vtensor<[4,2],si32>
    attributes {torch.onnx_meta.opset_version = 10 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.MatMulInteger"(%arg0, %arg1, %arg2)
      : (!torch.vtensor<[4,3],ui8>, !torch.vtensor<[3,2],si8>,
         !torch.vtensor<*,ui8>)
       -> !torch.vtensor<[4,2],si32>
  return %0 : !torch.vtensor<[4,2],si32>
}
