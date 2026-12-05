// RUN: torch-mlir-opt <%s -split-input-file -verify-diagnostics -convert-torch-onnx-to-torch

func.func @test_convtranspose_no_spatial_axis(
    %arg0: !torch.vtensor<[3],f32>,
    %arg1: !torch.vtensor<[3],f32>) -> !torch.vtensor<[5],f32>
    attributes {torch.onnx_meta.ir_version = 10 : si64,
                torch.onnx_meta.opset_version = 22 : si64,
                torch.onnx_meta.producer_name = "backend-test",
                torch.onnx_meta.producer_version = ""} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.ConvTranspose"(%arg0, %arg1)
      : (!torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>) -> !torch.vtensor<[5],f32>
  return %0 : !torch.vtensor<[5],f32>
}

// -----

func.func @test_convtranspose_result_rank_mismatch(
    %arg0: !torch.vtensor<[1,1,3,3],f32>,
    %arg1: !torch.vtensor<[1,2,3,3],f32>) -> !torch.vtensor<[6],f32>
    attributes {torch.onnx_meta.ir_version = 10 : si64,
                torch.onnx_meta.opset_version = 22 : si64,
                torch.onnx_meta.producer_name = "backend-test",
                torch.onnx_meta.producer_version = ""} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.ConvTranspose"(%arg0, %arg1)
      : (!torch.vtensor<[1,1,3,3],f32>, !torch.vtensor<[1,2,3,3],f32>) -> !torch.vtensor<[6],f32>
  return %0 : !torch.vtensor<[6],f32>
}

// -----

// ONNX shape inference declares 9x9 here, while the spec and ONNX Runtime give
// in * stride = 8x8.
func.func @test_convtranspose_result_size_mismatch(
    %arg0: !torch.vtensor<[1,1,4,4],f32>,
    %arg1: !torch.vtensor<[1,1,3,3],f32>) -> !torch.vtensor<[1,1,9,9],f32>
    attributes {torch.onnx_meta.ir_version = 10 : si64,
                torch.onnx_meta.opset_version = 22 : si64,
                torch.onnx_meta.producer_name = "backend-test",
                torch.onnx_meta.producer_version = ""} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.ConvTranspose"(%arg0, %arg1) {
    torch.onnx.auto_pad = "SAME_UPPER",
    torch.onnx.output_padding = [1 : si64, 1 : si64],
    torch.onnx.strides = [2 : si64, 2 : si64]
  } : (!torch.vtensor<[1,1,4,4],f32>, !torch.vtensor<[1,1,3,3],f32>) -> !torch.vtensor<[1,1,9,9],f32>
  return %0 : !torch.vtensor<[1,1,9,9],f32>
}

// -----

func.func @test_convtranspose_kernel_shape_mismatch(
    %arg0: !torch.vtensor<[1,1,3,3],f32>,
    %arg1: !torch.vtensor<[1,2,3,3],f32>) -> !torch.vtensor<[1,2,4,4],f32>
    attributes {torch.onnx_meta.ir_version = 10 : si64,
                torch.onnx_meta.opset_version = 22 : si64,
                torch.onnx_meta.producer_name = "backend-test",
                torch.onnx_meta.producer_version = ""} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.ConvTranspose"(%arg0, %arg1) {
    torch.onnx.kernel_shape = [2 : si64, 2 : si64]
  } : (!torch.vtensor<[1,1,3,3],f32>, !torch.vtensor<[1,2,3,3],f32>) -> !torch.vtensor<[1,2,4,4],f32>
  return %0 : !torch.vtensor<[1,2,4,4],f32>
}

// -----

func.func @test_convtranspose_negative_result_size(
    %arg0: !torch.vtensor<[1,1,1,1],f32>,
    %arg1: !torch.vtensor<[1,1,1,1],f32>) -> !torch.vtensor<[1,1,?,?],f32>
    attributes {torch.onnx_meta.ir_version = 10 : si64,
                torch.onnx_meta.opset_version = 22 : si64,
                torch.onnx_meta.producer_name = "backend-test",
                torch.onnx_meta.producer_version = ""} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.ConvTranspose"(%arg0, %arg1) {
    torch.onnx.pads = [2 : si64, 2 : si64, 2 : si64, 2 : si64]
  } : (!torch.vtensor<[1,1,1,1],f32>, !torch.vtensor<[1,1,1,1],f32>) -> !torch.vtensor<[1,1,?,?],f32>
  return %0 : !torch.vtensor<[1,1,?,?],f32>
}

// -----

// The spec forbids pads next to an auto_pad other than NOTSET.
func.func @test_convtranspose_pads_with_auto_pad(
    %arg0: !torch.vtensor<[1,1,3,3],f32>,
    %arg1: !torch.vtensor<[1,2,3,3],f32>) -> !torch.vtensor<[1,2,3,3],f32>
    attributes {torch.onnx_meta.ir_version = 10 : si64,
                torch.onnx_meta.opset_version = 22 : si64,
                torch.onnx_meta.producer_name = "backend-test",
                torch.onnx_meta.producer_version = ""} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.ConvTranspose"(%arg0, %arg1) {
    torch.onnx.auto_pad = "SAME_UPPER",
    torch.onnx.pads = [1 : si64, 1 : si64, 1 : si64, 1 : si64]
  } : (!torch.vtensor<[1,1,3,3],f32>, !torch.vtensor<[1,2,3,3],f32>) -> !torch.vtensor<[1,2,3,3],f32>
  return %0 : !torch.vtensor<[1,2,3,3],f32>
}
