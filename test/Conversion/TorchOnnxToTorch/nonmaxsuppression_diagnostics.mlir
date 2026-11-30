// RUN: torch-mlir-opt <%s -split-input-file -verify-diagnostics -convert-torch-onnx-to-torch

func.func @test_nonmaxsuppression_multiple_batches(
    %arg0: !torch.vtensor<[2,6,4],f32>,
    %arg1: !torch.vtensor<[2,1,6],f32>,
    %arg2: !torch.vtensor<[1],si64>,
    %arg3: !torch.vtensor<[1],f32>) -> !torch.vtensor<[6,3],si64>
    attributes {torch.onnx_meta.ir_version = 10 : si64,
                torch.onnx_meta.opset_version = 21 : si64,
                torch.onnx_meta.producer_name = "backend-test",
                torch.onnx_meta.producer_version = ""} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.NonMaxSuppression"(%arg0, %arg1, %arg2, %arg3) : (!torch.vtensor<[2,6,4],f32>, !torch.vtensor<[2,1,6],f32>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],f32>) -> !torch.vtensor<[6,3],si64>
  return %0 : !torch.vtensor<[6,3],si64>
}

// -----

func.func @test_nonmaxsuppression_multiple_classes(
    %arg0: !torch.vtensor<[1,6,4],f32>,
    %arg1: !torch.vtensor<[1,2,6],f32>,
    %arg2: !torch.vtensor<[1],si64>,
    %arg3: !torch.vtensor<[1],f32>) -> !torch.vtensor<[6,3],si64>
    attributes {torch.onnx_meta.ir_version = 10 : si64,
                torch.onnx_meta.opset_version = 21 : si64,
                torch.onnx_meta.producer_name = "backend-test",
                torch.onnx_meta.producer_version = ""} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.NonMaxSuppression"(%arg0, %arg1, %arg2, %arg3) : (!torch.vtensor<[1,6,4],f32>, !torch.vtensor<[1,2,6],f32>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],f32>) -> !torch.vtensor<[6,3],si64>
  return %0 : !torch.vtensor<[6,3],si64>
}

// -----

func.func @test_nonmaxsuppression_multiple_score_batches(
    %arg0: !torch.vtensor<[1,6,4],f32>,
    %arg1: !torch.vtensor<[2,1,6],f32>,
    %arg2: !torch.vtensor<[1],si64>,
    %arg3: !torch.vtensor<[1],f32>) -> !torch.vtensor<[6,3],si64>
    attributes {torch.onnx_meta.ir_version = 10 : si64,
                torch.onnx_meta.opset_version = 21 : si64,
                torch.onnx_meta.producer_name = "backend-test",
                torch.onnx_meta.producer_version = ""} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.NonMaxSuppression"(%arg0, %arg1, %arg2, %arg3) : (!torch.vtensor<[1,6,4],f32>, !torch.vtensor<[2,1,6],f32>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],f32>) -> !torch.vtensor<[6,3],si64>
  return %0 : !torch.vtensor<[6,3],si64>
}

// -----

func.func @test_nonmaxsuppression_rank2_boxes(
    %arg0: !torch.vtensor<[1,4],f32>,
    %arg1: !torch.vtensor<[1,1,6],f32>,
    %arg2: !torch.vtensor<[1],si64>,
    %arg3: !torch.vtensor<[1],f32>) -> !torch.vtensor<[6,3],si64>
    attributes {torch.onnx_meta.ir_version = 10 : si64,
                torch.onnx_meta.opset_version = 21 : si64,
                torch.onnx_meta.producer_name = "backend-test",
                torch.onnx_meta.producer_version = ""} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.NonMaxSuppression"(%arg0, %arg1, %arg2, %arg3) : (!torch.vtensor<[1,4],f32>, !torch.vtensor<[1,1,6],f32>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],f32>) -> !torch.vtensor<[6,3],si64>
  return %0 : !torch.vtensor<[6,3],si64>
}
