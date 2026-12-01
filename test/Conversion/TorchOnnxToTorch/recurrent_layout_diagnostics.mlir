// RUN: torch-mlir-opt %s -verify-diagnostics -convert-torch-onnx-to-torch

// layout must be 0 or 1. X has equal seq and batch dims so that both layouts
// would otherwise accept the shapes.
func.func @test_gru_invalid_layout(%arg0: !torch.vtensor<[2,2,4],f32>, %arg1: !torch.vtensor<[1,9,4],f32>, %arg2: !torch.vtensor<[1,9,3],f32>) -> (!torch.vtensor<[2,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2) {torch.onnx.hidden_size = 3 : si64, torch.onnx.layout = 2 : si64} : (!torch.vtensor<[2,2,4],f32>, !torch.vtensor<[1,9,4],f32>, !torch.vtensor<[1,9,3],f32>) -> (!torch.vtensor<[2,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[2,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}
