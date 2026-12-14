// RUN: torch-mlir-opt <%s -split-input-file -verify-diagnostics -convert-torch-onnx-to-torch

// 1-D LpPool with ceil_mode and a dynamic length: the ceil_mode overhang is
// unknown at compile time, so the op is not converted.
func.func @test_lppool_1d_ceil_dynamic(%arg0: !torch.vtensor<[1,3,?],f32>) -> !torch.vtensor<[1,3,?],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.LpPool"(%arg0) {torch.onnx.ceil_mode = 1 : si64, torch.onnx.kernel_shape = [3 : si64], torch.onnx.strides = [2 : si64]} : (!torch.vtensor<[1,3,?],f32>) -> !torch.vtensor<[1,3,?],f32>
  return %0 : !torch.vtensor<[1,3,?],f32>
}
