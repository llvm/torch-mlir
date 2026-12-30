// RUN: torch-mlir-opt %s -split-input-file -verify-diagnostics -convert-torch-onnx-to-torch

func.func @both_inputs(%x: !torch.vtensor<[1,1,2,3],f32>, %scales: !torch.vtensor<[4],f32>, %sizes: !torch.vtensor<[4],si64>) -> !torch.vtensor<[1,1,4,6],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %result = torch.operator "onnx.Resize"(%x, %none, %scales, %sizes) {torch.onnx.mode = "nearest", torch.onnx.coordinate_transformation_mode = "asymmetric", torch.onnx.nearest_mode = "floor"} : (!torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.vtensor<[4],f32>, !torch.vtensor<[4],si64>) -> !torch.vtensor<[1,1,4,6],f32>
  return %result : !torch.vtensor<[1,1,4,6],f32>
}

// -----

func.func @neither_input(%x: !torch.vtensor<[1,1,2,3],f32>) -> !torch.vtensor<[1,1,4,6],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %result = torch.operator "onnx.Resize"(%x, %none, %none, %none) {torch.onnx.mode = "nearest", torch.onnx.coordinate_transformation_mode = "asymmetric", torch.onnx.nearest_mode = "floor"} : (!torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.none, !torch.none) -> !torch.vtensor<[1,1,4,6],f32>
  return %result : !torch.vtensor<[1,1,4,6],f32>
}

// -----

func.func @empty_scales_without_sizes(%x: !torch.vtensor<[1,1,2,3],f32>, %empty: !torch.vtensor<[0],f32>) -> !torch.vtensor<[1,1,4,6],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %result = torch.operator "onnx.Resize"(%x, %none, %empty) {torch.onnx.mode = "nearest", torch.onnx.coordinate_transformation_mode = "asymmetric", torch.onnx.nearest_mode = "floor"} : (!torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.vtensor<[0],f32>) -> !torch.vtensor<[1,1,4,6],f32>
  return %result : !torch.vtensor<[1,1,4,6],f32>
}

// -----

func.func @empty_sizes(%x: !torch.vtensor<[1,1,2,3],f32>, %scales: !torch.vtensor<[4],f32>, %empty: !torch.vtensor<[0],si64>) -> !torch.vtensor<[1,1,4,6],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %result = torch.operator "onnx.Resize"(%x, %none, %scales, %empty) {torch.onnx.mode = "nearest", torch.onnx.coordinate_transformation_mode = "asymmetric", torch.onnx.nearest_mode = "floor"} : (!torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.vtensor<[4],f32>, !torch.vtensor<[0],si64>) -> !torch.vtensor<[1,1,4,6],f32>
  return %result : !torch.vtensor<[1,1,4,6],f32>
}

// -----

func.func @nontensor_scales(%x: !torch.vtensor<[1,1,2,3],f32>, %scales: !torch.int) -> !torch.vtensor<[1,1,4,6],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %result = torch.operator "onnx.Resize"(%x, %none, %scales) {torch.onnx.mode = "nearest", torch.onnx.coordinate_transformation_mode = "asymmetric", torch.onnx.nearest_mode = "floor"} : (!torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.int) -> !torch.vtensor<[1,1,4,6],f32>
  return %result : !torch.vtensor<[1,1,4,6],f32>
}

// -----

func.func @rank_two_sizes(%x: !torch.vtensor<[1,1,2,3],f32>, %sizes: !torch.vtensor<[2,2],si64>) -> !torch.vtensor<[1,1,4,6],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %result = torch.operator "onnx.Resize"(%x, %none, %none, %sizes) {torch.onnx.mode = "nearest", torch.onnx.coordinate_transformation_mode = "asymmetric", torch.onnx.nearest_mode = "floor"} : (!torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.none, !torch.vtensor<[2,2],si64>) -> !torch.vtensor<[1,1,4,6],f32>
  return %result : !torch.vtensor<[1,1,4,6],f32>
}

// -----

func.func @unknown_scales_length(%x: !torch.vtensor<[1,1,2,3],f32>, %scales: !torch.vtensor<[?],f32>) -> !torch.vtensor<[1,1,4,6],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %result = torch.operator "onnx.Resize"(%x, %none, %scales) {torch.onnx.mode = "nearest", torch.onnx.coordinate_transformation_mode = "asymmetric", torch.onnx.nearest_mode = "floor"} : (!torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.vtensor<[?],f32>) -> !torch.vtensor<[1,1,4,6],f32>
  return %result : !torch.vtensor<[1,1,4,6],f32>
}

// -----

func.func @resize_rank0(%x: !torch.vtensor<[],f32>, %scales: !torch.vtensor<[0],f32>)
    -> !torch.vtensor<[],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %result = torch.operator "onnx.Resize"(%x, %none, %scales)
      : (!torch.vtensor<[],f32>, !torch.none, !torch.vtensor<[0],f32>) -> !torch.vtensor<[],f32>
  return %result : !torch.vtensor<[],f32>
}

// -----

func.func @resize_rank1(%x: !torch.vtensor<[2],f32>, %scales: !torch.vtensor<[1],f32>)
    -> !torch.vtensor<[2],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %result = torch.operator "onnx.Resize"(%x, %none, %scales)
      : (!torch.vtensor<[2],f32>, !torch.none, !torch.vtensor<[1],f32>) -> !torch.vtensor<[2],f32>
  return %result : !torch.vtensor<[2],f32>
}

// -----

func.func @resize_rank2_wrong_scales_length(%x: !torch.vtensor<[2,3],f32>, %scales: !torch.vtensor<[4],f32>)
    -> !torch.vtensor<[2,3],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %result = torch.operator "onnx.Resize"(%x, %none, %scales)
      : (!torch.vtensor<[2,3],f32>, !torch.none, !torch.vtensor<[4],f32>) -> !torch.vtensor<[2,3],f32>
  return %result : !torch.vtensor<[2,3],f32>
}
