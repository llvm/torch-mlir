// RUN: torch-mlir-opt %s -split-input-file -convert-torch-onnx-to-torch | FileCheck %s --implicit-check-not=onnx.Resize

// Optional input slots must be selected by their contents, not by their count.

// CHECK-LABEL: func.func @scales_omitted_sizes(
// CHECK: torch.aten.select.int %arg1
// CHECK: %[[LIST:.*]] = torch.prim.ListConstruct {{.*}} -> !torch.list<float>
// CHECK: torch.aten.__interpolate.size_list_scale_list %arg0, %{{[^, ]+}}, %[[LIST]]
// CHECK-SAME: !torch.none, !torch.list<float>
func.func @scales_omitted_sizes(%x: !torch.vtensor<[1,1,2,3],f32>, %scales: !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,1,4,6],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  %result = torch.operator "onnx.Resize"(%x, %none, %scales) {torch.onnx.mode = "nearest", torch.onnx.coordinate_transformation_mode = "asymmetric", torch.onnx.nearest_mode = "floor"} : (!torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,1,4,6],f32>
  return %result : !torch.vtensor<[1,1,4,6],f32>
}

// -----

// CHECK-LABEL: func.func @scales_trailing_none(
// CHECK: torch.aten.select.int %arg1
// CHECK: %[[LIST:.*]] = torch.prim.ListConstruct {{.*}} -> !torch.list<float>
// CHECK: torch.aten.__interpolate.size_list_scale_list %arg0, %{{[^, ]+}}, %[[LIST]]
// CHECK-SAME: !torch.none, !torch.list<float>
func.func @scales_trailing_none(%x: !torch.vtensor<[1,1,2,3],f32>, %scales: !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,1,4,6],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  %result = torch.operator "onnx.Resize"(%x, %none, %scales, %none) {torch.onnx.mode = "nearest", torch.onnx.coordinate_transformation_mode = "asymmetric", torch.onnx.nearest_mode = "floor"} : (!torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.vtensor<[4],f32>, !torch.none) -> !torch.vtensor<[1,1,4,6],f32>
  return %result : !torch.vtensor<[1,1,4,6],f32>
}

// -----

// CHECK-LABEL: func.func @sizes_none_scales(
// CHECK: torch.aten.select.int %arg1
// CHECK: %[[LIST:.*]] = torch.prim.ListConstruct {{.*}} -> !torch.list<int>
// CHECK: torch.aten.__interpolate.size_list_scale_list %arg0, %[[LIST]], %{{[^, ]+}}
// CHECK-SAME: !torch.list<int>, !torch.none
func.func @sizes_none_scales(%x: !torch.vtensor<[1,1,2,3],f32>, %sizes: !torch.vtensor<[4],si64>) -> !torch.vtensor<[1,1,4,6],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  %result = torch.operator "onnx.Resize"(%x, %none, %none, %sizes) {torch.onnx.mode = "nearest", torch.onnx.coordinate_transformation_mode = "asymmetric", torch.onnx.nearest_mode = "floor"} : (!torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.none, !torch.vtensor<[4],si64>) -> !torch.vtensor<[1,1,4,6],f32>
  return %result : !torch.vtensor<[1,1,4,6],f32>
}

// -----

// CHECK-LABEL: func.func @sizes_empty_scales(
// CHECK: torch.aten.select.int %arg1
// CHECK: %[[LIST:.*]] = torch.prim.ListConstruct {{.*}} -> !torch.list<int>
// CHECK: torch.aten.__interpolate.size_list_scale_list %arg0, %[[LIST]], %{{[^, ]+}}
// CHECK-SAME: !torch.list<int>, !torch.none
func.func @sizes_empty_scales(%x: !torch.vtensor<[1,1,2,3],f32>, %sizes: !torch.vtensor<[4],si64>, %empty: !torch.vtensor<[0],f32>) -> !torch.vtensor<[1,1,4,6],f32> attributes {torch.onnx_meta.opset_version = 11 : si64} {
  %none = torch.constant.none
  %result = torch.operator "onnx.Resize"(%x, %empty, %empty, %sizes) {torch.onnx.mode = "nearest", torch.onnx.coordinate_transformation_mode = "asymmetric", torch.onnx.nearest_mode = "floor"} : (!torch.vtensor<[1,1,2,3],f32>, !torch.vtensor<[0],f32>, !torch.vtensor<[0],f32>, !torch.vtensor<[4],si64>) -> !torch.vtensor<[1,1,4,6],f32>
  return %result : !torch.vtensor<[1,1,4,6],f32>
}

// -----

// CHECK-LABEL: func.func @scales_trailing_none_dynamic(
// CHECK: torch.aten.select.int %arg1
// CHECK: %[[LIST:.*]] = torch.prim.ListConstruct {{.*}} -> !torch.list<float>
// CHECK: torch.aten.__interpolate.size_list_scale_list %arg0, %{{[^, ]+}}, %[[LIST]]
// CHECK-SAME: !torch.none, !torch.list<float>
func.func @scales_trailing_none_dynamic(%x: !torch.vtensor<[1,1,?,?],f32>, %scales: !torch.vtensor<[4],f32>) -> !torch.vtensor<[1,1,?,?],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  %result = torch.operator "onnx.Resize"(%x, %none, %scales, %none) {torch.onnx.mode = "nearest", torch.onnx.coordinate_transformation_mode = "asymmetric", torch.onnx.nearest_mode = "floor"} : (!torch.vtensor<[1,1,?,?],f32>, !torch.none, !torch.vtensor<[4],f32>, !torch.none) -> !torch.vtensor<[1,1,?,?],f32>
  return %result : !torch.vtensor<[1,1,?,?],f32>
}

// -----

// CHECK-LABEL: func.func @sizes_unknown_scales_length(
// CHECK-NOT: torch.aten.select.int %arg1
// CHECK: torch.aten.select.int %arg2
// CHECK: %[[SIZES:.*]] = torch.prim.ListConstruct {{.*}} -> !torch.list<int>
// CHECK: torch.aten.__interpolate.size_list_scale_list %arg0, %[[SIZES]],
func.func @sizes_unknown_scales_length(
    %x: !torch.vtensor<[1,1,2,3],f32>, %scales: !torch.vtensor<[?],f32>,
    %sizes: !torch.vtensor<[4],si64>) -> !torch.vtensor<[1,1,4,6],f32>
    attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  %result = torch.operator "onnx.Resize"(%x, %none, %scales, %sizes)
      : (!torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.vtensor<[?],f32>, !torch.vtensor<[4],si64>)
      -> !torch.vtensor<[1,1,4,6],f32>
  return %result : !torch.vtensor<[1,1,4,6],f32>
}

// -----

// CHECK-LABEL: func.func @sizes_unranked_scales(
// CHECK-NOT: torch.aten.select.int %arg1
// CHECK: torch.aten.select.int %arg2
// CHECK: %[[SIZES:.*]] = torch.prim.ListConstruct {{.*}} -> !torch.list<int>
// CHECK: torch.aten.__interpolate.size_list_scale_list %arg0, %[[SIZES]],
func.func @sizes_unranked_scales(
    %x: !torch.vtensor<[1,1,2,3],f32>, %scales: !torch.vtensor<*,f32>,
    %sizes: !torch.vtensor<[4],si64>) -> !torch.vtensor<[1,1,4,6],f32>
    attributes {torch.onnx_meta.opset_version = 17 : si64} {
  %none = torch.constant.none
  %result = torch.operator "onnx.Resize"(%x, %none, %scales, %sizes)
      : (!torch.vtensor<[1,1,2,3],f32>, !torch.none, !torch.vtensor<*,f32>, !torch.vtensor<[4],si64>)
      -> !torch.vtensor<[1,1,4,6],f32>
  return %result : !torch.vtensor<[1,1,4,6],f32>
}
