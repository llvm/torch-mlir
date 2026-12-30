// RUN: torch-mlir-opt <%s -convert-torch-to-stablehlo -split-input-file -verify-diagnostics | FileCheck %s

// A nearest upsample is one gather for each of H and W that does not read every
// index in order, with PyTorch's source indices as constants.

// H keeps its size, so nothing reads it by index. W doubles, and in a small output PyTorch then ignores the scale:
// stepping by 1/2.25 would give [0, 0, 0, 1].
// CHECK-LABEL: func.func @double_ignores_scale
// CHECK:         %[[IN:.*]] = torch_c.to_builtin_tensor %arg0
// CHECK-NOT:     collapsed_slice_dims = [2]
// CHECK:         %[[W_IDX:.*]] = stablehlo.constant dense<[0, 0, 1, 1]> : tensor<4xi64>
// CHECK:         %[[W:.*]] = "stablehlo.dynamic_gather"(%[[IN]], %[[W_IDX]], %{{.*}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1, 2], collapsed_slice_dims = [3], start_index_map = [3], index_vector_dim = 1>, {{.*}}}> : (tensor<1x1x2x2xf32>, tensor<4xi64>, tensor<4xi64>) -> tensor<1x1x2x4xf32>
// CHECK:         stablehlo.convert %[[W]]
func.func @double_ignores_scale(%arg0: !torch.vtensor<[1,1,2,2],f32>) -> !torch.vtensor<[1,1,2,4],f32> {
  %out_h = torch.constant.int 2
  %out_w = torch.constant.int 4
  %size = torch.prim.ListConstruct %out_h, %out_w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.float 1.250000e+00
  %scale_w = torch.constant.float 2.250000e+00
  %0 = torch.aten.upsample_nearest2d %arg0, %size, %scale_h, %scale_w : !torch.vtensor<[1,1,2,2],f32>, !torch.list<int>, !torch.float, !torch.float -> !torch.vtensor<[1,1,2,4],f32>
  return %0 : !torch.vtensor<[1,1,2,4],f32>
}

// -----

// Row 5 steps to 5 / 2.3 = 2.17, past the last input row, and is clamped to row 1.
// CHECK-LABEL: func.func @clamps_past_input
// CHECK:         %[[IN:.*]] = torch_c.to_builtin_tensor %arg0
// CHECK:         %[[H_IDX:.*]] = stablehlo.constant dense<[0, 0, 0, 1, 1, 1]> : tensor<6xi64>
// CHECK:         %[[H:.*]] = "stablehlo.dynamic_gather"(%[[IN]], %[[H_IDX]], %{{.*}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1, 3], collapsed_slice_dims = [2], start_index_map = [2], index_vector_dim = 1>, {{.*}}}> : (tensor<2x3x2x2xf32>, tensor<6xi64>, tensor<4xi64>) -> tensor<2x3x6x2xf32>
// CHECK:         %[[W_IDX:.*]] = stablehlo.constant dense<[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]> : tensor<10xi64>
// CHECK:         %[[W:.*]] = "stablehlo.dynamic_gather"(%[[H]], %[[W_IDX]], %{{.*}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1, 2], collapsed_slice_dims = [3], start_index_map = [3], index_vector_dim = 1>, {{.*}}}> : (tensor<2x3x6x2xf32>, tensor<10xi64>, tensor<4xi64>) -> tensor<2x3x6x10xf32>
// CHECK:         stablehlo.convert %[[W]]
func.func @clamps_past_input(%arg0: !torch.vtensor<[2,3,2,2],f32>) -> !torch.vtensor<[2,3,6,10],f32> {
  %out_h = torch.constant.int 6
  %out_w = torch.constant.int 10
  %size = torch.prim.ListConstruct %out_h, %out_w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.float 2.300000e+00
  %scale_w = torch.constant.float 4.700000e+00
  %0 = torch.aten.upsample_nearest2d %arg0, %size, %scale_h, %scale_w : !torch.vtensor<[2,3,2,2],f32>, !torch.list<int>, !torch.float, !torch.float -> !torch.vtensor<[2,3,6,10],f32>
  return %0 : !torch.vtensor<[2,3,6,10],f32>
}

// -----

// H and W both keep their sizes in a small output, so the op is only a convert, whatever its scales.
// CHECK-LABEL: func.func @keeps_both_sizes
// CHECK:         %[[IN:.*]] = torch_c.to_builtin_tensor %arg0
// CHECK-NOT:     stablehlo.dynamic_gather
// CHECK:         stablehlo.convert %[[IN]] : tensor<1x1x2x3xf32>
func.func @keeps_both_sizes(%arg0: !torch.vtensor<[1,1,2,3],f32>) -> !torch.vtensor<[1,1,2,3],f32> {
  %out_h = torch.constant.int 2
  %out_w = torch.constant.int 3
  %size = torch.prim.ListConstruct %out_h, %out_w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale = torch.constant.float 1.500000e+00
  %0 = torch.aten.upsample_nearest2d %arg0, %size, %scale, %scale : !torch.vtensor<[1,1,2,3],f32>, !torch.list<int>, !torch.float, !torch.float -> !torch.vtensor<[1,1,2,3],f32>
  return %0 : !torch.vtensor<[1,1,2,3],f32>
}

// -----

// Output H + W = 128 is the largest at which a doubled H ignores its scale. W keeps its size and needs no gather.
// CHECK-LABEL: func.func @double_at_size_limit
// CHECK:         %[[H_IDX:.*]] = stablehlo.constant dense<[0, 0, 1, 1]> : tensor<4xi64>
// CHECK:         "stablehlo.dynamic_gather"(%{{.*}}, %[[H_IDX]], %{{.*}})
// CHECK-NOT:     stablehlo.dynamic_gather
func.func @double_at_size_limit(%arg0: !torch.vtensor<[1,1,2,124],f32>) -> !torch.vtensor<[1,1,4,124],f32> {
  %out_h = torch.constant.int 4
  %out_w = torch.constant.int 124
  %size = torch.prim.ListConstruct %out_h, %out_w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.float 2.250000e+00
  %scale_w = torch.constant.none
  %0 = torch.aten.upsample_nearest2d %arg0, %size, %scale_h, %scale_w : !torch.vtensor<[1,1,2,124],f32>, !torch.list<int>, !torch.float, !torch.none -> !torch.vtensor<[1,1,4,124],f32>
  return %0 : !torch.vtensor<[1,1,4,124],f32>
}

// -----

// At H + W = 129 the scale steps through the doubled H.
// CHECK-LABEL: func.func @double_past_size_limit
// CHECK:         %[[H_IDX:.*]] = stablehlo.constant dense<[0, 0, 0, 1]> : tensor<4xi64>
// CHECK:         "stablehlo.dynamic_gather"(%{{.*}}, %[[H_IDX]], %{{.*}})
// CHECK-NOT:     stablehlo.dynamic_gather
func.func @double_past_size_limit(%arg0: !torch.vtensor<[1,1,2,125],f32>) -> !torch.vtensor<[1,1,4,125],f32> {
  %out_h = torch.constant.int 4
  %out_w = torch.constant.int 125
  %size = torch.prim.ListConstruct %out_h, %out_w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.float 2.250000e+00
  %scale_w = torch.constant.none
  %0 = torch.aten.upsample_nearest2d %arg0, %size, %scale_h, %scale_w : !torch.vtensor<[1,1,2,125],f32>, !torch.list<int>, !torch.float, !torch.none -> !torch.vtensor<[1,1,4,125],f32>
  return %0 : !torch.vtensor<[1,1,4,125],f32>
}

// -----

// At H + W = 129 the scale also steps through an H that keeps its size.
// CHECK-LABEL: func.func @same_size_past_size_limit
// CHECK:         %[[H_IDX:.*]] = stablehlo.constant dense<[0, 0, 1]> : tensor<3xi64>
// CHECK:         "stablehlo.dynamic_gather"(%{{.*}}, %[[H_IDX]], %{{.*}})
// CHECK-NOT:     stablehlo.dynamic_gather
func.func @same_size_past_size_limit(%arg0: !torch.vtensor<[1,1,3,126],f32>) -> !torch.vtensor<[1,1,3,126],f32> {
  %out_h = torch.constant.int 3
  %out_w = torch.constant.int 126
  %size = torch.prim.ListConstruct %out_h, %out_w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.float 1.500000e+00
  %scale_w = torch.constant.none
  %0 = torch.aten.upsample_nearest2d %arg0, %size, %scale_h, %scale_w : !torch.vtensor<[1,1,3,126],f32>, !torch.list<int>, !torch.float, !torch.none -> !torch.vtensor<[1,1,3,126],f32>
  return %0 : !torch.vtensor<[1,1,3,126],f32>
}

// -----

// With no scale, or one that is not positive, the step is input size / output size.
// CHECK-LABEL: func.func @sizes_give_scale
// CHECK:         %[[IN:.*]] = torch_c.to_builtin_tensor %arg0
// CHECK:         %[[H_IDX:.*]] = stablehlo.constant dense<[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3]> : tensor<11xi64>
// CHECK:         %[[H:.*]] = "stablehlo.dynamic_gather"(%[[IN]], %[[H_IDX]], %{{.*}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1, 3], collapsed_slice_dims = [2], start_index_map = [2], index_vector_dim = 1>, {{.*}}}> : (tensor<1x1x4x2xf32>, tensor<11xi64>, tensor<4xi64>) -> tensor<1x1x11x2xf32>
// CHECK:         %[[W_IDX:.*]] = stablehlo.constant dense<[0, 0, 1]> : tensor<3xi64>
// CHECK:         %[[W:.*]] = "stablehlo.dynamic_gather"(%[[H]], %[[W_IDX]], %{{.*}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1, 2], collapsed_slice_dims = [3], start_index_map = [3], index_vector_dim = 1>, {{.*}}}> : (tensor<1x1x11x2xf32>, tensor<3xi64>, tensor<4xi64>) -> tensor<1x1x11x3xf32>
// CHECK:         stablehlo.convert %[[W]]
func.func @sizes_give_scale(%arg0: !torch.vtensor<[1,1,4,2],f32>) -> !torch.vtensor<[1,1,11,3],f32> {
  %out_h = torch.constant.int 11
  %out_w = torch.constant.int 3
  %size = torch.prim.ListConstruct %out_h, %out_w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.none
  %scale_w = torch.constant.float -1.000000e+00
  %0 = torch.aten.upsample_nearest2d %arg0, %size, %scale_h, %scale_w : !torch.vtensor<[1,1,4,2],f32>, !torch.list<int>, !torch.none, !torch.float -> !torch.vtensor<[1,1,11,3],f32>
  return %0 : !torch.vtensor<[1,1,11,3],f32>
}

// -----

// F.interpolate with a size, over a dynamic batch. H shrinks.
// CHECK-LABEL: func.func @interpolate_size_dynamic_batch
// CHECK:         %[[IN:.*]] = torch_c.to_builtin_tensor %arg0
// CHECK:         %[[H_IDX:.*]] = stablehlo.constant dense<[0, 2]> : tensor<2xi64>
// CHECK:         %[[H:.*]] = "stablehlo.dynamic_gather"(%[[IN]], %[[H_IDX]], %{{.*}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1, 3], collapsed_slice_dims = [2], start_index_map = [2], index_vector_dim = 1>, {{.*}}}> : (tensor<?x1x4x5xf32>, tensor<2xi64>, tensor<4xi64>) -> tensor<?x1x2x5xf32>
// CHECK:         %[[W_IDX:.*]] = stablehlo.constant dense<[0, 0, 1, 2, 2, 3, 4]> : tensor<7xi64>
// CHECK:         %[[W:.*]] = "stablehlo.dynamic_gather"(%[[H]], %[[W_IDX]], %{{.*}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1, 2], collapsed_slice_dims = [3], start_index_map = [3], index_vector_dim = 1>, {{.*}}}> : (tensor<?x1x2x5xf32>, tensor<7xi64>, tensor<4xi64>) -> tensor<?x1x2x7xf32>
// CHECK:         stablehlo.convert %[[W]]
func.func @interpolate_size_dynamic_batch(%arg0: !torch.vtensor<[?,1,4,5],f32>) -> !torch.vtensor<[?,1,2,7],f32> {
  %out_0 = torch.constant.int 2
  %out_1 = torch.constant.int 7
  %size = torch.prim.ListConstruct %out_0, %out_1 : (!torch.int, !torch.int) -> !torch.list<int>
  %scales = torch.constant.none
  %recompute = torch.constant.none
  %mode = torch.constant.str "nearest"
  %none = torch.constant.none
  %antialias = torch.constant.bool false
  %0 = torch.aten.__interpolate.size_list_scale_list %arg0, %size, %scales, %mode, %none, %recompute, %antialias : !torch.vtensor<[?,1,4,5],f32>, !torch.list<int>, !torch.none, !torch.str, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[?,1,2,7],f32>
  return %0 : !torch.vtensor<[?,1,2,7],f32>
}

// -----

// The scale factors set the steps.
// CHECK-LABEL: func.func @interpolate_scale
// CHECK:         %[[IN:.*]] = torch_c.to_builtin_tensor %arg0
// CHECK:         %[[W_IDX:.*]] = stablehlo.constant dense<[0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4]> : tensor<11xi64>
// CHECK:         %[[W:.*]] = "stablehlo.dynamic_gather"(%[[IN]], %[[W_IDX]], %{{.*}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1, 2], collapsed_slice_dims = [3], start_index_map = [3], index_vector_dim = 1>, {{.*}}}> : (tensor<1x1x3x5xf32>, tensor<11xi64>, tensor<4xi64>) -> tensor<1x1x3x11xf32>
// CHECK:         stablehlo.convert %[[W]]
func.func @interpolate_scale(%arg0: !torch.vtensor<[1,1,3,5],f32>) -> !torch.vtensor<[1,1,3,11],f32> {
  %size = torch.constant.none
  %scale_h = torch.constant.float 1.000000e+00
  %scale_w = torch.constant.float 2.300000e+00
  %scales = torch.prim.ListConstruct %scale_h, %scale_w : (!torch.float, !torch.float) -> !torch.list<float>
  %recompute = torch.constant.none
  %mode = torch.constant.str "nearest"
  %none = torch.constant.none
  %antialias = torch.constant.bool false
  %0 = torch.aten.__interpolate.size_list_scale_list %arg0, %size, %scales, %mode, %none, %recompute, %antialias : !torch.vtensor<[1,1,3,5],f32>, !torch.none, !torch.list<float>, !torch.str, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[1,1,3,11],f32>
  return %0 : !torch.vtensor<[1,1,3,11],f32>
}

// -----

// recompute_scale_factor takes the step from the sizes instead: column 9 reads 4, not 3.
// CHECK-LABEL: func.func @interpolate_recomputes_scale
// CHECK:         %[[IN:.*]] = torch_c.to_builtin_tensor %arg0
// CHECK:         %[[W_IDX:.*]] = stablehlo.constant dense<[0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]> : tensor<11xi64>
// CHECK:         %[[W:.*]] = "stablehlo.dynamic_gather"(%[[IN]], %[[W_IDX]], %{{.*}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1, 2], collapsed_slice_dims = [3], start_index_map = [3], index_vector_dim = 1>, {{.*}}}> : (tensor<1x1x3x5xf32>, tensor<11xi64>, tensor<4xi64>) -> tensor<1x1x3x11xf32>
// CHECK:         stablehlo.convert %[[W]]
func.func @interpolate_recomputes_scale(%arg0: !torch.vtensor<[1,1,3,5],f32>) -> !torch.vtensor<[1,1,3,11],f32> {
  %size = torch.constant.none
  %scale_h = torch.constant.float 1.000000e+00
  %scale_w = torch.constant.float 2.300000e+00
  %scales = torch.prim.ListConstruct %scale_h, %scale_w : (!torch.float, !torch.float) -> !torch.list<float>
  %recompute = torch.constant.bool true
  %mode = torch.constant.str "nearest"
  %none = torch.constant.none
  %antialias = torch.constant.bool false
  %0 = torch.aten.__interpolate.size_list_scale_list %arg0, %size, %scales, %mode, %none, %recompute, %antialias : !torch.vtensor<[1,1,3,5],f32>, !torch.none, !torch.list<float>, !torch.str, !torch.none, !torch.bool, !torch.bool -> !torch.vtensor<[1,1,3,11],f32>
  return %0 : !torch.vtensor<[1,1,3,11],f32>
}

// -----

// recompute_scale_factor=False keeps the step from the scale factor: column 9 reads 3.
// CHECK-LABEL: func.func @interpolate_keeps_scale
// CHECK:         %[[IN:.*]] = torch_c.to_builtin_tensor %arg0
// CHECK:         %[[W_IDX:.*]] = stablehlo.constant dense<[0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4]> : tensor<11xi64>
// CHECK:         %[[W:.*]] = "stablehlo.dynamic_gather"(%[[IN]], %[[W_IDX]], %{{.*}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 1, 2], collapsed_slice_dims = [3], start_index_map = [3], index_vector_dim = 1>, {{.*}}}> : (tensor<1x1x3x5xf32>, tensor<11xi64>, tensor<4xi64>) -> tensor<1x1x3x11xf32>
// CHECK:         stablehlo.convert %[[W]]
func.func @interpolate_keeps_scale(%arg0: !torch.vtensor<[1,1,3,5],f32>) -> !torch.vtensor<[1,1,3,11],f32> {
  %size = torch.constant.none
  %scale_h = torch.constant.float 1.000000e+00
  %scale_w = torch.constant.float 2.300000e+00
  %scales = torch.prim.ListConstruct %scale_h, %scale_w : (!torch.float, !torch.float) -> !torch.list<float>
  %recompute = torch.constant.bool false
  %mode = torch.constant.str "nearest"
  %none = torch.constant.none
  %antialias = torch.constant.bool false
  %0 = torch.aten.__interpolate.size_list_scale_list %arg0, %size, %scales, %mode, %none, %recompute, %antialias : !torch.vtensor<[1,1,3,5],f32>, !torch.none, !torch.list<float>, !torch.str, !torch.none, !torch.bool, !torch.bool -> !torch.vtensor<[1,1,3,11],f32>
  return %0 : !torch.vtensor<[1,1,3,11],f32>
}

// -----

// The indices are constants, so the spatial sizes must be static.
func.func @dynamic_input_height(%arg0: !torch.vtensor<[1,1,?,2],f32>) -> !torch.vtensor<[1,1,4,4],f32> {
  %out_h = torch.constant.int 4
  %out_w = torch.constant.int 4
  %size = torch.prim.ListConstruct %out_h, %out_w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.none
  %scale_w = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.aten.upsample_nearest2d'}}
  %0 = torch.aten.upsample_nearest2d %arg0, %size, %scale_h, %scale_w : !torch.vtensor<[1,1,?,2],f32>, !torch.list<int>, !torch.none, !torch.none -> !torch.vtensor<[1,1,4,4],f32>
  return %0 : !torch.vtensor<[1,1,4,4],f32>
}

// -----

// The output size gives the number of indices, so it must be static.
func.func @dynamic_output_height(%arg0: !torch.vtensor<[1,1,3,2],f32>, %out_h: !torch.int) -> !torch.vtensor<[1,1,?,4],f32> {
  %out_w = torch.constant.int 4
  %size = torch.prim.ListConstruct %out_h, %out_w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.none
  %scale_w = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.aten.upsample_nearest2d'}}
  %0 = torch.aten.upsample_nearest2d %arg0, %size, %scale_h, %scale_w : !torch.vtensor<[1,1,3,2],f32>, !torch.list<int>, !torch.none, !torch.none -> !torch.vtensor<[1,1,?,4],f32>
  return %0 : !torch.vtensor<[1,1,?,4],f32>
}

// -----

// The step is computed at compile time, so a scale must be constant.
func.func @runtime_scale_h(%arg0: !torch.vtensor<[1,1,2,2],f32>, %scale_h: !torch.float) -> !torch.vtensor<[1,1,2,5],f32> {
  %out_h = torch.constant.int 2
  %out_w = torch.constant.int 5
  %size = torch.prim.ListConstruct %out_h, %out_w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_w = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.aten.upsample_nearest2d'}}
  %0 = torch.aten.upsample_nearest2d %arg0, %size, %scale_h, %scale_w : !torch.vtensor<[1,1,2,2],f32>, !torch.list<int>, !torch.float, !torch.none -> !torch.vtensor<[1,1,2,5],f32>
  return %0 : !torch.vtensor<[1,1,2,5],f32>
}

// -----

// The step is computed at compile time, so a scale must be constant.
func.func @runtime_scale_w(%arg0: !torch.vtensor<[1,1,2,2],f32>, %scale_w: !torch.float) -> !torch.vtensor<[1,1,2,5],f32> {
  %out_h = torch.constant.int 2
  %out_w = torch.constant.int 5
  %size = torch.prim.ListConstruct %out_h, %out_w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.aten.upsample_nearest2d'}}
  %0 = torch.aten.upsample_nearest2d %arg0, %size, %scale_h, %scale_w : !torch.vtensor<[1,1,2,2],f32>, !torch.list<int>, !torch.none, !torch.float -> !torch.vtensor<[1,1,2,5],f32>
  return %0 : !torch.vtensor<[1,1,2,5],f32>
}

// -----

// Only mode=nearest is lowered.
func.func @bilinear(%arg0: !torch.vtensor<[1,1,4,5],f32>) -> !torch.vtensor<[1,1,2,7],f32> {
  %out_0 = torch.constant.int 2
  %out_1 = torch.constant.int 7
  %size = torch.prim.ListConstruct %out_0, %out_1 : (!torch.int, !torch.int) -> !torch.list<int>
  %scales = torch.constant.none
  %recompute = torch.constant.none
  %mode = torch.constant.str "bilinear"
  %none = torch.constant.none
  %antialias = torch.constant.bool false
  // expected-error @+1 {{failed to legalize operation 'torch.aten.__interpolate.size_list_scale_list'}}
  %0 = torch.aten.__interpolate.size_list_scale_list %arg0, %size, %scales, %mode, %none, %recompute, %antialias : !torch.vtensor<[1,1,4,5],f32>, !torch.list<int>, !torch.none, !torch.str, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[1,1,2,7],f32>
  return %0 : !torch.vtensor<[1,1,2,7],f32>
}

// -----

// The mode must be known at compile time.
func.func @runtime_mode(%arg0: !torch.vtensor<[1,1,4,5],f32>, %mode: !torch.str) -> !torch.vtensor<[1,1,2,7],f32> {
  %out_0 = torch.constant.int 2
  %out_1 = torch.constant.int 7
  %size = torch.prim.ListConstruct %out_0, %out_1 : (!torch.int, !torch.int) -> !torch.list<int>
  %scales = torch.constant.none
  %recompute = torch.constant.none
  %none = torch.constant.none
  %antialias = torch.constant.bool false
  // expected-error @+1 {{failed to legalize operation 'torch.aten.__interpolate.size_list_scale_list'}}
  %0 = torch.aten.__interpolate.size_list_scale_list %arg0, %size, %scales, %mode, %none, %recompute, %antialias : !torch.vtensor<[1,1,4,5],f32>, !torch.list<int>, !torch.none, !torch.str, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[1,1,2,7],f32>
  return %0 : !torch.vtensor<[1,1,2,7],f32>
}

// -----

// A 4-D input needs a scale factor for each of H and W.
func.func @scale_count(%arg0: !torch.vtensor<[1,1,5,5],f32>) -> !torch.vtensor<[1,1,11,11],f32> {
  %size = torch.constant.none
  %scale_0 = torch.constant.float 2.300000e+00
  %scales = torch.prim.ListConstruct %scale_0 : (!torch.float) -> !torch.list<float>
  %recompute = torch.constant.none
  %mode = torch.constant.str "nearest"
  %none = torch.constant.none
  %antialias = torch.constant.bool false
  // expected-error @+1 {{failed to legalize operation 'torch.aten.__interpolate.size_list_scale_list'}}
  %0 = torch.aten.__interpolate.size_list_scale_list %arg0, %size, %scales, %mode, %none, %recompute, %antialias : !torch.vtensor<[1,1,5,5],f32>, !torch.none, !torch.list<float>, !torch.str, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[1,1,11,11],f32>
  return %0 : !torch.vtensor<[1,1,11,11],f32>
}

// -----

// PyTorch picks the source indices of a 1-D input by another rule: this one reads [0, 0, 0, 1], not [0, 0, 1, 1].
func.func @interpolate_1d(%arg0: !torch.vtensor<[1,1,2],f32>) -> !torch.vtensor<[1,1,4],f32> {
  %size = torch.constant.none
  %scale_h = torch.constant.float 2.300000e+00
  %scale_w = torch.constant.float 2.300000e+00
  %scales = torch.prim.ListConstruct %scale_h, %scale_w : (!torch.float, !torch.float) -> !torch.list<float>
  %recompute = torch.constant.none
  %mode = torch.constant.str "nearest"
  %none = torch.constant.none
  %antialias = torch.constant.bool false
  // expected-error @+1 {{failed to legalize operation 'torch.aten.__interpolate.size_list_scale_list'}}
  %0 = torch.aten.__interpolate.size_list_scale_list %arg0, %size, %scales, %mode, %none, %recompute, %antialias : !torch.vtensor<[1,1,2],f32>, !torch.none, !torch.list<float>, !torch.str, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[1,1,4],f32>
  return %0 : !torch.vtensor<[1,1,4],f32>
}

// -----

// The scale factors must be constant.
func.func @runtime_scale_factor(%arg0: !torch.vtensor<[1,1,3,5],f32>, %scale_0: !torch.float) -> !torch.vtensor<[1,1,3,11],f32> {
  %size = torch.constant.none
  %scales = torch.prim.ListConstruct %scale_0, %scale_0 : (!torch.float, !torch.float) -> !torch.list<float>
  %recompute = torch.constant.none
  %mode = torch.constant.str "nearest"
  %none = torch.constant.none
  %antialias = torch.constant.bool false
  // expected-error @+1 {{failed to legalize operation 'torch.aten.__interpolate.size_list_scale_list'}}
  %0 = torch.aten.__interpolate.size_list_scale_list %arg0, %size, %scales, %mode, %none, %recompute, %antialias : !torch.vtensor<[1,1,3,5],f32>, !torch.none, !torch.list<float>, !torch.str, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[1,1,3,11],f32>
  return %0 : !torch.vtensor<[1,1,3,11],f32>
}

// -----

// Whether the sizes or the scale factors give the step must be known at compile time.
func.func @runtime_recompute(%arg0: !torch.vtensor<[1,1,3,5],f32>, %recompute: !torch.bool) -> !torch.vtensor<[1,1,3,11],f32> {
  %size = torch.constant.none
  %scale_0 = torch.constant.float 2.300000e+00
  %scales = torch.prim.ListConstruct %scale_0, %scale_0 : (!torch.float, !torch.float) -> !torch.list<float>
  %mode = torch.constant.str "nearest"
  %none = torch.constant.none
  %antialias = torch.constant.bool false
  // expected-error @+1 {{failed to legalize operation 'torch.aten.__interpolate.size_list_scale_list'}}
  %0 = torch.aten.__interpolate.size_list_scale_list %arg0, %size, %scales, %mode, %none, %recompute, %antialias : !torch.vtensor<[1,1,3,5],f32>, !torch.none, !torch.list<float>, !torch.str, !torch.none, !torch.bool, !torch.bool -> !torch.vtensor<[1,1,3,11],f32>
  return %0 : !torch.vtensor<[1,1,3,11],f32>
}

// -----

// The input must be ranked.
func.func @unranked_input(%arg0: !torch.vtensor<*,f32>) -> !torch.vtensor<[1,1,4,4],f32> {
  %out_h = torch.constant.int 4
  %out_w = torch.constant.int 4
  %size = torch.prim.ListConstruct %out_h, %out_w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.none
  %scale_w = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.aten.upsample_nearest2d'}}
  %0 = torch.aten.upsample_nearest2d %arg0, %size, %scale_h, %scale_w : !torch.vtensor<*,f32>, !torch.list<int>, !torch.none, !torch.none -> !torch.vtensor<[1,1,4,4],f32>
  return %0 : !torch.vtensor<[1,1,4,4],f32>
}

// -----

// The output must be ranked.
func.func @unranked_output(%arg0: !torch.vtensor<[1,1,2,2],f32>) -> !torch.vtensor<*,f32> {
  %out_h = torch.constant.int 4
  %out_w = torch.constant.int 4
  %size = torch.prim.ListConstruct %out_h, %out_w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.none
  %scale_w = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.aten.upsample_nearest2d'}}
  %0 = torch.aten.upsample_nearest2d %arg0, %size, %scale_h, %scale_w : !torch.vtensor<[1,1,2,2],f32>, !torch.list<int>, !torch.none, !torch.none -> !torch.vtensor<*,f32>
  return %0 : !torch.vtensor<*,f32>
}
