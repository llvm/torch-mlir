// RUN: torch-mlir-opt <%s -convert-torch-to-linalg -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func @forward_max_pool1d
func.func @forward_max_pool1d(%arg0: !torch.vtensor<[?,?,?],f32>) -> !torch.vtensor<[?,?,?],f32> {
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %int4 = torch.constant.int 4
  %false = torch.constant.bool false
  // CHECK: %[[NEUTRAL:.*]] = arith.constant 0xFF800000 : f32
  // CHECK-NOT: arith.constant -3.40282347E+38 : f32
  // CHECK: %[[PADDED:.*]] = tensor.pad %{{.*}} low[0, 0, 3] high[0, 0, 3]
  // CHECK: %[[OUT:.*]] = linalg.fill ins(%[[NEUTRAL]] : f32) outs(%{{.*}} : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
  // CHECK: %[[INIT:.*]] = tensor.empty() : tensor<1xf32>
  // CHECK: linalg.pooling_ncw_max {dilations = dense<4> : vector<1xi64>, strides = dense<2> : vector<1xi64>} ins(%[[PADDED]], %[[INIT]] : tensor<?x?x?xf32>, tensor<1xf32>) outs(%[[OUT]] : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
  %kernel_size = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int2 : (!torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int3 : (!torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int4 : (!torch.int) -> !torch.list<int>
  %4 = torch.aten.max_pool1d %arg0, %kernel_size, %stride, %padding, %dilation, %false : !torch.vtensor<[?,?,?],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[?,?,?],f32>
  return %4 : !torch.vtensor<[?,?,?],f32>
}

// -----

// CHECK-LABEL: func @forward_max_pool2d
func.func @forward_max_pool2d(%arg0: !torch.vtensor<[?,?,?,?],f32>) -> !torch.vtensor<[?,?,?,?],f32> {
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %int4 = torch.constant.int 4
  %int5 = torch.constant.int 5
  %int6 = torch.constant.int 6
  %int7 = torch.constant.int 7
  %int8 = torch.constant.int 8
  %false = torch.constant.bool false
  // CHECK: %[[NEUTRAL:.*]] = arith.constant 0xFF800000 : f32
  // CHECK: %[[PADDED:.*]] = tensor.pad %{{.*}} low[0, 0, 5, 6] high[0, 0, 5, 6]
  // CHECK: %[[OUT:.*]] = linalg.fill ins(%[[NEUTRAL]] : f32) outs(%{{.*}} : tensor<?x?x?x?xf32>) -> tensor<?x?x?x?xf32>
  // CHECK: %[[INIT:.*]] = tensor.empty() : tensor<1x2xf32>
  // CHECK: linalg.pooling_nchw_max {dilations = dense<[7, 8]> : vector<2xi64>, strides = dense<[3, 4]> : vector<2xi64>} ins(%[[PADDED]], %[[INIT]] : tensor<?x?x?x?xf32>, tensor<1x2xf32>) outs(%[[OUT]] : tensor<?x?x?x?xf32>) -> tensor<?x?x?x?xf32>
  %kernel_size = torch.prim.ListConstruct %int1, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int3, %int4 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int5, %int6 : (!torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int7, %int8 : (!torch.int, !torch.int) -> !torch.list<int>
  %4 = torch.aten.max_pool2d %arg0, %kernel_size, %stride, %padding, %dilation, %false : !torch.vtensor<[?,?,?,?],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[?,?,?,?],f32>
  return %4 : !torch.vtensor<[?,?,?,?],f32>
}

// -----

// CHECK: #map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2 floordiv 2, d3 floordiv 2)>
// CHECK: #map1 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
// CHECK-LABEL: func @forward_max_unpool2d
func.func @forward_max_unpool2d(%arg0: !torch.vtensor<[2,2,2,4],f32>, %arg1: !torch.vtensor<[2,2,2,4],si64>) -> !torch.vtensor<[2,2,4,8],f32> {
  %int8 = torch.constant.int 8
  %int4 = torch.constant.int 4
  %0 = torch.prim.ListConstruct %int4, %int8 : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: = linalg.generic
  // CHECK-SAME: indexing_maps = [#map, #map, #map1]
  // CHECK-SAME: iterator_types = ["parallel", "parallel", "parallel", "parallel"]
  // CHECK: ins(
  // CHECK: outs(
  // CHECK: ^bb0(
  // CHECK:   %[[CST:.*]] = arith.constant 0.000000e+00 : f32
  // CHECK:   %[[CAST:.*]] = arith.index_cast %{{.*}} : i64 to index
  // CHECK:   %[[IDX2:.*]] = linalg.index 2 : index
  // CHECK:   %[[IDX3:.*]] = linalg.index 3 : index
  // CHECK:   %[[C8_2:.*]] = arith.constant 8 : index
  // CHECK:   %[[MUL:.*]] = arith.muli %[[IDX2]], %[[C8_2]] : index
  // CHECK:   %[[ADD:.*]] = arith.addi %[[MUL]], %[[IDX3]] : index
  // CHECK:   %[[CMP:.*]] = arith.cmpi eq, %[[CAST]], %[[ADD]] : index
  // CHECK:   %[[SEL:.*]] = arith.select %[[CMP]], %{{.*}}, %[[CST]] : f32
  // CHECK:   linalg.yield %[[SEL]] : f32
  %1 = torch.aten.max_unpool2d %arg0, %arg1, %0 : !torch.vtensor<[2,2,2,4],f32>, !torch.vtensor<[2,2,2,4],si64>, !torch.list<int> -> !torch.vtensor<[2,2,4,8],f32>
  return %1 : !torch.vtensor<[2,2,4,8],f32>
}

// -----

// CHECK: #map = affine_map<(d0, d1, d2, d3, d4, d5, d6, d7) -> (d0, d1, d2 * 2 + d5 * 3, d3 * 2 + d6 * 3, d4 * 2 + d7 * 3)>
// CHECK: #map1 = affine_map<(d0, d1, d2, d3, d4, d5, d6, d7) -> (d5, d6, d7)>
// CHECK: #map2 = affine_map<(d0, d1, d2, d3, d4, d5, d6, d7) -> (d0, d1, d2, d3, d4)>
// CHECK-LABEL: func @forward_max_pool3d
func.func @forward_max_pool3d(%arg0: !torch.vtensor<[?,?,?,?,?],f32>) -> !torch.vtensor<[?,?,?,?,?],f32> {
  %kernel_size1 = torch.constant.int 8
  %kernel_size2 = torch.constant.int 8
  %kernel_size3 = torch.constant.int 8

  %stride1 = torch.constant.int 2
  %stride2 = torch.constant.int 2
  %stride3 = torch.constant.int 2

  %padding1 = torch.constant.int 4
  %padding2 = torch.constant.int 4
  %padding3 = torch.constant.int 4

  %dilation1 = torch.constant.int 3
  %dilation2 = torch.constant.int 3
  %dilation3 = torch.constant.int 3

  %false = torch.constant.bool false
  %kernel_size = torch.prim.ListConstruct %kernel_size1, %kernel_size2, %kernel_size3 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %stride1, %stride2, %stride3 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %padding1, %padding2, %padding3 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %dilation1, %dilation2, %dilation3 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>

  %4 = torch.aten.max_pool3d %arg0, %kernel_size, %stride, %padding, %dilation, %false : !torch.vtensor<[?,?,?,?,?],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[?,?,?,?,?],f32>

  // CHECK: %[[NEUTRAL:.*]] = arith.constant 0xFF800000 : f32
  // CHECK: %[[PADDED_INPUT_TENSOR:.*]] = tensor.pad %{{.*}} low[0, 0, 4, 4, 4] high[0, 0, 4, 4, 4] {
  // CHECK-NEXT: ^bb0(%{{.*}}: index, %{{.*}}: index, %{{.*}}: index, %{{.*}}: index, %{{.*}}: index):
  // CHECK-NEXT:  tensor.yield %[[MIN_VALUE:.*]] : f32
  // CHECK: } : tensor<?x?x?x?x?xf32> to tensor<?x?x?x?x?xf32>

  // CHECK: %[[OUTPUT_TENSOR:.*]] = linalg.fill ins(%[[MIN_VALUE:.*]] : f32) outs(%{{.*}} : tensor<?x?x?x?x?xf32>) -> tensor<?x?x?x?x?xf32>
  // CHECK: %[[MAX_3D_POOL:.*]] = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%[[PADDED_INPUT_TENSOR:.*]], %{{.*}} : tensor<?x?x?x?x?xf32>, tensor<8x8x8xf32>) outs(%[[OUTPUT_TENSOR:.*]] : tensor<?x?x?x?x?xf32>) {
  // CHECK-NEXT:  ^bb0(%[[CURRENT_VALUE:.*]]: f32, %[[KERNEL:.*]]: f32, %[[ACC_OUT:.*]]: f32):
  // CHECK-NEXT:    %[[MAXF:.*]] = arith.maximumf %[[CURRENT_VALUE:.*]], %[[ACC_OUT:.*]] : f32
  // CHECK-NEXT:    linalg.yield %[[MAXF:.*]] : f32
  // CHECK:  } -> tensor<?x?x?x?x?xf32>
  return %4 : !torch.vtensor<[?,?,?,?,?],f32>
}

// -----

// Every window already fits in the unpadded input, so ceil_mode adds nothing.
// CHECK-LABEL: func @forward_max_pool3d_ceil_mode_unit_kernel
func.func @forward_max_pool3d_ceil_mode_unit_kernel(%arg0: !torch.vtensor<[1,3,64,33,56],f32>) -> !torch.vtensor<[1,3,58,29,56],f32> {
  %int7 = torch.constant.int 7
  %int5 = torch.constant.int 5
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %ceil_mode = torch.constant.bool true
  %kernel_size = torch.prim.ListConstruct %int7, %int5, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int1, %int1, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0, %int0 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[IN:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[1,3,64,33,56],f32> -> tensor<1x3x64x33x56xf32>
  // CHECK: %[[NEUTRAL:.*]] = arith.constant 0xFF800000 : f32
  // CHECK: %[[PADDED:.*]] = tensor.pad %[[IN]] low[0, 0, 0, 0, 0] high[0, 0, 0, 0, 0]
  // CHECK:   tensor.yield %[[NEUTRAL]] : f32
  // CHECK: } : tensor<1x3x64x33x56xf32> to tensor<1x3x64x33x56xf32>
  // CHECK: %[[OUT:.*]] = linalg.fill ins(%[[NEUTRAL]] : f32) outs(%{{.*}} : tensor<1x3x58x29x56xf32>) -> tensor<1x3x58x29x56xf32>
  // CHECK: %[[KERNEL:.*]] = tensor.empty() : tensor<7x5x1xf32>
  // CHECK: linalg.generic
  // CHECK-SAME: ins(%[[PADDED]], %[[KERNEL]] : tensor<1x3x64x33x56xf32>, tensor<7x5x1xf32>)
  // CHECK-SAME: outs(%[[OUT]] : tensor<1x3x58x29x56xf32>)
  %4 = torch.aten.max_pool3d %arg0, %kernel_size, %stride, %padding, %dilation, %ceil_mode : !torch.vtensor<[1,3,64,33,56],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,58,29,56],f32>
  return %4 : !torch.vtensor<[1,3,58,29,56],f32>
}

// -----

// With kernel 3 and stride 2, the last window starts at index 4 and reads
// through 6, the last element of the input, so ceil_mode adds nothing.
// CHECK-LABEL: func @forward_max_pool2d_ceil_mode_strided_exact_fit
func.func @forward_max_pool2d_ceil_mode_strided_exact_fit(%arg0: !torch.vtensor<[1,3,7,7],f32>) -> !torch.vtensor<[1,3,3,3],f32> {
  %int3 = torch.constant.int 3
  %int2 = torch.constant.int 2
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %ceil_mode = torch.constant.bool true
  %kernel_size = torch.prim.ListConstruct %int3, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[IN:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[1,3,7,7],f32> -> tensor<1x3x7x7xf32>
  // CHECK: %[[NEUTRAL:.*]] = arith.constant 0xFF800000 : f32
  // CHECK: %[[PADDED:.*]] = tensor.pad %[[IN]] low[0, 0, 0, 0] high[0, 0, 0, 0]
  // CHECK:   tensor.yield %[[NEUTRAL]] : f32
  // CHECK: } : tensor<1x3x7x7xf32> to tensor<1x3x7x7xf32>
  // CHECK: %[[OUT:.*]] = linalg.fill ins(%[[NEUTRAL]] : f32) outs(%{{.*}} : tensor<1x3x3x3xf32>) -> tensor<1x3x3x3xf32>
  // CHECK: %[[KERNEL:.*]] = tensor.empty() : tensor<3x3xf32>
  // CHECK: linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
  // CHECK-SAME: ins(%[[PADDED]], %[[KERNEL]] : tensor<1x3x7x7xf32>, tensor<3x3xf32>)
  // CHECK-SAME: outs(%[[OUT]] : tensor<1x3x3x3xf32>)
  %4 = torch.aten.max_pool2d %arg0, %kernel_size, %stride, %padding, %dilation, %ceil_mode : !torch.vtensor<[1,3,7,7],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,3,3],f32>
  return %4 : !torch.vtensor<[1,3,3,3],f32>
}

// -----

// The trailing window on the 10-wide dim starts at index 9 and reads through 11,
// so high padding is the deficit of 2.
// CHECK-LABEL: func @forward_max_pool3d_ceil_mode_partial_window
func.func @forward_max_pool3d_ceil_mode_partial_window(%arg0: !torch.vtensor<[1,3,10,10,10],f32>) -> !torch.vtensor<[1,3,4,4,4],f32> {
  %int3 = torch.constant.int 3
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %ceil_mode = torch.constant.bool true
  %kernel_size = torch.prim.ListConstruct %int3, %int3, %int3 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int3, %int3, %int3 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0, %int0 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[IN:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[1,3,10,10,10],f32> -> tensor<1x3x10x10x10xf32>
  // CHECK: %[[NEUTRAL:.*]] = arith.constant 0xFF800000 : f32
  // CHECK: %[[PADDED:.*]] = tensor.pad %[[IN]] low[0, 0, 0, 0, 0] high[0, 0, 2, 2, 2]
  // CHECK:   tensor.yield %[[NEUTRAL]] : f32
  // CHECK: } : tensor<1x3x10x10x10xf32> to tensor<1x3x12x12x12xf32>
  // CHECK: %[[OUT:.*]] = linalg.fill ins(%[[NEUTRAL]] : f32) outs(%{{.*}} : tensor<1x3x4x4x4xf32>) -> tensor<1x3x4x4x4xf32>
  // CHECK: %[[KERNEL:.*]] = tensor.empty() : tensor<3x3x3xf32>
  // CHECK: linalg.generic
  // CHECK-SAME: ins(%[[PADDED]], %[[KERNEL]] : tensor<1x3x12x12x12xf32>, tensor<3x3x3xf32>)
  // CHECK-SAME: outs(%[[OUT]] : tensor<1x3x4x4x4xf32>)
  %4 = torch.aten.max_pool3d %arg0, %kernel_size, %stride, %padding, %dilation, %ceil_mode : !torch.vtensor<[1,3,10,10,10],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,4,4,4],f32>
  return %4 : !torch.vtensor<[1,3,4,4,4],f32>
}

// -----

// Same overrun through the with_indices op, which shares the pooling helper.
// CHECK-LABEL: func @forward_max_pool3d_with_indices_ceil_mode_partial_window
func.func @forward_max_pool3d_with_indices_ceil_mode_partial_window(%arg0: !torch.vtensor<[1,3,10,10,10],f32>) -> (!torch.vtensor<[1,3,4,4,4],f32>, !torch.vtensor<[1,3,4,4,4],si64>) {
  %int3 = torch.constant.int 3
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %ceil_mode = torch.constant.bool true
  %kernel_size = torch.prim.ListConstruct %int3, %int3, %int3 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int3, %int3, %int3 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0, %int0 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[IN:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[1,3,10,10,10],f32> -> tensor<1x3x10x10x10xf32>
  // CHECK: %[[NEUTRAL:.*]] = arith.constant 0xFF800000 : f32
  // CHECK: %[[PADDED:.*]] = tensor.pad %[[IN]] low[0, 0, 0, 0, 0] high[0, 0, 2, 2, 2]
  // CHECK:   tensor.yield %[[NEUTRAL]] : f32
  // CHECK: } : tensor<1x3x10x10x10xf32> to tensor<1x3x12x12x12xf32>
  // CHECK: %[[OUT:.*]] = linalg.fill ins(%[[NEUTRAL]] : f32) outs(%{{.*}} : tensor<1x3x4x4x4xf32>) -> tensor<1x3x4x4x4xf32>
  // CHECK: %[[KERNEL:.*]] = tensor.empty() : tensor<3x3x3xf32>
  // CHECK: linalg.generic
  // CHECK-SAME: ins(%[[PADDED]], %[[KERNEL]] : tensor<1x3x12x12x12xf32>, tensor<3x3x3xf32>)
  // CHECK-SAME: outs(%[[OUT]] : tensor<1x3x4x4x4xf32>)
  %4, %5 = torch.aten.max_pool3d_with_indices %arg0, %kernel_size, %stride, %padding, %dilation, %ceil_mode : !torch.vtensor<[1,3,10,10,10],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,4,4,4],f32>, !torch.vtensor<[1,3,4,4,4],si64>
  return %4, %5 : !torch.vtensor<[1,3,4,4,4],f32>, !torch.vtensor<[1,3,4,4,4],si64>
}

// -----

// A dynamic spatial dim has no static deficit, so a stride above 1 falls back to
// one stride of padding.
// CHECK-LABEL: func @forward_max_pool3d_ceil_mode_dynamic_dim
func.func @forward_max_pool3d_ceil_mode_dynamic_dim(%arg0: !torch.vtensor<[1,3,?,10,10],f32>) -> !torch.vtensor<[1,3,?,4,4],f32> {
  %int3 = torch.constant.int 3
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %ceil_mode = torch.constant.bool true
  %kernel_size = torch.prim.ListConstruct %int3, %int3, %int3 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int3, %int3, %int3 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0, %int0 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[IN:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[1,3,?,10,10],f32> -> tensor<1x3x?x10x10xf32>
  // CHECK: %[[NEUTRAL:.*]] = arith.constant 0xFF800000 : f32
  // CHECK: %[[PADDED:.*]] = tensor.pad %[[IN]] low[0, 0, 0, 0, 0] high[0, 0, 3, 2, 2]
  // CHECK:   tensor.yield %[[NEUTRAL]] : f32
  // CHECK: } : tensor<1x3x?x10x10xf32> to tensor<1x3x?x12x12xf32>
  // CHECK: %[[OUT:.*]] = linalg.fill ins(%[[NEUTRAL]] : f32) outs(%{{.*}} : tensor<1x3x?x4x4xf32>) -> tensor<1x3x?x4x4xf32>
  // CHECK: %[[KERNEL:.*]] = tensor.empty() : tensor<3x3x3xf32>
  // CHECK: linalg.generic
  // CHECK-SAME: ins(%[[PADDED]], %[[KERNEL]] : tensor<1x3x?x12x12xf32>, tensor<3x3x3xf32>)
  // CHECK-SAME: outs(%[[OUT]] : tensor<1x3x?x4x4xf32>)
  %4 = torch.aten.max_pool3d %arg0, %kernel_size, %stride, %padding, %dilation, %ceil_mode : !torch.vtensor<[1,3,?,10,10],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,?,4,4],f32>
  return %4 : !torch.vtensor<[1,3,?,4,4],f32>
}

// -----

// A unit stride has zero deficit at any extent, so no padding is needed.
// CHECK-LABEL: func @forward_max_pool3d_ceil_mode_dynamic_dim_unit_stride
func.func @forward_max_pool3d_ceil_mode_dynamic_dim_unit_stride(%arg0: !torch.vtensor<[1,3,?,10,10],f32>) -> !torch.vtensor<[1,3,?,4,4],f32> {
  %int3 = torch.constant.int 3
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %ceil_mode = torch.constant.bool true
  %kernel_size = torch.prim.ListConstruct %int1, %int3, %int3 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int1, %int3, %int3 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0, %int0 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[IN:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[1,3,?,10,10],f32> -> tensor<1x3x?x10x10xf32>
  // CHECK: %[[NEUTRAL:.*]] = arith.constant 0xFF800000 : f32
  // CHECK: %[[PADDED:.*]] = tensor.pad %[[IN]] low[0, 0, 0, 0, 0] high[0, 0, 0, 2, 2]
  // CHECK:   tensor.yield %[[NEUTRAL]] : f32
  // CHECK: } : tensor<1x3x?x10x10xf32> to tensor<1x3x?x12x12xf32>
  // CHECK: %[[OUT:.*]] = linalg.fill ins(%[[NEUTRAL]] : f32) outs(%{{.*}} : tensor<1x3x?x4x4xf32>) -> tensor<1x3x?x4x4xf32>
  // CHECK: %[[KERNEL:.*]] = tensor.empty() : tensor<1x3x3xf32>
  // CHECK: linalg.generic
  // CHECK-SAME: ins(%[[PADDED]], %[[KERNEL]] : tensor<1x3x?x12x12xf32>, tensor<1x3x3xf32>)
  // CHECK-SAME: outs(%[[OUT]] : tensor<1x3x?x4x4xf32>)
  %4 = torch.aten.max_pool3d %arg0, %kernel_size, %stride, %padding, %dilation, %ceil_mode : !torch.vtensor<[1,3,?,10,10],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,?,4,4],f32>
  return %4 : !torch.vtensor<[1,3,?,4,4],f32>
}

// -----

// Explicit padding counts toward what the last window reads. The last window
// starts at index 6 and reads through 9, one element past the padded extent,
// so high padding is the requested 1 plus a deficit of 1.
// CHECK-LABEL: func @forward_max_pool2d_ceil_mode_explicit_padding
func.func @forward_max_pool2d_ceil_mode_explicit_padding(%arg0: !torch.vtensor<[1,3,7,7],f32>) -> !torch.vtensor<[1,3,3,3],f32> {
  %int4 = torch.constant.int 4
  %int3 = torch.constant.int 3
  %int1 = torch.constant.int 1
  %ceil_mode = torch.constant.bool true
  %kernel_size = torch.prim.ListConstruct %int4, %int4 : (!torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int3, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[IN:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[1,3,7,7],f32> -> tensor<1x3x7x7xf32>
  // CHECK: %[[NEUTRAL:.*]] = arith.constant 0xFF800000 : f32
  // CHECK: %[[PADDED:.*]] = tensor.pad %[[IN]] low[0, 0, 1, 1] high[0, 0, 2, 2]
  // CHECK:   tensor.yield %[[NEUTRAL]] : f32
  // CHECK: } : tensor<1x3x7x7xf32> to tensor<1x3x10x10xf32>
  // CHECK: %[[OUT:.*]] = linalg.fill ins(%[[NEUTRAL]] : f32) outs(%{{.*}} : tensor<1x3x3x3xf32>) -> tensor<1x3x3x3xf32>
  // CHECK: %[[KERNEL:.*]] = tensor.empty() : tensor<4x4xf32>
  // CHECK: linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<3> : vector<2xi64>}
  // CHECK-SAME: ins(%[[PADDED]], %[[KERNEL]] : tensor<1x3x10x10xf32>, tensor<4x4xf32>)
  // CHECK-SAME: outs(%[[OUT]] : tensor<1x3x3x3xf32>)
  %4 = torch.aten.max_pool2d %arg0, %kernel_size, %stride, %padding, %dilation, %ceil_mode : !torch.vtensor<[1,3,7,7],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,3,3],f32>
  return %4 : !torch.vtensor<[1,3,3,3],f32>
}

// -----

// Ceil division asks for a window starting at index 8 (kernel 3, stride 4).
// That start is at or past the input extent plus low padding (7 + 1), so the
// window is dropped and high padding stays at the requested 1.
// CHECK-LABEL: func @forward_max_pool2d_ceil_mode_dropped_window_with_padding
func.func @forward_max_pool2d_ceil_mode_dropped_window_with_padding(%arg0: !torch.vtensor<[1,3,7,7],f32>) -> !torch.vtensor<[1,3,2,2],f32> {
  %int4 = torch.constant.int 4
  %int3 = torch.constant.int 3
  %int1 = torch.constant.int 1
  %ceil_mode = torch.constant.bool true
  %kernel_size = torch.prim.ListConstruct %int3, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int4, %int4 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[IN:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[1,3,7,7],f32> -> tensor<1x3x7x7xf32>
  // CHECK: %[[NEUTRAL:.*]] = arith.constant 0xFF800000 : f32
  // CHECK: %[[PADDED:.*]] = tensor.pad %[[IN]] low[0, 0, 1, 1] high[0, 0, 1, 1]
  // CHECK:   tensor.yield %[[NEUTRAL]] : f32
  // CHECK: } : tensor<1x3x7x7xf32> to tensor<1x3x9x9xf32>
  // CHECK: %[[OUT:.*]] = linalg.fill ins(%[[NEUTRAL]] : f32) outs(%{{.*}} : tensor<1x3x2x2xf32>) -> tensor<1x3x2x2xf32>
  // CHECK: %[[KERNEL:.*]] = tensor.empty() : tensor<3x3xf32>
  // CHECK: linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<4> : vector<2xi64>}
  // CHECK-SAME: ins(%[[PADDED]], %[[KERNEL]] : tensor<1x3x9x9xf32>, tensor<3x3xf32>)
  // CHECK-SAME: outs(%[[OUT]] : tensor<1x3x2x2xf32>)
  %4 = torch.aten.max_pool2d %arg0, %kernel_size, %stride, %padding, %dilation, %ceil_mode : !torch.vtensor<[1,3,7,7],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,2,2],f32>
  return %4 : !torch.vtensor<[1,3,2,2],f32>
}

// -----

// Padding is [begin_h, begin_w, end_h, end_w] = [2, 0, 0, 2] with kernel 3 and
// stride 4. Height: ceil division puts the last window at index 8, before the
// input extent plus begin padding (7 + 2), so the window is kept and reads
// through 10, a deficit of 2 past the padded extent of 9. Width: the last
// window would start at 8, at or past 7 + 0, so it is dropped and only the
// requested end padding of 2 is applied.
// CHECK-LABEL: func @forward_max_pool2d_ceil_mode_asymmetric_padding
func.func @forward_max_pool2d_ceil_mode_asymmetric_padding(%arg0: !torch.vtensor<[1,3,7,7],f32>) -> !torch.vtensor<[1,3,3,2],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %int4 = torch.constant.int 4
  %ceil_mode = torch.constant.bool true
  %kernel_size = torch.prim.ListConstruct %int3, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int4, %int4 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int2, %int0, %int0, %int2 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[IN:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[1,3,7,7],f32> -> tensor<1x3x7x7xf32>
  // CHECK: %[[PADDED:.*]] = tensor.pad %[[IN]] low[0, 0, 2, 0] high[0, 0, 2, 2]
  // CHECK: } : tensor<1x3x7x7xf32> to tensor<1x3x11x9xf32>
  // CHECK: linalg.pooling_nchw_max {dilations = dense<1> : vector<2xi64>, strides = dense<4> : vector<2xi64>}
  // CHECK-SAME: ins(%[[PADDED]], %{{.*}} : tensor<1x3x11x9xf32>, tensor<3x3xf32>)
  // CHECK-SAME: outs(%{{.*}} : tensor<1x3x3x2xf32>)
  %4 = torch.aten.max_pool2d %arg0, %kernel_size, %stride, %padding, %dilation, %ceil_mode : !torch.vtensor<[1,3,7,7],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,3,2],f32>
  return %4 : !torch.vtensor<[1,3,3,2],f32>
}

// -----

// A non-constant kernel size makes the deficit unknown, so both spatial dims
// fall back to one stride of padding.
// CHECK-LABEL: func @forward_max_pool2d_ceil_mode_dynamic_kernel
func.func @forward_max_pool2d_ceil_mode_dynamic_kernel(%arg0: !torch.vtensor<[1,3,10,10],f32>, %arg1: !torch.int) -> !torch.vtensor<[1,3,?,?],f32> {
  %int3 = torch.constant.int 3
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %ceil_mode = torch.constant.bool true
  %kernel_size = torch.prim.ListConstruct %arg1, %arg1 : (!torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %int3, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
  %padding = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %dilation = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[IN:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[1,3,10,10],f32> -> tensor<1x3x10x10xf32>
  // CHECK: %[[NEUTRAL:.*]] = arith.constant 0xFF800000 : f32
  // CHECK: %[[PADDED:.*]] = tensor.pad %[[IN]] low[0, 0, 0, 0] high[0, 0, 3, 3]
  // CHECK:   tensor.yield %[[NEUTRAL]] : f32
  // CHECK: } : tensor<1x3x10x10xf32> to tensor<1x3x13x13xf32>
  %4 = torch.aten.max_pool2d %arg0, %kernel_size, %stride, %padding, %dilation, %ceil_mode : !torch.vtensor<[1,3,10,10],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,?,?],f32>
  return %4 : !torch.vtensor<[1,3,?,?],f32>
}

// -----

// CHECK: #map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
// CHECK-LABEL: func @forward_avg_pool2d
func.func @forward_avg_pool2d(%arg0: !torch.vtensor<[1,3,64,56],f32>) -> !torch.vtensor<[1,3, 61,27],f32> {
  // CHECK: linalg.pooling_nchw_sum {dilations = dense<1> : vector<2xi64>, strides = dense<[1, 2]> : vector<2xi64>} ins(%[[IN1:.*]], %[[KSIZE1:.*]] : tensor<1x3x64x58xf32>, tensor<4x5xf32>) outs(%[[OUT1:.*]] : tensor<1x3x61x27xf32>) -> tensor<1x3x61x27xf32>
  // CHECK: linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%[[IN2:.*]] : tensor<1x3x61x27xf32>) outs(%[[OUT2:.*]] : tensor<1x3x61x27xf32>)
  // CHECK-NEXT:  ^bb0(%[[BIIN1:.*]]: f32, %[[BOUT1:.*]]: f32):
  // CHECK-NEXT:  %[[TMP1:.*]] = arith.divf %[[BIIN1:.*]], %[[CONST1:.*]] : f32
  // CHECK-NEXT:  linalg.yield %[[TMP1:.*]] : f32
  // CHECK-NEXT:  } -> tensor<1x3x61x27xf32>
  %none = torch.constant.none
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %int0 = torch.constant.int 0
  %int2 = torch.constant.int 2
  %int1 = torch.constant.int 1
  %int4 = torch.constant.int 4
  %int5 = torch.constant.int 5
  %0 = torch.prim.ListConstruct %int4, %int5 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool2d %arg0, %0, %1, %2, %false, %true, %none : !torch.vtensor<[1,3,64,56],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,3,61,27],f32>
  return %3 : !torch.vtensor<[1,3,61,27],f32>
}

// -----

// CHECK: #map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
// CHECK-LABEL: func @forward_avg_pool2d_countincludepad_false
func.func @forward_avg_pool2d_countincludepad_false(%arg0: !torch.vtensor<[1,3,64,56],f32>) -> !torch.vtensor<[1,3, 61,27],f32> {
  // CHECK: linalg.pooling_nchw_sum {dilations = dense<1> : vector<2xi64>, strides = dense<[1, 2]> : vector<2xi64>} ins(%[[IN1:.*]], %[[KSIZE1:.*]] : tensor<1x3x64x58xf32>, tensor<4x5xf32>) outs(%[[OUT1:.*]] : tensor<1x3x61x27xf32>) -> tensor<1x3x61x27xf32>
  // CHECK: linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%[[IN2:.*]] : tensor<1x3x61x27xf32>) outs(%[[OUT2:.*]] : tensor<1x3x61x27xf32>)
  // CHECK-NEXT:  ^bb0(%[[BIIN1:.*]]: f32, %[[BOUT1:.*]]: f32):
  // CHECK-COUNT-1: arith.minsi
  // CHECK-COUNT-1: arith.divf
  // CHECK:  linalg.yield %[[TMP1:.*]] : f32
  // CHECK-NEXT:  } -> tensor<1x3x61x27xf32>
  %none = torch.constant.none
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %int0 = torch.constant.int 0
  %int2 = torch.constant.int 2
  %int1 = torch.constant.int 1
  %int4 = torch.constant.int 4
  %int5 = torch.constant.int 5
  %0 = torch.prim.ListConstruct %int4, %int5 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool2d %arg0, %0, %1, %2, %false, %false, %none : !torch.vtensor<[1,3,64,56],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,3,61,27],f32>
  return %3 : !torch.vtensor<[1,3,61,27],f32>
}

// -----

// CHECK: #map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
// CHECK-LABEL: func @forward_avg_pool3d
func.func @forward_avg_pool3d(%arg0: !torch.vtensor<[1,3,7,64,56],f32>) -> !torch.vtensor<[1,3,4,31,54],f32> {
  // CHECK: linalg.pooling_ndhwc_sum {dilations = dense<1> : vector<3xi64>, strides = dense<[1, 2, 1]> : vector<3xi64>} ins(%[[IN1:.*]], %[[KSIZE1:.*]] : tensor<1x7x66x58x3xf32>, tensor<4x5x5xf32>) outs(%[[OUT1:.*]] : tensor<1x4x31x54x3xf32>) -> tensor<1x4x31x54x3xf32>
  // CHECK: linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%[[IN2:.*]] : tensor<1x3x4x31x54xf32>) outs(%[[OUT2:.*]] : tensor<1x3x4x31x54xf32>)
  // CHECK-NEXT:  ^bb0(%[[BIN1:.*]]: f32, %[[BOUT1:.*]]: f32):
  // CHECK-NEXT:  %[[TMP1:.*]] = arith.divf %[[BIN1:.*]], %[[CONST1:.*]] : f32
  // CHECK-NEXT:  linalg.yield %[[TMP1:.*]] : f32
  // CHECK-NEXT:  } -> tensor<1x3x4x31x54xf32>
  %none = torch.constant.none
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %int0 = torch.constant.int 0
  %int2 = torch.constant.int 2
  %int1 = torch.constant.int 1
  %int4 = torch.constant.int 4
  %int5 = torch.constant.int 5
  %0 = torch.prim.ListConstruct %int4, %int5, %int5 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int2, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int1, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool3d %arg0, %0, %1, %2, %false, %true, %none : !torch.vtensor<[1,3,7,64,56],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,3,4,31,54],f32>
  return %3 : !torch.vtensor<[1,3,4,31,54],f32>
}

// -----

// CHECK: #map = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
// CHECK-LABEL: func @forward_avg_pool3dd_countincludepad_false
func.func @forward_avg_pool3dd_countincludepad_false(%arg0: !torch.vtensor<[1,3,7,64,56],f32>) -> !torch.vtensor<[1,3,4,31,54],f32> {
  // CHECK: linalg.pooling_ndhwc_sum {dilations = dense<1> : vector<3xi64>, strides = dense<[1, 2, 1]> : vector<3xi64>} ins(%[[IN1:.*]], %[[KSIZE1:.*]] : tensor<1x7x66x58x3xf32>, tensor<4x5x5xf32>) outs(%[[OUT1:.*]] : tensor<1x4x31x54x3xf32>) -> tensor<1x4x31x54x3xf32>
  // CHECK: linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%[[IN2:.*]] : tensor<1x3x4x31x54xf32>) outs(%[[OUT2:.*]] : tensor<1x3x4x31x54xf32>)
  // CHECK-NEXT:  ^bb0(%[[BIN1:.*]]: f32, %[[BOUT1:.*]]: f32):
  // CHECK-COUNT-3: arith.minsi
  // CHECK-COUNT-1: arith.divf
  // CHECK-NEXT:  linalg.yield %[[TMP1:.*]] : f32
  // CHECK-NEXT:  } -> tensor<1x3x4x31x54xf32>
  %none = torch.constant.none
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %int0 = torch.constant.int 0
  %int2 = torch.constant.int 2
  %int1 = torch.constant.int 1
  %int4 = torch.constant.int 4
  %int5 = torch.constant.int 5
  %0 = torch.prim.ListConstruct %int4, %int5, %int5 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int2, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int1, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool3d %arg0, %0, %1, %2, %false, %false, %none : !torch.vtensor<[1,3,7,64,56],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,3,4,31,54],f32>
  return %3 : !torch.vtensor<[1,3,4,31,54],f32>
}

// -----

// CHECK-LABEL: func @forward_avg_pool1d
func.func @forward_avg_pool1d(%arg0: !torch.vtensor<[1,512,10],f32>) -> !torch.vtensor<[1,512,12],f32> {
  // CHECK: linalg.pooling_ncw_sum {dilations = dense<1> : vector<1xi64>, strides = dense<1> : vector<1xi64>} ins(%[[IN1:.*]], %[[IN2:.*]] : tensor<1x512x12xf32>, tensor<1xf32>) outs(%[[OUT1:.*]] : tensor<1x512x12xf32>) -> tensor<1x512x12xf32>
  %int1 = torch.constant.int 1
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %0 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool1d %arg0, %0, %1, %2, %false, %true : !torch.vtensor<[1,512,10],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[1,512,12],f32>
  return %3 : !torch.vtensor<[1,512,12],f32>
}

// -----

// CHECK: #map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-LABEL: func @forward_avg_pool1d_countincludepad_false
func.func @forward_avg_pool1d_countincludepad_false(%arg0: !torch.vtensor<[1,512,10],f32>) -> !torch.vtensor<[1,512,12],f32> {
  // CHECK: linalg.pooling_ncw_sum {dilations = dense<1> : vector<1xi64>, strides = dense<1> : vector<1xi64>} ins(%[[IN1:.*]], %[[IN2:.*]] : tensor<1x512x12xf32>, tensor<1xf32>) outs(%[[OUT1:.*]] : tensor<1x512x12xf32>) -> tensor<1x512x12xf32>
  // CHECK: linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel"]} ins(%[[IN3:.*]] : tensor<1x512x12xf32>) outs(%[[OUT2:.*]] : tensor<1x512x12xf32>
  // CHECK-NEXT:  ^bb0(%[[BIN1:.*]]: f32, %[[BOUT1:.*]]: f32):
  // CHECK-COUNT-1: arith.minsi
  // CHECK-COUNT-1: arith.divf
  // CHECK-NEXT:  linalg.yield %[[TMP1:.*]] : f32
  // CHECK-NEXT:  } -> tensor<1x512x12xf32>
  %int1 = torch.constant.int 1
  %false = torch.constant.bool false
  %0 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool1d %arg0, %0, %1, %2, %false, %false : !torch.vtensor<[1,512,10],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[1,512,12],f32>
  return %3 : !torch.vtensor<[1,512,12],f32>
}

// CHECK-LABEL: func @forward_avgpool_2d_ceil
func.func @forward_avgpool_2d_ceil(%arg0: !torch.vtensor<[1,1,4,4],f32>) -> !torch.vtensor<[1,1,2,2],f32> {
  // CHECK: %[[IN:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[1,1,4,4],f32> -> tensor<1x1x4x4xf32>
  // CHECK: %[[PADDED:.*]] = tensor.pad %[[IN]] low[0, 0, 0, 0] high[0, 0, 1, 1]
  // CHECK: } : tensor<1x1x4x4xf32> to tensor<1x1x5x5xf32>
  // CHECK: %[[OUT1:.*]] = linalg.fill
  // CHECK: %[[KERNEL_IN:.*]] = tensor.empty() : tensor<3x3xf32>
  // CHECK: %[[POOL_OUT:.*]] = linalg.pooling_nchw_sum {dilations = dense<1> : vector<2xi64>, strides = dense<2> : vector<2xi64>} ins(%[[PADDED]], %[[KERNEL_IN]] : tensor<1x1x5x5xf32>, tensor<3x3xf32>) outs(%[[OUT1]] : tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  // CHECK: linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%[[POOL_OUT]] : tensor<1x1x2x2xf32>) outs(%[[GEN_OUT:.*]] : tensor<1x1x2x2xf32>) {
  // CHECK-NEXT:  ^bb0(%[[BIN1:.*]]: f32, %[[BOUT1:.*]]: f32):
  // CHECK-COUNT-3: arith.muli
  // CHECK-COUNT-1: arith.sitofp
  // CHECK-COUNT-1: arith.divf
  // CHECK-NEXT:  linalg.yield %[[TMP1:.*]] : f32
  // CHECK-NEXT:  } -> tensor<1x1x2x2xf32>
  %int3 = torch.constant.int 3
  %int3_0 = torch.constant.int 3
  %int0 = torch.constant.int 0
  %int0_1 = torch.constant.int 0
  %int2 = torch.constant.int 2
  %int2_2 = torch.constant.int 2
  %int1 = torch.constant.int 1
  %int1_3 = torch.constant.int 1
  %0 = torch.prim.ListConstruct %int3, %int3_0 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int0, %int0_1 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int2, %int2_2, %int1, %int1_3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %ceil_mode = torch.constant.bool true
  %false = torch.constant.bool false
  %none = torch.constant.none
  %3 = torch.aten.avg_pool2d %arg0, %0, %2, %1, %ceil_mode, %false, %none : !torch.vtensor<[1,1,4,4],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,2,2],f32>
  return %3 : !torch.vtensor<[1,1,2,2],f32>
}

// -----

// CHECK: #[[$MAP:.*]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
// CHECK-LABEL: func @forward_avgpool_2d_ceil_dilated
func.func @forward_avgpool_2d_ceil_dilated(%arg0: !torch.vtensor<[1,1,7,7],f32>) -> !torch.vtensor<[1,1,2,2],f32> {
  // Sum pool uses dilation=2, and ceil_mode pads by the dilated-kernel deficit
  // of 1:
  // CHECK: %[[IN:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[1,1,7,7],f32> -> tensor<1x1x7x7xf32>
  // CHECK: %[[PADDED:.*]] = tensor.pad %[[IN]] low[0, 0, 0, 0] high[0, 0, 1, 1]
  // CHECK: } : tensor<1x1x7x7xf32> to tensor<1x1x8x8xf32>
  // CHECK: %[[KERNEL:.*]] = tensor.empty() : tensor<3x3xf32>
  // CHECK: linalg.pooling_nchw_sum {dilations = dense<2> : vector<2xi64>, strides = dense<3> : vector<2xi64>}
  // CHECK-SAME: ins(%[[PADDED]], %[[KERNEL]] : tensor<1x1x8x8xf32>, tensor<3x3xf32>)

  // The divisor generic uses dilation to count valid taps per dim:
  // effectiveKernel = (3-1)*2+1 = 5, then ceildivsi to count valid taps.
  // CHECK: linalg.generic {indexing_maps = [#[[$MAP]], #[[$MAP]]], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
  // CHECK:   %[[C5:.*]] = arith.constant 5 : i64
  // CHECK:   arith.addi %{{.*}}, %[[C5]] : i64
  // CHECK:   arith.ceildivsi {{.*}} : i64
  // CHECK:   arith.divf
  // CHECK:   linalg.yield

  %int3 = torch.constant.int 3
  %int3_0 = torch.constant.int 3
  %int0 = torch.constant.int 0
  %int0_1 = torch.constant.int 0
  %int3_s = torch.constant.int 3
  %int3_s2 = torch.constant.int 3
  %int2_d = torch.constant.int 2
  %int2_d2 = torch.constant.int 2
  // stride list = [stride_h, stride_w, dilation_h, dilation_w]
  %0 = torch.prim.ListConstruct %int3, %int3_0 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int0, %int0_1 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int3_s, %int3_s2, %int2_d, %int2_d2 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %ceil_mode = torch.constant.bool true
  %false = torch.constant.bool false
  %none = torch.constant.none
  %3 = torch.aten.avg_pool2d %arg0, %0, %2, %1, %ceil_mode, %false, %none : !torch.vtensor<[1,1,7,7],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,2,2],f32>
  return %3 : !torch.vtensor<[1,1,2,2],f32>
}

// -----

// CHECK: #[[$MAP:.*]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
// CHECK-LABEL: func @forward_avgpool_2d_count_include_pad_dilated
func.func @forward_avgpool_2d_count_include_pad_dilated(%arg0: !torch.vtensor<[1,1,7,7],f32>) -> !torch.vtensor<[1,1,3,3],f32> {
  // CHECK: linalg.pooling_nchw_sum {dilations = dense<2> : vector<2xi64>, strides = dense<2> : vector<2xi64>}

  // count_include_pad=true with dilation: ValidTaps uses ceildivsi; FullTaps uses divsi.
  // CHECK: linalg.generic {indexing_maps = [#[[$MAP]], #[[$MAP]]], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
  // CHECK:   %[[C5:.*]] = arith.constant 5 : i64
  // CHECK:   arith.addi %{{.*}}, %[[C5]] : i64
  // CHECK:   arith.ceildivsi {{.*}} : i64
  // CHECK:   arith.divf
  // CHECK:   linalg.yield

  %int3 = torch.constant.int 3
  %int3_0 = torch.constant.int 3
  %int1 = torch.constant.int 1
  %int1_1 = torch.constant.int 1
  %int2_s = torch.constant.int 2
  %int2_s2 = torch.constant.int 2
  %int2_d = torch.constant.int 2
  %int2_d2 = torch.constant.int 2
  // stride list = [stride_h, stride_w, dilation_h, dilation_w]
  %0 = torch.prim.ListConstruct %int3, %int3_0 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int1_1 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int2_s, %int2_s2, %int2_d, %int2_d2 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  %3 = torch.aten.avg_pool2d %arg0, %0, %2, %1, %false, %true, %none : !torch.vtensor<[1,1,7,7],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,3,3],f32>
  return %3 : !torch.vtensor<[1,1,3,3],f32>
}

// -----

// CHECK-LABEL: func @forward_avgpool_2d_exclude_pad_dilated_edge
func.func @forward_avgpool_2d_exclude_pad_dilated_edge(%arg0: !torch.vtensor<[1,1,11,11],f32>) -> !torch.vtensor<[1,1,1,1],f32> {
  // kernel=4, dilation=4, padding=1, stride=1, count_include_pad=false.
  // effective_kernel = (4-1)*4+1 = 13; output = (11+2-13)/1+1 = 1.
  // At output position 0: start_idx = 0*1 - 1 = -1. Taps land at -1, 3, 7, 11.
  // Valid taps (in [0,11)): 3 and 7 -> ValidTaps = 2.
  // Correct divisor is 2.
  // CHECK: linalg.pooling_nchw_sum {dilations = dense<4> : vector<2xi64>, strides = dense<1> : vector<2xi64>}
  // CHECK: linalg.generic
  // CHECK:   arith.ceildivsi
  // CHECK:   arith.divf
  // CHECK:   linalg.yield
  %int4   = torch.constant.int 4
  %int4_0 = torch.constant.int 4
  %int1   = torch.constant.int 1
  %int1_1 = torch.constant.int 1
  %int1_s = torch.constant.int 1
  %int1_s2 = torch.constant.int 1
  %int4_d = torch.constant.int 4
  %int4_d2 = torch.constant.int 4
  %0 = torch.prim.ListConstruct %int4, %int4_0 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int1_1 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int1_s, %int1_s2, %int4_d, %int4_d2 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %false = torch.constant.bool false
  %false_1 = torch.constant.bool false
  %none = torch.constant.none
  %3 = torch.aten.avg_pool2d %arg0, %0, %2, %1, %false, %false_1, %none : !torch.vtensor<[1,1,11,11],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,1,1],f32>
  return %3 : !torch.vtensor<[1,1,1,1],f32>
}

// -----

// All four padding entries differ, so confusing begin with end, or height with
// width, cannot pass. effective_kernel = (3-1)*2+1 = 5, so the output is
// floor((6+1+2-5)/2)+1 = 3 by floor((6+0+1-5)/2)+1 = 2. Height pads begin 1,
// end 2, so the window end clamps to 6+2 = 8: the trailing window spans
// [3, 8) with taps at 3, 5 and 7, and count_include_pad divides by 3. Width
// pads begin 0, end 1 and clamps to 6+1 = 7.
// CHECK-LABEL: func @forward_avgpool_2d_count_include_pad_asymmetric
// CHECK: linalg.pooling_nchw_sum {dilations = dense<2> : vector<2xi64>, strides = dense<2> : vector<2xi64>}
// CHECK: linalg.generic
// Height: the start subtracts the begin pad, the limit adds the end pad.
// CHECK: linalg.index 2
// CHECK: %[[H_BEGIN:.*]] = arith.constant 1 : i64
// CHECK: %[[H_STRIDED:.*]] = arith.muli
// CHECK: %[[H_START:.*]] = arith.subi %[[H_STRIDED]], %[[H_BEGIN]] : i64
// CHECK: %[[H_KERNEL:.*]] = arith.constant 5 : i64
// CHECK: %[[H_END:.*]] = arith.addi %[[H_START]], %[[H_KERNEL]] : i64
// CHECK: %[[H_LIMIT:.*]] = arith.constant 8 : i64
// CHECK: arith.minsi %[[H_END]], %[[H_LIMIT]] : i64
// Width: a begin pad of 0 folds out of the start, and the limit is 6 + 1.
// CHECK: linalg.index 3
// CHECK: %[[W_STRIDED:.*]] = arith.muli
// CHECK: %[[W_KERNEL:.*]] = arith.constant 5 : i64
// CHECK: %[[W_END:.*]] = arith.addi %[[W_STRIDED]], %[[W_KERNEL]] : i64
// CHECK: %[[W_LIMIT:.*]] = arith.constant 7 : i64
// CHECK: arith.minsi %[[W_END]], %[[W_LIMIT]] : i64
// CHECK: arith.divf
// CHECK: linalg.yield
func.func @forward_avgpool_2d_count_include_pad_asymmetric(%arg0: !torch.vtensor<[1,1,6,6],f32>) -> !torch.vtensor<[1,1,3,2],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %kernel = torch.prim.ListConstruct %int3, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
  // padding = [begin_h, begin_w, end_h, end_w]
  %padding = torch.prim.ListConstruct %int1, %int0, %int2, %int1 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // avg_pool has no dilation operand; an over-long stride list carries it as
  // [stride_h, stride_w, dilation_h, dilation_w].
  %stride = torch.prim.ListConstruct %int2, %int2, %int2, %int2 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  %0 = torch.aten.avg_pool2d %arg0, %kernel, %stride, %padding, %false, %true, %none : !torch.vtensor<[1,1,6,6],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,3,2],f32>
  return %0 : !torch.vtensor<[1,1,3,2],f32>
}

// -----

// An unbatched input has no N dim, so its spatial dims do not start at index 2.
// The lowering does not support this layout and fails to legalize the op.
func.func @forward_avgpool_2d_unbatched(%arg0: !torch.vtensor<[3,10,10],f32>) -> !torch.vtensor<[3,4,4],f32> {
  %int3 = torch.constant.int 3
  %int0 = torch.constant.int 0
  %ceil_mode = torch.constant.bool true
  %true = torch.constant.bool true
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int3, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int3, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  // expected-error @+1 {{failed to legalize operation 'torch.aten.avg_pool2d'}}
  %3 = torch.aten.avg_pool2d %arg0, %0, %1, %2, %ceil_mode, %true, %none : !torch.vtensor<[3,10,10],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[3,4,4],f32>
  return %3 : !torch.vtensor<[3,4,4],f32>
}

// -----

// An f16 average pool sums and divides in f32 and truncates the result to f16,
// so a large sum does not overflow the input type.
// CHECK-LABEL: func @forward_avg_pool1d_f16
// CHECK-NOT:     arith.extf
// CHECK:         linalg.pooling_ncw_sum {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1x1x2xf16>, tensor<2xf16>) outs(%{{.*}} : tensor<1x1x1xf32>) -> tensor<1x1x1xf32>
// CHECK:         linalg.generic {{.*}} ins(%{{.*}} : tensor<1x1x1xf32>) outs(%{{.*}} : tensor<1x1x1xf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: f16):
// CHECK:           %[[AVG:.*]] = arith.divf %{{.*}}, %{{.*}} : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[AVG]] : f32 to f16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : f16
func.func @forward_avg_pool1d_f16(%arg0: !torch.vtensor<[1,1,2],f16>) -> !torch.vtensor<[1,1,1],f16> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %0 = torch.prim.ListConstruct %int2 : (!torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0 : (!torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool1d %arg0, %0, %1, %2, %false, %true : !torch.vtensor<[1,1,2],f16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[1,1,1],f16>
  return %3 : !torch.vtensor<[1,1,1],f16>
}

// -----

// An f16 average pool sums and divides in f32 and truncates the result to f16.
// CHECK-LABEL: func @forward_avg_pool2d_f16
// CHECK-NOT:     arith.extf
// CHECK:         linalg.pooling_nchw_sum {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1x1x2x2xf16>, tensor<2x2xf16>) outs(%{{.*}} : tensor<1x1x1x1xf32>) -> tensor<1x1x1x1xf32>
// CHECK:         linalg.generic {{.*}} ins(%{{.*}} : tensor<1x1x1x1xf32>) outs(%{{.*}} : tensor<1x1x1x1xf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: f16):
// CHECK:           %[[AVG:.*]] = arith.divf %{{.*}}, %{{.*}} : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[AVG]] : f32 to f16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : f16
func.func @forward_avg_pool2d_f16(%arg0: !torch.vtensor<[1,1,2,2],f16>) -> !torch.vtensor<[1,1,1,1],f16> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool2d %arg0, %0, %1, %2, %false, %true, %none : !torch.vtensor<[1,1,2,2],f16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,1,1],f16>
  return %3 : !torch.vtensor<[1,1,1,1],f16>
}

// -----

// The clamped divisor path also divides in f32 for f16 input.
// CHECK-LABEL: func @forward_avg_pool2d_f16_countincludepad_false
// CHECK-NOT:     arith.extf
// CHECK:         linalg.pooling_nchw_sum {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1x1x4x4xf16>, tensor<2x2xf16>) outs(%{{.*}} : tensor<1x1x3x3xf32>) -> tensor<1x1x3x3xf32>
// CHECK:         linalg.generic {{.*}} ins(%{{.*}} : tensor<1x1x3x3xf32>) outs(%{{.*}} : tensor<1x1x3x3xf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: f16):
// CHECK:           arith.minsi
// CHECK:           %[[AVG:.*]] = arith.divf %{{.*}}, %{{.*}} : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[AVG]] : f32 to f16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : f16
func.func @forward_avg_pool2d_f16_countincludepad_false(%arg0: !torch.vtensor<[1,1,2,2],f16>) -> !torch.vtensor<[1,1,3,3],f16> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool2d %arg0, %0, %1, %2, %false, %false, %none : !torch.vtensor<[1,1,2,2],f16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,3,3],f16>
  return %3 : !torch.vtensor<[1,1,3,3],f16>
}

// -----

// A divisor_override is converted to f32 for f16 input.
// CHECK-LABEL: func @forward_avg_pool2d_f16_divisor_override
// CHECK:         %[[C3:.*]] = arith.constant 3 : i64
// CHECK-NOT:     arith.extf
// CHECK:         linalg.pooling_nchw_sum {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1x1x2x2xf16>, tensor<2x2xf16>) outs(%{{.*}} : tensor<1x1x1x1xf32>) -> tensor<1x1x1x1xf32>
// CHECK:         %[[DIV:.*]] = arith.sitofp %[[C3]] : i64 to f32
// CHECK:         linalg.generic {{.*}} ins(%{{.*}} : tensor<1x1x1x1xf32>) outs(%{{.*}} : tensor<1x1x1x1xf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: f16):
// CHECK:           %[[AVG:.*]] = arith.divf %{{.*}}, %[[DIV]] : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[AVG]] : f32 to f16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : f16
func.func @forward_avg_pool2d_f16_divisor_override(%arg0: !torch.vtensor<[1,1,2,2],f16>) -> !torch.vtensor<[1,1,1,1],f16> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool2d %arg0, %0, %1, %2, %false, %true, %int3 : !torch.vtensor<[1,1,2,2],f16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.int -> !torch.vtensor<[1,1,1,1],f16>
  return %3 : !torch.vtensor<[1,1,1,1],f16>
}

// -----

// A bf16 average pool sums and divides in f32 and truncates the result to bf16,
// so the sum does not lose precision in the input type.
// CHECK-LABEL: func @forward_avg_pool1d_bf16
// CHECK-NOT:     arith.extf
// CHECK:         linalg.pooling_ncw_sum {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1x1x2xbf16>, tensor<2xbf16>) outs(%{{.*}} : tensor<1x1x1xf32>) -> tensor<1x1x1xf32>
// CHECK:         linalg.generic {{.*}} ins(%{{.*}} : tensor<1x1x1xf32>) outs(%{{.*}} : tensor<1x1x1xbf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: bf16):
// CHECK:           %[[AVG:.*]] = arith.divf %{{.*}}, %{{.*}} : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[AVG]] : f32 to bf16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : bf16
func.func @forward_avg_pool1d_bf16(%arg0: !torch.vtensor<[1,1,2],bf16>) -> !torch.vtensor<[1,1,1],bf16> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %0 = torch.prim.ListConstruct %int2 : (!torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0 : (!torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool1d %arg0, %0, %1, %2, %false, %true : !torch.vtensor<[1,1,2],bf16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[1,1,1],bf16>
  return %3 : !torch.vtensor<[1,1,1],bf16>
}

// -----

// A bf16 average pool sums and divides in f32 and truncates the result to bf16.
// CHECK-LABEL: func @forward_avg_pool2d_bf16
// CHECK-NOT:     arith.extf
// CHECK:         linalg.pooling_nchw_sum {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1x1x2x2xbf16>, tensor<2x2xbf16>) outs(%{{.*}} : tensor<1x1x1x1xf32>) -> tensor<1x1x1x1xf32>
// CHECK:         linalg.generic {{.*}} ins(%{{.*}} : tensor<1x1x1x1xf32>) outs(%{{.*}} : tensor<1x1x1x1xbf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: bf16):
// CHECK:           %[[AVG:.*]] = arith.divf %{{.*}}, %{{.*}} : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[AVG]] : f32 to bf16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : bf16
func.func @forward_avg_pool2d_bf16(%arg0: !torch.vtensor<[1,1,2,2],bf16>) -> !torch.vtensor<[1,1,1,1],bf16> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool2d %arg0, %0, %1, %2, %false, %true, %none : !torch.vtensor<[1,1,2,2],bf16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,1,1],bf16>
  return %3 : !torch.vtensor<[1,1,1,1],bf16>
}

// -----

// The clamped divisor path also divides in f32 for bf16 input.
// CHECK-LABEL: func @forward_avg_pool2d_bf16_countincludepad_false
// CHECK-NOT:     arith.extf
// CHECK:         linalg.pooling_nchw_sum {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1x1x4x4xbf16>, tensor<2x2xbf16>) outs(%{{.*}} : tensor<1x1x3x3xf32>) -> tensor<1x1x3x3xf32>
// CHECK:         linalg.generic {{.*}} ins(%{{.*}} : tensor<1x1x3x3xf32>) outs(%{{.*}} : tensor<1x1x3x3xbf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: bf16):
// CHECK:           arith.minsi
// CHECK:           %[[AVG:.*]] = arith.divf %{{.*}}, %{{.*}} : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[AVG]] : f32 to bf16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : bf16
func.func @forward_avg_pool2d_bf16_countincludepad_false(%arg0: !torch.vtensor<[1,1,2,2],bf16>) -> !torch.vtensor<[1,1,3,3],bf16> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool2d %arg0, %0, %1, %2, %false, %false, %none : !torch.vtensor<[1,1,2,2],bf16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,3,3],bf16>
  return %3 : !torch.vtensor<[1,1,3,3],bf16>
}

// -----

// A divisor_override is converted to f32 for bf16 input.
// CHECK-LABEL: func @forward_avg_pool2d_bf16_divisor_override
// CHECK:         %[[C3:.*]] = arith.constant 3 : i64
// CHECK-NOT:     arith.extf
// CHECK:         linalg.pooling_nchw_sum {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1x1x2x2xbf16>, tensor<2x2xbf16>) outs(%{{.*}} : tensor<1x1x1x1xf32>) -> tensor<1x1x1x1xf32>
// CHECK:         %[[DIV:.*]] = arith.sitofp %[[C3]] : i64 to f32
// CHECK:         linalg.generic {{.*}} ins(%{{.*}} : tensor<1x1x1x1xf32>) outs(%{{.*}} : tensor<1x1x1x1xbf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: bf16):
// CHECK:           %[[AVG:.*]] = arith.divf %{{.*}}, %[[DIV]] : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[AVG]] : f32 to bf16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : bf16
func.func @forward_avg_pool2d_bf16_divisor_override(%arg0: !torch.vtensor<[1,1,2,2],bf16>) -> !torch.vtensor<[1,1,1,1],bf16> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool2d %arg0, %0, %1, %2, %false, %true, %int3 : !torch.vtensor<[1,1,2,2],bf16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.int -> !torch.vtensor<[1,1,1,1],bf16>
  return %3 : !torch.vtensor<[1,1,1,1],bf16>
}

// -----

// An f16 avg_pool3d also sums and divides in f32 and truncates the result to f16.
// CHECK-LABEL: func @forward_avg_pool3d_f16
// CHECK-NOT:     arith.extf
// CHECK:         linalg.pooling_ndhwc_sum {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1x2x2x2x1xf16>, tensor<2x2x2xf16>) outs(%{{.*}} : tensor<1x1x1x1x1xf32>)
// CHECK:         linalg.generic {{.*}} ins(%{{.*}} : tensor<1x1x1x1x1xf32>) outs(%{{.*}} : tensor<1x1x1x1x1xf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: f16):
// CHECK:           %[[AVG:.*]] = arith.divf %{{.*}}, %{{.*}} : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[AVG]] : f32 to f16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : f16
func.func @forward_avg_pool3d_f16(%arg0: !torch.vtensor<[1,1,2,2,2],f16>) -> !torch.vtensor<[1,1,1,1,1],f16> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int2, %int2, %int2 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int1, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0, %int0 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool3d %arg0, %0, %1, %2, %false, %true, %none : !torch.vtensor<[1,1,2,2,2],f16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,1,1,1],f16>
  return %3 : !torch.vtensor<[1,1,1,1,1],f16>
}

// -----

// An integer average pool keeps its element type.
// CHECK-LABEL: func @forward_avg_pool2d_si32
// CHECK:         linalg.pooling_nchw_sum {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1x1x2x2xi32>, tensor<2x2xi32>) outs(%{{.*}} : tensor<1x1x1x1xi32>)
// CHECK:         %[[DIV:.*]] = arith.trunci %{{.*}} : i64 to i32
// CHECK:           %[[AVG:.*]] = arith.divsi %{{.*}}, %[[DIV]] : i32
// CHECK-NEXT:      linalg.yield %[[AVG]] : i32
func.func @forward_avg_pool2d_si32(%arg0: !torch.vtensor<[1,1,2,2],si32>) -> !torch.vtensor<[1,1,1,1],si32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  %0 = torch.prim.ListConstruct %int2, %int2 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.aten.avg_pool2d %arg0, %0, %1, %2, %false, %true, %none : !torch.vtensor<[1,1,2,2],si32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,1,1],si32>
  return %3 : !torch.vtensor<[1,1,1,1],si32>
}

// -----

// An f16 adaptive average pool sums, counts and divides in f32 and truncates the
// result to f16.
// CHECK-LABEL: func @forward_adaptive_avg_pool1d_f16
// CHECK-NOT:     arith.extf
// CHECK:         arith.constant 0.000000e+00 : f32
// CHECK:         tensor.pad
// CHECK:         } : tensor<1x1x2xf16> to tensor<1x1x3xf16>
// CHECK:         linalg.generic {{.*}} outs(%{{.*}}, %{{.*}} : tensor<1x1x1xf32>, tensor<1xf32>)
// CHECK:           %[[EXT:.*]] = arith.extf %{{.*}} : f16 to f32
// CHECK:           arith.select %{{.*}}, %[[EXT]], %{{.*}} : f32
// CHECK:           arith.addf %{{.*}}, %{{.*}} : f32
// CHECK:           arith.sitofp %{{.*}} : i64 to f32
// CHECK:         %[[AVG:.*]] = linalg.generic {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1xf32>, tensor<1x1x1xf32>) outs(%{{.*}} : tensor<1x1x1xf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: f32, %{{.*}}: f16):
// CHECK-NEXT:      %[[DIV:.*]] = arith.divf %{{.*}}, %{{.*}} : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[DIV]] : f32 to f16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : f16
// CHECK-NEXT:    } -> tensor<1x1x1xf16>
// CHECK-NEXT:    tensor.cast %[[AVG]]
func.func @forward_adaptive_avg_pool1d_f16(%arg0: !torch.vtensor<[1,1,2],f16>) -> !torch.vtensor<[1,1,1],f16> {
  %int1 = torch.constant.int 1
  %0 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %1 = torch.aten.adaptive_avg_pool1d %arg0, %0 : !torch.vtensor<[1,1,2],f16>, !torch.list<int> -> !torch.vtensor<[1,1,1],f16>
  return %1 : !torch.vtensor<[1,1,1],f16>
}

// -----

// An f16 adaptive average pool sums, counts and divides in f32 and truncates the
// result to f16.
// CHECK-LABEL: func @forward_adaptive_avg_pool2d_f16
// CHECK-NOT:     arith.extf
// CHECK:         arith.constant 0.000000e+00 : f32
// CHECK:         tensor.pad
// CHECK:         } : tensor<1x1x2x2xf16> to tensor<1x1x3x3xf16>
// CHECK:         linalg.generic {{.*}} outs(%{{.*}}, %{{.*}} : tensor<1x1x1x1xf32>, tensor<1x1xf32>)
// CHECK:           %[[EXT:.*]] = arith.extf %{{.*}} : f16 to f32
// CHECK:           arith.select %{{.*}}, %[[EXT]], %{{.*}} : f32
// CHECK:           arith.addf %{{.*}}, %{{.*}} : f32
// CHECK:           arith.sitofp %{{.*}} : i64 to f32
// CHECK:         %[[AVG:.*]] = linalg.generic {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1x1xf32>, tensor<1x1x1x1xf32>) outs(%{{.*}} : tensor<1x1x1x1xf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: f32, %{{.*}}: f16):
// CHECK-NEXT:      %[[DIV:.*]] = arith.divf %{{.*}}, %{{.*}} : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[DIV]] : f32 to f16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : f16
// CHECK-NEXT:    } -> tensor<1x1x1x1xf16>
// CHECK-NEXT:    tensor.cast %[[AVG]]
func.func @forward_adaptive_avg_pool2d_f16(%arg0: !torch.vtensor<[1,1,2,2],f16>) -> !torch.vtensor<[1,1,1,1],f16> {
  %int1 = torch.constant.int 1
  %0 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.adaptive_avg_pool2d %arg0, %0 : !torch.vtensor<[1,1,2,2],f16>, !torch.list<int> -> !torch.vtensor<[1,1,1,1],f16>
  return %1 : !torch.vtensor<[1,1,1,1],f16>
}

// -----

// A bf16 adaptive average pool sums, counts and divides in f32 and truncates the
// result to bf16.
// CHECK-LABEL: func @forward_adaptive_avg_pool1d_bf16
// CHECK-NOT:     arith.extf
// CHECK:         arith.constant 0.000000e+00 : f32
// CHECK:         tensor.pad
// CHECK:         } : tensor<1x1x2xbf16> to tensor<1x1x3xbf16>
// CHECK:         linalg.generic {{.*}} outs(%{{.*}}, %{{.*}} : tensor<1x1x1xf32>, tensor<1xf32>)
// CHECK:           %[[EXT:.*]] = arith.extf %{{.*}} : bf16 to f32
// CHECK:           arith.select %{{.*}}, %[[EXT]], %{{.*}} : f32
// CHECK:           arith.addf %{{.*}}, %{{.*}} : f32
// CHECK:           arith.sitofp %{{.*}} : i64 to f32
// CHECK:         %[[AVG:.*]] = linalg.generic {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1xf32>, tensor<1x1x1xf32>) outs(%{{.*}} : tensor<1x1x1xbf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: f32, %{{.*}}: bf16):
// CHECK-NEXT:      %[[DIV:.*]] = arith.divf %{{.*}}, %{{.*}} : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[DIV]] : f32 to bf16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : bf16
// CHECK-NEXT:    } -> tensor<1x1x1xbf16>
// CHECK-NEXT:    tensor.cast %[[AVG]]
func.func @forward_adaptive_avg_pool1d_bf16(%arg0: !torch.vtensor<[1,1,2],bf16>) -> !torch.vtensor<[1,1,1],bf16> {
  %int1 = torch.constant.int 1
  %0 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %1 = torch.aten.adaptive_avg_pool1d %arg0, %0 : !torch.vtensor<[1,1,2],bf16>, !torch.list<int> -> !torch.vtensor<[1,1,1],bf16>
  return %1 : !torch.vtensor<[1,1,1],bf16>
}

// -----

// A bf16 adaptive average pool sums, counts and divides in f32 and truncates the
// result to bf16.
// CHECK-LABEL: func @forward_adaptive_avg_pool2d_bf16
// CHECK-NOT:     arith.extf
// CHECK:         arith.constant 0.000000e+00 : f32
// CHECK:         tensor.pad
// CHECK:         } : tensor<1x1x2x2xbf16> to tensor<1x1x3x3xbf16>
// CHECK:         linalg.generic {{.*}} outs(%{{.*}}, %{{.*}} : tensor<1x1x1x1xf32>, tensor<1x1xf32>)
// CHECK:           %[[EXT:.*]] = arith.extf %{{.*}} : bf16 to f32
// CHECK:           arith.select %{{.*}}, %[[EXT]], %{{.*}} : f32
// CHECK:           arith.addf %{{.*}}, %{{.*}} : f32
// CHECK:           arith.sitofp %{{.*}} : i64 to f32
// CHECK:         %[[AVG:.*]] = linalg.generic {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1x1xf32>, tensor<1x1x1x1xf32>) outs(%{{.*}} : tensor<1x1x1x1xbf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: f32, %{{.*}}: bf16):
// CHECK-NEXT:      %[[DIV:.*]] = arith.divf %{{.*}}, %{{.*}} : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[DIV]] : f32 to bf16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : bf16
// CHECK-NEXT:    } -> tensor<1x1x1x1xbf16>
// CHECK-NEXT:    tensor.cast %[[AVG]]
func.func @forward_adaptive_avg_pool2d_bf16(%arg0: !torch.vtensor<[1,1,2,2],bf16>) -> !torch.vtensor<[1,1,1,1],bf16> {
  %int1 = torch.constant.int 1
  %0 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.adaptive_avg_pool2d %arg0, %0 : !torch.vtensor<[1,1,2,2],bf16>, !torch.list<int> -> !torch.vtensor<[1,1,1,1],bf16>
  return %1 : !torch.vtensor<[1,1,1,1],bf16>
}

// -----

// An f16 adaptive_avg_pool3d also sums, counts and divides in f32 and truncates
// the result to f16.
// CHECK-LABEL: func @forward_adaptive_avg_pool3d_f16
// CHECK-NOT:     arith.extf
// CHECK:         arith.constant 0.000000e+00 : f32
// CHECK:         tensor.pad
// CHECK:         } : tensor<1x1x2x2x2xf16> to tensor<1x1x3x3x3xf16>
// CHECK:         linalg.generic {{.*}} outs(%{{.*}}, %{{.*}} : tensor<1x1x1x1x1xf32>, tensor<1x1x1xf32>)
// CHECK:           %[[EXT:.*]] = arith.extf %{{.*}} : f16 to f32
// CHECK:           arith.select %{{.*}}, %[[EXT]], %{{.*}} : f32
// CHECK:           arith.addf %{{.*}}, %{{.*}} : f32
// CHECK:           arith.sitofp %{{.*}} : i64 to f32
// CHECK:         %[[AVG:.*]] = linalg.generic {{.*}} ins(%{{.*}}, %{{.*}} : tensor<1x1x1xf32>, tensor<1x1x1x1x1xf32>) outs(%{{.*}} : tensor<1x1x1x1x1xf16>)
// CHECK-NEXT:    ^bb0(%{{.*}}: f32, %{{.*}}: f32, %{{.*}}: f16):
// CHECK-NEXT:      %[[DIV:.*]] = arith.divf %{{.*}}, %{{.*}} : f32
// CHECK-NEXT:      %[[TRUNC:.*]] = arith.truncf %[[DIV]] : f32 to f16
// CHECK-NEXT:      linalg.yield %[[TRUNC]] : f16
// CHECK-NEXT:    } -> tensor<1x1x1x1x1xf16>
// CHECK-NEXT:    tensor.cast %[[AVG]]
func.func @forward_adaptive_avg_pool3d_f16(%arg0: !torch.vtensor<[1,1,2,2,2],f16>) -> !torch.vtensor<[1,1,1,1,1],f16> {
  %int1 = torch.constant.int 1
  %0 = torch.prim.ListConstruct %int1, %int1, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.adaptive_avg_pool3d %arg0, %0 : !torch.vtensor<[1,1,2,2,2],f16>, !torch.list<int> -> !torch.vtensor<[1,1,1,1,1],f16>
  return %1 : !torch.vtensor<[1,1,1,1,1],f16>
}
