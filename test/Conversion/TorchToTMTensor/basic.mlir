// RUN: torch-mlir-opt <%s -convert-torch-to-tmtensor -split-input-file -verify-diagnostics | FileCheck %s

// -----

// CHECK-LABEL: @sdpa_scale_none
// CHECK: tm_tensor.attention
func.func @sdpa_scale_none(%query: !torch.vtensor<[1,4,8,64],f32>, %key: !torch.vtensor<[1,4,8,64],f32>, %value: !torch.vtensor<[1,4,8,64],f32>) -> !torch.vtensor<[1,4,8,64],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %float0, %false, %none, %false : !torch.vtensor<[1,4,8,64],f32>, !torch.vtensor<[1,4,8,64],f32>, !torch.vtensor<[1,4,8,64],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,4,8,64],f32>
  return %0 : !torch.vtensor<[1,4,8,64],f32>
}

// -----

// Test scale = 1/sqrt(64) = 0.125 which is the default PyTorch scale for headDim=64
// CHECK-LABEL: @sdpa_scale_rsqrt_head_dim
// CHECK: tm_tensor.attention <scale = {{(1\.250000e-01|0\.125)}}>
func.func @sdpa_scale_rsqrt_head_dim(%query: !torch.vtensor<[1,4,8,64],f32>, %key: !torch.vtensor<[1,4,8,64],f32>, %value: !torch.vtensor<[1,4,8,64],f32>) -> !torch.vtensor<[1,4,8,64],f32> {
  %float0 = torch.constant.float 0.000000e+00
  // 1/sqrt(64) = 1/8 = 0.125
  %scale = torch.constant.float 1.250000e-01
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %float0, %false, %scale, %false : !torch.vtensor<[1,4,8,64],f32>, !torch.vtensor<[1,4,8,64],f32>, !torch.vtensor<[1,4,8,64],f32>, !torch.none, !torch.float, !torch.bool, !torch.float, !torch.bool -> !torch.vtensor<[1,4,8,64],f32>
  return %0 : !torch.vtensor<[1,4,8,64],f32>
}

// -----

// Test scale = 1/sqrt(128) ≈ 0.0883883 for headDim=128
// CHECK-LABEL: @sdpa_scale_rsqrt_head_dim_128
// CHECK: tm_tensor.attention <scale = 0.0883883{{[0-9]*}}>
func.func @sdpa_scale_rsqrt_head_dim_128(%query: !torch.vtensor<[1,4,8,128],f32>, %key: !torch.vtensor<[1,4,8,128],f32>, %value: !torch.vtensor<[1,4,8,128],f32>) -> !torch.vtensor<[1,4,8,128],f32> {
  %float0 = torch.constant.float 0.000000e+00
  // 1/sqrt(128) ≈ 0.0883883476483184
  %scale = torch.constant.float 0.0883883476483184
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %float0, %false, %scale, %false : !torch.vtensor<[1,4,8,128],f32>, !torch.vtensor<[1,4,8,128],f32>, !torch.vtensor<[1,4,8,128],f32>, !torch.none, !torch.float, !torch.bool, !torch.float, !torch.bool -> !torch.vtensor<[1,4,8,128],f32>
  return %0 : !torch.vtensor<[1,4,8,128],f32>
}

// -----

// Test GQA with different sequence lengths between query and key/value.
// Query has 32 heads with seq_len=10, key/value have 8 heads with seq_len=20.
// Key and value are not repeated: the 4 query heads of each KV head attend as
// one head with 4 * 10 rows, and the result is viewed back as 32 heads.
// CHECK-LABEL: @sdpa_gqa_different_seq_len
// CHECK-NOT:     torch.aten.broadcast_to
// CHECK:         %[[Q_HEADS:.+]] = tensor.collapse_shape %{{.+}} {{\[\[}}0, 1], [2], [3]] : tensor<1x32x10x64xf32> into tensor<32x10x64xf32>
// CHECK:         %[[K:.+]] = tensor.collapse_shape %{{.+}} {{\[\[}}0, 1], [2], [3]] : tensor<1x8x20x64xf32> into tensor<8x20x64xf32>
// CHECK:         %[[V:.+]] = tensor.collapse_shape %{{.+}} {{\[\[}}0, 1], [2], [3]] : tensor<1x8x20x64xf32> into tensor<8x20x64xf32>
// CHECK:         %[[Q_GROUPS:.+]] = tensor.expand_shape %[[Q_HEADS]] {{\[\[}}0, 1], [2], [3]] output_shape [8, 4, 10, 64] : tensor<32x10x64xf32> into tensor<8x4x10x64xf32>
// CHECK:         %[[Q:.+]] = tensor.collapse_shape %[[Q_GROUPS]] {{\[\[}}0], [1, 2], [3]] : tensor<8x4x10x64xf32> into tensor<8x40x64xf32>
// CHECK:         %[[ATTN:.+]] = tm_tensor.attention ins(%[[Q]], %[[K]], %[[V]] : tensor<8x40x64xf32>, tensor<8x20x64xf32>, tensor<8x20x64xf32>) outs(%{{.+}} : tensor<8x40x64xf32>)
// CHECK:         %[[OUT_GROUPS:.+]] = tensor.expand_shape %[[ATTN]] {{\[\[}}0], [1, 2], [3]] output_shape [8, 4, 10, 64] : tensor<8x40x64xf32> into tensor<8x4x10x64xf32>
// CHECK:         %[[OUT_HEADS:.+]] = tensor.collapse_shape %[[OUT_GROUPS]] {{\[\[}}0, 1], [2], [3]] : tensor<8x4x10x64xf32> into tensor<32x10x64xf32>
// CHECK:         tensor.expand_shape %[[OUT_HEADS]] {{\[\[}}0, 1], [2], [3]] output_shape [1, 32, 10, 64] : tensor<32x10x64xf32> into tensor<1x32x10x64xf32>
func.func @sdpa_gqa_different_seq_len(%query: !torch.vtensor<[1,32,10,64],f32>, %key: !torch.vtensor<[1,8,20,64],f32>, %value: !torch.vtensor<[1,8,20,64],f32>) -> !torch.vtensor<[1,32,10,64],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %float0, %false, %none, %true : !torch.vtensor<[1,32,10,64],f32>, !torch.vtensor<[1,8,20,64],f32>, !torch.vtensor<[1,8,20,64],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,32,10,64],f32>
  return %0 : !torch.vtensor<[1,32,10,64],f32>
}

// -----

// Test GQA with independent key/value head counts (H_k != H_v).
// Q=8 heads, K=4 heads, V=2 heads. Key and value are repeated only up to the
// 4 heads of their least common multiple: key not at all, value 2x. The 2
// query heads of each of these heads attend as one head with 2 * 10 rows.
// CHECK-LABEL: @sdpa_gqa_independent_kv_heads
// CHECK-NOT:     torch.aten.broadcast_to {{.*}} !torch.vtensor<[1,4,1,20,64],f32>
// CHECK:         torch.aten.broadcast_to {{.*}} : !torch.vtensor<[1,2,1,20,64],f32>, !torch.list<int> -> !torch.vtensor<[1,2,2,20,64],f32>
// CHECK-NOT:     torch.aten.broadcast_to
// CHECK:         tensor.collapse_shape %{{.+}} {{\[\[}}0], [1, 2], [3]] : tensor<4x2x10x64xf32> into tensor<4x20x64xf32>
// CHECK:         tm_tensor.attention
// CHECK-SAME:      tensor<4x20x64xf32>, tensor<4x20x64xf32>, tensor<4x20x64xf32>
// CHECK-SAME:      outs({{.*}} : tensor<4x20x64xf32>)
// CHECK:         tensor.collapse_shape %{{.+}} {{\[\[}}0, 1], [2], [3]] : tensor<4x2x10x64xf32> into tensor<8x10x64xf32>
func.func @sdpa_gqa_independent_kv_heads(%query: !torch.vtensor<[1,8,10,64],f32>, %key: !torch.vtensor<[1,4,20,64],f32>, %value: !torch.vtensor<[1,2,20,64],f32>) -> !torch.vtensor<[1,8,10,64],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %float0, %false, %none, %true : !torch.vtensor<[1,8,10,64],f32>, !torch.vtensor<[1,4,20,64],f32>, !torch.vtensor<[1,2,20,64],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,8,10,64],f32>
  return %0 : !torch.vtensor<[1,8,10,64],f32>
}

// -----

// The mask rows follow the query rows of each KV head, also with dynamic
// sequence lengths: the broadcast mask is viewed as 2 heads of 4 * S rows, and
// the result rows as 8 heads of S rows.
// CHECK-LABEL: @sdpa_gqa_mask_dynamic_seq
// CHECK-NOT:     torch.aten.broadcast_to
// CHECK:         %[[MASK:.+]] = linalg.generic {{.+}} ins(%{{.+}} : tensor<1x1x?x?xi1>) outs(%{{.+}} : tensor<1x8x?x?xi1>)
// CHECK:         %[[Q_HEADS:.+]] = tensor.collapse_shape %{{.+}} {{\[\[}}0, 1], [2], [3]] : tensor<1x8x?x16xf32> into tensor<8x?x16xf32>
// CHECK:         %[[M_HEADS:.+]] = tensor.collapse_shape %[[MASK]] {{\[\[}}0, 1], [2], [3]] : tensor<1x8x?x?xi1> into tensor<8x?x?xi1>
// CHECK:         %[[Q_GROUPS:.+]] = tensor.expand_shape %[[Q_HEADS]] {{\[\[}}0, 1], [2], [3]] output_shape [2, 4, %{{.+}}, 16] : tensor<8x?x16xf32> into tensor<2x4x?x16xf32>
// CHECK:         %[[Q:.+]] = tensor.collapse_shape %[[Q_GROUPS]] {{\[\[}}0], [1, 2], [3]] : tensor<2x4x?x16xf32> into tensor<2x?x16xf32>
// CHECK:         %[[M_GROUPS:.+]] = tensor.expand_shape %[[M_HEADS]] {{\[\[}}0, 1], [2], [3]] output_shape [2, 4, %{{.+}}, %{{.+}}] : tensor<8x?x?xi1> into tensor<2x4x?x?xi1>
// CHECK:         %[[M:.+]] = tensor.collapse_shape %[[M_GROUPS]] {{\[\[}}0], [1, 2], [3]] : tensor<2x4x?x?xi1> into tensor<2x?x?xi1>
// CHECK:         %[[ATTN:.+]] = tm_tensor.attention ins(%[[Q]], %{{.+}}, %{{.+}}, %[[M]] : tensor<2x?x16xf32>, tensor<2x?x16xf32>, tensor<2x?x16xf32>, tensor<2x?x?xi1>)
// CHECK:         %[[ROWS:.+]] = tensor.dim %[[ATTN]], %{{.+}} : tensor<2x?x16xf32>
// CHECK:         %[[C4:.+]] = arith.constant 4 : index
// CHECK-NEXT:    %[[SEQ:.+]] = arith.divsi %[[ROWS]], %[[C4]] : index
// CHECK:         %[[OUT_GROUPS:.+]] = tensor.expand_shape %[[ATTN]] {{\[\[}}0], [1, 2], [3]] output_shape [2, 4, %[[SEQ]], 16] : tensor<2x?x16xf32> into tensor<2x4x?x16xf32>
// CHECK:         %[[OUT_HEADS:.+]] = tensor.collapse_shape %[[OUT_GROUPS]] {{\[\[}}0, 1], [2], [3]] : tensor<2x4x?x16xf32> into tensor<8x?x16xf32>
// CHECK:         tensor.expand_shape %[[OUT_HEADS]] {{\[\[}}0, 1], [2], [3]] output_shape [1, 8, %{{.+}}, 16] : tensor<8x?x16xf32> into tensor<1x8x?x16xf32>
func.func @sdpa_gqa_mask_dynamic_seq(%query: !torch.vtensor<[1,8,?,16],f32>, %key: !torch.vtensor<[1,2,?,16],f32>, %value: !torch.vtensor<[1,2,?,16],f32>, %mask: !torch.vtensor<[1,1,?,?],i1>) -> !torch.vtensor<[1,8,?,16],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %mask, %float0, %false, %none, %true : !torch.vtensor<[1,8,?,16],f32>, !torch.vtensor<[1,2,?,16],f32>, !torch.vtensor<[1,2,?,16],f32>, !torch.vtensor<[1,1,?,?],i1>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,8,?,16],f32>
  return %0 : !torch.vtensor<[1,8,?,16],f32>
}

// -----

// Without enable_gqa, a single key/value head broadcasts over the query heads,
// so all 4 query heads attend as one head with 4 * 3 rows.
// CHECK-LABEL: @sdpa_kv_head_broadcast
// CHECK-NOT:     torch.aten.broadcast_to
// CHECK:         tensor.collapse_shape %{{.+}} {{\[\[}}0], [1, 2], [3]] : tensor<2x4x3x16xf32> into tensor<2x12x16xf32>
// CHECK:         tm_tensor.attention
// CHECK-SAME:      tensor<2x12x16xf32>, tensor<2x5x16xf32>, tensor<2x5x16xf32>
// CHECK:         tensor.collapse_shape %{{.+}} {{\[\[}}0, 1], [2], [3]] : tensor<2x4x3x16xf32> into tensor<8x3x16xf32>
func.func @sdpa_kv_head_broadcast(%query: !torch.vtensor<[2,4,3,16],f32>, %key: !torch.vtensor<[2,1,5,16],f32>, %value: !torch.vtensor<[2,1,5,16],f32>) -> !torch.vtensor<[2,4,3,16],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %float0, %false, %none, %false : !torch.vtensor<[2,4,3,16],f32>, !torch.vtensor<[2,1,5,16],f32>, !torch.vtensor<[2,1,5,16],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[2,4,3,16],f32>
  return %0 : !torch.vtensor<[2,4,3,16],f32>
}

// -----

// A result type with a dynamic head dim takes the static query heads by a
// cast.
// CHECK-LABEL: @sdpa_result_heads_dynamic
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %{{.+}} {{\[\[}}0, 1], [2], [3]] output_shape [1, 4, 3, 16] : tensor<4x3x16xf32> into tensor<1x4x3x16xf32>
// CHECK-NEXT:    %[[CAST:.+]] = tensor.cast %[[OUT]] : tensor<1x4x3x16xf32> to tensor<1x?x3x16xf32>
// CHECK-NEXT:    torch_c.from_builtin_tensor %[[CAST]] : tensor<1x?x3x16xf32> -> !torch.vtensor<[1,?,3,16],f32>
func.func @sdpa_result_heads_dynamic(%query: !torch.vtensor<[1,4,3,16],f32>, %key: !torch.vtensor<[1,4,5,16],f32>, %value: !torch.vtensor<[1,4,5,16],f32>) -> !torch.vtensor<[1,?,3,16],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %float0, %false, %none, %false : !torch.vtensor<[1,4,3,16],f32>, !torch.vtensor<[1,4,5,16],f32>, !torch.vtensor<[1,4,5,16],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,?,3,16],f32>
  return %0 : !torch.vtensor<[1,?,3,16],f32>
}

// -----

// The attention mask must have the query rank.
func.func @sdpa_mask_rank_mismatch(%query: !torch.vtensor<[1,4,10,16],f32>, %key: !torch.vtensor<[1,4,20,16],f32>, %value: !torch.vtensor<[1,4,20,16],f32>, %mask: !torch.vtensor<[10,20],f32>) -> !torch.vtensor<[1,4,10,16],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %none = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.aten.scaled_dot_product_attention'}}
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %mask, %float0, %false, %none, %false : !torch.vtensor<[1,4,10,16],f32>, !torch.vtensor<[1,4,20,16],f32>, !torch.vtensor<[1,4,20,16],f32>, !torch.vtensor<[10,20],f32>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,4,10,16],f32>
  return %0 : !torch.vtensor<[1,4,10,16],f32>
}

// -----

// Equal head counts may be dynamic, as in a rank-3 attention whose leading dim
// holds a dynamic batch.
// CHECK-LABEL: @sdpa_heads_dynamic
// CHECK:         %[[ATTN:.+]] = tm_tensor.attention ins(%{{.+}}, %{{.+}}, %{{.+}} : tensor<?x3x16xf32>, tensor<?x5x16xf32>, tensor<?x5x16xf32>) outs(%{{.+}} : tensor<?x3x16xf32>)
// CHECK-NEXT:    torch_c.from_builtin_tensor %[[ATTN]] : tensor<?x3x16xf32> -> !torch.vtensor<[?,3,16],f32>
func.func @sdpa_heads_dynamic(%query: !torch.vtensor<[?,3,16],f32>, %key: !torch.vtensor<[?,5,16],f32>, %value: !torch.vtensor<[?,5,16],f32>) -> !torch.vtensor<[?,3,16],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %float0, %false, %none, %false : !torch.vtensor<[?,3,16],f32>, !torch.vtensor<[?,5,16],f32>, !torch.vtensor<[?,5,16],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[?,3,16],f32>
  return %0 : !torch.vtensor<[?,3,16],f32>
}

// -----

// Grouping the query heads needs static head counts.
func.func @sdpa_gqa_heads_dynamic(%query: !torch.vtensor<[1,?,3,16],f32>, %key: !torch.vtensor<[1,2,5,16],f32>, %value: !torch.vtensor<[1,2,5,16],f32>) -> !torch.vtensor<[1,?,3,16],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.aten.scaled_dot_product_attention'}}
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %float0, %false, %none, %true : !torch.vtensor<[1,?,3,16],f32>, !torch.vtensor<[1,2,5,16],f32>, !torch.vtensor<[1,2,5,16],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,?,3,16],f32>
  return %0 : !torch.vtensor<[1,?,3,16],f32>
}

// -----

// The query heads must be a multiple of the key and value heads.
func.func @sdpa_gqa_heads_not_multiple(%query: !torch.vtensor<[1,6,3,16],f32>, %key: !torch.vtensor<[1,4,5,16],f32>, %value: !torch.vtensor<[1,4,5,16],f32>) -> !torch.vtensor<[1,6,3,16],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %none = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.aten.scaled_dot_product_attention'}}
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %float0, %false, %none, %true : !torch.vtensor<[1,6,3,16],f32>, !torch.vtensor<[1,4,5,16],f32>, !torch.vtensor<[1,4,5,16],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,6,3,16],f32>
  return %0 : !torch.vtensor<[1,6,3,16],f32>
}

// -----

// Without enable_gqa, key and value heads broadcast only from a single head,
// as in eager PyTorch.
func.func @sdpa_kv_heads_without_gqa(%query: !torch.vtensor<[1,8,3,16],f32>, %key: !torch.vtensor<[1,2,5,16],f32>, %value: !torch.vtensor<[1,2,5,16],f32>) -> !torch.vtensor<[1,8,3,16],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %none = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.aten.scaled_dot_product_attention'}}
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %float0, %false, %none, %false : !torch.vtensor<[1,8,3,16],f32>, !torch.vtensor<[1,2,5,16],f32>, !torch.vtensor<[1,2,5,16],f32>, !torch.none, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,8,3,16],f32>
  return %0 : !torch.vtensor<[1,8,3,16],f32>
}

// -----

// Test that a constant scale with dynamic head dimension is propagated.
// CHECK-LABEL: @sdpa_scale_dynamic_head_dim
// CHECK: tm_tensor.attention <scale = {{(1\.250000e-01|0\.125)}}>
func.func @sdpa_scale_dynamic_head_dim(%query: !torch.vtensor<[1,4,8,?],f32>, %key: !torch.vtensor<[1,4,8,?],f32>, %value: !torch.vtensor<[1,4,8,?],f32>) -> !torch.vtensor<[1,4,8,?],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %scale = torch.constant.float 1.250000e-01
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %none, %float0, %false, %scale, %false : !torch.vtensor<[1,4,8,?],f32>, !torch.vtensor<[1,4,8,?],f32>, !torch.vtensor<[1,4,8,?],f32>, !torch.none, !torch.float, !torch.bool, !torch.float, !torch.bool -> !torch.vtensor<[1,4,8,?],f32>
  return %0 : !torch.vtensor<[1,4,8,?],f32>
}

// -----

// CHECK: #map = affine_map<(d0, d1, d2) -> (0, d1, d2)>
// CHECK: #map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-LABEL: @sdpa_bool_mask_key_seq_dynamic
// CHECK: %[[MASK_IN:.*]] = torch_c.to_builtin_tensor %arg3 : !torch.vtensor<[1,1,?],i1> -> tensor<1x1x?xi1>
// CHECK: %[[KEY:.*]] = torch_c.to_builtin_tensor %arg1 : !torch.vtensor<[16,?,128],f16> -> tensor<16x?x128xf16>
// CHECK: %[[C1:.*]] = arith.constant 1 : index
// CHECK: %[[KEY_SEQ:.*]] = tensor.dim %[[KEY]], %[[C1]] : tensor<16x?x128xf16>
// CHECK: %[[EMPTY_MASK:.*]] = tensor.empty(%[[KEY_SEQ]]) : tensor<16x1x?xi1>
// CHECK: %[[BCAST_MASK:.*]] = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%[[MASK_IN]] : tensor<1x1x?xi1>) outs(%[[EMPTY_MASK]] : tensor<16x1x?xi1>)
// CHECK: tm_tensor.attention ins(%{{.*}}, %{{.*}}, %{{.*}}, %[[BCAST_MASK]] : tensor<16x1x128xf16>, tensor<16x?x128xf16>, tensor<16x?x128xf16>, tensor<16x1x?xi1>)
func.func @sdpa_bool_mask_key_seq_dynamic(%query: !torch.vtensor<[16,1,128],f16>, %key: !torch.vtensor<[16,?,128],f16>, %value: !torch.vtensor<[16,?,128],f16>, %mask: !torch.vtensor<[1,1,?],i1>) -> !torch.vtensor<[16,1,128],f16> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %mask, %float0, %false, %none, %false : !torch.vtensor<[16,1,128],f16>, !torch.vtensor<[16,?,128],f16>, !torch.vtensor<[16,?,128],f16>, !torch.vtensor<[1,1,?],i1>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[16,1,128],f16>
  return %0 : !torch.vtensor<[16,1,128],f16>
}

// -----

// CHECK: #map = affine_map<(d0, d1, d2) -> (0, d1, d2)>
// CHECK: #map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-LABEL: @sdpa_bool_mask_both_seq_dynamic
// CHECK: %[[MASK_IN:.*]] = torch_c.to_builtin_tensor %arg3 : !torch.vtensor<[1,?,?],i1> -> tensor<1x?x?xi1>
// CHECK: %[[KEY:.*]] = torch_c.to_builtin_tensor %arg1 : !torch.vtensor<[16,?,128],f16> -> tensor<16x?x128xf16>
// CHECK: %[[QUERY:.*]] = torch_c.to_builtin_tensor %arg0 : !torch.vtensor<[16,?,128],f16> -> tensor<16x?x128xf16>
// CHECK: %[[C1_A:.*]] = arith.constant 1 : index
// CHECK: %[[QSEQ:.*]] = tensor.dim %[[QUERY]], %[[C1_A]] : tensor<16x?x128xf16>
// CHECK: %[[C1_B:.*]] = arith.constant 1 : index
// CHECK: %[[KSEQ:.*]] = tensor.dim %[[KEY]], %[[C1_B]] : tensor<16x?x128xf16>
// CHECK: %[[EMPTY_MASK:.*]] = tensor.empty(%[[QSEQ]], %[[KSEQ]]) : tensor<16x?x?xi1>
// CHECK: %[[BCAST_MASK:.*]] = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%[[MASK_IN]] : tensor<1x?x?xi1>) outs(%[[EMPTY_MASK]] : tensor<16x?x?xi1>)
// CHECK: tm_tensor.attention ins(%{{.*}}, %{{.*}}, %{{.*}}, %[[BCAST_MASK]] : tensor<16x?x128xf16>, tensor<16x?x128xf16>, tensor<16x?x128xf16>, tensor<16x?x?xi1>)
func.func @sdpa_bool_mask_both_seq_dynamic(%query: !torch.vtensor<[16,?,128],f16>, %key: !torch.vtensor<[16,?,128],f16>, %value: !torch.vtensor<[16,?,128],f16>, %mask: !torch.vtensor<[1,?,?],i1>) -> !torch.vtensor<[16,?,128],f16> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %mask, %float0, %false, %none, %false : !torch.vtensor<[16,?,128],f16>, !torch.vtensor<[16,?,128],f16>, !torch.vtensor<[16,?,128],f16>, !torch.vtensor<[1,?,?],i1>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[16,?,128],f16>
  return %0 : !torch.vtensor<[16,?,128],f16>
}

// -----

// CHECK: #map = affine_map<(d0, d1, d2, d3) -> (d0, 0, d2, 0)>
// CHECK-LABEL: @sdpa_bool_mask_4d_static_ones
// CHECK: %[[MASK_IN:.*]] = torch_c.to_builtin_tensor %arg3 : !torch.vtensor<[1,1,1,1],i1> -> tensor<1x1x1x1xi1>
// CHECK: %[[KEY:.*]] = torch_c.to_builtin_tensor %arg1 : !torch.vtensor<[1,16,?,128],f16> -> tensor<1x16x?x128xf16>
// CHECK: %[[C2:.*]] = arith.constant 2 : index
// CHECK: %[[KSEQ:.*]] = tensor.dim %[[KEY]], %[[C2]] : tensor<1x16x?x128xf16>
// CHECK: %[[EMPTY_MASK:.*]] = tensor.empty(%[[KSEQ]]) : tensor<1x16x1x?xi1>
// CHECK: %[[BCAST_MASK:.*]] = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%[[MASK_IN]] : tensor<1x1x1x1xi1>) outs(%[[EMPTY_MASK]] : tensor<1x16x1x?xi1>)
// CHECK: %[[COLLAPSED_MASK:.*]] = tensor.collapse_shape %[[BCAST_MASK]] {{.*}} : tensor<1x16x1x?xi1> into tensor<16x1x?xi1>
// CHECK: tm_tensor.attention ins(%{{.*}}, %{{.*}}, %{{.*}}, %[[COLLAPSED_MASK]] : tensor<16x1x128xf16>, tensor<16x?x128xf16>, tensor<16x?x128xf16>, tensor<16x1x?xi1>)
func.func @sdpa_bool_mask_4d_static_ones(%query: !torch.vtensor<[1,16,1,128],f16>, %key: !torch.vtensor<[1,16,?,128],f16>, %value: !torch.vtensor<[1,16,?,128],f16>, %mask: !torch.vtensor<[1,1,1,1],i1>) -> !torch.vtensor<[1,16,1,128],f16> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %mask, %float0, %false, %none, %false : !torch.vtensor<[1,16,1,128],f16>, !torch.vtensor<[1,16,?,128],f16>, !torch.vtensor<[1,16,?,128],f16>, !torch.vtensor<[1,1,1,1],i1>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,16,1,128],f16>
  return %0 : !torch.vtensor<[1,16,1,128],f16>
}

// -----

// Only the static unit head dim of the mask broadcasts. Its static key
// sequence dim is read as the dynamic key sequence.
// CHECK: #map = affine_map<(d0, d1, d2, d3) -> (d0, 0, d2, d3)>
// CHECK-LABEL: @sdpa_bool_mask_key_seq_static
// CHECK: %[[MASK_IN:.*]] = torch_c.to_builtin_tensor %arg3 : !torch.vtensor<[1,1,4,4],i1> -> tensor<1x1x4x4xi1>
// CHECK: %[[KEY:.*]] = torch_c.to_builtin_tensor %arg1 : !torch.vtensor<[1,4,?,16],f32> -> tensor<1x4x?x16xf32>
// CHECK: %[[C2:.*]] = arith.constant 2 : index
// CHECK: %[[KSEQ:.*]] = tensor.dim %[[KEY]], %[[C2]] : tensor<1x4x?x16xf32>
// CHECK: %[[EMPTY_MASK:.*]] = tensor.empty(%[[KSEQ]]) : tensor<1x4x4x?xi1>
// CHECK: %[[BCAST_MASK:.*]] = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%[[MASK_IN]] : tensor<1x1x4x4xi1>) outs(%[[EMPTY_MASK]] : tensor<1x4x4x?xi1>)
// CHECK: %[[COLLAPSED_MASK:.*]] = tensor.collapse_shape %[[BCAST_MASK]] {{.*}} : tensor<1x4x4x?xi1> into tensor<4x4x?xi1>
// CHECK: tm_tensor.attention ins(%{{.*}}, %{{.*}}, %{{.*}}, %[[COLLAPSED_MASK]] : tensor<4x4x16xf32>, tensor<4x?x16xf32>, tensor<4x?x16xf32>, tensor<4x4x?xi1>)
func.func @sdpa_bool_mask_key_seq_static(%query: !torch.vtensor<[1,4,4,16],f32>, %key: !torch.vtensor<[1,4,?,16],f32>, %value: !torch.vtensor<[1,4,?,16],f32>, %mask: !torch.vtensor<[1,1,4,4],i1>) -> !torch.vtensor<[1,4,4,16],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %mask, %float0, %false, %none, %false : !torch.vtensor<[1,4,4,16],f32>, !torch.vtensor<[1,4,?,16],f32>, !torch.vtensor<[1,4,?,16],f32>, !torch.vtensor<[1,1,4,4],i1>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,4,4,16],f32>
  return %0 : !torch.vtensor<[1,4,4,16],f32>
}

// -----

// A dynamic head dim of the mask is read as the static head dim, so the mask
// needs no broadcast.
// CHECK-LABEL: @sdpa_bool_mask_heads_dynamic
// CHECK: %[[MASK_IN:.*]] = torch_c.to_builtin_tensor %arg3 : !torch.vtensor<[1,?,8,8],i1> -> tensor<1x?x8x8xi1>
// CHECK-NOT: linalg.generic
// CHECK: %[[COLLAPSED_MASK:.*]] = tensor.collapse_shape %[[MASK_IN]] {{.*}} : tensor<1x?x8x8xi1> into tensor<?x8x8xi1>
// CHECK: tm_tensor.attention ins(%{{.*}}, %{{.*}}, %{{.*}}, %[[COLLAPSED_MASK]] : tensor<4x8x16xf32>, tensor<4x8x16xf32>, tensor<4x8x16xf32>, tensor<?x8x8xi1>)
func.func @sdpa_bool_mask_heads_dynamic(%query: !torch.vtensor<[1,4,8,16],f32>, %key: !torch.vtensor<[1,4,8,16],f32>, %value: !torch.vtensor<[1,4,8,16],f32>, %mask: !torch.vtensor<[1,?,8,8],i1>) -> !torch.vtensor<[1,4,8,16],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %mask, %float0, %false, %none, %false : !torch.vtensor<[1,4,8,16],f32>, !torch.vtensor<[1,4,8,16],f32>, !torch.vtensor<[1,4,8,16],f32>, !torch.vtensor<[1,?,8,8],i1>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,4,8,16],f32>
  return %0 : !torch.vtensor<[1,4,8,16],f32>
}

// -----

// A static mask dim other than 1 that differs from the target does not
// broadcast.
func.func @sdpa_bool_mask_not_broadcastable(%query: !torch.vtensor<[1,4,8,16],f32>, %key: !torch.vtensor<[1,4,8,16],f32>, %value: !torch.vtensor<[1,4,8,16],f32>, %mask: !torch.vtensor<[1,1,3,8],i1>) -> !torch.vtensor<[1,4,8,16],f32> {
  %float0 = torch.constant.float 0.000000e+00
  %false = torch.constant.bool false
  %none = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.aten.scaled_dot_product_attention'}}
  %0 = torch.aten.scaled_dot_product_attention %query, %key, %value, %mask, %float0, %false, %none, %false : !torch.vtensor<[1,4,8,16],f32>, !torch.vtensor<[1,4,8,16],f32>, !torch.vtensor<[1,4,8,16],f32>, !torch.vtensor<[1,1,3,8],i1>, !torch.float, !torch.bool, !torch.none, !torch.bool -> !torch.vtensor<[1,4,8,16],f32>
  return %0 : !torch.vtensor<[1,4,8,16],f32>
}

// -----

// CHECK-LABEL: @scatter_src_i64_index
// CHECK: tm_tensor.scatter <dimension_map = [0, 1, 2]> unique_indices(false) ins(%{{.*}}, %{{.*}} : tensor<?xf32>, tensor<?x3xi64>) outs(%{{.*}} : tensor<10x8x6xf32>) {
// CHECK:      ^bb0(%arg3: f32, %arg4: f32):
// CHECK:        tm_tensor.yield %arg3 : f32
// CHECK:      } -> tensor<10x8x6xf32>
func.func @scatter_src_i64_index(%arg0: !torch.vtensor<[10,8,6],f32>, %arg1: !torch.vtensor<[2,4,3],si64>, %arg2: !torch.vtensor<[5,8,6],f32>) -> !torch.vtensor<[10,8,6],f32> {
  %int0 = torch.constant.int 0
  %0 = torch.aten.scatter.src %arg0, %int0, %arg1, %arg2 : !torch.vtensor<[10,8,6],f32>, !torch.int, !torch.vtensor<[2,4,3],si64>, !torch.vtensor<[5,8,6],f32> -> !torch.vtensor<[10,8,6],f32>
  return %0 : !torch.vtensor<[10,8,6],f32>
}


// -----

// CHECK-LABEL: @scatter_src_i32_index
// CHECK: tm_tensor.scatter <dimension_map = [0, 1, 2]> unique_indices(false) ins(%{{.*}}, %{{.*}} : tensor<?xf32>, tensor<?x3xi32>) outs(%{{.*}} : tensor<10x8x6xf32>) {
// CHECK:      ^bb0(%arg3: f32, %arg4: f32):
// CHECK:        tm_tensor.yield %arg3 : f32
// CHECK:      } -> tensor<10x8x6xf32>
func.func @scatter_src_i32_index(%arg0: !torch.vtensor<[10,8,6],f32>, %arg1: !torch.vtensor<[2,4,3],si32>, %arg2: !torch.vtensor<[5,8,6],f32>) -> !torch.vtensor<[10,8,6],f32> {
  %int0 = torch.constant.int 0
  %0 = torch.aten.scatter.src %arg0, %int0, %arg1, %arg2 : !torch.vtensor<[10,8,6],f32>, !torch.int, !torch.vtensor<[2,4,3],si32>, !torch.vtensor<[5,8,6],f32> -> !torch.vtensor<[10,8,6],f32>
  return %0 : !torch.vtensor<[10,8,6],f32>
}

// -----

// CHECK-LABEL: @scatter_src_dim2
// CHECK: tm_tensor.scatter <dimension_map = [0, 1, 2, 3]> unique_indices(false) ins(%{{.*}}, %{{.*}} : tensor<?xf32>, tensor<?x4xi64>) outs(%{{.*}} : tensor<2x2x5x8xf32>) {
// CHECK:      ^bb0(%arg3: f32, %arg4: f32):
// CHECK:        tm_tensor.yield %arg3 : f32
// CHECK:      } -> tensor<2x2x5x8xf32>
func.func @scatter_src_dim2(%arg0: !torch.vtensor<[2,2,5,8],f32>, %arg1: !torch.vtensor<[2,2,1,8],si64>, %arg2: !torch.vtensor<[2,2,1,8],f32>) -> !torch.vtensor<[2,2,5,8],f32> {
  %int2 = torch.constant.int 2
  %0 = torch.aten.scatter.src %arg0, %int2, %arg1, %arg2 : !torch.vtensor<[2,2,5,8],f32>, !torch.int, !torch.vtensor<[2,2,1,8],si64>, !torch.vtensor<[2,2,1,8],f32> -> !torch.vtensor<[2,2,5,8],f32>
  return %0 : !torch.vtensor<[2,2,5,8],f32>
}

// -----

// CHECK-LABEL: @index_put_negative_index
// CHECK:         %[[NEG:.*]] = torch.aten.lt.Scalar %arg1, %{{.*}} : !torch.vtensor<[2],si64>, !torch.int -> !torch.vtensor<[2],i1>
// CHECK:         %[[WRAPPED:.*]] = torch.aten.add.Scalar %arg1, %{{.*}}, %{{.*}} : !torch.vtensor<[2],si64>, !torch.int, !torch.int -> !torch.vtensor<[2],si64>
// CHECK:         %[[INDEX:.*]] = torch.aten.where.self %[[NEG]], %[[WRAPPED]], %arg1
// CHECK:         torch.aten.broadcast_to %[[INDEX]]
// CHECK:         tm_tensor.scatter
func.func @index_put_negative_index(%arg0: !torch.vtensor<[5,4],f32>, %arg1: !torch.vtensor<[2],si64>, %arg2: !torch.vtensor<[2,4],f32>) -> !torch.vtensor<[5,4],f32> {
  %false = torch.constant.bool false
  %0 = torch.prim.ListConstruct %arg1 : (!torch.vtensor<[2],si64>) -> !torch.list<vtensor>
  %1 = torch.aten.index_put.hacked_twin %arg0, %0, %arg2, %false : !torch.vtensor<[5,4],f32>, !torch.list<vtensor>, !torch.vtensor<[2,4],f32>, !torch.bool -> !torch.vtensor<[5,4],f32>
  return %1 : !torch.vtensor<[5,4],f32>
}

// -----

// With sizes known only at runtime, the first index gives the broadcast size,
// and the second one replaces it where it is 1, also by 0:
// rows + (cols - rows) * (rows == 1). Both sizes must be that size or 1. The
// values and the indices broadcast to that size.
// CHECK-LABEL: @index_put_dynamic_index_sizes
// CHECK:         %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK:         %[[ROWS:.+]] = torch.aten.size.int %arg1, %{{.+}} : !torch.vtensor<[?],si64>, !torch.int -> !torch.int
// CHECK:         %[[COLS:.+]] = torch.aten.size.int %arg2, %{{.+}} : !torch.vtensor<[?],si64>, !torch.int -> !torch.int
// CHECK-NEXT:    %[[IS_ONE:.+]] = torch.aten.eq.int %[[ROWS]], %[[ONE]] :
// CHECK-NEXT:    %[[DIFFERENCE:.+]] = torch.aten.sub.int %[[COLS]], %[[ROWS]] :
// CHECK-NEXT:    %[[IS_ONE_INT:.+]] = torch.aten.Int.bool %[[IS_ONE]] :
// CHECK-NEXT:    %[[STEP:.+]] = torch.aten.mul.int %[[DIFFERENCE]], %[[IS_ONE_INT]] :
// CHECK-NEXT:    %[[SIZE:.+]] = torch.aten.add.int %[[ROWS]], %[[STEP]] :
// CHECK-NEXT:    torch.aten.eq.int %[[ROWS]], %[[SIZE]] :
// CHECK:         torch.aten.eq.int %[[COLS]], %[[SIZE]] :
// CHECK:         torch.runtime.assert %{{.+}}, "tensors are not broadcast compatible"
// CHECK:         %[[SIZES:.+]] = torch.prim.ListConstruct %[[SIZE]] :
// CHECK-NEXT:    torch.aten.broadcast_to %arg3, %[[SIZES]] :
// CHECK-NOT:     "tensors are not broadcast compatible"
// CHECK:         %[[INDEX_SIZES:.+]] = torch.prim.ListConstruct %[[SIZE]] :
// CHECK-NEXT:    torch.aten.broadcast_to %{{.+}}, %[[INDEX_SIZES]] :
func.func @index_put_dynamic_index_sizes(%input: !torch.vtensor<[4,5],f32>, %rows: !torch.vtensor<[?],si64>, %cols: !torch.vtensor<[?],si64>, %values: !torch.vtensor<[?],f32>) -> !torch.vtensor<[4,5],f32> {
  %false = torch.constant.bool false
  %indices = torch.prim.ListConstruct %rows, %cols : (!torch.vtensor<[?],si64>, !torch.vtensor<[?],si64>) -> !torch.list<vtensor>
  %0 = torch.aten.index_put.hacked_twin %input, %indices, %values, %false : !torch.vtensor<[4,5],f32>, !torch.list<vtensor>, !torch.vtensor<[?],f32>, !torch.bool -> !torch.vtensor<[4,5],f32>
  return %0 : !torch.vtensor<[4,5],f32>
}

// -----

// CHECK-LABEL: @sort_ui8
// CHECK:         tm_tensor.sort dimension(0) outs(%{{.*}}, %{{.*}} : tensor<?xi8>, tensor<?xi64>) {
// CHECK:         ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i8, %{{.*}}: i64, %{{.*}}: i64):
// CHECK:           arith.cmpi ule, %[[LHS]], %[[RHS]] : i8
func.func @sort_ui8(%arg0: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[?],ui8> {
  %int0 = torch.constant.int 0
  %false = torch.constant.bool false
  %values, %indices = torch.aten.sort %arg0, %int0, %false : !torch.vtensor<[?],ui8>, !torch.int, !torch.bool -> !torch.vtensor<[?],ui8>, !torch.vtensor<[?],si64>
  return %values : !torch.vtensor<[?],ui8>
}

// -----

// CHECK-LABEL: @kthvalue_ui8
// CHECK:         tm_tensor.topk dimension(0) ins(%{{.*}} : tensor<?xi8>) outs(%{{.*}}, %{{.*}} : tensor<2xi8>, tensor<2xi32>) {
// CHECK:         ^bb0(%[[LHS:.*]]: i8, %[[RHS:.*]]: i8):
// CHECK:           arith.cmpi ult, %[[LHS]], %[[RHS]] : i8
func.func @kthvalue_ui8(%arg0: !torch.vtensor<[?],ui8>) -> !torch.vtensor<[],ui8> {
  %int2 = torch.constant.int 2
  %int0 = torch.constant.int 0
  %false = torch.constant.bool false
  %values, %indices = torch.aten.kthvalue %arg0, %int2, %int0, %false : !torch.vtensor<[?],ui8>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[],ui8>, !torch.vtensor<[],si64>
  return %values : !torch.vtensor<[],ui8>
}

// -----

// With include_self=false, the self positions are first filled with the
// smallest ui8 value, which is 0.
// CHECK-LABEL: @scatter_reduce_amax_ui8
// CHECK:         tensor.insert_slice
// CHECK:         %[[INIT:.*]] = arith.constant 0 : i8
// CHECK:         %[[FILL:.*]] = linalg.fill ins(%[[INIT]] : i8)
// CHECK:         %[[SELF:.*]] = tm_tensor.scatter {{.*}} ins(%[[FILL]], %{{.*}} : tensor<?xi8>, tensor<?x1xi64>)
// CHECK:         tm_tensor.scatter {{.*}} outs(%[[SELF]] : tensor<10xi8>) {
// CHECK:         ^bb0(%[[UPDATE:.*]]: i8, %[[CURRENT:.*]]: i8):
// CHECK:           arith.maxui %[[UPDATE]], %[[CURRENT]] : i8
func.func @scatter_reduce_amax_ui8(%arg0: !torch.vtensor<[10],ui8>, %arg1: !torch.vtensor<[4],si64>, %arg2: !torch.vtensor<[4],ui8>) -> !torch.vtensor<[10],ui8> {
  %int0 = torch.constant.int 0
  %str = torch.constant.str "amax"
  %false = torch.constant.bool false
  %0 = torch.aten.scatter_reduce.two %arg0, %int0, %arg1, %arg2, %str, %false : !torch.vtensor<[10],ui8>, !torch.int, !torch.vtensor<[4],si64>, !torch.vtensor<[4],ui8>, !torch.str, !torch.bool -> !torch.vtensor<[10],ui8>
  return %0 : !torch.vtensor<[10],ui8>
}

// -----

// With include_self=false, the self positions are first filled with the
// largest ui8 value, 255, which prints as -1.
// CHECK-LABEL: @scatter_reduce_amin_ui8
// CHECK:         tensor.insert_slice
// CHECK:         %[[INIT:.*]] = arith.constant -1 : i8
// CHECK:         %[[FILL:.*]] = linalg.fill ins(%[[INIT]] : i8)
// CHECK:         %[[SELF:.*]] = tm_tensor.scatter {{.*}} ins(%[[FILL]], %{{.*}} : tensor<?xi8>, tensor<?x1xi64>)
// CHECK:         tm_tensor.scatter {{.*}} outs(%[[SELF]] : tensor<10xi8>) {
// CHECK:         ^bb0(%[[UPDATE:.*]]: i8, %[[CURRENT:.*]]: i8):
// CHECK:           arith.minui %[[UPDATE]], %[[CURRENT]] : i8
func.func @scatter_reduce_amin_ui8(%arg0: !torch.vtensor<[10],ui8>, %arg1: !torch.vtensor<[4],si64>, %arg2: !torch.vtensor<[4],ui8>) -> !torch.vtensor<[10],ui8> {
  %int0 = torch.constant.int 0
  %str = torch.constant.str "amin"
  %false = torch.constant.bool false
  %0 = torch.aten.scatter_reduce.two %arg0, %int0, %arg1, %arg2, %str, %false : !torch.vtensor<[10],ui8>, !torch.int, !torch.vtensor<[4],si64>, !torch.vtensor<[4],ui8>, !torch.str, !torch.bool -> !torch.vtensor<[10],ui8>
  return %0 : !torch.vtensor<[10],ui8>
}

// -----

// CHECK-LABEL: @scatter_reduce_mean_ui8
// CHECK:         linalg.map { arith.divui } ins(%{{.*}}, %{{.*}} : tensor<10xi8>, tensor<10xi8>)
func.func @scatter_reduce_mean_ui8(%arg0: !torch.vtensor<[10],ui8>, %arg1: !torch.vtensor<[4],si64>, %arg2: !torch.vtensor<[4],ui8>) -> !torch.vtensor<[10],ui8> {
  %int0 = torch.constant.int 0
  %str = torch.constant.str "mean"
  %true = torch.constant.bool true
  %0 = torch.aten.scatter_reduce.two %arg0, %int0, %arg1, %arg2, %str, %true : !torch.vtensor<[10],ui8>, !torch.int, !torch.vtensor<[4],si64>, !torch.vtensor<[4],ui8>, !torch.str, !torch.bool -> !torch.vtensor<[10],ui8>
  return %0 : !torch.vtensor<[10],ui8>
}
