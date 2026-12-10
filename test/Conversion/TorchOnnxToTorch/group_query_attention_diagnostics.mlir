// RUN: torch-mlir-opt %s -split-input-file -verify-diagnostics -convert-torch-onnx-to-torch

// The reasons passed to notifyMatchFailure are not emitted as diagnostics, so
// each case can only check the generic legalization failure. To keep that
// check meaningful, every case is a valid input layout with exactly one
// input changed, so the intended check is the only one that can fail.

// num_heads is not a multiple of kv_num_heads. The key and value have a
// dynamic hidden size and there are no caches, so that no other shape depends
// on kv_num_heads.
func.func @group_query_attention_num_heads_not_multiple(%q: !torch.vtensor<[1,1,24],f32>, %k: !torch.vtensor<[1,1,?],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,1,24],f32> attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.GroupQueryAttention"(%q, %k, %k, %none, %none, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 3 : si64} : (!torch.vtensor<[1,1,24],f32>, !torch.vtensor<[1,1,?],f32>, !torch.vtensor<[1,1,?],f32>, !torch.none, !torch.none, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,1,24],f32>
  return %0 : !torch.vtensor<[1,1,24],f32>
}

// -----

// num_heads is absent, which reads as 0. Separate key and value, so that the
// query holds the num_heads heads alone.
func.func @group_query_attention_num_heads_missing(%q: !torch.vtensor<[1,1,32],f32>, %k: !torch.vtensor<[1,1,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,1,32],f32> attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.GroupQueryAttention"(%q, %k, %k, %none, %none, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64} : (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,1,16],f32>, !torch.none, !torch.none, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,1,32],f32>
  return %0 : !torch.vtensor<[1,1,32],f32>
}

// -----

// kv_num_heads is absent, which reads as 0.
func.func @group_query_attention_kv_num_heads_missing(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// causal is neither 0 nor 1.
func.func @group_query_attention_causal_2(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.causal = 2 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A local window of zero keys.
func.func @group_query_attention_local_window_size_zero(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.local_window_size = 0 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A local window without causal attention.
func.func @group_query_attention_local_window_size_non_causal(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.causal = 0 : si64, torch.onnx.local_window_size = 2 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// qk_output is neither 0, 1 nor 2.
func.func @group_query_attention_qk_output_3(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,4,1,1],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:4 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.qk_output = 3 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,4,1,1],f32>)
  return %0#0, %0#1, %0#2, %0#3 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,4,1,1],f32>
}

// -----

// Only the K cache is quantized.
func.func @group_query_attention_quant_types_differ(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],si8>, %pv: !torch.vtensor<[1,2,0,8],si8>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %s: !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],si8>, !torch.vtensor<[1,2,1,8],si8>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %none, %none, %s, %s) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.k_quant_type = "PER_TENSOR", torch.onnx.kv_cache_bit_width = 8 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],si8>, !torch.vtensor<[1,2,0,8],si8>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],si8>, !torch.vtensor<[1,2,1,8],si8>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],si8>, !torch.vtensor<[1,2,1,8],si8>
}

// -----

// A v_quant_type that onnxruntime does not know, also with an unquantized
// K cache.
func.func @group_query_attention_v_quant_type_invalid(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.v_quant_type = "PER_ROW"} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// An f16 k_scale, which onnxruntime does not register, also with an
// unquantized cache that ignores it.
func.func @group_query_attention_k_scale_f16_unquantized(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %ks: !torch.vtensor<[1],f16>, %vs: !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %none, %none, %ks, %vs) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],f16>, !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// present_value shorter than the past cache, with a dynamic present_key.
func.func @group_query_attention_present_value_shorter_than_past(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,4,8],f32>, %pv: !torch.vtensor<[1,2,4,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,3,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,3,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,3,8],f32>
}

// -----

// A past_value of 3 rows for a past_key of 2 rows. The present caches are
// dynamic.
func.func @group_query_attention_past_value_length_mismatch(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,2,8],f32>, %pv: !torch.vtensor<[1,2,3,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,?,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,2,8],f32>, !torch.vtensor<[1,2,3,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,?,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,?,8],f32>
}

// -----

// A windowed present_value longer than the past cache, with a dynamic
// present_key.
func.func @group_query_attention_sliding_window_cache_present_value_too_long(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,4,8],f32>, %pv: !torch.vtensor<[1,2,4,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,5,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.local_window_size = 2 : si64, torch.onnx.sliding_window_cache = 1 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,5,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,5,8],f32>
}

// -----

// A present cache longer than the past one, but not by the 1 new row.
func.func @group_query_attention_present_longer_than_past_and_key(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,2,8],f32>, %pv: !torch.vtensor<[1,2,2,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,2,8],f32>, !torch.vtensor<[1,2,2,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>
}

// -----

// attention_bias with 4 columns, but total_sequence_length is the sequence
// length 1 without a past cache.
func.func @group_query_attention_attention_bias_wrong_total_length(%qkv: !torch.vtensor<[1,1,64],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %bias: !torch.vtensor<[1,1,1,4],f32>) -> !torch.vtensor<[1,1,32],f32> attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %none, %none, %sk, %tsl, %none, %none, %none, %bias) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1,1,1,4],f32>) -> !torch.vtensor<[1,1,32],f32>
  return %0 : !torch.vtensor<[1,1,32],f32>
}

// -----

// attention_bias with 6 columns, but total_sequence_length is at most the
// 4 rows of the fixed-capacity caches.
func.func @group_query_attention_attention_bias_longer_than_present(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,4,8],f32>, %pv: !torch.vtensor<[1,2,4,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %bias: !torch.vtensor<[1,1,1,6],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %bias) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1,1,1,6],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>
}

// -----

// attention_bias with 4 columns for present caches that grow from 4 to 5
// rows, which hold the total_sequence_length = 5 rows that the bias spans.
func.func @group_query_attention_attention_bias_shorter_than_growing_present(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,4,8],f32>, %pv: !torch.vtensor<[1,2,4,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %bias: !torch.vtensor<[1,1,1,4],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %bias) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1,1,1,4],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>
}

// -----

// do_rotary=1 with a cos_cache of 2 positions for the 4 positions of a
// sequence without a past cache.
func.func @group_query_attention_rotary_cos_cache_too_few_positions(%qkv: !torch.vtensor<[1,4,128],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[1,4,64],f32> attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %none, %none, %sk, %tsl, %cos, %cos) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,4,128],f32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[1,4,64],f32>
  return %0 : !torch.vtensor<[1,4,64],f32>
}

// -----

// Rotary caches for a head size of 8, which onnxruntime checks also with
// do_rotary=0.
func.func @group_query_attention_rotary_caches_without_rotary_head_size_not_multiple_of_16(%qkv: !torch.vtensor<[1,1,64],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[2,4],f32>) -> !torch.vtensor<[1,1,32],f32> attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %none, %none, %sk, %tsl, %cos, %cos) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],f32>) -> !torch.vtensor<[1,1,32],f32>
  return %0 : !torch.vtensor<[1,1,32],f32>
}

// -----

// An si64 seqlens_k, but onnxruntime registers int32 lengths only.
func.func @group_query_attention_seqlens_k_si64(%qkv: !torch.vtensor<[1,1,64],f32>, %sk: !torch.vtensor<[1],si64>, %tsl: !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,1,32],f32> attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %none, %none, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],si64>, !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,1,32],f32>
  return %0 : !torch.vtensor<[1,1,32],f32>
}

// -----

// num_heads given as a string.
func.func @group_query_attention_num_heads_string(%qkv: !torch.vtensor<[1,1,64],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,1,32],f32> attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %none, %none, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = "4"} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,1,32],f32>
  return %0 : !torch.vtensor<[1,1,32],f32>
}

// -----

// A !torch.int in the place of the past_key tensor.
func.func @group_query_attention_past_key_not_a_tensor(%qkv: !torch.vtensor<[1,1,64],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %n: !torch.int) -> !torch.vtensor<[1,1,32],f32> attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %n, %none, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.int, !torch.none, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,1,32],f32>
  return %0 : !torch.vtensor<[1,1,32],f32>
}

// -----

// A 17th input, such as query_seqlens of onnxruntime 1.32, which the lowering
// would otherwise ignore.
func.func @group_query_attention_too_many_operands(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %qs: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %none, %none, %none, %none, %none, %none, %qs) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A 4-bit past_key whose packed head size is dynamic, which unpacking needs
// statically. The present caches may be dynamic.
func.func @group_query_attention_int4_past_key_dynamic_head_size(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,?],ui8>, %pv: !torch.vtensor<[1,2,0,4],ui8>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %s: !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,?],ui8>, !torch.vtensor<[1,2,1,?],ui8>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %none, %none, %s, %s) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.k_quant_type = "PER_TENSOR", torch.onnx.v_quant_type = "PER_TENSOR", torch.onnx.kv_cache_bit_width = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,?],ui8>, !torch.vtensor<[1,2,0,4],ui8>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,?],ui8>, !torch.vtensor<[1,2,1,?],ui8>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,?],ui8>, !torch.vtensor<[1,2,1,?],ui8>
}

// -----

// kv_cache_bit_width without a quantized cache.
func.func @group_query_attention_kv_cache_bit_width_without_quantization(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.kv_cache_bit_width = 8 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A 2-bit quantized cache, which onnxruntime does not support. The caches
// hold four 2-bit values per byte, so that only the bit width is invalid.
func.func @group_query_attention_kv_cache_bit_width_2(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,2],ui8>, %pv: !torch.vtensor<[1,2,0,2],ui8>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %s: !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,2],ui8>, !torch.vtensor<[1,2,1,2],ui8>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %none, %none, %s, %s) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.k_quant_type = "PER_TENSOR", torch.onnx.v_quant_type = "PER_TENSOR", torch.onnx.kv_cache_bit_width = 2 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,2],ui8>, !torch.vtensor<[1,2,0,2],ui8>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,2],ui8>, !torch.vtensor<[1,2,1,2],ui8>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,2],ui8>, !torch.vtensor<[1,2,1,2],ui8>
}

// -----

// sliding_window_cache without a local window, for caches of capacity 4.
func.func @group_query_attention_sliding_window_cache_without_window(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,4,8],f32>, %pv: !torch.vtensor<[1,2,4,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.sliding_window_cache = 1 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>
}

// -----

// query is absent.
func.func @group_query_attention_query_none(%pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%none, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.none, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// Only one of key and value is absent. The output has a dynamic hidden size
// and there are no caches, so that the query also reads as packed Q, K and V,
// with a head size of 8.
func.func @group_query_attention_key_none_value_present(%q: !torch.vtensor<[1,1,64],f32>, %v: !torch.vtensor<[1,1,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,1,?],f32> attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.GroupQueryAttention"(%q, %none, %v, %none, %none, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.vtensor<[1,1,16],f32>, !torch.none, !torch.none, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,1,?],f32>
  return %0 : !torch.vtensor<[1,1,?],f32>
}

// -----

// Only one of past_key and past_value is absent.
func.func @group_query_attention_past_key_none(%qkv: !torch.vtensor<[1,1,64],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %none, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// Missing seqlens_k.
func.func @group_query_attention_seqlens_k_none(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %none, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.none, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// total_sequence_length is absent.
func.func @group_query_attention_total_sequence_length_none(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %none) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.none) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A seqlens_k of unknown rank.
func.func @group_query_attention_seqlens_k_unranked(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<*,si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<*,si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A seqlens_k with one element for a batch of 2.
func.func @group_query_attention_seqlens_k_wrong_size(%qkv: !torch.vtensor<[2,1,64],f32>, %pk: !torch.vtensor<[2,2,0,8],f32>, %pv: !torch.vtensor<[2,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,1,32],f32>, !torch.vtensor<[2,2,1,8],f32>, !torch.vtensor<[2,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[2,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[2,2,0,8],f32>, !torch.vtensor<[2,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,1,32],f32>, !torch.vtensor<[2,2,1,8],f32>, !torch.vtensor<[2,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,1,32],f32>, !torch.vtensor<[2,2,1,8],f32>, !torch.vtensor<[2,2,1,8],f32>
}

// -----

// A rank-0 seqlens_k for a batch of 1, which onnxruntime rejects.
func.func @group_query_attention_seqlens_k_rank_0(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A seqlens_k of shape [2, 2] for a batch of 4: four elements, but dims that
// are neither 1 nor the batch.
func.func @group_query_attention_seqlens_k_wrong_dims(%qkv: !torch.vtensor<[4,1,64],f32>, %pk: !torch.vtensor<[4,2,0,8],f32>, %pv: !torch.vtensor<[4,2,0,8],f32>, %sk: !torch.vtensor<[2,2],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[4,1,32],f32>, !torch.vtensor<[4,2,1,8],f32>, !torch.vtensor<[4,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[4,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[4,2,0,8],f32>, !torch.vtensor<[4,2,0,8],f32>, !torch.vtensor<[2,2],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[4,1,32],f32>, !torch.vtensor<[4,2,1,8],f32>, !torch.vtensor<[4,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[4,1,32],f32>, !torch.vtensor<[4,2,1,8],f32>, !torch.vtensor<[4,2,1,8],f32>
}

// -----

// A total_sequence_length with two elements.
func.func @group_query_attention_total_sequence_length_wrong_size(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[2],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A total_sequence_length of rank 2, which onnxruntime rejects although it
// holds one element.
func.func @group_query_attention_total_sequence_length_rank_2(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1,1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1,1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// The fused per-head Q/K norm, which the onnxruntime CPU kernel rejects too.
func.func @group_query_attention_q_norm_weight(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %w: !torch.vtensor<[8],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %none, %none, %none, %none, %w, %w) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[8],f32>, !torch.vtensor<[8],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A quantized cache without k_scale and v_scale.
func.func @group_query_attention_quantized_without_scales(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],si8>, %pv: !torch.vtensor<[1,2,0,8],si8>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],si8>, !torch.vtensor<[1,2,1,8],si8>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.k_quant_type = "PER_TENSOR", torch.onnx.v_quant_type = "PER_TENSOR", torch.onnx.kv_cache_bit_width = 8 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],si8>, !torch.vtensor<[1,2,0,8],si8>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],si8>, !torch.vtensor<[1,2,1,8],si8>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],si8>, !torch.vtensor<[1,2,1,8],si8>
}

// -----

// A quantized cache with k_scale but without v_scale.
func.func @group_query_attention_v_scale_none(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],si8>, %pv: !torch.vtensor<[1,2,0,8],si8>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %ks: !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],si8>, !torch.vtensor<[1,2,1,8],si8>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %none, %none, %ks, %none) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.k_quant_type = "PER_TENSOR", torch.onnx.v_quant_type = "PER_TENSOR", torch.onnx.kv_cache_bit_width = 8 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],si8>, !torch.vtensor<[1,2,0,8],si8>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],f32>, !torch.none) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],si8>, !torch.vtensor<[1,2,1,8],si8>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],si8>, !torch.vtensor<[1,2,1,8],si8>
}

// -----

// A present_key and present_value that are not tensors.
func.func @group_query_attention_result_not_tensor(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.int, !torch.int) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.int, !torch.int)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.int, !torch.int
}

// -----

// A fifth tensor output, after an omitted output_qk.
func.func @group_query_attention_five_outputs(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,1,32],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:5 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.none, !torch.vtensor<[1,1,32],f32>)
  return %0#0, %0#1, %0#2, %0#4 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,1,32],f32>
}

// -----

// An output of 16 values per token instead of num_heads * head_size = 32.
func.func @group_query_attention_output_wrong_hidden(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// An output_qk of rank 3.
func.func @group_query_attention_output_qk_rank_3(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,4,1],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:4 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.qk_output = 1 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,4,1],f32>)
  return %0#0, %0#1, %0#2, %0#3 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,4,1],f32>
}

// -----

// Without a past cache and without present caches, an output_qk of 4
// columns for a sequence of 1.
func.func @group_query_attention_output_qk_length_without_past(%qkv: !torch.vtensor<[1,1,64],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,4,1,4],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:4 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %none, %none, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.qk_output = 1 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.none, !torch.none, !torch.vtensor<[1,4,1,4],f32>)
  return %0#0, %0#3 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,4,1,4],f32>
}

// -----

// present_key without present_value.
func.func @group_query_attention_present_key_only(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.none)
  return %0#0, %0#1 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// qk_output without an output_qk output.
func.func @group_query_attention_qk_output_without_output_qk(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.qk_output = 1 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A quantized cache without present outputs.
func.func @group_query_attention_quantized_without_presents(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],si8>, %pv: !torch.vtensor<[1,2,0,8],si8>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %s: !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,1,32],f32> attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %none, %none, %s, %s) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.k_quant_type = "PER_TENSOR", torch.onnx.v_quant_type = "PER_TENSOR", torch.onnx.kv_cache_bit_width = 8 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],si8>, !torch.vtensor<[1,2,0,8],si8>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,1,32],f32>
  return %0 : !torch.vtensor<[1,1,32],f32>
}

// -----

// sliding_window_cache without a past cache, for present caches of 1 row.
func.func @group_query_attention_sliding_window_cache_without_past(%qkv: !torch.vtensor<[1,1,64],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %none, %none, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.local_window_size = 1 : si64, torch.onnx.sliding_window_cache = 1 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// sliding_window_cache with qk_output, which onnxruntime does not implement.
func.func @group_query_attention_sliding_window_cache_qk_output(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,4,8],f32>, %pv: !torch.vtensor<[1,2,4,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,4,1,?],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:4 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.local_window_size = 2 : si64, torch.onnx.sliding_window_cache = 1 : si64, torch.onnx.qk_output = 1 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,4,1,?],f32>)
  return %0#0, %0#1, %0#2, %0#3 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,4,1,?],f32>
}

// -----

// sliding_window_cache with an empty key, which onnxruntime does not support.
func.func @group_query_attention_sliding_window_cache_empty_key(%q: !torch.vtensor<[1,1,32],f32>, %k: !torch.vtensor<[1,0,16],f32>, %pk: !torch.vtensor<[1,2,4,8],f32>, %pv: !torch.vtensor<[1,2,4,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%q, %k, %k, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.local_window_size = 2 : si64, torch.onnx.sliding_window_cache = 1 : si64} : (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,0,16],f32>, !torch.vtensor<[1,0,16],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>
}

// -----

// sliding_window_cache with a past capacity of 2 and a local window of 4.
func.func @group_query_attention_sliding_window_cache_capacity_below_window(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,2,8],f32>, %pv: !torch.vtensor<[1,2,2,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,2,8],f32>, !torch.vtensor<[1,2,2,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.local_window_size = 4 : si64, torch.onnx.sliding_window_cache = 1 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,2,8],f32>, !torch.vtensor<[1,2,2,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,2,8],f32>, !torch.vtensor<[1,2,2,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,2,8],f32>, !torch.vtensor<[1,2,2,8],f32>
}

// -----

// An int8 sliding_window_cache with a head size of 8. onnxruntime moves its
// rows in 16-byte vectors.
func.func @group_query_attention_sliding_window_cache_int8_head_size(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,4,8],si8>, %pv: !torch.vtensor<[1,2,4,8],si8>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %s: !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],si8>, !torch.vtensor<[1,2,4,8],si8>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %none, %none, %s, %s) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.local_window_size = 2 : si64, torch.onnx.sliding_window_cache = 1 : si64, torch.onnx.k_quant_type = "PER_TENSOR", torch.onnx.v_quant_type = "PER_TENSOR", torch.onnx.kv_cache_bit_width = 8 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,4,8],si8>, !torch.vtensor<[1,2,4,8],si8>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],si8>, !torch.vtensor<[1,2,4,8],si8>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],si8>, !torch.vtensor<[1,2,4,8],si8>
}

// -----

// An int4 sliding_window_cache with a head size of 16, packed into 8 bytes.
// onnxruntime moves its rows in 16-byte vectors.
func.func @group_query_attention_sliding_window_cache_int4_head_size(%qkv: !torch.vtensor<[1,1,128],f32>, %pk: !torch.vtensor<[1,2,4,8],ui8>, %pv: !torch.vtensor<[1,2,4,8],ui8>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %s: !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,4,8],ui8>, !torch.vtensor<[1,2,4,8],ui8>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %none, %none, %s, %s) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.local_window_size = 2 : si64, torch.onnx.sliding_window_cache = 1 : si64, torch.onnx.k_quant_type = "PER_TENSOR", torch.onnx.v_quant_type = "PER_TENSOR", torch.onnx.kv_cache_bit_width = 4 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,4,8],ui8>, !torch.vtensor<[1,2,4,8],ui8>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,4,8],ui8>, !torch.vtensor<[1,2,4,8],ui8>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,4,8],ui8>, !torch.vtensor<[1,2,4,8],ui8>
}

// -----

// A query with a dynamic hidden size. The query holds a single head, so that
// the head count divides its hidden size even when it is unknown.
func.func @group_query_attention_query_dynamic_hidden(%q: !torch.vtensor<[1,1,?],f32>, %k: !torch.vtensor<[1,1,8],f32>, %pk: !torch.vtensor<[1,1,0,8],f32>, %pv: !torch.vtensor<[1,1,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,8],f32>, !torch.vtensor<[1,1,1,8],f32>, !torch.vtensor<[1,1,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%q, %k, %k, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 1 : si64, torch.onnx.num_heads = 1 : si64} : (!torch.vtensor<[1,1,?],f32>, !torch.vtensor<[1,1,8],f32>, !torch.vtensor<[1,1,8],f32>, !torch.vtensor<[1,1,0,8],f32>, !torch.vtensor<[1,1,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,8],f32>, !torch.vtensor<[1,1,1,8],f32>, !torch.vtensor<[1,1,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,8],f32>, !torch.vtensor<[1,1,1,8],f32>, !torch.vtensor<[1,1,1,8],f32>
}

// -----

// A packed query whose hidden size is not a multiple of its 8 heads. The
// output has a dynamic hidden size and there are no caches, so that no other
// shape depends on the head size.
func.func @group_query_attention_query_hidden_not_multiple(%qkv: !torch.vtensor<[1,1,68],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,1,?],f32> attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %none, %none, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,68],f32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,1,?],f32>
  return %0 : !torch.vtensor<[1,1,?],f32>
}

// -----

// A key of 12 values per token instead of kv_num_heads * head_size = 16.
func.func @group_query_attention_key_hidden_mismatch(%q: !torch.vtensor<[1,1,32],f32>, %k: !torch.vtensor<[1,1,12],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%q, %k, %k, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,1,12],f32>, !torch.vtensor<[1,1,12],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A key with more tokens than the query.
func.func @group_query_attention_key_sequence_mismatch(%q: !torch.vtensor<[1,1,32],f32>, %k: !torch.vtensor<[1,2,16],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%q, %k, %k, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,16],f32>, !torch.vtensor<[1,2,16],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A value with more tokens than the key.
func.func @group_query_attention_value_sequence_mismatch(%q: !torch.vtensor<[1,1,32],f32>, %k: !torch.vtensor<[1,1,16],f32>, %v: !torch.vtensor<[1,2,16],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%q, %k, %v, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,16],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A key with a batch of 2 for a batch of 1.
func.func @group_query_attention_key_wrong_batch(%q: !torch.vtensor<[1,1,32],f32>, %k: !torch.vtensor<[2,1,16],f32>, %v: !torch.vtensor<[1,1,16],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%q, %k, %v, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[2,1,16],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// An empty key without a past cache to share.
func.func @group_query_attention_empty_key_without_past(%q: !torch.vtensor<[1,1,32],f32>, %k: !torch.vtensor<[1,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%q, %k, %k, %none, %none, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,0,16],f32>, !torch.vtensor<[1,0,16],f32>, !torch.none, !torch.none, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A head size of 4, which onnxruntime rejects: head sizes are multiples of 8.
func.func @group_query_attention_head_size_not_multiple_of_8(%qkv: !torch.vtensor<[1,1,32],f32>, %pk: !torch.vtensor<[1,2,0,4],f32>, %pv: !torch.vtensor<[1,2,0,4],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,1,4],f32>, !torch.vtensor<[1,2,1,4],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,32],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,4],f32>, !torch.vtensor<[1,2,0,4],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,1,4],f32>, !torch.vtensor<[1,2,1,4],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,1,4],f32>, !torch.vtensor<[1,2,1,4],f32>
}

// -----

// An f16 past cache for an f32 query.
func.func @group_query_attention_past_key_wrong_dtype(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f16>, %pv: !torch.vtensor<[1,2,0,8],f16>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f16>, !torch.vtensor<[1,2,0,8],f16>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// Without a past cache, present caches of 4 rows for a sequence of 1.
func.func @group_query_attention_present_length_without_past(%qkv: !torch.vtensor<[1,1,64],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %none, %none, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>
}

// -----

// An output_qk of 6 columns for fixed-capacity caches of 4 rows.
func.func @group_query_attention_output_qk_longer_than_present(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,4,8],f32>, %pv: !torch.vtensor<[1,2,4,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,4,1,6],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:4 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.qk_output = 1 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,4,1,6],f32>)
  return %0#0, %0#1, %0#2, %0#3 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,4,1,6],f32>
}

// -----

// An output_qk of 4 columns for present caches that grow from 4 to 5 rows,
// which hold the total_sequence_length = 5 rows that output_qk spans.
func.func @group_query_attention_output_qk_shorter_than_growing_present(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,4,8],f32>, %pv: !torch.vtensor<[1,2,4,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,4,1,4],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:4 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.qk_output = 1 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,4,1,4],f32>)
  return %0#0, %0#1, %0#2, %0#3 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,4,1,4],f32>
}

// -----

// A PER_TENSOR k_scale with two elements.
func.func @group_query_attention_k_scale_wrong_size(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],si8>, %pv: !torch.vtensor<[1,2,0,8],si8>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %ks: !torch.vtensor<[2],f32>, %vs: !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],si8>, !torch.vtensor<[1,2,1,8],si8>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %none, %none, %ks, %vs) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.k_quant_type = "PER_TENSOR", torch.onnx.v_quant_type = "PER_TENSOR", torch.onnx.kv_cache_bit_width = 8 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],si8>, !torch.vtensor<[1,2,0,8],si8>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[2],f32>, !torch.vtensor<[1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],si8>, !torch.vtensor<[1,2,1,8],si8>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],si8>, !torch.vtensor<[1,2,1,8],si8>
}

// -----

// An attention_bias with 2 heads, neither 1 nor num_heads.
func.func @group_query_attention_attention_bias_wrong_heads(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %bias: !torch.vtensor<[1,2,1,1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %bias) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1,2,1,1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// An attention_bias with a batch of 2 for a batch of 1.
func.func @group_query_attention_attention_bias_wrong_batch(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %bias: !torch.vtensor<[2,1,1,1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %bias) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.vtensor<[2,1,1,1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// An attention_bias with 2 rows for a sequence of 1.
func.func @group_query_attention_attention_bias_wrong_sequence(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %bias: !torch.vtensor<[1,1,2,1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %bias) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1,1,2,1],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// A head_sink with 3 values for 4 heads.
func.func @group_query_attention_head_sink_wrong_size(%qkv: !torch.vtensor<[1,1,64],f32>, %pk: !torch.vtensor<[1,2,0,8],f32>, %pv: !torch.vtensor<[1,2,0,8],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %sink: !torch.vtensor<[3],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %none, %none, %none, %none, %sink) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[3],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// position_ids of rank 1.
func.func @group_query_attention_position_ids_rank_1(%qkv: !torch.vtensor<[1,1,128],f32>, %pk: !torch.vtensor<[1,2,0,16],f32>, %pv: !torch.vtensor<[1,2,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[2,8],f32>, %ids: !torch.vtensor<[1],si64>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %cos, %cos, %ids) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[1],si64>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// position_ids with a batch of 2 for a batch of 1.
func.func @group_query_attention_position_ids_wrong_batch(%qkv: !torch.vtensor<[1,1,128],f32>, %pk: !torch.vtensor<[1,2,0,16],f32>, %pv: !torch.vtensor<[1,2,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[2,8],f32>, %ids: !torch.vtensor<[2,1],si64>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %cos, %cos, %ids) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,1],si64>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// si32 position_ids.
func.func @group_query_attention_position_ids_si32(%qkv: !torch.vtensor<[1,1,128],f32>, %pk: !torch.vtensor<[1,2,0,16],f32>, %pv: !torch.vtensor<[1,2,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[2,8],f32>, %ids: !torch.vtensor<[1,1],si32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %cos, %cos, %ids) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[1,1],si32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// position_ids of 1 position for a sequence of 2.
func.func @group_query_attention_position_ids_too_short(%qkv: !torch.vtensor<[1,2,128],f32>, %pk: !torch.vtensor<[1,2,0,16],f32>, %pv: !torch.vtensor<[1,2,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[4,8],f32>, %ids: !torch.vtensor<[1,1],si64>) -> (!torch.vtensor<[1,2,64],f32>, !torch.vtensor<[1,2,2,16],f32>, !torch.vtensor<[1,2,2,16],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %cos, %cos, %ids) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,2,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[4,8],f32>, !torch.vtensor<[4,8],f32>, !torch.vtensor<[1,1],si64>) -> (!torch.vtensor<[1,2,64],f32>, !torch.vtensor<[1,2,2,16],f32>, !torch.vtensor<[1,2,2,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,2,64],f32>, !torch.vtensor<[1,2,2,16],f32>, !torch.vtensor<[1,2,2,16],f32>
}

// -----

// Too few operands: only query is given. This also lacks seqlens_k and
// total_sequence_length, as does any op with fewer than 7 operands.
func.func @group_query_attention_one_operand(%qkv: !torch.vtensor<[1,1,64],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// do_rotary=1 with the 7 non-rotary operands but no cos/sin cache operands.
func.func @group_query_attention_rotary_missing_cache_operands(%qkv: !torch.vtensor<[1,1,128],f32>, %pk: !torch.vtensor<[1,2,0,16],f32>, %pv: !torch.vtensor<[1,2,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// do_rotary=1 but sin_cache is absent.
func.func @group_query_attention_rotary_sin_cache_none(%qkv: !torch.vtensor<[1,1,128],f32>, %pk: !torch.vtensor<[1,2,0,16],f32>, %pv: !torch.vtensor<[1,2,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %cos, %none) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f32>, !torch.none) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// do_rotary=1 with a rank-1 cos_cache, also passed as sin_cache.
func.func @group_query_attention_rotary_cos_cache_rank_1(%qkv: !torch.vtensor<[1,1,128],f32>, %pk: !torch.vtensor<[1,2,0,16],f32>, %pv: !torch.vtensor<[1,2,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[8],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %cos, %cos) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[8],f32>, !torch.vtensor<[8],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// do_rotary=1 with f16 cos_cache and sin_cache for an f32 query.
func.func @group_query_attention_rotary_cos_cache_wrong_dtype(%qkv: !torch.vtensor<[1,1,128],f32>, %pk: !torch.vtensor<[1,2,0,16],f32>, %pv: !torch.vtensor<[1,2,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[2,8],f16>, %sin: !torch.vtensor<[2,8],f16>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %cos, %sin) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f16>, !torch.vtensor<[2,8],f16>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// do_rotary=1 with a cos_cache of 16 columns, also passed as sin_cache, for
// head_size / 2 = 8.
func.func @group_query_attention_rotary_cos_cache_too_wide(%qkv: !torch.vtensor<[1,1,128],f32>, %pk: !torch.vtensor<[1,2,0,16],f32>, %pv: !torch.vtensor<[1,2,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[2,16],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %cos, %cos) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,16],f32>, !torch.vtensor<[2,16],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// do_rotary=1 with a cos_cache of dynamic width, also passed as sin_cache. The
// width gives the rotary dim.
func.func @group_query_attention_rotary_cos_cache_dynamic_width(%qkv: !torch.vtensor<[1,1,128],f32>, %pk: !torch.vtensor<[1,2,0,16],f32>, %pv: !torch.vtensor<[1,2,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[?,?],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %cos, %cos) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[?,?],f32>, !torch.vtensor<[?,?],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// do_rotary=1 with a head size of 24, which onnxruntime rotates only for
// multiples of 16.
func.func @group_query_attention_rotary_head_size_not_multiple_of_16(%qkv: !torch.vtensor<[1,1,192],f32>, %pk: !torch.vtensor<[1,2,0,24],f32>, %pv: !torch.vtensor<[1,2,0,24],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[1,1,96],f32>, !torch.vtensor<[1,2,1,24],f32>, !torch.vtensor<[1,2,1,24],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %cos, %cos) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,192],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,24],f32>, !torch.vtensor<[1,2,0,24],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[1,1,96],f32>, !torch.vtensor<[1,2,1,24],f32>, !torch.vtensor<[1,2,1,24],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,96],f32>, !torch.vtensor<[1,2,1,24],f32>, !torch.vtensor<[1,2,1,24],f32>
}

// -----

// do_rotary=1 with a cos_cache of 4 columns, also passed as sin_cache, which
// onnxruntime rejects: the width is a multiple of 8.
func.func @group_query_attention_rotary_cos_cache_width_not_multiple_of_8(%qkv: !torch.vtensor<[1,1,128],f32>, %pk: !torch.vtensor<[1,2,0,16],f32>, %pv: !torch.vtensor<[1,2,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[2,4],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %cos, %cos) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,4],f32>, !torch.vtensor<[2,4],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// do_rotary=1 with a sin_cache of 2 columns for a cos_cache of 8.
func.func @group_query_attention_rotary_sin_cache_wrong_shape(%qkv: !torch.vtensor<[1,1,128],f32>, %pk: !torch.vtensor<[1,2,0,16],f32>, %pv: !torch.vtensor<[1,2,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[2,8],f32>, %sin: !torch.vtensor<[2,2],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %cos, %sin) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,2],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// The caches have no columns, so there is no rotary dim.
func.func @group_query_attention_rotary_cos_cache_empty(%qkv: !torch.vtensor<[1,1,128],f32>, %pk: !torch.vtensor<[1,2,0,16],f32>, %pv: !torch.vtensor<[1,2,0,16],f32>, %sk: !torch.vtensor<[1],si32>, %tsl: !torch.vtensor<[1],si32>, %cos: !torch.vtensor<[2,0],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%qkv, %none, %none, %pk, %pv, %sk, %tsl, %cos, %cos) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,0],f32>, !torch.vtensor<[2,0],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}
