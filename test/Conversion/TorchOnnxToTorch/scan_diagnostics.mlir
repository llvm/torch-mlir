// RUN: torch-mlir-opt %s -split-input-file -verify-diagnostics -convert-torch-onnx-to-torch

// num_scan_inputs larger than the operand count.
func.func @scan_too_many_scan_inputs(%arg0: !torch.vtensor<[2],f32>, %arg1: !torch.vtensor<[3,2],f32>) -> !torch.vtensor<[2],f32> attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.Scan"(%arg0, %arg1) {torch.onnx.num_scan_inputs = 3 : si64} : (!torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>) -> !torch.vtensor<[2],f32> {
  ^bb0(%arg2: !torch.vtensor<[2],f32>, %arg3: !torch.vtensor<[2],f32>):
    torch.operator_terminator %arg2 : !torch.vtensor<[2],f32>
  }
  return %0 : !torch.vtensor<[2],f32>
}

// -----

// Two states but only one result.
func.func @scan_fewer_results_than_states(%arg0: !torch.vtensor<[2],f32>, %arg1: !torch.vtensor<[2],f32>, %arg2: !torch.vtensor<[3,2],f32>) -> !torch.vtensor<[2],f32> attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.Scan"(%arg0, %arg1, %arg2) {torch.onnx.num_scan_inputs = 1 : si64} : (!torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>) -> !torch.vtensor<[2],f32> {
  ^bb0(%arg3: !torch.vtensor<[2],f32>, %arg4: !torch.vtensor<[2],f32>, %arg5: !torch.vtensor<[2],f32>):
    torch.operator_terminator %arg3 : !torch.vtensor<[2],f32>
  }
  return %0 : !torch.vtensor<[2],f32>
}

// -----

// The body yields two values but the op declares one result.
func.func @scan_body_yield_count_mismatch(%arg0: !torch.vtensor<[2],f32>, %arg1: !torch.vtensor<[3,2],f32>) -> !torch.vtensor<[2],f32> attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.Scan"(%arg0, %arg1) {torch.onnx.num_scan_inputs = 1 : si64} : (!torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>) -> !torch.vtensor<[2],f32> {
  ^bb0(%arg2: !torch.vtensor<[2],f32>, %arg3: !torch.vtensor<[2],f32>):
    torch.operator_terminator %arg2, %arg3 : !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>
  }
  return %0 : !torch.vtensor<[2],f32>
}

// -----

// scan_input_axes has two entries for one scan input.
func.func @scan_input_axes_length_mismatch(%arg0: !torch.vtensor<[2],f32>, %arg1: !torch.vtensor<[3,2],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>) attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.Scan"(%arg0, %arg1) {torch.onnx.num_scan_inputs = 1 : si64, torch.onnx.scan_input_axes = [0 : si64, 0 : si64]} : (!torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>) {
  ^bb0(%arg2: !torch.vtensor<[2],f32>, %arg3: !torch.vtensor<[2],f32>):
    torch.operator_terminator %arg2, %arg3 : !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>
  }
  return %0#0, %0#1 : !torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>
}

// -----

// Directions must be 0 or 1.
func.func @scan_bad_direction(%arg0: !torch.vtensor<[2],f32>, %arg1: !torch.vtensor<[3,2],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>) attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.Scan"(%arg0, %arg1) {torch.onnx.num_scan_inputs = 1 : si64, torch.onnx.scan_input_directions = [2 : si64]} : (!torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>) {
  ^bb0(%arg2: !torch.vtensor<[2],f32>, %arg3: !torch.vtensor<[2],f32>):
    torch.operator_terminator %arg2, %arg3 : !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>
  }
  return %0#0, %0#1 : !torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>
}

// -----

// scan_output_axes out of range for a rank-2 scan output.
func.func @scan_output_axis_out_of_range(%arg0: !torch.vtensor<[2],f32>, %arg1: !torch.vtensor<[3,2],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>) attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.Scan"(%arg0, %arg1) {torch.onnx.num_scan_inputs = 1 : si64, torch.onnx.scan_output_axes = [2 : si64]} : (!torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>) {
  ^bb0(%arg2: !torch.vtensor<[2],f32>, %arg3: !torch.vtensor<[2],f32>):
    torch.operator_terminator %arg2, %arg3 : !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>
  }
  return %0#0, %0#1 : !torch.vtensor<[2],f32>, !torch.vtensor<[3,2],f32>
}

// -----

// A dynamic scan output dim off the scan axis has no known size.
func.func @scan_output_dynamic_non_scan_dim(%arg0: !torch.vtensor<[2],f32>, %arg1: !torch.vtensor<[3,?],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[3,?],f32>) attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.Scan"(%arg0, %arg1) {torch.onnx.num_scan_inputs = 1 : si64} : (!torch.vtensor<[2],f32>, !torch.vtensor<[3,?],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[3,?],f32>) {
  ^bb0(%arg2: !torch.vtensor<[2],f32>, %arg3: !torch.vtensor<[?],f32>):
    torch.operator_terminator %arg2, %arg3 : !torch.vtensor<[2],f32>, !torch.vtensor<[?],f32>
  }
  return %0#0, %0#1 : !torch.vtensor<[2],f32>, !torch.vtensor<[3,?],f32>
}

// -----

// A rank-0 scan input has no axis 0 to scan over.
func.func @scan_rank0_input(%arg0: !torch.vtensor<[],f32>, %arg1: !torch.vtensor<[],f32>) -> !torch.vtensor<[],f32> attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.Scan"(%arg0, %arg1) {torch.onnx.num_scan_inputs = 1 : si64} : (!torch.vtensor<[],f32>, !torch.vtensor<[],f32>) -> !torch.vtensor<[],f32> {
  ^bb0(%arg2: !torch.vtensor<[],f32>, %arg3: !torch.vtensor<[],f32>):
    torch.operator_terminator %arg2 : !torch.vtensor<[],f32>
  }
  return %0 : !torch.vtensor<[],f32>
}

// -----

// An empty body region.
func.func @scan_empty_body(%arg0: !torch.vtensor<[3,2],f32>) -> !torch.vtensor<[3,2],f32> attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.Scan"(%arg0) {torch.onnx.num_scan_inputs = 1 : si64} : (!torch.vtensor<[3,2],f32>) -> !torch.vtensor<[3,2],f32> {
  }
  return %0 : !torch.vtensor<[3,2],f32>
}

// -----

// A scan output without a known dtype cannot be allocated.
func.func @scan_output_unknown_dtype(%arg0: !torch.vtensor<[3,2],f32>) -> !torch.vtensor<[3,2],unk> attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.Scan"(%arg0) {torch.onnx.num_scan_inputs = 1 : si64} : (!torch.vtensor<[3,2],f32>) -> !torch.vtensor<[3,2],unk> {
  ^bb0(%arg1: !torch.vtensor<[2],f32>):
    torch.operator_terminator %arg1 : !torch.vtensor<[2],f32>
  }
  return %0 : !torch.vtensor<[3,2],unk>
}

// -----

// The body yields a non-tensor value for a tensor scan output.
func.func @scan_non_tensor_yield(%arg0: !torch.vtensor<[3,2],f32>) -> !torch.vtensor<[3],si64> attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.Scan"(%arg0) {torch.onnx.num_scan_inputs = 1 : si64} : (!torch.vtensor<[3,2],f32>) -> !torch.vtensor<[3],si64> {
  ^bb0(%arg1: !torch.vtensor<[2],f32>):
    %int1 = torch.constant.int 1
    torch.operator_terminator %int1 : !torch.int
  }
  return %0 : !torch.vtensor<[3],si64>
}

// -----

// Torch has no scalar type for uint16, so the scan output buffer cannot be built.
func.func @scan_output_uint16(%arg0: !torch.vtensor<[3,2],ui16>) -> !torch.vtensor<[3,2],ui16> attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.Scan"(%arg0) {torch.onnx.num_scan_inputs = 1 : si64} : (!torch.vtensor<[3,2],ui16>) -> !torch.vtensor<[3,2],ui16> {
  ^bb0(%arg1: !torch.vtensor<[2],ui16>):
    torch.operator_terminator %arg1 : !torch.vtensor<[2],ui16>
  }
  return %0 : !torch.vtensor<[3,2],ui16>
}

// -----

// A rank-0 stacked scan output has no axis 0 to stack along.
func.func @scan_rank0_output(%arg0: !torch.vtensor<[3],f32>) -> !torch.vtensor<[],f32> attributes {torch.onnx_meta.opset_version = 21 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0 = torch.operator "onnx.Scan"(%arg0) {torch.onnx.num_scan_inputs = 1 : si64} : (!torch.vtensor<[3],f32>) -> !torch.vtensor<[],f32> {
  ^bb0(%arg1: !torch.vtensor<[],f32>):
    torch.operator_terminator %arg1 : !torch.vtensor<[],f32>
  }
  return %0 : !torch.vtensor<[],f32>
}
