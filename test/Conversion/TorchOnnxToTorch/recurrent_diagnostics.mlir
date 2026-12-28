// RUN: torch-mlir-opt %s -split-input-file -verify-diagnostics -convert-torch-onnx-to-torch

// An unsupported activation name is a match failure, not a crash.
func.func @test_rnn_unknown_activation(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,3,4],f32>, %arg2: !torch.vtensor<[1,3,3],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.RNN"(%arg0, %arg1, %arg2) {torch.onnx.hidden_size = 3 : si64, torch.onnx.activations = ["NotAnActivation"]} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,3,4],f32>, !torch.vtensor<[1,3,3],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// activation_alpha must be a list of f32.
func.func @test_rnn_integer_activation_alpha(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,3,4],f32>, %arg2: !torch.vtensor<[1,3,3],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.RNN"(%arg0, %arg1, %arg2) {torch.onnx.hidden_size = 3 : si64, torch.onnx.activations = ["LeakyRelu"], torch.onnx.activation_alpha = [1 : si64]} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,3,4],f32>, !torch.vtensor<[1,3,3],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// A bidirectional LSTM with sequence_lens is a match failure: sequence_lens is not
// supported yet.
func.func @test_lstm_bidirectional_sequence_lens(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[2,12,4],f32>, %arg2: !torch.vtensor<[2,12,3],f32>, %arg3: !torch.vtensor<[2,24],f32>, %arg4: !torch.vtensor<[2],si32>) -> (!torch.vtensor<[3,2,2,3],f32>, !torch.vtensor<[2,2,3],f32>, !torch.vtensor<[2,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.LSTM"(%arg0, %arg1, %arg2, %arg3, %arg4) {torch.onnx.direction = "bidirectional", torch.onnx.hidden_size = 3 : si64} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[2,12,4],f32>, !torch.vtensor<[2,12,3],f32>, !torch.vtensor<[2,24],f32>, !torch.vtensor<[2],si32>) -> (!torch.vtensor<[3,2,2,3],f32>, !torch.vtensor<[2,2,3],f32>, !torch.vtensor<[2,2,3],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[3,2,2,3],f32>, !torch.vtensor<[2,2,3],f32>, !torch.vtensor<[2,2,3],f32>
}

// -----

// A reverse GRU with sequence_lens is a match failure: sequence_lens is not
// supported yet.
func.func @test_gru_reverse_sequence_lens(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,9,4],f32>, %arg2: !torch.vtensor<[1,9,3],f32>, %arg3: !torch.vtensor<[1,18],f32>, %arg4: !torch.vtensor<[2],si32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3, %arg4) {torch.onnx.direction = "reverse", torch.onnx.hidden_size = 3 : si64} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,9,4],f32>, !torch.vtensor<[1,9,3],f32>, !torch.vtensor<[1,18],f32>, !torch.vtensor<[2],si32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// A reverse RNN with sequence_lens is a match failure: sequence_lens is not
// supported yet.
func.func @test_rnn_reverse_sequence_lens(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,3,4],f32>, %arg2: !torch.vtensor<[1,3,3],f32>, %arg3: !torch.vtensor<[1,6],f32>, %arg4: !torch.vtensor<[2],si32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.RNN"(%arg0, %arg1, %arg2, %arg3, %arg4) {torch.onnx.direction = "reverse", torch.onnx.hidden_size = 3 : si64} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,3,4],f32>, !torch.vtensor<[1,3,3],f32>, !torch.vtensor<[1,6],f32>, !torch.vtensor<[2],si32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// A forward LSTM with sequence_lens is a match failure: sequence_lens is not
// supported yet.
func.func @test_lstm_forward_sequence_lens(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,12,4],f32>, %arg2: !torch.vtensor<[1,12,3],f32>, %arg3: !torch.vtensor<[1,24],f32>, %arg4: !torch.vtensor<[2],si32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.LSTM"(%arg0, %arg1, %arg2, %arg3, %arg4) {torch.onnx.hidden_size = 3 : si64} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,12,3],f32>, !torch.vtensor<[1,24],f32>, !torch.vtensor<[2],si32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// A forward GRU with sequence_lens is a match failure: sequence_lens is not
// supported yet.
func.func @test_gru_forward_sequence_lens(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,9,4],f32>, %arg2: !torch.vtensor<[1,9,3],f32>, %arg3: !torch.vtensor<[1,18],f32>, %arg4: !torch.vtensor<[2],si32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3, %arg4) {torch.onnx.hidden_size = 3 : si64} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,9,4],f32>, !torch.vtensor<[1,9,3],f32>, !torch.vtensor<[1,18],f32>, !torch.vtensor<[2],si32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// A forward RNN with sequence_lens is a match failure: sequence_lens is not
// supported yet.
func.func @test_rnn_forward_sequence_lens(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,3,4],f32>, %arg2: !torch.vtensor<[1,3,3],f32>, %arg3: !torch.vtensor<[1,6],f32>, %arg4: !torch.vtensor<[2],si32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.RNN"(%arg0, %arg1, %arg2, %arg3, %arg4) {torch.onnx.hidden_size = 3 : si64} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,3,4],f32>, !torch.vtensor<[1,3,3],f32>, !torch.vtensor<[1,6],f32>, !torch.vtensor<[2],si32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// layout must be 0 or 1. X has equal seq and batch dims so that both layouts
// would otherwise accept the shapes.
func.func @test_gru_invalid_layout(%arg0: !torch.vtensor<[2,2,4],f32>, %arg1: !torch.vtensor<[1,9,4],f32>, %arg2: !torch.vtensor<[1,9,3],f32>) -> (!torch.vtensor<[2,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2) {torch.onnx.hidden_size = 3 : si64, torch.onnx.layout = 2 : si64} : (!torch.vtensor<[2,2,4],f32>, !torch.vtensor<[1,9,4],f32>, !torch.vtensor<[1,9,3],f32>) -> (!torch.vtensor<[2,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[2,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// The lowering has no peephole connections, so an LSTM with P is a match
// failure.
func.func @test_lstm_peepholes(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,12,4],f32>, %arg2: !torch.vtensor<[1,12,3],f32>, %arg3: !torch.vtensor<[1,24],f32>, %arg4: !torch.vtensor<[1,9],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.LSTM"(%arg0, %arg1, %arg2, %arg3, %none, %none, %none, %arg4) {torch.onnx.hidden_size = 3 : si64} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,12,3],f32>, !torch.vtensor<[1,24],f32>, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1,9],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// The lowering does not clip the cell input, so any clip attribute is a match
// failure.
func.func @test_rnn_clip(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,3,4],f32>, %arg2: !torch.vtensor<[1,3,3],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.RNN"(%arg0, %arg1, %arg2) {torch.onnx.hidden_size = 3 : si64, torch.onnx.clip = 1.000000e+00 : f32} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,3,4],f32>, !torch.vtensor<[1,3,3],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// A zero clip bounds the cell input to zero, so it is a match failure too.
func.func @test_rnn_clip_zero(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,3,4],f32>, %arg2: !torch.vtensor<[1,3,3],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.RNN"(%arg0, %arg1, %arg2) {torch.onnx.hidden_size = 3 : si64, torch.onnx.clip = 0.000000e+00 : f32} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,3,4],f32>, !torch.vtensor<[1,3,3],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// Dim 2 of R must match hidden_size.
func.func @test_gru_wrong_r_hidden_size(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,9,4],f32>, %arg2: !torch.vtensor<[1,9,5],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2) {torch.onnx.hidden_size = 3 : si64} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,9,4],f32>, !torch.vtensor<[1,9,5],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// Dim 2 of R must match hidden_size (RNN).
func.func @test_rnn_wrong_r_hidden_size(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,3,4],f32>, %arg2: !torch.vtensor<[1,3,5],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.RNN"(%arg0, %arg1, %arg2) {torch.onnx.hidden_size = 3 : si64} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,3,4],f32>, !torch.vtensor<[1,3,5],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// Static batch_size of initial_h must match static batch_size of X (layout 0).
func.func @test_gru_initial_h_batch_mismatch(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,9,4],f32>, %arg2: !torch.vtensor<[1,9,3],f32>, %arg3: !torch.vtensor<[1,5,3],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %none, %none, %arg3) {torch.onnx.hidden_size = 3 : si64} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,9,4],f32>, !torch.vtensor<[1,9,3],f32>, !torch.none, !torch.none, !torch.vtensor<[1,5,3],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// Static batch_size of initial_h must match static batch_size of X (layout 1).
func.func @test_gru_layout1_initial_h_batch_mismatch(%arg0: !torch.vtensor<[2,3,4],f32>, %arg1: !torch.vtensor<[1,9,4],f32>, %arg2: !torch.vtensor<[1,9,3],f32>, %arg3: !torch.vtensor<[5,1,3],f32>) -> (!torch.vtensor<[2,3,1,3],f32>, !torch.vtensor<[2,1,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %none, %none, %arg3) {torch.onnx.hidden_size = 3 : si64, torch.onnx.layout = 1 : si64} : (!torch.vtensor<[2,3,4],f32>, !torch.vtensor<[1,9,4],f32>, !torch.vtensor<[1,9,3],f32>, !torch.none, !torch.none, !torch.vtensor<[5,1,3],f32>) -> (!torch.vtensor<[2,3,1,3],f32>, !torch.vtensor<[2,1,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[2,3,1,3],f32>, !torch.vtensor<[2,1,3],f32>
}

// -----

// Static dim 2 of initial_h must match hidden_size.
func.func @test_gru_initial_h_hidden_mismatch(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,9,4],f32>, %arg2: !torch.vtensor<[1,9,3],f32>, %arg3: !torch.vtensor<[1,2,5],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %none, %none, %arg3) {torch.onnx.hidden_size = 3 : si64} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,9,4],f32>, !torch.vtensor<[1,9,3],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,5],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}

// -----

// Static batch_size of LSTM initial_c must match static batch_size of X.
func.func @test_lstm_initial_c_batch_mismatch(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[1,12,4],f32>, %arg2: !torch.vtensor<[1,12,3],f32>, %arg3: !torch.vtensor<[1,5,3],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>, !torch.vtensor<[1,2,3],f32>) attributes {torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  // expected-error @below {{failed to legalize operation 'torch.operator' that was explicitly marked illegal}}
  %0:3 = torch.operator "onnx.LSTM"(%arg0, %arg1, %arg2, %none, %none, %none, %arg3) {torch.onnx.hidden_size = 3 : si64} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,12,3],f32>, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1,5,3],f32>) -> (!torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>, !torch.vtensor<[1,2,3],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[3,1,2,3],f32>, !torch.vtensor<[1,2,3],f32>, !torch.vtensor<[1,2,3],f32>
}
