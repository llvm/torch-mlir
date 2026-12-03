// RUN: torch-mlir-opt <%s -convert-torch-to-linalg -split-input-file -mlir-print-local-scope -verify-diagnostics | FileCheck %s --enable-var-scope

// NaN inputs must survive clamping, and NaN bounds must propagate.

// CHECK-LABEL: func.func @clamp_scalar_both(
// CHECK: ^bb0(%[[X:[a-zA-Z0-9_]+]]: f32, %{{[a-zA-Z0-9_]+}}: f32):
// CHECK: %[[MIN_OUT:.+]] = arith.cmpf olt, %[[X]], %[[MIN:[a-zA-Z0-9_]+]] : f32
// CHECK: %[[MIN_NAN:.+]] = arith.cmpf uno, %[[MIN]], %[[MIN]] : f32
// CHECK: %[[MIN_PRED:.+]] = arith.ori %[[MIN_OUT]], %[[MIN_NAN]] : i1
// CHECK: %[[MIN_RESULT:.+]] = arith.select %[[MIN_PRED]], %[[MIN]], %[[X]] : f32
// CHECK: %[[MAX_OUT:.+]] = arith.cmpf ogt, %[[MIN_RESULT]], %[[MAX:[a-zA-Z0-9_]+]] : f32
// CHECK: %[[MAX_NAN:.+]] = arith.cmpf uno, %[[MAX]], %[[MAX]] : f32
// CHECK: %[[MAX_PRED:.+]] = arith.ori %[[MAX_OUT]], %[[MAX_NAN]] : i1
// CHECK: %[[MAX_RESULT:.+]] = arith.select %[[MAX_PRED]], %[[MAX]], %[[MIN_RESULT]] : f32
// CHECK: linalg.yield %[[MAX_RESULT]] : f32
func.func @clamp_scalar_both(%x: !torch.vtensor<[4],f32>, %min: !torch.float, %max: !torch.float) -> !torch.vtensor<[4],f32> {
  %0 = torch.aten.clamp %x, %min, %max : !torch.vtensor<[4],f32>, !torch.float, !torch.float -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

// CHECK-LABEL: func.func @clamp_scalar_min(
// CHECK: ^bb0(%[[X:[a-zA-Z0-9_]+]]: f32, %{{[a-zA-Z0-9_]+}}: f32):
// CHECK: %[[MIN_OUT:.+]] = arith.cmpf olt, %[[X]], %[[MIN:[a-zA-Z0-9_]+]] : f32
// CHECK: %[[MIN_NAN:.+]] = arith.cmpf uno, %[[MIN]], %[[MIN]] : f32
// CHECK: %[[MIN_PRED:.+]] = arith.ori %[[MIN_OUT]], %[[MIN_NAN]] : i1
// CHECK: %[[MIN_RESULT:.+]] = arith.select %[[MIN_PRED]], %[[MIN]], %[[X]] : f32
// CHECK: linalg.yield %[[MIN_RESULT]] : f32
func.func @clamp_scalar_min(%x: !torch.vtensor<[4],f32>, %min: !torch.float) -> !torch.vtensor<[4],f32> {
  %none = torch.constant.none
  %0 = torch.aten.clamp %x, %min, %none : !torch.vtensor<[4],f32>, !torch.float, !torch.none -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

// CHECK-LABEL: func.func @clamp_scalar_max(
// CHECK: ^bb0(%[[X:[a-zA-Z0-9_]+]]: f32, %{{[a-zA-Z0-9_]+}}: f32):
// CHECK: %[[MAX_OUT:.+]] = arith.cmpf ogt, %[[X]], %[[MAX:[a-zA-Z0-9_]+]] : f32
// CHECK: %[[MAX_NAN:.+]] = arith.cmpf uno, %[[MAX]], %[[MAX]] : f32
// CHECK: %[[MAX_PRED:.+]] = arith.ori %[[MAX_OUT]], %[[MAX_NAN]] : i1
// CHECK: %[[MAX_RESULT:.+]] = arith.select %[[MAX_PRED]], %[[MAX]], %[[X]] : f32
// CHECK: linalg.yield %[[MAX_RESULT]] : f32
func.func @clamp_scalar_max(%x: !torch.vtensor<[4],f32>, %max: !torch.float) -> !torch.vtensor<[4],f32> {
  %none = torch.constant.none
  %0 = torch.aten.clamp %x, %none, %max : !torch.vtensor<[4],f32>, !torch.none, !torch.float -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

// CHECK-LABEL: func.func @clamp_tensor_both(
// CHECK: ^bb0(%[[X:[a-zA-Z0-9_]+]]: f32, %[[MIN:[a-zA-Z0-9_]+]]: f32, %[[MAX:[a-zA-Z0-9_]+]]: f32, %{{[a-zA-Z0-9_]+}}: f32):
// CHECK: %[[MIN_OUT:.+]] = arith.cmpf olt, %[[X]], %[[MIN]] : f32
// CHECK: %[[MIN_NAN:.+]] = arith.cmpf uno, %[[MIN]], %[[MIN]] : f32
// CHECK: %[[MIN_PRED:.+]] = arith.ori %[[MIN_OUT]], %[[MIN_NAN]] : i1
// CHECK: %[[MIN_RESULT:.+]] = arith.select %[[MIN_PRED]], %[[MIN]], %[[X]] : f32
// CHECK: %[[MAX_OUT:.+]] = arith.cmpf ogt, %[[MIN_RESULT]], %[[MAX]] : f32
// CHECK: %[[MAX_NAN:.+]] = arith.cmpf uno, %[[MAX]], %[[MAX]] : f32
// CHECK: %[[MAX_PRED:.+]] = arith.ori %[[MAX_OUT]], %[[MAX_NAN]] : i1
// CHECK: %[[MAX_RESULT:.+]] = arith.select %[[MAX_PRED]], %[[MAX]], %[[MIN_RESULT]] : f32
// CHECK: linalg.yield %[[MAX_RESULT]] : f32
func.func @clamp_tensor_both(%x: !torch.vtensor<[4],f32>, %min: !torch.vtensor<[4],f32>, %max: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %0 = torch.aten.clamp.Tensor %x, %min, %max : !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

// CHECK-LABEL: func.func @clamp_tensor_min(
// CHECK: ^bb0(%[[X:[a-zA-Z0-9_]+]]: f32, %[[MIN:[a-zA-Z0-9_]+]]: f32, %{{[a-zA-Z0-9_]+}}: f32):
// CHECK: %[[MIN_OUT:.+]] = arith.cmpf olt, %[[X]], %[[MIN]] : f32
// CHECK: %[[MIN_NAN:.+]] = arith.cmpf uno, %[[MIN]], %[[MIN]] : f32
// CHECK: %[[MIN_PRED:.+]] = arith.ori %[[MIN_OUT]], %[[MIN_NAN]] : i1
// CHECK: %[[MIN_RESULT:.+]] = arith.select %[[MIN_PRED]], %[[MIN]], %[[X]] : f32
// CHECK: linalg.yield %[[MIN_RESULT]] : f32
func.func @clamp_tensor_min(%x: !torch.vtensor<[4],f32>, %min: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %none = torch.constant.none
  %0 = torch.aten.clamp.Tensor %x, %min, %none : !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.none -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

// CHECK-LABEL: func.func @clamp_tensor_max(
// CHECK: ^bb0(%[[X:[a-zA-Z0-9_]+]]: f32, %[[MAX:[a-zA-Z0-9_]+]]: f32, %{{[a-zA-Z0-9_]+}}: f32):
// CHECK: %[[MAX_OUT:.+]] = arith.cmpf ogt, %[[X]], %[[MAX]] : f32
// CHECK: %[[MAX_NAN:.+]] = arith.cmpf uno, %[[MAX]], %[[MAX]] : f32
// CHECK: %[[MAX_PRED:.+]] = arith.ori %[[MAX_OUT]], %[[MAX_NAN]] : i1
// CHECK: %[[MAX_RESULT:.+]] = arith.select %[[MAX_PRED]], %[[MAX]], %[[X]] : f32
// CHECK: linalg.yield %[[MAX_RESULT]] : f32
func.func @clamp_tensor_max(%x: !torch.vtensor<[4],f32>, %max: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %none = torch.constant.none
  %0 = torch.aten.clamp.Tensor %x, %none, %max : !torch.vtensor<[4],f32>, !torch.none, !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}
