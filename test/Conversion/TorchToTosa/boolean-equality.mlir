// RUN: torch-mlir-opt %s -convert-torch-to-tosa -split-input-file -verify-diagnostics | FileCheck %s

// Boolean equality must not produce tosa.equal with i1 operands.
// CHECK-LABEL: func.func @eq_bool(
// CHECK: %[[XOR:.*]] = tosa.logical_xor {{.*}} : (tensor<?x?xi1>, tensor<?x?xi1>) -> tensor<?x?xi1>
// CHECK-NEXT: %[[NOT:.*]] = tosa.logical_not %[[XOR]] : (tensor<?x?xi1>) -> tensor<?x?xi1>
// CHECK-NEXT: %[[RESULT:.*]] = torch_c.from_builtin_tensor %[[NOT]]
// CHECK-NEXT: return %[[RESULT]]
func.func @eq_bool(%a: !torch.vtensor<[?,?],i1>, %b: !torch.vtensor<[?,?],i1>) -> !torch.vtensor<[?,?],i1> {
  %0 = torch.aten.eq.Tensor %a, %b : !torch.vtensor<[?,?],i1>, !torch.vtensor<[?,?],i1> -> !torch.vtensor<[?,?],i1>
  return %0 : !torch.vtensor<[?,?],i1>
}

// -----

// CHECK-LABEL: func.func @ne_bool_broadcast(
// CHECK: tosa.reshape {{.*}} : (tensor<4xi1>, !tosa.shape<2>) -> tensor<1x4xi1>
// CHECK: %[[XOR:.*]] = tosa.logical_xor {{.*}} : (tensor<2x1xi1>, tensor<1x4xi1>) -> tensor<2x4xi1>
// CHECK-NEXT: %[[RESULT:.*]] = torch_c.from_builtin_tensor %[[XOR]]
// CHECK-NEXT: return %[[RESULT]]
func.func @ne_bool_broadcast(%a: !torch.vtensor<[2,1],i1>, %b: !torch.vtensor<[4],i1>) -> !torch.vtensor<[2,4],i1> {
  %0 = torch.aten.ne.Tensor %a, %b : !torch.vtensor<[2,1],i1>, !torch.vtensor<[4],i1> -> !torch.vtensor<[2,4],i1>
  return %0 : !torch.vtensor<[2,4],i1>
}

// -----

// Preserve numeric promotion when only one operand is boolean.
// CHECK-LABEL: func.func @eq_bool_int(
// CHECK: %[[CAST:.*]] = tosa.cast {{.*}} : (tensor<4xi1>) -> tensor<4xi32>
// CHECK: tosa.equal %[[CAST]], {{.*}} : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
func.func @eq_bool_int(%a: !torch.vtensor<[4],i1>, %b: !torch.vtensor<[4],si32>) -> !torch.vtensor<[4],i1> {
  %0 = torch.aten.eq.Tensor %a, %b : !torch.vtensor<[4],i1>, !torch.vtensor<[4],si32> -> !torch.vtensor<[4],i1>
  return %0 : !torch.vtensor<[4],i1>
}

// -----

// A numeric scalar must not be coerced to boolean (true == 2 is false).
// CHECK-LABEL: func.func @eq_bool_numeric_scalar(
// CHECK: tosa.cast {{.*}} : (tensor<4xi1>) -> tensor<4xi64>
// CHECK: tosa.equal {{.*}} : (tensor<4xi64>, tensor<1xi64>) -> tensor<4xi1>
func.func @eq_bool_numeric_scalar(%a: !torch.vtensor<[4],i1>) -> !torch.vtensor<[4],i1> {
  %two = torch.constant.int 2
  %0 = torch.aten.eq.Scalar %a, %two : !torch.vtensor<[4],i1>, !torch.int -> !torch.vtensor<[4],i1>
  return %0 : !torch.vtensor<[4],i1>
}
