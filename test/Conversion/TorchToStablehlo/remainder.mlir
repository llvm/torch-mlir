// RUN: torch-mlir-opt %s -split-input-file -torch-backend-to-stablehlo-backend-pipeline | FileCheck %s

// CHECK-LABEL: func.func @remainder_scalar(
// CHECK: %[[R:.*]] = stablehlo.remainder %arg0, %[[Y:.*]] : tensor<6xi64>
// CHECK: %[[NZ:.*]] = stablehlo.compare NE, %[[R]], %[[ZERO:.*]], SIGNED
// CHECK: %[[NEG:.*]] = stablehlo.compare LT, %[[R]], %[[ZERO]], SIGNED
// CHECK: %[[SUM:.*]] = stablehlo.add %[[R]], %[[Y]]
// CHECK: %[[RES:.*]] = stablehlo.select {{.*}}, %[[SUM]], %[[R]]
// CHECK: return %[[RES]] : tensor<6xi64>
func.func @remainder_scalar(%x: !torch.vtensor<[6],si64>) -> !torch.vtensor<[6],si64> {
  %y = torch.constant.int 8
  %r = torch.aten.remainder.Scalar %x, %y : !torch.vtensor<[6],si64>, !torch.int -> !torch.vtensor<[6],si64>
  return %r : !torch.vtensor<[6],si64>
}

// -----

// Broadcast the divisor and its sign. Keep the original remainder for +/-0.
// CHECK-LABEL: func.func @remainder_tensor(
// CHECK: %[[Y:.*]] = stablehlo.broadcast_in_dim %arg1, dims = [1]
// CHECK: %[[R:.*]] = stablehlo.remainder {{.*}}, %[[Y]]
// CHECK: %[[NZ:.*]] = stablehlo.compare NE, %[[R]], %[[ZERO:.*]], FLOAT
// CHECK: %[[RN:.*]] = stablehlo.compare LT, %[[R]], %[[ZERO]], FLOAT
// CHECK: %[[YN:.*]] = stablehlo.compare LT, %arg1, {{.*}}, FLOAT
// CHECK: %[[B:.*]] = stablehlo.broadcast_in_dim %[[YN]], dims = [1]
// CHECK: %[[DIFF:.*]] = stablehlo.xor %[[RN]], %[[B]]
// CHECK: %[[FIX:.*]] = stablehlo.and %[[NZ]], %[[DIFF]]
// CHECK: %[[SUM:.*]] = stablehlo.add %[[R]], %[[Y]]
// CHECK: %[[RES:.*]] = stablehlo.select %[[FIX]], %[[SUM]], %[[R]]
// CHECK: return %[[RES]] : tensor<2x3xf32>
func.func @remainder_tensor(%x: !torch.vtensor<[2,1],f32>, %y: !torch.vtensor<[3],f32>) -> !torch.vtensor<[2,3],f32> {
  %r = torch.aten.remainder.Tensor %x, %y : !torch.vtensor<[2,1],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[2,3],f32>
  return %r : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @remainder_unsigned(
// CHECK: %[[R:.*]] = stablehlo.remainder
// CHECK-NEXT: return %[[R]] : tensor<3xui8>
func.func @remainder_unsigned(%x: !torch.vtensor<[3],ui8>, %y: !torch.vtensor<[3],ui8>) -> !torch.vtensor<[3],ui8> {
  %r = torch.aten.remainder.Tensor %x, %y : !torch.vtensor<[3],ui8>, !torch.vtensor<[3],ui8> -> !torch.vtensor<[3],ui8>
  return %r : !torch.vtensor<[3],ui8>
}
