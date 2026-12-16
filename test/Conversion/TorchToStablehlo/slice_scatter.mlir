// RUN: torch-mlir-opt %s -verify-diagnostics -split-input-file -torch-backend-to-stablehlo-backend-pipeline | FileCheck %s

// torch.export represents x[4:] with INT64_MAX as the end.
// CHECK-LABEL: func.func @open_end(
// CHECK-DAG: %[[OFFSET:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CHECK-DAG: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: stablehlo.dynamic_update_slice %arg0, %arg1, %[[OFFSET]], %[[ZERO]]
func.func @open_end(%x: !torch.vtensor<[8,4],f32>, %src: !torch.vtensor<[4,4],f32>) -> !torch.vtensor<[8,4],f32> {
  %dim = torch.constant.int 0
  %start = torch.constant.int 4
  %end = torch.constant.int 9223372036854775807
  %step = torch.constant.int 1
  %r = torch.aten.slice_scatter %x, %src, %dim, %start, %end, %step : !torch.vtensor<[8,4],f32>, !torch.vtensor<[4,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[8,4],f32>
  return %r : !torch.vtensor<[8,4],f32>
}

// -----

// Clamp both bounds before computing the length of x[-20:12:2].
// CHECK-LABEL: func.func @strided(
// CHECK-DAG: %[[START:.*]] = stablehlo.constant dense<0> : tensor<4x1xi64>
// CHECK-DAG: %[[STEP:.*]] = stablehlo.constant dense<2> : tensor<4x1xi64>
// CHECK: %[[I:.*]] = stablehlo.iota dim = 0 : tensor<4x1xi64>
// CHECK: %[[S:.*]] = stablehlo.multiply %[[I]], %[[STEP]]
// CHECK: %[[IDX:.*]] = stablehlo.add %[[S]], %[[START]]
// CHECK: "stablehlo.scatter"(%arg0, %[[IDX]], %arg1)
func.func @strided(%x: !torch.vtensor<[8,4],f32>, %src: !torch.vtensor<[4,4],f32>) -> !torch.vtensor<[8,4],f32> {
  %dim = torch.constant.int 0
  %start = torch.constant.int -20
  %end = torch.constant.int 12
  %step = torch.constant.int 2
  %r = torch.aten.slice_scatter %x, %src, %dim, %start, %end, %step : !torch.vtensor<[8,4],f32>, !torch.vtensor<[4,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[8,4],f32>
  return %r : !torch.vtensor<[8,4],f32>
}

// -----

// CHECK-LABEL: func.func @empty(
// CHECK-NEXT: return %arg0
func.func @empty(%x: !torch.vtensor<[8,4],f32>, %src: !torch.vtensor<[0,4],f32>) -> !torch.vtensor<[8,4],f32> {
  %dim = torch.constant.int 0
  %start = torch.constant.int 12
  %end = torch.constant.none
  %step = torch.constant.int 1
  %r = torch.aten.slice_scatter %x, %src, %dim, %start, %end, %step : !torch.vtensor<[8,4],f32>, !torch.vtensor<[0,4],f32>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[8,4],f32>
  return %r : !torch.vtensor<[8,4],f32>
}

// -----

// For x[2::3], derive the number of indices from src at runtime.
// CHECK-LABEL: func.func @dynamic(
// CHECK: %[[N:.*]] = tensor.dim %arg1,
// CHECK: %[[SHAPE:.*]] = tensor.from_elements %[[N]],
// CHECK: stablehlo.dynamic_iota %[[SHAPE]], dim = 0
// CHECK: stablehlo.multiply
// CHECK: stablehlo.add
// CHECK: "stablehlo.scatter"
func.func @dynamic(%x: !torch.vtensor<[?,4],f32>, %src: !torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,4],f32> {
  %dim = torch.constant.int 0
  %start = torch.constant.int 2
  %end = torch.constant.int 9223372036854775807
  %step = torch.constant.int 3
  %r = torch.aten.slice_scatter %x, %src, %dim, %start, %end, %step : !torch.vtensor<[?,4],f32>, !torch.vtensor<[?,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?,4],f32>
  return %r : !torch.vtensor<[?,4],f32>
}

// -----

// CHECK-LABEL: func.func @negative(
// CHECK: tensor.dim %arg0,
// CHECK: arith.addi
// CHECK: stablehlo.dynamic_update_slice %arg0, %arg1,
func.func @negative(%x: !torch.vtensor<[?,4],f32>, %src: !torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,4],f32> {
  %dim = torch.constant.int 0
  %start = torch.constant.int -4
  %end = torch.constant.none
  %step = torch.constant.int 1
  %r = torch.aten.slice_scatter %x, %src, %dim, %start, %end, %step : !torch.vtensor<[?,4],f32>, !torch.vtensor<[?,4],f32>, !torch.int, !torch.int, !torch.none, !torch.int -> !torch.vtensor<[?,4],f32>
  return %r : !torch.vtensor<[?,4],f32>
}

// -----

// A host-side loop incrementing 4 by INT64_MAX would overflow.
// CHECK-LABEL: func.func @large_step(
// CHECK: %[[OFFSET:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CHECK: stablehlo.dynamic_update_slice %arg0, %arg1, %[[OFFSET]],
func.func @large_step(%x: !torch.vtensor<[8,4],f32>, %src: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[8,4],f32> {
  %dim = torch.constant.int 0
  %start = torch.constant.int 4
  %end = torch.constant.int 9223372036854775807
  %step = torch.constant.int 9223372036854775807
  %r = torch.aten.slice_scatter %x, %src, %dim, %start, %end, %step : !torch.vtensor<[8,4],f32>, !torch.vtensor<[1,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[8,4],f32>
  return %r : !torch.vtensor<[8,4],f32>
}

// -----

func.func @zero_step(%x: !torch.vtensor<[8,4],f32>, %src: !torch.vtensor<[4,4],f32>) -> !torch.vtensor<[8,4],f32> {
  %dim = torch.constant.int 0
  %start = torch.constant.int 0
  %end = torch.constant.int 4
  %step = torch.constant.int 0
  // expected-error @+2 {{slice_scatter requires a positive step}}
  // expected-error @+1 {{failed to legalize operation 'torch.aten.slice_scatter'}}
  %r = torch.aten.slice_scatter %x, %src, %dim, %start, %end, %step : !torch.vtensor<[8,4],f32>, !torch.vtensor<[4,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[8,4],f32>
  return %r : !torch.vtensor<[8,4],f32>
}
