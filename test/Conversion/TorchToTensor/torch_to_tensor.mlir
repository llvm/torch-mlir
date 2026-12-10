// RUN: torch-mlir-opt <%s -convert-torch-to-tensor -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @test_shape
func.func @test_shape(%arg0: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3],si64> {
  // CHECK: %[[SHAPE:.+]] = arith.constant dense<[3, 4, 5]> : tensor<3xi64>
  %0 = torch.aten._shape_as_tensor %arg0 : !torch.vtensor<[3,4,5],f32> -> !torch.vtensor<[3],si64>
  return %0 : !torch.vtensor<[3],si64>
}

// -----

// Only the dynamic dim of a one-element tensor is checked at runtime.
// CHECK-LABEL: func.func @test_item_dynamic
// CHECK-SAME:    %[[ARG:.+]]: !torch.vtensor<[?,1],si64>
// CHECK:         %[[T:.+]] = torch_c.to_builtin_tensor %[[ARG]] : !torch.vtensor<[?,1],si64> -> tensor<?x1xi64>
// CHECK:         %[[DIM0:.+]] = arith.constant 0 : index
// CHECK:         %[[SIZE:.+]] = tensor.dim %[[T]], %[[DIM0]] : tensor<?x1xi64>
// CHECK:         %[[ONE:.+]] = arith.constant 1 : index
// CHECK:         %[[IS_ONE:.+]] = arith.cmpi eq, %[[SIZE]], %[[ONE]] : index
// CHECK:         cf.assert %[[IS_ONE]], "expected only one item"
// CHECK-NOT:     cf.assert
// CHECK:         %[[C0:.+]] = arith.constant 0 : index
// CHECK:         %[[ITEM:.+]] = tensor.extract %[[T]][%[[C0]], %[[C0]]] : tensor<?x1xi64>
// CHECK:         %[[RESULT:.+]] = torch_c.from_i64 %[[ITEM]]
// CHECK:         return %[[RESULT]] : !torch.int
func.func @test_item_dynamic(%arg0: !torch.vtensor<[?,1],si64>) -> !torch.int {
  %0 = torch.aten.item %arg0 : !torch.vtensor<[?,1],si64> -> !torch.int
  return %0 : !torch.int
}

// -----

// A static dim other than 1 rules out one element, whatever the dynamic dims.
func.func @test_item_static_dim_not_one(%arg0: !torch.vtensor<[2,?],si64>) -> !torch.int {
  // expected-error @+1 {{failed to legalize operation 'torch.aten.item'}}
  %0 = torch.aten.item %arg0 : !torch.vtensor<[2,?],si64> -> !torch.int
  return %0 : !torch.int
}
