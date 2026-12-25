// RUN: torch-mlir-opt -torch-decompose-complex-ops="legal-ops=aten.new_empty" -split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @new_empty_strided_default(
// CHECK-NOT: torch.aten.new_empty_strided
// CHECK-NOT: torch.runtime.assert
// CHECK: %[[RESULT:.*]] = torch.aten.new_empty {{.*}} -> !torch.vtensor<[2,3,4,5],f32>
// CHECK: return %[[RESULT]]
func.func @new_empty_strided_default(%input: !torch.vtensor<[2,3,4,5],f32>) -> !torch.vtensor<[2,3,4,5],f32> {
  %c1 = torch.constant.int 1
  %c2 = torch.constant.int 2
  %c3 = torch.constant.int 3
  %c4 = torch.constant.int 4
  %c5 = torch.constant.int 5
  %c20 = torch.constant.int 20
  %c60 = torch.constant.int 60
  %none = torch.constant.none
  %size = torch.prim.ListConstruct %c2, %c3, %c4, %c5 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %c60, %c20, %c5, %c1 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %result = torch.aten.new_empty_strided %input, %size, %stride, %none, %none, %none, %none : !torch.vtensor<[2,3,4,5],f32>, !torch.list<int>, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2,3,4,5],f32>
  return %result : !torch.vtensor<[2,3,4,5],f32>
}

// -----

// CHECK-LABEL: func.func @new_empty_strided_channels_last(
// CHECK-NOT: torch.aten.new_empty_strided
// CHECK-NOT: torch.runtime.assert
// CHECK: %[[RESULT:.*]] = torch.aten.new_empty {{.*}} -> !torch.vtensor<[2,3,4,5],f32>
// CHECK: return %[[RESULT]]
func.func @new_empty_strided_channels_last(%input: !torch.vtensor<[2,3,4,5],f32>) -> !torch.vtensor<[2,3,4,5],f32> {
  %c1 = torch.constant.int 1
  %c2 = torch.constant.int 2
  %c3 = torch.constant.int 3
  %c4 = torch.constant.int 4
  %c5 = torch.constant.int 5
  %c15 = torch.constant.int 15
  %c60 = torch.constant.int 60
  %none = torch.constant.none
  %size = torch.prim.ListConstruct %c2, %c3, %c4, %c5 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %c60, %c1, %c15, %c3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %result = torch.aten.new_empty_strided %input, %size, %stride, %none, %none, %none, %none : !torch.vtensor<[2,3,4,5],f32>, !torch.list<int>, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2,3,4,5],f32>
  return %result : !torch.vtensor<[2,3,4,5],f32>
}

// -----

// CHECK-LABEL: func.func @new_empty_strided_channels_last_batch_one(
// CHECK-NOT: torch.aten.new_empty_strided
// CHECK-NOT: torch.runtime.assert
// CHECK: %[[RESULT:.*]] = torch.aten.new_empty {{.*}} -> !torch.vtensor<[1,3,4,5],f32>
// CHECK: return %[[RESULT]]
func.func @new_empty_strided_channels_last_batch_one(%input: !torch.vtensor<[1,3,4,5],f32>) -> !torch.vtensor<[1,3,4,5],f32> {
  %c1 = torch.constant.int 1
  %c3 = torch.constant.int 3
  %c4 = torch.constant.int 4
  %c5 = torch.constant.int 5
  %c15 = torch.constant.int 15
  %c60 = torch.constant.int 60
  %none = torch.constant.none
  %size = torch.prim.ListConstruct %c1, %c3, %c4, %c5 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %c60, %c1, %c15, %c3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %result = torch.aten.new_empty_strided %input, %size, %stride, %none, %none, %none, %none : !torch.vtensor<[1,3,4,5],f32>, !torch.list<int>, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[1,3,4,5],f32>
  return %result : !torch.vtensor<[1,3,4,5],f32>
}

// -----

// CHECK-LABEL: func.func @new_empty_strided_channels_last_3d(
// CHECK-NOT: torch.aten.new_empty_strided
// CHECK-NOT: torch.runtime.assert
// CHECK: %[[RESULT:.*]] = torch.aten.new_empty {{.*}} -> !torch.vtensor<[2,3,4,5,6],f32>
// CHECK: return %[[RESULT]]
func.func @new_empty_strided_channels_last_3d(%input: !torch.vtensor<[2,3,4,5,6],f32>) -> !torch.vtensor<[2,3,4,5,6],f32> {
  %c1 = torch.constant.int 1
  %c2 = torch.constant.int 2
  %c3 = torch.constant.int 3
  %c4 = torch.constant.int 4
  %c5 = torch.constant.int 5
  %c6 = torch.constant.int 6
  %c18 = torch.constant.int 18
  %c90 = torch.constant.int 90
  %c360 = torch.constant.int 360
  %none = torch.constant.none
  %size = torch.prim.ListConstruct %c2, %c3, %c4, %c5, %c6 : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %c360, %c1, %c90, %c18, %c3 : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %result = torch.aten.new_empty_strided %input, %size, %stride, %none, %none, %none, %none : !torch.vtensor<[2,3,4,5,6],f32>, !torch.list<int>, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2,3,4,5,6],f32>
  return %result : !torch.vtensor<[2,3,4,5,6],f32>
}

// -----

// CHECK-LABEL: func.func @new_empty_strided_transposed(
// CHECK-NOT: torch.aten.new_empty_strided
// CHECK-NOT: torch.runtime.assert
// CHECK: %[[RESULT:.*]] = torch.aten.new_empty {{.*}} -> !torch.vtensor<[2,3],f32>
// CHECK: return %[[RESULT]]
func.func @new_empty_strided_transposed(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %c1 = torch.constant.int 1
  %c2 = torch.constant.int 2
  %c3 = torch.constant.int 3
  %none = torch.constant.none
  %size = torch.prim.ListConstruct %c2, %c3 : (!torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %c1, %c2 : (!torch.int, !torch.int) -> !torch.list<int>
  %result = torch.aten.new_empty_strided %input, %size, %stride, %none, %none, %none, %none : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2,3],f32>
  return %result : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @new_empty_strided_singleton_strides(
// CHECK-NOT: torch.aten.new_empty_strided
// CHECK-NOT: torch.runtime.assert
// CHECK: %[[RESULT:.*]] = torch.aten.new_empty {{.*}} -> !torch.vtensor<[1,3,1,5],f32>
// CHECK: return %[[RESULT]]
func.func @new_empty_strided_singleton_strides(%input: !torch.vtensor<[1,3,1,5],f32>) -> !torch.vtensor<[1,3,1,5],f32> {
  %c1 = torch.constant.int 1
  %c3 = torch.constant.int 3
  %c5 = torch.constant.int 5
  %c111 = torch.constant.int 111
  %c999 = torch.constant.int 999
  %none = torch.constant.none
  %size = torch.prim.ListConstruct %c1, %c3, %c1, %c5 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %c999, %c1, %c111, %c3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %result = torch.aten.new_empty_strided %input, %size, %stride, %none, %none, %none, %none : !torch.vtensor<[1,3,1,5],f32>, !torch.list<int>, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[1,3,1,5],f32>
  return %result : !torch.vtensor<[1,3,1,5],f32>
}

// -----

// CHECK-LABEL: func.func @new_empty_strided_overlapping(
// CHECK: %[[RESULT:.*]] = torch.aten.new_empty_strided
// CHECK: return %[[RESULT]]
func.func @new_empty_strided_overlapping(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %c1 = torch.constant.int 1
  %c2 = torch.constant.int 2
  %c3 = torch.constant.int 3
  %none = torch.constant.none
  %size = torch.prim.ListConstruct %c2, %c3 : (!torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %c1, %c1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result = torch.aten.new_empty_strided %input, %size, %stride, %none, %none, %none, %none : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2,3],f32>
  return %result : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @new_empty_strided_gapped(
// CHECK: %[[RESULT:.*]] = torch.aten.new_empty_strided
// CHECK: return %[[RESULT]]
func.func @new_empty_strided_gapped(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %c1 = torch.constant.int 1
  %c2 = torch.constant.int 2
  %c3 = torch.constant.int 3
  %c4 = torch.constant.int 4
  %none = torch.constant.none
  %size = torch.prim.ListConstruct %c2, %c3 : (!torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %c4, %c1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result = torch.aten.new_empty_strided %input, %size, %stride, %none, %none, %none, %none : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2,3],f32>
  return %result : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @new_empty_strided_negative_stride(
// CHECK: %[[RESULT:.*]] = torch.aten.new_empty_strided
// CHECK: return %[[RESULT]]
func.func @new_empty_strided_negative_stride(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %cm3 = torch.constant.int -3
  %c1 = torch.constant.int 1
  %c2 = torch.constant.int 2
  %c3 = torch.constant.int 3
  %none = torch.constant.none
  %size = torch.prim.ListConstruct %c2, %c3 : (!torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %cm3, %c1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result = torch.aten.new_empty_strided %input, %size, %stride, %none, %none, %none, %none : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2,3],f32>
  return %result : !torch.vtensor<[2,3],f32>
}

// -----

// CHECK-LABEL: func.func @new_empty_strided_empty_channels_last(
// CHECK: %[[RESULT:.*]] = torch.aten.new_empty_strided
// CHECK: return %[[RESULT]]
func.func @new_empty_strided_empty_channels_last(%input: !torch.vtensor<[0,3,4,5],f32>) -> !torch.vtensor<[0,3,4,5],f32> {
  %c0 = torch.constant.int 0
  %c1 = torch.constant.int 1
  %c3 = torch.constant.int 3
  %c4 = torch.constant.int 4
  %c5 = torch.constant.int 5
  %c15 = torch.constant.int 15
  %c60 = torch.constant.int 60
  %none = torch.constant.none
  %size = torch.prim.ListConstruct %c0, %c3, %c4, %c5 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %c60, %c1, %c15, %c3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %result = torch.aten.new_empty_strided %input, %size, %stride, %none, %none, %none, %none : !torch.vtensor<[0,3,4,5],f32>, !torch.list<int>, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[0,3,4,5],f32>
  return %result : !torch.vtensor<[0,3,4,5],f32>
}

// -----

// CHECK-LABEL: func.func @new_empty_strided_non_value_channels_last(
// CHECK: %[[RESULT:.*]] = torch.aten.new_empty_strided
// CHECK: return %[[RESULT]]
func.func @new_empty_strided_non_value_channels_last(%input: !torch.tensor<[2,3,4,5],f32>) -> !torch.tensor<[2,3,4,5],f32> {
  %c1 = torch.constant.int 1
  %c2 = torch.constant.int 2
  %c3 = torch.constant.int 3
  %c4 = torch.constant.int 4
  %c5 = torch.constant.int 5
  %c15 = torch.constant.int 15
  %c60 = torch.constant.int 60
  %none = torch.constant.none
  %size = torch.prim.ListConstruct %c2, %c3, %c4, %c5 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %c60, %c1, %c15, %c3 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %result = torch.aten.new_empty_strided %input, %size, %stride, %none, %none, %none, %none : !torch.tensor<[2,3,4,5],f32>, !torch.list<int>, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.tensor<[2,3,4,5],f32>
  return %result : !torch.tensor<[2,3,4,5],f32>
}

// -----

// CHECK-LABEL: func.func @new_empty_strided_dynamic_stride(
// CHECK: torch.runtime.assert
// CHECK: %[[RESULT:.*]] = torch.aten.new_empty {{.*}} -> !torch.vtensor<[2,3],f32>
// CHECK: return %[[RESULT]]
func.func @new_empty_strided_dynamic_stride(%input: !torch.vtensor<[2,3],f32>, %dynamic: !torch.int) -> !torch.vtensor<[2,3],f32> {
  %c1 = torch.constant.int 1
  %c2 = torch.constant.int 2
  %c3 = torch.constant.int 3
  %none = torch.constant.none
  %size = torch.prim.ListConstruct %c2, %c3 : (!torch.int, !torch.int) -> !torch.list<int>
  %stride = torch.prim.ListConstruct %dynamic, %c1 : (!torch.int, !torch.int) -> !torch.list<int>
  %result = torch.aten.new_empty_strided %input, %size, %stride, %none, %none, %none, %none : !torch.vtensor<[2,3],f32>, !torch.list<int>, !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2,3],f32>
  return %result : !torch.vtensor<[2,3],f32>
}
