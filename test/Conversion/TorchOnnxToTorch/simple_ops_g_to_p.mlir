// RUN: torch-mlir-opt <%s -convert-torch-onnx-to-torch --split-input-file | FileCheck %s
// Generally, the test cases accumulated here come from running the importer
// over all included backend tests that involve simple ops with no model
// level constants. This is a pragmatic choice which lets us have a lot
// of tests in this file, whereas the others tend to be more bespoke.

// CHECK-LABEL: func.func @test_greater
func.func @test_greater(%arg0: !torch.vtensor<[3,4,5],f32>, %arg1: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],i1> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 16 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9]+]]: !torch.vtensor<[3,4,5],f32>
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9]+]]: !torch.vtensor<[3,4,5],f32>
  // CHECK: torch.aten.gt.Tensor %[[ARG0]], %[[ARG1]] : !torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],f32> -> !torch.vtensor<[3,4,5],i1>
  %0 = torch.operator "onnx.Greater"(%arg0, %arg1) : (!torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],i1>
  return %0 : !torch.vtensor<[3,4,5],i1>
}

// -----

// CHECK-LABEL: func.func @test_greater_or_equal
func.func @test_greater_or_equal(%arg0: !torch.vtensor<[3,4,5],f32>, %arg1: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],i1> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 16 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9]+]]: !torch.vtensor<[3,4,5],f32>
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9]+]]: !torch.vtensor<[3,4,5],f32>
  // CHECK: torch.aten.ge.Tensor %[[ARG0]], %[[ARG1]] : !torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],f32> -> !torch.vtensor<[3,4,5],i1>
  %0 = torch.operator "onnx.GreaterOrEqual"(%arg0, %arg1) : (!torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],i1>
  return %0 : !torch.vtensor<[3,4,5],i1>
}

// -----

// CHECK-LABEL: func.func @test_less
func.func @test_less(%arg0: !torch.vtensor<[3,4,5],f32>, %arg1: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],i1> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK-SAME: %[[ARG0:[a-zA-Z0-9]+]]: !torch.vtensor<[3,4,5],f32>
  // CHECK-SAME: %[[ARG1:[a-zA-Z0-9]+]]: !torch.vtensor<[3,4,5],f32>
  // CHECK: torch.aten.lt.Tensor %[[ARG0]], %[[ARG1]] : !torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],f32> -> !torch.vtensor<[3,4,5],i1>
  %0 = torch.operator "onnx.Less"(%arg0, %arg1) : (!torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],i1>
  return %0 : !torch.vtensor<[3,4,5],i1>
}

// -----

// CHECK-LABEL: func.func @test_gather
func.func @test_gather(%arg0: !torch.vtensor<[3,4,5],f32>, %arg1: !torch.vtensor<[8,10,20,40], si64>) -> !torch.vtensor<[8,10,20,40,4,5],f32> attributes {torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK: %[[AXIS:.+]] = torch.constant.int 0
  // CHECK: %[[ZERO:.+]] = torch.constant.int 0
  // CHECK: %[[ONE:.+]] = torch.constant.int 1
  // CHECK: %[[LT:.+]] = torch.aten.lt.Scalar %arg1, %[[ZERO]]
  // CHECK: %[[SZ:.+]] = torch.aten.size.int %arg0, %[[AXIS]]
  // CHECK: %[[ADD:.+]] = torch.aten.add.Scalar %arg1, %[[SZ]], %[[ONE]]
  // CHECK: %[[SEL:.+]] = torch.aten.where.self %[[LT]], %[[ADD]], %arg1
  // CHECK: %[[D0:.+]] = torch.constant.int 0
  // CHECK: %[[SZ0:.+]] = torch.aten.size.int %[[SEL]], %[[D0]]
  // CHECK: %[[D1:.+]] = torch.constant.int 1
  // CHECK: %[[SZ1:.+]] = torch.aten.size.int %[[SEL]], %[[D1]]
  // CHECK: %[[D2:.+]] = torch.constant.int 2
  // CHECK: %[[SZ2:.+]] = torch.aten.size.int %[[SEL]], %[[D2]]
  // CHECK: %[[D3:.+]] = torch.constant.int 3
  // CHECK: %[[SZ3:.+]] = torch.aten.size.int %[[SEL]], %[[D3]]
  // CHECK: %[[SZ:.+]] = torch.prim.ListConstruct %[[SZ0]], %[[SZ1]], %[[SZ2]], %[[SZ3]]
  // CHECK: %[[DIM:.+]] = torch.aten.dim %[[SEL]]
  // CHECK: %[[SUB:.+]] = torch.aten.sub.int %[[DIM]], %[[ONE]]
  // CHECK: %[[FLAT:.+]] = torch.aten.flatten.using_ints %[[SEL]], %[[ZERO]], %[[SUB]]
  // CHECK: %[[ISEL:.+]] = torch.aten.index_select %arg0, %[[AXIS]], %[[FLAT]]
  // CHECK: %[[RES:.+]] = torch.aten.unflatten.int %[[ISEL]], %[[AXIS]], %[[SZ]]
  // CHECK: return %[[RES]]
  %0 = torch.operator "onnx.Gather"(%arg0, %arg1) {torch.onnx.axis = 0 : si64} : (!torch.vtensor<[3,4,5],f32>, !torch.vtensor<[8,10,20,40], si64>) -> !torch.vtensor<[8,10,20,40,4,5],f32>
  return %0 : !torch.vtensor<[8,10,20,40,4,5],f32>
}

// -----

// CHECK-LABEL: func.func @test_gather_scalar
func.func @test_gather_scalar(%arg0: !torch.vtensor<[3,4,5],f32>, %arg1: !torch.vtensor<[], si64>) -> !torch.vtensor<[4,5],f32> attributes {torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK: %[[AXIS:.+]] = torch.constant.int 0
  // CHECK: %[[ZERO:.+]] = torch.constant.int 0
  // CHECK: %[[ONE:.+]] = torch.constant.int 1
  // CHECK: %[[LT:.+]] = torch.aten.lt.Scalar %arg1, %[[ZERO]]
  // CHECK: %[[SZ:.+]] = torch.aten.size.int %arg0, %[[AXIS]]
  // CHECK: %[[ADD:.+]] = torch.aten.add.Scalar %arg1, %[[SZ]], %[[ONE]]
  // CHECK: %[[SEL:.+]] = torch.aten.where.self %[[LT]], %[[ADD]], %arg1
  // CHECK: %[[FLAT:.+]] = torch.aten.unsqueeze %[[SEL]], %[[ZERO]] : !torch.vtensor<[],si64>, !torch.int -> !torch.vtensor<[1],si64>
  // CHECK: %[[ISEL:.+]] = torch.aten.index_select %arg0, %[[AXIS]], %[[FLAT]]
  // CHECK: %[[RES:.+]] = torch.aten.squeeze.dim %[[ISEL]], %[[AXIS]] : !torch.vtensor<[1,4,5],f32>, !torch.int -> !torch.vtensor<[4,5],f32>
  // CHECK: return %[[RES]]
  %0 = torch.operator "onnx.Gather"(%arg0, %arg1) {torch.onnx.axis = 0 : si64} : (!torch.vtensor<[3,4,5],f32>, !torch.vtensor<[], si64>) -> !torch.vtensor<[4,5],f32>
  return %0 : !torch.vtensor<[4,5],f32>
}

// -----

// CHECK-LABEL: func.func @test_gather_nd
func.func @test_gather_nd(%arg0: !torch.vtensor<[2,6,8,5],f32>, %arg1: !torch.vtensor<[2,4,3,2], si64>) -> !torch.vtensor<[2,4,3,5],f32> attributes {torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK: %[[INT0:.+]] = torch.constant.int 0
  // CHECK: %[[SIZE0:.+]] = torch.aten.size.int %arg0, %[[INT0]] : !torch.vtensor<[2,6,8,5],f32>, !torch.int -> !torch.int
  // CHECK: %[[INT1:.+]] = torch.constant.int 1
  // CHECK: %[[SIZE1:.+]] = torch.aten.size.int %arg0, %[[INT1]] : !torch.vtensor<[2,6,8,5],f32>, !torch.int -> !torch.int
  // CHECK: %[[INT2:.+]] = torch.constant.int 2
  // CHECK: %[[SIZE2:.+]] = torch.aten.size.int %arg0, %[[INT2]] : !torch.vtensor<[2,6,8,5],f32>, !torch.int -> !torch.int
  // CHECK: %[[INT3:.+]] = torch.constant.int 3
  // CHECK: %[[SIZE3:.+]] = torch.aten.size.int %arg0, %[[INT3]] : !torch.vtensor<[2,6,8,5],f32>, !torch.int -> !torch.int
  // CHECK: %[[INT0_3:.+]] = torch.constant.int 0
  // CHECK: %[[INT1_4:.+]] = torch.constant.int 1
  // CHECK: %[[INT0_0:.+]] = torch.constant.int 0
  // CHECK: %[[INDSIZE0:.+]] = torch.aten.size.int %arg1, %[[INT0_0]] : !torch.vtensor<[2,4,3,2],si64>, !torch.int -> !torch.int
  // CHECK: %[[INT1_1:.+]] = torch.constant.int 1
  // CHECK: %[[INDSIZE1:.+]] = torch.aten.size.int %arg1, %[[INT1_1]] : !torch.vtensor<[2,4,3,2],si64>, !torch.int -> !torch.int
  // CHECK: %[[MUL1:.+]] = torch.aten.mul.int %[[INT1_4]], %[[INDSIZE1]] : !torch.int, !torch.int -> !torch.int
  // CHECK: %[[INT2_2:.+]] = torch.constant.int 2
  // CHECK: %[[INDSIZE2:.+]] = torch.aten.size.int %arg1, %[[INT2_2]] : !torch.vtensor<[2,4,3,2],si64>, !torch.int -> !torch.int
  // CHECK: %[[MUL2:.+]] = torch.aten.mul.int %[[MUL1]], %[[INDSIZE2]] : !torch.int, !torch.int -> !torch.int
  // CHECK: %[[INT3_5:.+]] = torch.constant.int 3
  // CHECK: %[[INT1_6:.+]] = torch.constant.int 1
  // CHECK: %[[SLICE0:.+]] = torch.aten.slice.Tensor %arg1, %[[INT3_5]], %[[INT0_3]], %[[INT1_6]], %[[INT1_4]] : !torch.vtensor<[2,4,3,2],si64>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,4,3,1],si64>
  // CHECK: %[[LT0:.+]] = torch.aten.lt.Scalar %[[SLICE0]], %[[INT0_3]] : !torch.vtensor<[2,4,3,1],si64>, !torch.int -> !torch.vtensor<[2,4,3,1],i1>
  // CHECK: %[[ADD0:.+]] = torch.aten.add.Scalar %[[SLICE0]], %[[SIZE1]], %[[INT1_4]] : !torch.vtensor<[2,4,3,1],si64>, !torch.int, !torch.int -> !torch.vtensor<[2,4,3,1],si64>
  // CHECK: %[[WHERE0:.+]] = torch.aten.where.self %[[LT0]], %[[ADD0]], %[[SLICE0]] : !torch.vtensor<[2,4,3,1],i1>, !torch.vtensor<[2,4,3,1],si64>, !torch.vtensor<[2,4,3,1],si64> -> !torch.vtensor<[2,4,3,1],si64>
  // CHECK: %[[INT2_7:.+]] = torch.constant.int 2
  // CHECK: %[[SLICE1:.+]] = torch.aten.slice.Tensor %arg1, %[[INT3_5]], %[[INT1_6]], %[[INT2_7]], %[[INT1_4]] : !torch.vtensor<[2,4,3,2],si64>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[2,4,3,1],si64>
  // CHECK: %[[LT1:.+]] = torch.aten.lt.Scalar %[[SLICE1]], %[[INT0_3]] : !torch.vtensor<[2,4,3,1],si64>, !torch.int -> !torch.vtensor<[2,4,3,1],i1>
  // CHECK: %[[ADD1:.+]] = torch.aten.add.Scalar %[[SLICE1]], %[[SIZE2]], %[[INT1_4]] : !torch.vtensor<[2,4,3,1],si64>, !torch.int, !torch.int -> !torch.vtensor<[2,4,3,1],si64>
  // CHECK: %[[WHERE1:.+]] = torch.aten.where.self %[[LT1]], %[[ADD1]], %[[SLICE1]] : !torch.vtensor<[2,4,3,1],i1>, !torch.vtensor<[2,4,3,1],si64>, !torch.vtensor<[2,4,3,1],si64> -> !torch.vtensor<[2,4,3,1],si64>
  // CHECK: %[[NEWIND:.+]] = torch.aten.add.Tensor %[[WHERE1]], %[[WHERE0]], %[[SIZE2]] : !torch.vtensor<[2,4,3,1],si64>, !torch.vtensor<[2,4,3,1],si64>, !torch.int -> !torch.vtensor<[2,4,3,1],si64>
  // CHECK: %[[LIST0:.+]] = torch.prim.ListConstruct %[[INDSIZE0]], %[[INDSIZE1]], %[[INDSIZE2]], %[[INT1_4]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[VIEW:.+]] = torch.aten.view %[[NEWIND]], %[[LIST0]] : !torch.vtensor<[2,4,3,1],si64>, !torch.list<int> -> !torch.vtensor<[2,4,3,1],si64>
  // CHECK: %[[INT1_8:.+]] = torch.constant.int 1
  // CHECK: %[[INT2_9:.+]] = torch.constant.int 2
  // CHECK: %[[FLATIND:.+]] = torch.aten.flatten.using_ints %[[VIEW]], %[[INT1_8]], %[[INT2_9]] : !torch.vtensor<[2,4,3,1],si64>, !torch.int, !torch.int -> !torch.vtensor<[2,12,1],si64>
  // CHECK: %[[EXLIST:.+]] = torch.prim.ListConstruct %[[SIZE0]], %[[MUL2]], %[[SIZE3]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[FALSE:.+]] = torch.constant.bool false
  // CHECK: %[[EXPANDIND:.+]] = torch.aten.expand %[[FLATIND]], %[[EXLIST]], %[[FALSE]] : !torch.vtensor<[2,12,1],si64>, !torch.list<int>, !torch.bool -> !torch.vtensor<[2,12,5],si64>
  // CHECK: %[[INT2_10:.+]] = torch.constant.int 2
  // CHECK: %[[FLATDATA:.+]] = torch.aten.flatten.using_ints %arg0, %[[INT1_8]], %[[INT2_10]] : !torch.vtensor<[2,6,8,5],f32>, !torch.int, !torch.int -> !torch.vtensor<[2,48,5],f32>
  // CHECK: %[[GATHER:.+]] = torch.aten.gather %[[FLATDATA]], %[[INT1_8]], %[[EXPANDIND]], %[[FALSE]]
  // CHECK: %[[LIST1:.+]] = torch.prim.ListConstruct %[[INDSIZE1]], %[[INDSIZE2]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[UNFLAT:.+]] = torch.aten.unflatten.int %[[GATHER]], %[[INT1_8]], %[[LIST1]] : !torch.vtensor<[2,12,5],f32>, !torch.int, !torch.list<int> -> !torch.vtensor<[2,4,3,5],f32>
  // CHECK: return %[[UNFLAT]] : !torch.vtensor<[2,4,3,5],f32>
  %0 = torch.operator "onnx.GatherND"(%arg0, %arg1) {torch.onnx.batch_dims = 1 : si64} : (!torch.vtensor<[2,6,8,5],f32>, !torch.vtensor<[2,4,3,2], si64>) -> !torch.vtensor<[2,4,3,5],f32>
  return %0 : !torch.vtensor<[2,4,3,5],f32>
}

// -----

// CHECK-LABEL: func.func @test_gather_nd_1D_indices
func.func @test_gather_nd_1D_indices(%arg0: !torch.vtensor<[2,6,8,5],f32>, %arg1: !torch.vtensor<[2], si64>) -> !torch.vtensor<[8,5],f32> attributes {torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK: %[[INT0:.+]] = torch.constant.int 0
  // CHECK: %[[SIZE0:.+]] = torch.aten.size.int %arg0, %[[INT0]] : !torch.vtensor<[2,6,8,5],f32>, !torch.int -> !torch.int
  // CHECK: %[[INT1:.+]] = torch.constant.int 1
  // CHECK: %[[SIZE1:.+]] = torch.aten.size.int %arg0, %[[INT1]] : !torch.vtensor<[2,6,8,5],f32>, !torch.int -> !torch.int
  // CHECK: %[[INT2:.+]] = torch.constant.int 2
  // CHECK: %[[SIZE2:.+]] = torch.aten.size.int %arg0, %[[INT2]] : !torch.vtensor<[2,6,8,5],f32>, !torch.int -> !torch.int
  // CHECK: %[[INT3:.+]] = torch.constant.int 3
  // CHECK: %[[SIZE3:.+]] = torch.aten.size.int %arg0, %[[INT3]] : !torch.vtensor<[2,6,8,5],f32>, !torch.int -> !torch.int
  // CHECK: %[[INT0_0:.+]] = torch.constant.int 0
  // CHECK: %[[INT1_1:.+]] = torch.constant.int 1
  // CHECK: %[[INT0_2:.+]] = torch.constant.int 0
  // CHECK: %[[INT1_3:.+]] = torch.constant.int 1
  // CHECK: %[[SLICE0:.+]] = torch.aten.slice.Tensor %arg1, %[[INT0_2]], %[[INT0_0]], %[[INT1_3]], %[[INT1_1]] : !torch.vtensor<[2],si64>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[1],si64>
  // CHECK: %[[LT0:.+]] = torch.aten.lt.Scalar %[[SLICE0]], %[[INT0_0]] : !torch.vtensor<[1],si64>, !torch.int -> !torch.vtensor<[1],i1>
  // CHECK: %[[ADD0:.+]] = torch.aten.add.Scalar %[[SLICE0]], %[[SIZE0]], %[[INT1_1]] : !torch.vtensor<[1],si64>, !torch.int, !torch.int -> !torch.vtensor<[1],si64>
  // CHECK: %[[WHERE0:.+]] = torch.aten.where.self %[[LT0]], %[[ADD0]], %[[SLICE0]] : !torch.vtensor<[1],i1>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],si64> -> !torch.vtensor<[1],si64>
  // CHECK: %[[INT2_4:.+]] = torch.constant.int 2
  // CHECK: %[[SLICE1:.+]] = torch.aten.slice.Tensor %arg1, %[[INT0_2]], %[[INT1_3]], %[[INT2_4]], %[[INT1_1]] : !torch.vtensor<[2],si64>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[1],si64>
  // CHECK: %[[LT1:.+]] = torch.aten.lt.Scalar %[[SLICE1]], %[[INT0_0]] : !torch.vtensor<[1],si64>, !torch.int -> !torch.vtensor<[1],i1>
  // CHECK: %[[ADD1:.+]] = torch.aten.add.Scalar %[[SLICE1]], %[[SIZE1]], %[[INT1_1]] : !torch.vtensor<[1],si64>, !torch.int, !torch.int -> !torch.vtensor<[1],si64>
  // CHECK: %[[WHERE1:.+]] = torch.aten.where.self %[[LT1]], %[[ADD1]], %[[SLICE1]] : !torch.vtensor<[1],i1>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],si64> -> !torch.vtensor<[1],si64>
  // CHECK: %[[NEWIND:.+]] = torch.aten.add.Tensor %[[WHERE1]], %[[WHERE0]], %[[SIZE1]] : !torch.vtensor<[1],si64>, !torch.vtensor<[1],si64>, !torch.int -> !torch.vtensor<[1],si64>
  // CHECK: %[[LIST0:.+]] = torch.prim.ListConstruct %[[INT1_1]], %[[INT1_1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[VIEW:.+]] = torch.aten.view %[[NEWIND]], %[[LIST0]] : !torch.vtensor<[1],si64>, !torch.list<int> -> !torch.vtensor<[1,1],si64>
  // CHECK: %[[INT0_5:.+]] = torch.constant.int 0
  // CHECK: %[[FLATIND:.+]] = torch.aten.unsqueeze %[[VIEW]], %[[INT0_0]] : !torch.vtensor<[1,1],si64>, !torch.int -> !torch.vtensor<[1,1,1],si64>
  // CHECK: %[[EXLIST:.+]] = torch.prim.ListConstruct %[[INT1_1]], %[[SIZE2]], %[[SIZE3]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[FALSE:.+]] = torch.constant.bool false
  // CHECK: %[[EXPANDIND:.+]] = torch.aten.expand %[[FLATIND]], %[[EXLIST]], %[[FALSE]] : !torch.vtensor<[1,1,1],si64>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,8,5],si64>
  // CHECK: %[[INT1_6:.+]] = torch.constant.int 1
  // CHECK: %[[FLATDATA:.+]] = torch.aten.flatten.using_ints %arg0, %[[INT0_5]], %[[INT1_6]] : !torch.vtensor<[2,6,8,5],f32>, !torch.int, !torch.int -> !torch.vtensor<[12,8,5],f32>
  // CHECK: %[[GATHER:.+]] = torch.aten.gather %[[FLATDATA]], %[[INT0_5]], %[[EXPANDIND]], %[[FALSE]]
  // CHECK: %[[SQUEEZE:.+]] = torch.aten.squeeze.dim %[[GATHER]], %[[INT0_0]] : !torch.vtensor<[1,8,5],f32>, !torch.int -> !torch.vtensor<[8,5],f32>
  // CHECK: return %[[SQUEEZE]] : !torch.vtensor<[8,5],f32>
  %0 = torch.operator "onnx.GatherND"(%arg0, %arg1) {torch.onnx.batch_dims = 0 : si64} : (!torch.vtensor<[2,6,8,5],f32>, !torch.vtensor<[2], si64>) -> !torch.vtensor<[8,5],f32>
  return %0 : !torch.vtensor<[8,5],f32>
}

// -----

// CHECK-LABEL: func.func @test_gathernd_example_int32_batch_dim1
func.func @test_gathernd_example_int32_batch_dim1(%arg0: !torch.vtensor<[2,2,2],si32>, %arg1: !torch.vtensor<[2,1],si64>) -> !torch.vtensor<[2,2],si32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 17 : si64} {
  // CHECK: %[[INT0:.+]] = torch.constant.int 0
  // CHECK: %[[DIM0:.+]] = torch.aten.size.int %arg0, %[[INT0]]
  // CHECK: %[[INT1:.+]] = torch.constant.int 1
  // CHECK: %[[DIM1:.+]] = torch.aten.size.int %arg0, %[[INT1]]
  // CHECK: %[[INT2:.+]] = torch.constant.int 2
  // CHECK: %[[DIM2:.+]] = torch.aten.size.int %arg0, %[[INT2]]
  // CHECK: %[[INT0_0:.+]] = torch.constant.int 0
  // CHECK: %[[INT1_1:.+]] = torch.constant.int 1
  // CHECK: %[[INT0_2:.+]] = torch.constant.int 0
  // CHECK: %[[B0:.+]] = torch.aten.size.int %arg1, %[[INT0_2]]
  // CHECK: %[[INT1_3:.+]] = torch.constant.int 1
  // CHECK: %[[INT1_4:.+]] = torch.constant.int 1
  // CHECK: %[[SLICE:.+]] = torch.aten.slice.Tensor %arg1, %[[INT1_3]], %[[INT0_0]], %[[INT1_4]], %[[INT1_1]]
  // CHECK: %[[LT:.+]] = torch.aten.lt.Scalar %[[SLICE]], %[[INT0_0]]
  // CHECK: %[[ADD:.+]] = torch.aten.add.Scalar %[[SLICE]], %[[DIM1]], %[[INT1_1]]
  // CHECK: %[[WHERE:.+]] = torch.aten.where.self %[[LT]], %[[ADD]], %[[SLICE]]
  // CHECK: %[[LIST:.+]] = torch.prim.ListConstruct %[[B0]], %[[INT1_1]]
  // CHECK: %[[VIEW:.+]] = torch.aten.view %[[WHERE]], %[[LIST]]
  // CHECK: %[[INT1_5:.+]] = torch.constant.int 1
  // CHECK: %[[UNSQ:.+]] = torch.aten.unsqueeze %[[VIEW]], %[[INT1_5]]
  // CHECK: %[[LIST:.+]] = torch.prim.ListConstruct %[[DIM0]], %[[INT1_1]], %[[DIM2]]
  // CHECK: %[[FALSE:.+]] = torch.constant.bool false
  // CHECK: %[[EXPAND:.+]] = torch.aten.expand %[[UNSQ]], %[[LIST]], %[[FALSE]]
  // CHECK: %[[INT1_6:.+]] = torch.constant.int 1
  // CHECK: %[[GATHER:.+]] = torch.aten.gather %arg0, %[[INT1_5]], %[[EXPAND]], %[[FALSE]]
  // CHECK: %[[SQ:.+]] = torch.aten.squeeze.dim %[[GATHER]], %[[INT1_5]]
  %none = torch.constant.none
  %0 = torch.operator "onnx.GatherND"(%arg0, %arg1) {torch.onnx.batch_dims = 1 : si64} : (!torch.vtensor<[2,2,2],si32>, !torch.vtensor<[2,1],si64>) -> !torch.vtensor<[2,2],si32>
  return %0 : !torch.vtensor<[2,2],si32>
}

// -----

// CHECK-LABEL: func.func @test_gather_elements
func.func @test_gather_elements(%arg0: !torch.vtensor<[3,4,5],f32>, %arg1: !torch.vtensor<[3,4,5], si64>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK-DAG: %[[INT0:.+]] = torch.constant.int 0
  // CHECK-DAG: %[[ONE:.+]] = torch.constant.int 1
  // CHECK-DAG: %[[DIM:.+]] = torch.aten.size.int %arg0, %[[INT0]]
  // CHECK-DAG: %[[ADD:.+]] = torch.aten.add.Scalar %arg1, %[[DIM]], %[[ONE]]
  // CHECK-DAG: %[[LT:.+]] = torch.aten.lt.Scalar %arg1, %[[INT0]]
  // CHECK-DAG: %[[WHERE:.+]] = torch.aten.where.self %[[LT]], %[[ADD]], %arg1
  // CHECK-DAG: %[[FALSE:.+]] = torch.constant.bool false
  // CHECK: %[[GATHER:.+]] = torch.aten.gather %arg0, %[[INT0]], %[[WHERE]], %[[FALSE]]
  %0 = torch.operator "onnx.GatherElements"(%arg0, %arg1) {torch.onnx.axis = 0 : si64} : (!torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5], si64>) -> !torch.vtensor<[3,4,5],f32>
  return %0 : !torch.vtensor<[3,4,5],f32>
}

// -----

// CHECK-LABEL: func.func @test_gemm_defaultA
func.func @test_gemm_defaultA(%arg0: !torch.vtensor<[3,5],f32>, %arg1: !torch.vtensor<[5,4],f32>) -> !torch.vtensor<[3,4],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK-DAG: %[[MM:.+]] = torch.aten.mm %arg0, %arg1 : !torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32> -> !torch.vtensor<[3,4],f32>
  %0 = torch.operator "onnx.Gemm"(%arg0, %arg1) : (!torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32>) -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_gemm_alpha_no_bias
func.func @test_gemm_alpha_no_bias(%arg0: !torch.vtensor<[3,5],f32>, %arg1: !torch.vtensor<[5,4],f32>) -> !torch.vtensor<[3,4],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK-DAG: %[[MM:.+]] = torch.aten.mm %arg0, %arg1 : !torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32> -> !torch.vtensor<[3,4],f32>
  // CHECK-DAG: %[[ALPHA:.+]] = torch.constant.float 5.000000e-01
  // CHECK: torch.aten.mul.Scalar %[[MM]], %[[ALPHA]] : !torch.vtensor<[3,4],f32>, !torch.float -> !torch.vtensor<[3,4],f32>
  %0 = torch.operator "onnx.Gemm"(%arg0, %arg1) {torch.onnx.alpha = 5.000000e-01 : f32} : (!torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32>) -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_gemm_alpha_none_bias
func.func @test_gemm_alpha_none_bias(%arg0: !torch.vtensor<[3,5],f32>, %arg1: !torch.vtensor<[5,4],f32>) -> !torch.vtensor<[3,4],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK-DAG: %[[MM:.+]] = torch.aten.mm %arg0, %arg1 : !torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32> -> !torch.vtensor<[3,4],f32>
  // CHECK-DAG: %[[ALPHA:.+]] = torch.constant.float 5.000000e-01
  // CHECK: torch.aten.mul.Scalar %[[MM]], %[[ALPHA]] : !torch.vtensor<[3,4],f32>, !torch.float -> !torch.vtensor<[3,4],f32>
  %none = torch.constant.none
  %0 = torch.operator "onnx.Gemm"(%arg0, %arg1, %none) {torch.onnx.alpha = 5.000000e-01 : f32} : (!torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32>, !torch.none) -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_gemm_defaultB
func.func @test_gemm_defaultB(%arg0: !torch.vtensor<[3,5],f32>, %arg1: !torch.vtensor<[5,4],f32>, %arg2: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[3,4],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK: %[[I1:.+]] = torch.constant.int 1
  // CHECK: %[[MM:.+]] = torch.aten.mm %arg0, %arg1 : !torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32> -> !torch.vtensor<[3,4],f32>
  // CHECK: torch.aten.add.Tensor %[[MM]], %arg2, %[[I1]] : !torch.vtensor<[3,4],f32>, !torch.vtensor<[1,4],f32>, !torch.int -> !torch.vtensor<[3,4],f32>
  %0 = torch.operator "onnx.Gemm"(%arg0, %arg1, %arg2) : (!torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32>, !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_gemm_transposeA
func.func @test_gemm_transposeA(%arg0: !torch.vtensor<[5,3],f32>, %arg1: !torch.vtensor<[5,4],f32>, %arg2: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[3,4],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK: %[[I0:.+]] = torch.constant.int 0
  // CHECK: %[[I1:.+]] = torch.constant.int 1
  // CHECK: %[[TRANS:.+]] = torch.aten.transpose.int %arg0, %[[I0]], %[[I1]] : !torch.vtensor<[5,3],f32>, !torch.int, !torch.int -> !torch.vtensor<[3,5],f32>
  // CHECK: %[[MM:.+]] = torch.aten.mm %[[TRANS]], %arg1 : !torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32> -> !torch.vtensor<[3,4],f32>
  // CHECK: torch.aten.add.Tensor %[[MM]], %arg2, %[[I1]] : !torch.vtensor<[3,4],f32>, !torch.vtensor<[1,4],f32>, !torch.int -> !torch.vtensor<[3,4],f32>
  %0 = torch.operator "onnx.Gemm"(%arg0, %arg1, %arg2) {torch.onnx.transA = 1 : si64} : (!torch.vtensor<[5,3],f32>, !torch.vtensor<[5,4],f32>, !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_gemm_transposeB
func.func @test_gemm_transposeB(%arg0: !torch.vtensor<[3,5],f32>, %arg1: !torch.vtensor<[4,5],f32>, %arg2: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[3,4],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK: %[[I0:.+]] = torch.constant.int 0
  // CHECK: %[[I1:.+]] = torch.constant.int 1
  // CHECK: %[[TRANS:.+]] = torch.aten.transpose.int %arg1, %[[I0]], %[[I1]] : !torch.vtensor<[4,5],f32>, !torch.int, !torch.int -> !torch.vtensor<[5,4],f32>
  // CHECK: %[[MM:.+]] = torch.aten.mm %arg0, %[[TRANS]] : !torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32> -> !torch.vtensor<[3,4],f32>
  // CHECK: torch.aten.add.Tensor %[[MM]], %arg2, %[[I1]] : !torch.vtensor<[3,4],f32>, !torch.vtensor<[1,4],f32>, !torch.int -> !torch.vtensor<[3,4],f32>
  %0 = torch.operator "onnx.Gemm"(%arg0, %arg1, %arg2) {torch.onnx.transB = 1 : si64} : (!torch.vtensor<[3,5],f32>, !torch.vtensor<[4,5],f32>, !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_gemm_alpha
func.func @test_gemm_alpha(%arg0: !torch.vtensor<[3,5],f32>, %arg1: !torch.vtensor<[5,4],f32>, %arg2: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[3,4],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK-DAG: %[[MM:.+]] = torch.aten.mm %arg0, %arg1 : !torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32> -> !torch.vtensor<[3,4],f32>
  // CHECK-DAG: %[[ALPHA:.+]] = torch.constant.float 5.000000e-01
  // CHECK: torch.aten.add.Tensor %arg2, %[[MM]], %[[ALPHA]] : !torch.vtensor<[1,4],f32>, !torch.vtensor<[3,4],f32>, !torch.float -> !torch.vtensor<[3,4],f32>
  %0 = torch.operator "onnx.Gemm"(%arg0, %arg1, %arg2) {torch.onnx.alpha = 5.000000e-01 : f32} : (!torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32>, !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_gemm_beta
func.func @test_gemm_beta(%arg0: !torch.vtensor<[3,5],f32>, %arg1: !torch.vtensor<[5,4],f32>, %arg2: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[3,4],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK-DAG: %[[MM:.+]] = torch.aten.mm %arg0, %arg1 : !torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32> -> !torch.vtensor<[3,4],f32>
  // CHECK-DAG: %[[BETA:.+]] = torch.constant.float 5.000000e-01
  // CHECK: torch.aten.add.Tensor %[[MM]], %arg2, %[[BETA]] : !torch.vtensor<[3,4],f32>, !torch.vtensor<[1,4],f32>, !torch.float -> !torch.vtensor<[3,4],f32>
  %0 = torch.operator "onnx.Gemm"(%arg0, %arg1, %arg2) {torch.onnx.beta = 5.000000e-01 : f32} : (!torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32>, !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_gemm_alpha_beta
func.func @test_gemm_alpha_beta(%arg0: !torch.vtensor<[3,5],f32>, %arg1: !torch.vtensor<[5,4],f32>, %arg2: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[3,4],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64} {
  // CHECK-DAG: %[[I0:.+]] = torch.constant.int 0
  // CHECK-DAG: %[[I1:.+]] = torch.constant.int 1
  // CHECK-DAG: %[[MM:.+]] = torch.aten.mm %arg0, %arg1 : !torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32> -> !torch.vtensor<[3,4],f32>
  // CHECK-DAG: %[[ALPHA:.+]] = torch.constant.float 5.000000e-01
  // CHECK-DAG: %[[BETA:.+]] = torch.constant.float 2.500000e-01
  // CHECK-DAG: %[[MUL:.+]] = torch.aten.mul.Scalar %[[MM]], %[[ALPHA]] : !torch.vtensor<[3,4],f32>, !torch.float -> !torch.vtensor<[3,4],f32>
  // CHECK: torch.aten.add.Tensor %[[MUL]], %arg2, %[[BETA]] : !torch.vtensor<[3,4],f32>, !torch.vtensor<[1,4],f32>, !torch.float -> !torch.vtensor<[3,4],f32>
  %0 = torch.operator "onnx.Gemm"(%arg0, %arg1, %arg2) {torch.onnx.alpha = 5.000000e-01 : f32, torch.onnx.beta = 2.500000e-01 : f32} : (!torch.vtensor<[3,5],f32>, !torch.vtensor<[5,4],f32>, !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_lppool_2d
func.func @test_lppool_2d(%arg0: !torch.vtensor<[1,3,32,32],f32>) -> !torch.vtensor<[1,3,31,31],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  // CHECK: %[[I1:.*]] = torch.constant.int 1
  // CHECK: %[[I2:.*]] = torch.constant.int 2
  // CHECK: %[[NE:.*]] = torch.aten.mul %[[I2]], %[[I1]] : !torch.int, !torch.int -> !torch.int
  // CHECK: %[[I2_1:.*]] = torch.constant.int 2
  // CHECK: %[[NE1:.*]] = torch.aten.mul %[[I2_1]], %[[NE]] : !torch.int, !torch.int -> !torch.int
  // CHECK: %[[K:.*]] = torch.prim.ListConstruct %[[I2]], %[[I2_1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[I0:.*]] = torch.constant.int 0
  // CHECK: %[[I0_1:.*]] = torch.constant.int 0
  // CHECK: %[[I0_2:.*]] = torch.constant.int 0
  // CHECK: %[[I0_3:.*]] = torch.constant.int 0
  // CHECK: %[[PAD:.*]] = torch.prim.ListConstruct %[[I0]], %[[I0_1]], %[[I0_2]], %[[I0_3]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[I1_1:.*]] = torch.constant.int 1
  // CHECK: %[[I1_2:.*]] = torch.constant.int 1
  // CHECK: %[[STR:.*]] = torch.prim.ListConstruct %[[I1_1]], %[[I1_2]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[CEIL:.*]] = torch.constant.bool false
  // CHECK: %[[CIP:.*]] = torch.constant.bool true
  // CHECK: %[[P:.*]] = torch.constant.int 2
  // CHECK: %[[ABS:.*]] = torch.aten.abs %arg0 : !torch.vtensor<[1,3,32,32],f32> -> !torch.vtensor<[1,3,32,32],f32>
  // CHECK: %[[POW:.*]] = torch.aten.pow.Tensor_Scalar %[[ABS]], %[[P]] : !torch.vtensor<[1,3,32,32],f32>, !torch.int -> !torch.vtensor<[1,3,32,32],f32>
  // CHECK: %[[AVG:.*]] = torch.aten.avg_pool2d %[[POW]], %[[K]], %[[STR]], %[[PAD]], %[[CEIL]], %[[CIP]], %[[I1]] : !torch.vtensor<[1,3,32,32],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.int -> !torch.vtensor<[1,3,31,31],f32>
  // CHECK: %[[INVP:.*]] = torch.constant.float 5.000000e-01
  // CHECK: torch.aten.pow.Tensor_Scalar %[[AVG]], %[[INVP]] : !torch.vtensor<[1,3,31,31],f32>, !torch.float -> !torch.vtensor<[1,3,31,31],f32>
  %0 = torch.operator "onnx.LpPool"(%arg0) {torch.onnx.kernel_shape = [2 : si64, 2 : si64]} : (!torch.vtensor<[1,3,32,32],f32>) -> !torch.vtensor<[1,3,31,31],f32>
  return %0 : !torch.vtensor<[1,3,31,31],f32>
}

// -----

// CHECK-LABEL: func.func @test_lppool_1d
func.func @test_lppool_1d(%arg0: !torch.vtensor<[1,3,32],f32>) -> !torch.vtensor<[1,3,31],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  // CHECK: %[[I1:.*]] = torch.constant.int 1
  // CHECK: %[[I2:.*]] = torch.constant.int 2
  // CHECK: %[[NE:.*]] = torch.aten.mul %[[I2]], %[[I1]] : !torch.int, !torch.int -> !torch.int
  // CHECK: %[[K:.*]] = torch.prim.ListConstruct %[[I2]] : (!torch.int) -> !torch.list<int>
  // CHECK: %[[I0:.*]] = torch.constant.int 0
  // CHECK: %[[I0_1:.*]] = torch.constant.int 0
  // CHECK: %[[PAD:.*]] = torch.prim.ListConstruct %[[I0]], %[[I0_1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[I1_1:.*]] = torch.constant.int 1
  // CHECK: %[[STR:.*]] = torch.prim.ListConstruct %[[I1_1]] : (!torch.int) -> !torch.list<int>
  // CHECK: %[[CEIL:.*]] = torch.constant.bool false
  // CHECK: %[[CIP:.*]] = torch.constant.bool true
  // CHECK: %[[P:.*]] = torch.constant.int 2
  // CHECK: %[[ABS:.*]] = torch.aten.abs %arg0 : !torch.vtensor<[1,3,32],f32> -> !torch.vtensor<[1,3,32],f32>
  // CHECK: %[[POW:.*]] = torch.aten.pow.Tensor_Scalar %[[ABS]], %[[P]] : !torch.vtensor<[1,3,32],f32>, !torch.int -> !torch.vtensor<[1,3,32],f32>
  // CHECK: %[[AVG:.*]] = torch.aten.avg_pool1d %[[POW]], %[[K]], %[[STR]], %[[PAD]], %[[CEIL]], %[[CIP]] : !torch.vtensor<[1,3,32],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[1,3,31],f32>
  // CHECK: %[[POW_0:.*]] = torch.aten.mul.Scalar %[[AVG]], %[[NE]] : !torch.vtensor<[1,3,31],f32>, !torch.int -> !torch.vtensor<[1,3,31],f32>
  // CHECK: %[[INVP:.*]] = torch.constant.float 5.000000e-01
  // CHECK: torch.aten.pow.Tensor_Scalar %[[POW_0]], %[[INVP]] : !torch.vtensor<[1,3,31],f32>, !torch.float -> !torch.vtensor<[1,3,31],f32>
  %0 = torch.operator "onnx.LpPool"(%arg0) {torch.onnx.kernel_shape = [2 : si64]} : (!torch.vtensor<[1,3,32],f32>) -> !torch.vtensor<[1,3,31],f32>
  return %0 : !torch.vtensor<[1,3,31],f32>
}

// -----

// CHECK-LABEL : func.func @test_layer_norm
func.func @test_layer_norm(%arg0: !torch.vtensor<[3,4],f32>, %arg1: !torch.vtensor<[3,4],f32>, %arg2: !torch.vtensor<[3,4],f32>) -> (!torch.vtensor<[3,4], f32>, !torch.vtensor<[1,1],f32>, !torch.vtensor<[1,1],f32>)
                           attributes {torch.onnx_meta.ir_version = 6 : si64, torch.onnx_meta.opset_version = 17 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %int3 = torch.constant.int 3
  // CHECK: %int4 = torch.constant.int 4
  // CHECK: %0 = torch.prim.ListConstruct %int3, %int4 : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %result0, %result1, %result2 = torch.aten.native_layer_norm %arg0, %0, %arg1, %arg2
  %0:3 = torch.operator "onnx.LayerNormalization"(%arg0, %arg1, %arg2) {torch.onnx.axis = 0 : si64} : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[3,4],f32>, !torch.vtensor<[3,4],f32>) -> (!torch.vtensor<[3,4],f32>, !torch.vtensor<[1,1],f32>, !torch.vtensor<[1,1],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[3,4],f32>, !torch.vtensor<[1,1],f32>, !torch.vtensor<[1,1],f32>
}

// -----

// CHECK-LABEL : func.func @test_layer_norm_single_result
func.func @test_layer_norm_single_result(%arg0: !torch.vtensor<[1,4,768],f32>, %arg1: !torch.vtensor<[768],f32>, %arg2: !torch.vtensor<[768],f32>) -> (!torch.vtensor<[1,4,768], f32>)
                           attributes {torch.onnx_meta.ir_version = 6 : si64, torch.onnx_meta.opset_version = 17 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %float9.999990e-06 = torch.constant.float 9.9999997473787516E-6
  // CHECK: %int768 = torch.constant.int 768
  // CHECK: %0 = torch.prim.ListConstruct %int768 : (!torch.int) -> !torch.list<int>
  // CHECK: %result0, %result1, %result2 = torch.aten.native_layer_norm %arg0, %0, %arg1, %arg2
  %0 = torch.operator "onnx.LayerNormalization"(%arg0, %arg1, %arg2) {torch.onnx.axis = -1 : si64, torch.onnx.epsilon = 9.99999974E-6 : f32} : (!torch.vtensor<[1,4,768],f32>, !torch.vtensor<[768],f32>, !torch.vtensor<[768],f32>) -> !torch.vtensor<[1,4,768],f32>
  return %0 : !torch.vtensor<[1,4,768],f32>
}

// -----

// CHECK-LABEL : func.func @test_layer_norm_optional_bias
func.func @test_layer_norm_optional_bias(%arg0: !torch.vtensor<[1,4,768],f32>, %arg1: !torch.vtensor<[768],f32>) -> (!torch.vtensor<[1,4,768], f32>)
                           attributes {torch.onnx_meta.ir_version = 6 : si64, torch.onnx_meta.opset_version = 17 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %none = torch.constant.none
  // CHECK: %float9.999990e-06 = torch.constant.float 9.9999997473787516E-6
  // CHECK: %int768 = torch.constant.int 768
  // CHECK: %0 = torch.prim.ListConstruct %int768 : (!torch.int) -> !torch.list<int>
  // CHECK: %result0, %result1, %result2 = torch.aten.native_layer_norm %arg0, %0, %arg1, %none
  %0 = torch.operator "onnx.LayerNormalization"(%arg0, %arg1) {torch.onnx.axis = -1 : si64, torch.onnx.epsilon = 9.99999974E-6 : f32} : (!torch.vtensor<[1,4,768],f32>, !torch.vtensor<[768],f32>) -> !torch.vtensor<[1,4,768],f32>
  return %0 : !torch.vtensor<[1,4,768],f32>
}

// -----

// CHECK-LABEL: func.func @test_leaky_relu
func.func @test_leaky_relu(%arg0: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.opset_version = 16 : si64} {
  // CHECK-DAG: %[[F2:.+]] = torch.constant.float 2
  // CHECK: %[[LRELU:.+]] = torch.aten.leaky_relu %arg0, %[[F2]]
  %0 = torch.operator "onnx.LeakyRelu"(%arg0) {torch.onnx.alpha = 2.000000e+00 : f32} : (!torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
  return %0 : !torch.vtensor<[3,4,5],f32>
}

// -----

// CHECK-LABEL: func.func @test_lrn_default
func.func @test_lrn_default(%arg0: !torch.vtensor<[20,10,3,50],f32>) -> !torch.vtensor<[20,10,3,50],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
    // CHECK-DAG: %[[TRUE:.+]] = torch.constant.bool true
    // CHECK-DAG: %[[FALSE:.+]] = torch.constant.bool false
    // CHECK-DAG: %[[F0:.+]] = torch.constant.float 0.000000e+00
    // CHECK-DAG: %[[ALPHA:.*]] = torch.constant.float 9.9999997473787516E-5
    // CHECK-DAG: %[[BETA:.*]] = torch.constant.float 7.500000e-01
    // CHECK-DAG: %[[BIAS:.*]] = torch.constant.float 1.000000e+00
    // CHECK-DAG: %[[INSQ:.*]] = torch.aten.mul.Tensor %arg0, %arg0

    // CHECK-DAG: %[[VIEWSHAPE:.*]] = torch.prim.ListConstruct %[[N:[a-z0-9_]+]], %[[I1:[a-z0-9_]+]], %[[C:[a-z0-9_]+]], %[[SPATIAL:[a-z0-9_]+]] :
    // CHECK-DAG: %[[N]] = torch.constant.int 20
    // CHECK-DAG: %[[I1]] = torch.constant.int 1
    // CHECK-DAG: %[[C]] = torch.constant.int 10
    // CHECK-DAG: %[[SPATIAL]] = torch.constant.int 150
    // CHECK-DAG: %[[VIEW1:.*]] = torch.aten.view %[[INSQ]], %[[VIEWSHAPE]]

    // CHECK-DAG: %[[PADDING:.*]] = torch.prim.ListConstruct %[[P0:[a-z0-9_]+]], %[[P1:[a-z0-9_]+]], %[[PLOW:[a-z0-9_]+]], %[[PHIGH:[a-z0-9_]+]] :
    // CHECK-DAG: %[[P0]] = torch.constant.int 0
    // CHECK-DAG: %[[P1]] = torch.constant.int 0
    // CHECK-DAG: %[[PLOW]] = torch.constant.int 1
    // CHECK-DAG: %[[PHIGH]] = torch.constant.int 1
    // CHECK-DAG: %[[PADDED:.*]] = torch.aten.constant_pad_nd %[[VIEW1]], %[[PADDING]], %[[F0]]

    // CHECK-DAG: %[[KERNELSIZE:.*]] = torch.prim.ListConstruct %[[K0:[a-z0-9_]+]], %[[K1:[a-z0-9_]+]] :
    // CHECK-DAG: %[[K0]] = torch.constant.int 3
    // CHECK-DAG: %[[K1]] = torch.constant.int 1
    // CHECK-DAG: %[[STRIDES:.*]] = torch.prim.ListConstruct %[[S0:[a-z0-9_]+]], %[[S1:[a-z0-9_]+]] :
    // CHECK-DAG: %[[S0]] = torch.constant.int 1
    // CHECK-DAG: %[[S1]] = torch.constant.int 1
    // CHECK-DAG: %[[POOLPADDING:.*]] = torch.prim.ListConstruct %[[PP0:[a-z0-9_]+]], %[[PP1:[a-z0-9_]+]] :
    // CHECK-DAG: %[[PP0]] = torch.constant.int 0
    // CHECK-DAG: %[[PP1]] = torch.constant.int 0

    // CHECK-DAG: %[[POOL2D:.*]] = torch.aten.avg_pool2d %[[PADDED]], %[[KERNELSIZE]], %[[STRIDES]], %[[POOLPADDING]], %[[FALSE]], %[[TRUE]]

    // CHECK-DAG: %[[ISHAPE:.*]] = torch.prim.ListConstruct %[[N]], %[[C]], %[[D2:[a-z0-9_]+]], %[[D3:[a-z0-9_]+]] :
    // CHECK-DAG: %[[D2]] = torch.constant.int 3
    // CHECK-DAG: %[[D3]] = torch.constant.int 50
    // CHECK-DAG: %[[VIEW2:.*]] = torch.aten.view %[[POOL2D]], %[[ISHAPE]]
    // CHECK-DAG: %[[POSTALPHA:.*]] = torch.aten.mul.Scalar %[[VIEW2]], %[[ALPHA]]
    // CHECK-DAG: %[[POSTBIAS:.*]] = torch.aten.add.Scalar %[[POSTALPHA]], %[[BIAS]], %[[I1]]
    // CHECK-DAG: %[[POSTBETA:.*]] = torch.aten.pow.Tensor_Scalar %[[POSTBIAS]], %[[BETA]]
    // CHECK-DAG: %[[OUTPUT:.*]] = torch.aten.div.Tensor %arg0, %[[POSTBETA]]
    // CHECK: return  %[[OUTPUT]]
    %0 = torch.operator "onnx.LRN"(%arg0) {torch.onnx.size = 3 : si64} : (!torch.vtensor<[20,10,3,50],f32>) -> !torch.vtensor<[20,10,3,50],f32>
    return %0 : !torch.vtensor<[20,10,3,50],f32>
}

// -----

// CHECK-LABEL: func.func @test_lrn_with_optionals
func.func @test_lrn_with_optionals(%arg0: !torch.vtensor<[13,19,100,200],f32>) -> !torch.vtensor<[13,19,100,200],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
    // CHECK-DAG: %[[TRUE:.+]] = torch.constant.bool true
    // CHECK-DAG: %[[FALSE:.+]] = torch.constant.bool false
    // CHECK-DAG: %[[F0:.+]] = torch.constant.float 0.000000e+00
    // CHECK-DAG: %[[ALPHA:.*]] = torch.constant.float 0.0020000000949949026
    // CHECK-DAG: %[[BETA:.*]] = torch.constant.float 0.64999997615814209
    // CHECK-DAG: %[[BIAS:.*]] = torch.constant.float 3.000000e+00
    // CHECK-DAG: %[[INSQ:.*]] = torch.aten.mul.Tensor %arg0, %arg0

    // CHECK-DAG: %[[VIEWSHAPE:.*]] = torch.prim.ListConstruct %[[N:[a-z0-9_]+]], %[[I1:[a-z0-9_]+]], %[[C:[a-z0-9_]+]], %[[SPATIAL:[a-z0-9_]+]] :
    // CHECK-DAG: %[[N]] = torch.constant.int 13
    // CHECK-DAG: %[[I1]] = torch.constant.int 1
    // CHECK-DAG: %[[C]] = torch.constant.int 19
    // CHECK-DAG: %[[SPATIAL]] = torch.constant.int 20000
    // CHECK-DAG: %[[VIEW1:.*]] = torch.aten.view %[[INSQ]], %[[VIEWSHAPE]]

    // CHECK-DAG: %[[PADDING:.*]] = torch.prim.ListConstruct %[[P0:[a-z0-9_]+]], %[[P1:[a-z0-9_]+]], %[[PLOW:[a-z0-9_]+]], %[[PHIGH:[a-z0-9_]+]] :
    // CHECK-DAG: %[[P0]] = torch.constant.int 0
    // CHECK-DAG: %[[P1]] = torch.constant.int 0
    // CHECK-DAG: %[[PLOW]] = torch.constant.int 2
    // CHECK-DAG: %[[PHIGH]] = torch.constant.int 2
    // CHECK-DAG: %[[PADDED:.*]] = torch.aten.constant_pad_nd %[[VIEW1]], %[[PADDING]], %[[F0]]

    // CHECK-DAG: %[[KERNELSIZE:.*]] = torch.prim.ListConstruct %[[K0:[a-z0-9_]+]], %[[K1:[a-z0-9_]+]] :
    // CHECK-DAG: %[[K0]] = torch.constant.int 5
    // CHECK-DAG: %[[K1]] = torch.constant.int 1
    // CHECK-DAG: %[[STRIDES:.*]] = torch.prim.ListConstruct %[[S0:[a-z0-9_]+]], %[[S1:[a-z0-9_]+]] :
    // CHECK-DAG: %[[S0]] = torch.constant.int 1
    // CHECK-DAG: %[[S1]] = torch.constant.int 1
    // CHECK-DAG: %[[POOLPADDING:.*]] = torch.prim.ListConstruct %[[PP0:[a-z0-9_]+]], %[[PP1:[a-z0-9_]+]] :
    // CHECK-DAG: %[[PP0]] = torch.constant.int 0
    // CHECK-DAG: %[[PP1]] = torch.constant.int 0

    // CHECK-DAG: %[[POOL2D:.*]] = torch.aten.avg_pool2d %[[PADDED]], %[[KERNELSIZE]], %[[STRIDES]], %[[POOLPADDING]], %[[FALSE]], %[[TRUE]]

    // CHECK-DAG: %[[ISHAPE:.*]] = torch.prim.ListConstruct %[[N]], %[[C]], %[[D2:[a-z0-9_]+]], %[[D3:[a-z0-9_]+]] :
    // CHECK-DAG: %[[D2]] = torch.constant.int 100
    // CHECK-DAG: %[[D3]] = torch.constant.int 200
    // CHECK-DAG: %[[VIEW2:.*]] = torch.aten.view %[[POOL2D]], %[[ISHAPE]]
    // CHECK-DAG: %[[POSTALPHA:.*]] = torch.aten.mul.Scalar %[[VIEW2]], %[[ALPHA]]
    // CHECK-DAG: %[[POSTBIAS:.*]] = torch.aten.add.Scalar %[[POSTALPHA]], %[[BIAS]], %[[I1]]
    // CHECK-DAG: %[[POSTBETA:.*]] = torch.aten.pow.Tensor_Scalar %[[POSTBIAS]], %[[BETA]]
    // CHECK-DAG: %[[OUTPUT:.*]] = torch.aten.div.Tensor %arg0, %[[POSTBETA]]
    // CHECK: return  %[[OUTPUT]]
    %0 = torch.operator "onnx.LRN"(%arg0) {torch.onnx.alpha = 2.000000e-03 : f32, torch.onnx.beta = 6.500000e-01 : f32, torch.onnx.bias = 3.000000e+00 : f32, torch.onnx.size = 5 : si64} : (!torch.vtensor<[13,19,100,200],f32>) -> !torch.vtensor<[13,19,100,200],f32>
    return %0 : !torch.vtensor<[13,19,100,200],f32>
}

// -----

// With an even size the channel window is asymmetric: it covers
// floor((size - 1) / 2) = 1 channel before c and ceil((size - 1) / 2) = 2
// after it.
// CHECK-LABEL: func.func @test_lrn_even_size
func.func @test_lrn_even_size(%arg0: !torch.vtensor<[2,8,5,5],f32>) -> !torch.vtensor<[2,8,5,5],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
    // CHECK-DAG: torch.aten.constant_pad_nd %{{.*}}, %[[PADDING:[a-z0-9_]+]], %{{.*}} : !torch.vtensor<[2,1,8,25],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[2,1,11,25],f32>
    // CHECK-DAG: %[[PADDING]] = torch.prim.ListConstruct %[[P0:[a-z0-9_]+]], %[[P1:[a-z0-9_]+]], %[[PLOW:[a-z0-9_]+]], %[[PHIGH:[a-z0-9_]+]] :
    // CHECK-DAG: %[[P0]] = torch.constant.int 0
    // CHECK-DAG: %[[P1]] = torch.constant.int 0
    // CHECK-DAG: %[[PLOW]] = torch.constant.int 1
    // CHECK-DAG: %[[PHIGH]] = torch.constant.int 2
    %0 = torch.operator "onnx.LRN"(%arg0) {torch.onnx.size = 4 : si64} : (!torch.vtensor<[2,8,5,5],f32>) -> !torch.vtensor<[2,8,5,5],f32>
    return %0 : !torch.vtensor<[2,8,5,5],f32>
}

// -----

// CHECK-LABEL: func.func @test_lrn_dynamic_batch
func.func @test_lrn_dynamic_batch(%arg0: !torch.vtensor<[?,96,55,55],f32>) -> !torch.vtensor<[?,96,55,55],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
    // CHECK-DAG: %[[N:.*]] = torch.aten.size.int %arg0, %[[N_DIM:[a-z0-9_]+]] :
    // CHECK-DAG: %[[N_DIM]] = torch.constant.int 0
    // CHECK-DAG: %[[VIEWSHAPE:.*]] = torch.prim.ListConstruct %[[N]], %[[I1:[a-z0-9_]+]], %[[C:[a-z0-9_]+]], %[[SPATIAL:[a-z0-9_]+]] :
    // CHECK-DAG: %[[I1]] = torch.constant.int 1
    // CHECK-DAG: %[[C]] = torch.constant.int 96
    // CHECK-DAG: %[[SPATIAL]] = torch.constant.int 3025
    // CHECK-DAG: torch.aten.view %{{.*}}, %[[VIEWSHAPE]] : !torch.vtensor<[?,96,55,55],f32>, !torch.list<int> -> !torch.vtensor<[?,1,96,3025],f32>
    // CHECK-DAG: %[[ISHAPE:.*]] = torch.prim.ListConstruct %[[N]], %[[C]], %[[D2:[a-z0-9_]+]], %[[D3:[a-z0-9_]+]] :
    // CHECK-DAG: %[[D2]] = torch.constant.int 55
    // CHECK-DAG: %[[D3]] = torch.constant.int 55
    // CHECK-DAG: torch.aten.view %{{.*}}, %[[ISHAPE]] : {{.*}} -> !torch.vtensor<[?,96,55,55],f32>
    %0 = torch.operator "onnx.LRN"(%arg0) {torch.onnx.size = 5 : si64} : (!torch.vtensor<[?,96,55,55],f32>) -> !torch.vtensor<[?,96,55,55],f32>
    return %0 : !torch.vtensor<[?,96,55,55],f32>
}

// -----

// CHECK-LABEL: func.func @test_lrn_dynamic_height
func.func @test_lrn_dynamic_height(%arg0: !torch.vtensor<[1,96,?,55],f32>) -> !torch.vtensor<[1,96,?,55],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
    // CHECK-DAG: %[[H:.*]] = torch.aten.size.int %arg0, %[[H_DIM:[a-z0-9_]+]] :
    // CHECK-DAG: %[[H_DIM]] = torch.constant.int 2
    // CHECK-DAG: %[[SPATIAL:.*]] = torch.aten.mul.int %[[H]], %[[W:[a-z0-9_]+]] :
    // CHECK-DAG: %[[W]] = torch.constant.int 55
    // CHECK-DAG: %[[VIEWSHAPE:.*]] = torch.prim.ListConstruct %[[N:[a-z0-9_]+]], %[[I1:[a-z0-9_]+]], %[[C:[a-z0-9_]+]], %[[SPATIAL]] :
    // CHECK-DAG: %[[N]] = torch.constant.int 1
    // CHECK-DAG: %[[I1]] = torch.constant.int 1
    // CHECK-DAG: %[[C]] = torch.constant.int 96
    // CHECK-DAG: torch.aten.view %{{.*}}, %[[VIEWSHAPE]] : !torch.vtensor<[1,96,?,55],f32>, !torch.list<int> -> !torch.vtensor<[1,1,96,?],f32>
    // CHECK-DAG: %[[ISHAPE:.*]] = torch.prim.ListConstruct %[[N]], %[[C]], %[[H]], %[[W]] :
    // CHECK-DAG: torch.aten.view %{{.*}}, %[[ISHAPE]] : {{.*}} -> !torch.vtensor<[1,96,?,55],f32>
    %0 = torch.operator "onnx.LRN"(%arg0) {torch.onnx.size = 5 : si64} : (!torch.vtensor<[1,96,?,55],f32>) -> !torch.vtensor<[1,96,?,55],f32>
    return %0 : !torch.vtensor<[1,96,?,55],f32>
}

// -----

// CHECK-LABEL: func.func @test_lrn_dynamic_spatial
func.func @test_lrn_dynamic_spatial(%arg0: !torch.vtensor<[1,96,?,?],f32>) -> !torch.vtensor<[1,96,?,?],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
    // CHECK-DAG: %[[H:.*]] = torch.aten.size.int %arg0, %[[H_DIM:[a-z0-9_]+]] :
    // CHECK-DAG: %[[H_DIM]] = torch.constant.int 2
    // CHECK-DAG: %[[W:.*]] = torch.aten.size.int %arg0, %[[W_DIM:[a-z0-9_]+]] :
    // CHECK-DAG: %[[W_DIM]] = torch.constant.int 3
    // CHECK-DAG: %[[SPATIAL:.*]] = torch.aten.mul.int %[[H]], %[[W]] :
    // CHECK-DAG: %[[VIEWSHAPE:.*]] = torch.prim.ListConstruct %[[N:[a-z0-9_]+]], %[[I1:[a-z0-9_]+]], %[[C:[a-z0-9_]+]], %[[SPATIAL]] :
    // CHECK-DAG: %[[N]] = torch.constant.int 1
    // CHECK-DAG: %[[I1]] = torch.constant.int 1
    // CHECK-DAG: %[[C]] = torch.constant.int 96
    // CHECK-DAG: torch.aten.view %{{.*}}, %[[VIEWSHAPE]] : !torch.vtensor<[1,96,?,?],f32>, !torch.list<int> -> !torch.vtensor<[1,1,96,?],f32>
    // CHECK-DAG: %[[ISHAPE:.*]] = torch.prim.ListConstruct %[[N]], %[[C]], %[[H]], %[[W]] :
    // CHECK-DAG: torch.aten.view %{{.*}}, %[[ISHAPE]] : {{.*}} -> !torch.vtensor<[1,96,?,?],f32>
    %0 = torch.operator "onnx.LRN"(%arg0) {torch.onnx.size = 5 : si64} : (!torch.vtensor<[1,96,?,?],f32>) -> !torch.vtensor<[1,96,?,?],f32>
    return %0 : !torch.vtensor<[1,96,?,?],f32>
}

// -----

// CHECK-LABEL: func.func @test_lrn_rank3_dynamic_spatial
func.func @test_lrn_rank3_dynamic_spatial(%arg0: !torch.vtensor<[2,8,?],f32>) -> !torch.vtensor<[2,8,?],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
    // CHECK-DAG: %[[SPATIAL:.*]] = torch.aten.size.int %arg0, %[[SPATIAL_DIM:[a-z0-9_]+]] :
    // CHECK-DAG: %[[SPATIAL_DIM]] = torch.constant.int 2
    // CHECK-DAG: %[[VIEWSHAPE:.*]] = torch.prim.ListConstruct %[[N:[a-z0-9_]+]], %[[I1:[a-z0-9_]+]], %[[C:[a-z0-9_]+]], %[[SPATIAL]] :
    // CHECK-DAG: %[[N]] = torch.constant.int 2
    // CHECK-DAG: %[[I1]] = torch.constant.int 1
    // CHECK-DAG: %[[C]] = torch.constant.int 8
    // CHECK-DAG: torch.aten.view %{{.*}}, %[[VIEWSHAPE]] : !torch.vtensor<[2,8,?],f32>, !torch.list<int> -> !torch.vtensor<[2,1,8,?],f32>
    // CHECK-DAG: %[[ISHAPE:.*]] = torch.prim.ListConstruct %[[N]], %[[C]], %[[SPATIAL]] :
    // CHECK-DAG: torch.aten.view %{{.*}}, %[[ISHAPE]] : {{.*}} -> !torch.vtensor<[2,8,?],f32>
    %0 = torch.operator "onnx.LRN"(%arg0) {torch.onnx.size = 5 : si64} : (!torch.vtensor<[2,8,?],f32>) -> !torch.vtensor<[2,8,?],f32>
    return %0 : !torch.vtensor<[2,8,?],f32>
}

// -----

// CHECK-LABEL: func.func @test_lrn_rank5_dynamic_trailing
func.func @test_lrn_rank5_dynamic_trailing(%arg0: !torch.vtensor<[1,96,55,?,?],f32>) -> !torch.vtensor<[1,96,55,?,?],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
    // CHECK-DAG: %[[D3:.*]] = torch.aten.size.int %arg0, %[[D3_DIM:[a-z0-9_]+]] :
    // CHECK-DAG: %[[D3_DIM]] = torch.constant.int 3
    // CHECK-DAG: %[[D4:.*]] = torch.aten.size.int %arg0, %[[D4_DIM:[a-z0-9_]+]] :
    // CHECK-DAG: %[[D4_DIM]] = torch.constant.int 4
    // CHECK-DAG: %[[HD:.*]] = torch.aten.mul.int %[[H:[a-z0-9_]+]], %[[D3]] :
    // CHECK-DAG: %[[H]] = torch.constant.int 55
    // CHECK-DAG: %[[SPATIAL:.*]] = torch.aten.mul.int %[[HD]], %[[D4]] :
    // CHECK-DAG: %[[VIEWSHAPE:.*]] = torch.prim.ListConstruct %[[N:[a-z0-9_]+]], %[[I1:[a-z0-9_]+]], %[[C:[a-z0-9_]+]], %[[SPATIAL]] :
    // CHECK-DAG: %[[N]] = torch.constant.int 1
    // CHECK-DAG: %[[I1]] = torch.constant.int 1
    // CHECK-DAG: %[[C]] = torch.constant.int 96
    // CHECK-DAG: torch.aten.view %{{.*}}, %[[VIEWSHAPE]] : !torch.vtensor<[1,96,55,?,?],f32>, !torch.list<int> -> !torch.vtensor<[1,1,96,?],f32>
    // CHECK-DAG: %[[ISHAPE:.*]] = torch.prim.ListConstruct %[[N]], %[[C]], %[[H]], %[[D3]], %[[D4]] :
    // CHECK-DAG: torch.aten.view %{{.*}}, %[[ISHAPE]] : {{.*}} -> !torch.vtensor<[1,96,55,?,?],f32>
    %0 = torch.operator "onnx.LRN"(%arg0) {torch.onnx.size = 5 : si64} : (!torch.vtensor<[1,96,55,?,?],f32>) -> !torch.vtensor<[1,96,55,?,?],f32>
    return %0 : !torch.vtensor<[1,96,55,?,?],f32>
}

// -----

// CHECK-LABEL: func.func @test_lrn_rank5_dynamic_batch_and_trailing
func.func @test_lrn_rank5_dynamic_batch_and_trailing(%arg0: !torch.vtensor<[?,96,55,?,?],f32>) -> !torch.vtensor<[?,96,55,?,?],f32> attributes {torch.onnx_meta.opset_version = 17 : si64} {
    // CHECK-DAG: %[[N:.*]] = torch.aten.size.int %arg0, %[[N_DIM:[a-z0-9_]+]] :
    // CHECK-DAG: %[[N_DIM]] = torch.constant.int 0
    // CHECK-DAG: %[[D3:.*]] = torch.aten.size.int %arg0, %[[D3_DIM:[a-z0-9_]+]] :
    // CHECK-DAG: %[[D3_DIM]] = torch.constant.int 3
    // CHECK-DAG: %[[D4:.*]] = torch.aten.size.int %arg0, %[[D4_DIM:[a-z0-9_]+]] :
    // CHECK-DAG: %[[D4_DIM]] = torch.constant.int 4
    // CHECK-DAG: %[[HD:.*]] = torch.aten.mul.int %[[H:[a-z0-9_]+]], %[[D3]] :
    // CHECK-DAG: %[[H]] = torch.constant.int 55
    // CHECK-DAG: %[[SPATIAL:.*]] = torch.aten.mul.int %[[HD]], %[[D4]] :
    // CHECK-DAG: %[[VIEWSHAPE:.*]] = torch.prim.ListConstruct %[[N]], %[[I1:[a-z0-9_]+]], %[[C:[a-z0-9_]+]], %[[SPATIAL]] :
    // CHECK-DAG: %[[I1]] = torch.constant.int 1
    // CHECK-DAG: %[[C]] = torch.constant.int 96
    // CHECK-DAG: torch.aten.view %{{.*}}, %[[VIEWSHAPE]] : !torch.vtensor<[?,96,55,?,?],f32>, !torch.list<int> -> !torch.vtensor<[?,1,96,?],f32>
    // CHECK-DAG: %[[ISHAPE:.*]] = torch.prim.ListConstruct %[[N]], %[[C]], %[[H]], %[[D3]], %[[D4]] :
    // CHECK-DAG: torch.aten.view %{{.*}}, %[[ISHAPE]] : {{.*}} -> !torch.vtensor<[?,96,55,?,?],f32>
    %0 = torch.operator "onnx.LRN"(%arg0) {torch.onnx.size = 5 : si64} : (!torch.vtensor<[?,96,55,?,?],f32>) -> !torch.vtensor<[?,96,55,?,?],f32>
    return %0 : !torch.vtensor<[?,96,55,?,?],f32>
}

// -----

// CHECK-LABEL: @test_matmul_2d
func.func @test_matmul_2d(%arg0: !torch.vtensor<[3,4],f32>, %arg1: !torch.vtensor<[4,3],f32>) -> !torch.vtensor<[3,3],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[3,4],f32>, !torch.vtensor<[4,3],f32> -> !torch.vtensor<[3,3],f32>
  %0 = torch.operator "onnx.MatMul"(%arg0, %arg1) : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[4,3],f32>) -> !torch.vtensor<[3,3],f32>
  return %0 : !torch.vtensor<[3,3],f32>
}

// -----

// CHECK-LABEL: @test_matmul_3d
func.func @test_matmul_3d(%arg0: !torch.vtensor<[2,3,4],f32>, %arg1: !torch.vtensor<[2,4,3],f32>) -> !torch.vtensor<[2,3,3],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[2,3,4],f32>, !torch.vtensor<[2,4,3],f32> -> !torch.vtensor<[2,3,3],f32>
  %0 = torch.operator "onnx.MatMul"(%arg0, %arg1) : (!torch.vtensor<[2,3,4],f32>, !torch.vtensor<[2,4,3],f32>) -> !torch.vtensor<[2,3,3],f32>
  return %0 : !torch.vtensor<[2,3,3],f32>
}

// -----

// CHECK-LABEL: @test_matmul_4d
func.func @test_matmul_4d(%arg0: !torch.vtensor<[1,2,3,4],f32>, %arg1: !torch.vtensor<[1,2,4,3],f32>) -> !torch.vtensor<[1,2,3,3],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[1,2,3,4],f32>, !torch.vtensor<[1,2,4,3],f32> -> !torch.vtensor<[1,2,3,3],f32>
  %0 = torch.operator "onnx.MatMul"(%arg0, %arg1) : (!torch.vtensor<[1,2,3,4],f32>, !torch.vtensor<[1,2,4,3],f32>) -> !torch.vtensor<[1,2,3,3],f32>
  return %0 : !torch.vtensor<[1,2,3,3],f32>
}

// -----

// CHECK-LABEL: @test_matmulinteger
func.func @test_matmulinteger(%arg0: !torch.vtensor<[4,3],ui8>, %arg1: !torch.vtensor<[3,2],ui8>, %arg2: !torch.vtensor<[1],ui8>, %arg3: !torch.vtensor<[1],ui8>) -> !torch.vtensor<[4,2],si32> attributes {torch.onnx_meta.ir_version = 5 : si64, torch.onnx_meta.opset_version = 10 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  %0 = torch.operator "onnx.MatMulInteger"(%arg0, %arg1, %arg2, %arg3) : (!torch.vtensor<[4,3],ui8>, !torch.vtensor<[3,2],ui8>, !torch.vtensor<[1],ui8>, !torch.vtensor<[1],ui8>) -> !torch.vtensor<[4,2],si32>
  // CHECK: %[[LHS:.*]] = torch.aten.to.dtype %arg0, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}} : !torch.vtensor<[4,3],ui8>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[4,3],si32>
  // CHECK: %[[RHS:.*]] = torch.aten.to.dtype %arg1, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}} : !torch.vtensor<[3,2],ui8>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[3,2],si32>
  // CHECK: %[[LHS_MINUS_ZP:.*]] = torch.aten.sub.Tensor %[[LHS]], %arg2, %{{.+}} : !torch.vtensor<[4,3],si32>, !torch.vtensor<[1],ui8>, !torch.int -> !torch.vtensor<[4,3],si32>
  // CHECK: %[[RHS_MINUS_ZP:.*]] = torch.aten.sub.Tensor %[[RHS]], %arg3, %{{.+}} : !torch.vtensor<[3,2],si32>, !torch.vtensor<[1],ui8>, !torch.int -> !torch.vtensor<[3,2],si32>
  // CHECK: %[[MM:.+]] = torch.aten.matmul %[[LHS_MINUS_ZP]], %[[RHS_MINUS_ZP]] : !torch.vtensor<[4,3],si32>, !torch.vtensor<[3,2],si32> -> !torch.vtensor<[4,2],si32>
  // CHECK: return %[[MM]] : !torch.vtensor<[4,2],si32>
  return %0 : !torch.vtensor<[4,2],si32>
}

// -----

// CHECK-LABEL: @test_matmulinteger_batched
func.func @test_matmulinteger_batched(%arg0: !torch.vtensor<[7,4,3],ui8>, %arg1: !torch.vtensor<[3,2],ui8>, %arg2: !torch.vtensor<[1],ui8>, %arg3: !torch.vtensor<[1],ui8>) -> !torch.vtensor<[7,4,2],si32> attributes {torch.onnx_meta.ir_version = 5 : si64, torch.onnx_meta.opset_version = 10 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  %0 = torch.operator "onnx.MatMulInteger"(%arg0, %arg1, %arg2, %arg3) : (!torch.vtensor<[7,4,3],ui8>, !torch.vtensor<[3,2],ui8>, !torch.vtensor<[1],ui8>, !torch.vtensor<[1],ui8>) -> !torch.vtensor<[7,4,2],si32>
  // CHECK: %[[LHS:.*]] = torch.aten.to.dtype %arg0, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}} : !torch.vtensor<[7,4,3],ui8>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[7,4,3],si32>
  // CHECK: %[[RHS:.*]] = torch.aten.to.dtype %arg1, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}} : !torch.vtensor<[3,2],ui8>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[3,2],si32>
  // CHECK: %[[LHS_MINUS_ZP:.*]] = torch.aten.sub.Tensor %[[LHS]], %arg2, %{{.+}} : !torch.vtensor<[7,4,3],si32>, !torch.vtensor<[1],ui8>, !torch.int -> !torch.vtensor<[7,4,3],si32>
  // CHECK: %[[RHS_MINUS_ZP:.*]] = torch.aten.sub.Tensor %[[RHS]], %arg3, %{{.+}} : !torch.vtensor<[3,2],si32>, !torch.vtensor<[1],ui8>, !torch.int -> !torch.vtensor<[3,2],si32>
  // CHECK: %[[MM:.+]] = torch.aten.matmul %[[LHS_MINUS_ZP]], %[[RHS_MINUS_ZP]] : !torch.vtensor<[7,4,3],si32>, !torch.vtensor<[3,2],si32> -> !torch.vtensor<[7,4,2],si32>
  // CHECK: return %[[MM]] : !torch.vtensor<[7,4,2],si32>
  return %0 : !torch.vtensor<[7,4,2],si32>
}

// -----

// CHECK-LABEL:   func.func @test_matmulinteger_non_scalar_lhsZp(
func.func @test_matmulinteger_non_scalar_lhsZp(%arg0: !torch.vtensor<[16, 2],ui8>, %arg1: !torch.vtensor<[2,768],si8>,  %arg2: !torch.vtensor<[16,1],ui8>, %arg3: !torch.vtensor<[],si8>) ->  !torch.vtensor<[16,768],si32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 21 : si64, torch.onnx_meta.producer_name = "pytorch", torch.onnx_meta.producer_version = "0.1.0"} {
  // CHECK: %[[LHS:.*]] = torch.aten.to.dtype %arg0, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}} : !torch.vtensor<[16,2],ui8>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[16,2],si32>
  // CHECK: %[[RHS:.*]] = torch.aten.to.dtype %arg1, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}} : !torch.vtensor<[2,768],si8>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2,768],si32>
  // CHECK: %[[LHS_MINUS_ZP:.*]] = torch.aten.sub.Tensor %[[LHS]], %arg2, %{{.+}} : !torch.vtensor<[16,2],si32>, !torch.vtensor<[16,1],ui8>, !torch.int -> !torch.vtensor<[16,2],si32>
  // CHECK: %[[RHS_MINUS_ZP:.*]] = torch.aten.sub.Tensor %[[RHS]], %arg3, %{{.+}} : !torch.vtensor<[2,768],si32>, !torch.vtensor<[],si8>, !torch.int -> !torch.vtensor<[2,768],si32>
  // CHECK: %[[MM:.+]] = torch.aten.matmul %[[LHS_MINUS_ZP]], %[[RHS_MINUS_ZP]] : !torch.vtensor<[16,2],si32>, !torch.vtensor<[2,768],si32> -> !torch.vtensor<[16,768],si32>
  // CHECK: return %[[MM]] : !torch.vtensor<[16,768],si32>
  %0 = torch.operator "onnx.MatMulInteger"(%arg0, %arg1, %arg2, %arg3) : (!torch.vtensor<[16,2],ui8>, !torch.vtensor<[2,768],si8>, !torch.vtensor<[16,1],ui8>, !torch.vtensor<[],si8>) -> !torch.vtensor<[16,768],si32>
  return %0 : !torch.vtensor<[16,768],si32>
}

// -----

// CHECK-LABEL:   func.func @test_matmulinteger_non_scalar_rhsZp(
func.func @test_matmulinteger_non_scalar_rhsZp(%arg0: !torch.vtensor<[?,?],ui8>, %arg1: !torch.vtensor<[2,768],si8>,  %arg2: !torch.vtensor<[],ui8>, %arg3: !torch.vtensor<[768],si8>) ->  !torch.vtensor<[?,768],si32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 21 : si64, torch.onnx_meta.producer_name = "pytorch", torch.onnx_meta.producer_version = "0.1.0"} {
  // CHECK: %[[LHS:.*]] = torch.aten.to.dtype %arg0, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}} : !torch.vtensor<[?,?],ui8>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[?,?],si32>
  // CHECK: %[[RHS:.*]] = torch.aten.to.dtype %arg1, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}} : !torch.vtensor<[2,768],si8>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2,768],si32>
  // CHECK: %[[LHS_MINUS_ZP:.*]] = torch.aten.sub.Tensor %[[LHS]], %arg2, %{{.+}} : !torch.vtensor<[?,?],si32>, !torch.vtensor<[],ui8>, !torch.int -> !torch.vtensor<[?,?],si32>
  // CHECK: %[[RHS_MINUS_ZP:.*]] = torch.aten.sub.Tensor %[[RHS]], %arg3, %{{.+}} : !torch.vtensor<[2,768],si32>, !torch.vtensor<[768],si8>, !torch.int -> !torch.vtensor<[2,768],si32>
  // CHECK: %[[MM:.+]] = torch.aten.matmul %[[LHS_MINUS_ZP]], %[[RHS_MINUS_ZP]] : !torch.vtensor<[?,?],si32>, !torch.vtensor<[2,768],si32> -> !torch.vtensor<[?,768],si32>
  // CHECK: return %[[MM]] : !torch.vtensor<[?,768],si32>
  %0 = torch.operator "onnx.MatMulInteger"(%arg0, %arg1, %arg2, %arg3) : (!torch.vtensor<[?,?],ui8>, !torch.vtensor<[2,768],si8>, !torch.vtensor<[],ui8>, !torch.vtensor<[768],si8>) -> !torch.vtensor<[?,768],si32>
  return %0 : !torch.vtensor<[?,768],si32>
}

// -----

// CHECK-LABEL: @test_matmulinteger_no_zero_points
func.func @test_matmulinteger_no_zero_points(%arg0: !torch.vtensor<[4,3],si8>, %arg1: !torch.vtensor<[3,2],si8>) -> !torch.vtensor<[4,2],si32> attributes {torch.onnx_meta.ir_version = 5 : si64, torch.onnx_meta.opset_version = 10 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // When zero-points are absent, operands stay in their native dtype (i8xi8 -> i32 in this case)
  // CHECK-NOT: torch.aten.to.dtype
  // CHECK-NOT: torch.aten.sub
  // CHECK: %[[MM:.+]] = torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[4,3],si8>, !torch.vtensor<[3,2],si8> -> !torch.vtensor<[4,2],si32>
  // CHECK: return %[[MM]] : !torch.vtensor<[4,2],si32>
  %0 = torch.operator "onnx.MatMulInteger"(%arg0, %arg1) : (!torch.vtensor<[4,3],si8>, !torch.vtensor<[3,2],si8>) -> !torch.vtensor<[4,2],si32>
  return %0 : !torch.vtensor<[4,2],si32>
}

// -----

// CHECK-LABEL: @test_matmulinteger_no_zero_points_batched
func.func @test_matmulinteger_no_zero_points_batched(%arg0: !torch.vtensor<[2,4096,640],si8>, %arg1: !torch.vtensor<[2,640,640],si8>) -> !torch.vtensor<[2,4096,640],si32> attributes {torch.onnx_meta.ir_version = 5 : si64, torch.onnx_meta.opset_version = 10 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK-NOT: torch.aten.to.dtype
  // CHECK-NOT: torch.aten.sub
  // CHECK: %[[MM:.+]] = torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[2,4096,640],si8>, !torch.vtensor<[2,640,640],si8> -> !torch.vtensor<[2,4096,640],si32>
  // CHECK: return %[[MM]] : !torch.vtensor<[2,4096,640],si32>
  %0 = torch.operator "onnx.MatMulInteger"(%arg0, %arg1) : (!torch.vtensor<[2,4096,640],si8>, !torch.vtensor<[2,640,640],si8>) -> !torch.vtensor<[2,4096,640],si32>
  return %0 : !torch.vtensor<[2,4096,640],si32>
}

// -----

// CHECK-LABEL: func.func @test_mul
  func.func @test_mul(%arg0: !torch.vtensor<[3,4,5],f32>, %arg1: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 14 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: torch.aten.mul.Tensor %arg0, %arg1 : !torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],f32> -> !torch.vtensor<[3,4,5],f32>
    %0 = torch.operator "onnx.Mul"(%arg0, %arg1) : (!torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
    return %0 : !torch.vtensor<[3,4,5],f32>
  }

// -----

// CHECK-LABEL:   func.func @test_multinomial_default
func.func @test_multinomial_default(%arg0: !torch.vtensor<[3,5],f64>) -> !torch.vtensor<[3, 1],si32> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 15 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK:           %[[VAL_1:.*]] = torch.constant.int 3
    // CHECK:           %[[VAL_2:.*]] = torch.constant.int 1
    // CHECK:           %[[VAL_3:.*]] = torch.constant.none
    // CHECK:           %[[VAL_4:.*]] = torch.constant.bool true
    // CHECK:           %[[VAL_5:.*]] = torch.aten.multinomial %arg0, %[[VAL_2]], %[[VAL_4]], %[[VAL_3]] : !torch.vtensor<[3,5],f64>, !torch.int, !torch.bool, !torch.none -> !torch.vtensor<[3,1],si64>
    // CHECK:           %[[VAL_6:.*]] = torch.constant.bool false
    // CHECK:           %[[VAL_7:.*]] = torch.aten.to.dtype %[[VAL_5]], %[[VAL_1]], %[[VAL_6]], %[[VAL_6]], %[[VAL_3]] : !torch.vtensor<[3,1],si64>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[3,1],si32>
    // CHECK:           return %[[VAL_7]] : !torch.vtensor<[3,1],si32>
    %0 = torch.operator "onnx.Multinomial"(%arg0) : (!torch.vtensor<[3,5],f64>) -> !torch.vtensor<[3,1],si32>
    return %0 : !torch.vtensor<[3,1],si32>
}

// CHECK-LABEL:   func.func @test_multinomial_dtype_double_samplenum_4
func.func @test_multinomial_dtype_double_samplenum_4(%arg0: !torch.vtensor<[3,5],f64>) -> !torch.vtensor<[3, 4],f64> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 15 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK:           %[[VAL_1:.*]] = torch.constant.int 7
    // CHECK:           %[[VAL_2:.*]] = torch.constant.int 4
    // CHECK:           %[[VAL_3:.*]] = torch.constant.none
    // CHECK:           %[[VAL_4:.*]] = torch.constant.bool true
    // CHECK:           %[[VAL_5:.*]] = torch.aten.multinomial %arg0, %[[VAL_2]], %[[VAL_4]], %[[VAL_3]] : !torch.vtensor<[3,5],f64>, !torch.int, !torch.bool, !torch.none -> !torch.vtensor<[3,4],si64>
    // CHECK:           %[[VAL_6:.*]] = torch.constant.bool false
    // CHECK:           %[[VAL_7:.*]] = torch.aten.to.dtype %[[VAL_5]], %[[VAL_1]], %[[VAL_6]], %[[VAL_6]], %[[VAL_3]] : !torch.vtensor<[3,4],si64>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[3,4],f64>
    // CHECK:           return %[[VAL_7]] : !torch.vtensor<[3,4],f64>
    %0 = torch.operator "onnx.Multinomial"(%arg0) {torch.onnx.dtype = 11 : si64, torch.onnx.sample_size = 4 : si64} : (!torch.vtensor<[3,5],f64>) -> !torch.vtensor<[3,4],f64>
    return %0 : !torch.vtensor<[3,4],f64>
}

// -----

// CHECK-LABEL:   func.func @test_maxpool_1d_indices_default
func.func @test_maxpool_1d_indices_default(%arg0: !torch.vtensor<[1,3,32],f32>) -> !torch.vtensor<[1,3,31],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 12 : si64} {
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[1,3,32],f32>) -> !torch.vtensor<[1,3,31],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 12 : si64} {
// CHECK:           %[[VAL_0:.*]] = torch.constant.int 2
// CHECK:           %[[VAL_1:.*]] = torch.prim.ListConstruct %[[VAL_0]] : (!torch.int) -> !torch.list<int>
// CHECK:           %[[VAL_2:.*]] = torch.constant.int 0
// CHECK:           %[[VAL_3:.*]] = torch.prim.ListConstruct %[[VAL_2]] : (!torch.int) -> !torch.list<int>
// CHECK:           %[[VAL_4:.*]] = torch.constant.int 1
// CHECK:           %[[VAL_5:.*]] = torch.prim.ListConstruct %[[VAL_4]] : (!torch.int) -> !torch.list<int>
// CHECK:           %[[VAL_6:.*]] = torch.constant.int 1
// CHECK:           %[[VAL_7:.*]] = torch.prim.ListConstruct %[[VAL_6]] : (!torch.int) -> !torch.list<int>
// CHECK:           %[[VAL_8:.*]] = torch.constant.bool false
// CHECK:           %[[VAL_9:.*]], %[[VAL_10:.*]] = torch.aten.max_pool1d_with_indices %[[ARG0]], %[[VAL_1]], %[[VAL_5]], %[[VAL_3]], %[[VAL_7]], %[[VAL_8]] : !torch.vtensor<[1,3,32],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,31],f32>, !torch.vtensor<[93],ui64>
// CHECK:           return %[[VAL_9]] : !torch.vtensor<[1,3,31],f32>
// CHECK:         }
  %0:2 = torch.operator "onnx.MaxPool"(%arg0) {torch.onnx.kernel_shape = [2 : si64]} : (!torch.vtensor<[1,3,32],f32>) -> (!torch.vtensor<[1,3,31],f32>, !torch.vtensor<[93], ui64>)
  return %0#0 : !torch.vtensor<[1,3,31],f32>
}

// -----

// CHECK-LABEL:   func.func @test_maxpool_1d_indices_ceil_pad_stride(
func.func @test_maxpool_1d_indices_ceil_pad_stride(%arg0: !torch.vtensor<[1,3,32],f32>) -> !torch.vtensor<[1,3,16],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 12 : si64} {
  // CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[1,3,32],f32>) -> !torch.vtensor<[1,3,16],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 12 : si64} {
  // CHECK:           %[[VAL_0:.*]] = torch.constant.int 5
  // CHECK:           %[[VAL_1:.*]] = torch.prim.ListConstruct %[[VAL_0]] : (!torch.int) -> !torch.list<int>
  // CHECK:           %[[VAL_2:.*]] = torch.constant.int 2
  // CHECK:           %[[VAL_3:.*]] = torch.prim.ListConstruct %[[VAL_2]] : (!torch.int) -> !torch.list<int>
  // CHECK:           %[[VAL_4:.*]] = torch.constant.int 2
  // CHECK:           %[[VAL_5:.*]] = torch.prim.ListConstruct %[[VAL_4]] : (!torch.int) -> !torch.list<int>
  // CHECK:           %[[VAL_6:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_7:.*]] = torch.prim.ListConstruct %[[VAL_6]] : (!torch.int) -> !torch.list<int>
  // CHECK:           %[[VAL_8:.*]] = torch.constant.bool true
  // CHECK:           %[[VAL_9:.*]], %[[VAL_10:.*]] = torch.aten.max_pool1d_with_indices %[[ARG0]], %[[VAL_1]], %[[VAL_5]], %[[VAL_3]], %[[VAL_7]], %[[VAL_8]] : !torch.vtensor<[1,3,32],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,16],f32>, !torch.vtensor<[48],ui64>
  // CHECK:           return %[[VAL_9]] : !torch.vtensor<[1,3,16],f32>
  // CHECK:         }
  %0:2 = torch.operator "onnx.MaxPool"(%arg0) {torch.onnx.ceil_mode = 1 : si64, torch.onnx.kernel_shape = [5 : si64], torch.onnx.pads = [2 : si64, 2: si64], torch.onnx.strides = [2 : si64]} : (!torch.vtensor<[1,3,32],f32>) -> (!torch.vtensor<[1,3,16],f32>, !torch.vtensor<[48], ui64>)
  return %0#0 : !torch.vtensor<[1,3,16],f32>
}

// -----

// CHECK-LABEL: func.func @test_maxpool_2d_default
func.func @test_maxpool_2d_default(%arg0: !torch.vtensor<[1,3,32,32],f32>) -> !torch.vtensor<[1,3,31,31],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 12 : si64} {
  // CHECK: %[[I2:.*]] = torch.constant.int 2
  // CHECK: %[[I2_1:.*]] = torch.constant.int 2
  // CHECK: %[[LIST22:.*]] = torch.prim.ListConstruct %[[I2]], %[[I2_1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[I0_0:.*]] = torch.constant.int 0
  // CHECK: %[[I0_1:.*]] = torch.constant.int 0
  // CHECK: %[[LIST0:.*]] = torch.prim.ListConstruct %[[I0_0]], %[[I0_1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[I1_0:.*]] = torch.constant.int 1
  // CHECK: %[[I1_1:.*]] = torch.constant.int 1
  // CHECK: %[[LIST1:.*]] = torch.prim.ListConstruct %[[I1_0]], %[[I1_1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[I1_2:.*]] = torch.constant.int 1
  // CHECK: %[[I1_3:.*]] = torch.constant.int 1
  // CHECK: %[[LIST3:.*]] = torch.prim.ListConstruct %[[I1_2]], %[[I1_3]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: torch.aten.max_pool2d %arg0, %[[LIST22]], %[[LIST1]], %[[LIST0]], %[[LIST3]], %[[FALSE]] : !torch.vtensor<[1,3,32,32],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,31,31],f32>
  %0 = torch.operator "onnx.MaxPool"(%arg0) {torch.onnx.kernel_shape = [2 : si64, 2 : si64]} : (!torch.vtensor<[1,3,32,32],f32>) -> !torch.vtensor<[1,3,31,31],f32>
  return %0 : !torch.vtensor<[1,3,31,31],f32>
}

// -----

// CHECK-LABEL: func.func @test_maxpool_2d_ceil
func.func @test_maxpool_2d_ceil(%arg0: !torch.vtensor<[1,1,4,4],f32>) -> !torch.vtensor<[1,1,2,2],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 12 : si64} {
  // CHECK: %[[I3:.*]] = torch.constant.int 3
  // CHECK: %[[I3_1:.*]] = torch.constant.int 3
  // CHECK: %[[LIST33:.*]] = torch.prim.ListConstruct %[[I3]], %[[I3_1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[I0_0:.*]] = torch.constant.int 0
  // CHECK: %[[I0_1:.*]] = torch.constant.int 0
  // CHECK: %[[LIST0:.*]] = torch.prim.ListConstruct %[[I0_0]], %[[I0_1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[I2:.*]] = torch.constant.int 2
  // CHECK: %[[I2_1:.*]] = torch.constant.int 2
  // CHECK: %[[LIST22:.*]] = torch.prim.ListConstruct %[[I2]], %[[I2_1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[I1_0:.*]] = torch.constant.int 1
  // CHECK: %[[I1_1:.*]] = torch.constant.int 1
  // CHECK: %[[LIST:.*]] = torch.prim.ListConstruct %[[I1_0]], %[[I1_1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[TRUE:.*]] = torch.constant.bool true
  // CHECK: torch.aten.max_pool2d %arg0, %[[LIST33]], %[[LIST22]], %[[LIST0]], %[[LIST]], %[[TRUE]] : !torch.vtensor<[1,1,4,4],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,1,2,2],f32>
  %0 = torch.operator "onnx.MaxPool"(%arg0) {torch.onnx.ceil_mode = 1 : si64, torch.onnx.kernel_shape = [3 : si64, 3 : si64], torch.onnx.strides = [2 : si64, 2 : si64]} : (!torch.vtensor<[1,1,4,4],f32>) -> !torch.vtensor<[1,1,2,2],f32>
  return %0 : !torch.vtensor<[1,1,2,2],f32>
}

// -----

// CHECK-LABEL: func.func @test_maxpool_3d_default
func.func @test_maxpool_3d_default(%arg0: !torch.vtensor<[1,3,32,32,32],f32>) -> !torch.vtensor<[1,3,31,31,31],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 12 : si64} {
  // CHECK: %[[I2:.*]] = torch.constant.int 2
  // CHECK: %[[I2_1:.*]] = torch.constant.int 2
  // CHECK: %[[I2_2:.*]] = torch.constant.int 2
  // CHECK: %[[LIST222:.*]] = torch.prim.ListConstruct %[[I2]], %[[I2_1]], %[[I2_2]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[I0_0:.*]] = torch.constant.int 0
  // CHECK: %[[I0_1:.*]] = torch.constant.int 0
  // CHECK: %[[I0_2:.*]] = torch.constant.int 0
  // CHECK: %[[LIST0:.*]] = torch.prim.ListConstruct %[[I0_0]], %[[I0_1]], %[[I0_2]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[I1_0:.*]] = torch.constant.int 1
  // CHECK: %[[I1_1:.*]] = torch.constant.int 1
  // CHECK: %[[I1_2:.*]] = torch.constant.int 1
  // CHECK: %[[LIST1:.*]] = torch.prim.ListConstruct %[[I1_0]], %[[I1_1]], %[[I1_2]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[I1_3:.*]] = torch.constant.int 1
  // CHECK: %[[I1_4:.*]] = torch.constant.int 1
  // CHECK: %[[I1_5:.*]] = torch.constant.int 1
  // CHECK: %[[LIST:.*]] = torch.prim.ListConstruct %[[I1_3]], %[[I1_4]], %[[I1_5]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: torch.aten.max_pool3d %arg0, %[[LIST222]], %[[LIST1]], %[[LIST0]], %[[LIST]], %[[FALSE]] : !torch.vtensor<[1,3,32,32,32],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,31,31,31],f32>
  %0 = torch.operator "onnx.MaxPool"(%arg0) {torch.onnx.kernel_shape = [2 : si64, 2 : si64, 2 : si64]} : (!torch.vtensor<[1,3,32,32,32],f32>) -> !torch.vtensor<[1,3,31,31,31],f32>
  return %0 : !torch.vtensor<[1,3,31,31,31],f32>
}

// -----

// CHECK-LABEL: func.func @test_maxpool_pad
func.func @test_maxpool_pad(%arg0: !torch.vtensor<[1,64,111,111],f32>) -> !torch.vtensor<[1,64,56,56],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 12 : si64} {
  // CHECK: %[[INT1_0:.+]] = torch.constant.int 1
  // CHECK: %[[INT1_1:.+]] = torch.constant.int 2
  // CHECK: %[[INT2_0:.+]] = torch.constant.int 1
  // CHECK: %[[INT2_1:.+]] = torch.constant.int 2
  // CHECK: %[[PADI:.+]] = torch.prim.ListConstruct %[[INT1_0]], %[[INT1_1]], %[[INT2_0]], %[[INT2_1]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[MIN:.+]] = torch.constant.float -1.7976931348623157E+308
  // CHECK: %[[PADDED:.+]] = torch.aten.constant_pad_nd %arg0, %[[PADI]], %[[MIN]] : !torch.vtensor<[1,64,111,111],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[1,64,114,114],f32>
  // CHECK: %[[INT3:.*]] = torch.constant.int 3
  // CHECK: %[[INT3_0:.*]] = torch.constant.int 3
  // CHECK: %[[LIST:.*]] = torch.prim.ListConstruct %[[INT3]], %[[INT3_0]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[INT0:.*]] = torch.constant.int 0
  // CHECK: %[[INT0_1:.*]] = torch.constant.int 0
  // CHECK: %[[LIST2:.*]] = torch.prim.ListConstruct %[[INT0]], %[[INT0_1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[INT2:.*]] = torch.constant.int 2
  // CHECK: %[[INT2_4:.*]] = torch.constant.int 2
  // CHECK: %[[LIST3:.*]] = torch.prim.ListConstruct %[[INT2]], %[[INT2_4]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[INT1_0:.*]] = torch.constant.int 1
  // CHECK: %[[INT1_1:.*]] = torch.constant.int 1
  // CHECK: %[[EMPTY_LIST:.*]] = torch.prim.ListConstruct %[[INT1_0]], %[[INT1_1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[OUT:.*]] = torch.aten.max_pool2d %[[PADDED]], %[[LIST]], %[[LIST3]], %[[LIST2]], %[[EMPTY_LIST]], %[[FALSE]] : !torch.vtensor<[1,64,114,114],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,64,56,56],f32>
  // CHECK: return %[[OUT]] : !torch.vtensor<[1,64,56,56],f32>
  %0 = torch.operator "onnx.MaxPool"(%arg0) {torch.onnx.ceil_mode = 0 : si64, torch.onnx.kernel_shape = [3 : si64, 3 : si64], torch.onnx.pads = [1 : si64, 1 : si64, 2 : si64, 2 : si64], torch.onnx.strides = [2 : si64, 2 : si64]} : (!torch.vtensor<[1,64,111,111],f32>) -> !torch.vtensor<[1,64,56,56],f32>
  return %0 : !torch.vtensor<[1,64,56,56],f32>
}

// -----

// CHECK-LABEL: func.func @test_maxpool_2d_same_lower
func.func @test_maxpool_2d_same_lower(%arg0: !torch.vtensor<[1,3,32,32],f32>) -> !torch.vtensor<[1,3,32,32],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 12 : si64} {
    // CHECK: %[[int1:.*]] = torch.constant.int 1
    // CHECK: %[[int0:.*]] = torch.constant.int 0
    // CHECK: %[[int1_0:.*]] = torch.constant.int 1
    // CHECK: %[[int0_1:.*]] = torch.constant.int 0
    // CHECK: %[[list0:.*]] = torch.prim.ListConstruct %[[int1]], %[[int0]], %[[int1_0]], %[[int0_1]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    // CHECK: %[[FLOAT0:.*]] = torch.constant.float -1.7976931348623157E+308
    // CHECK: %[[FUNC1:.*]] = torch.aten.constant_pad_nd %arg0, %[[list0]], %[[FLOAT0]] : !torch.vtensor<[1,3,32,32],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[1,3,33,33],f32>
    // CHECK: %[[int2:.*]] = torch.constant.int 2
    // CHECK: %[[int2_2:.*]] = torch.constant.int 2
    // CHECK: %[[list1:.*]] = torch.prim.ListConstruct %[[int2]], %[[int2_2]] : (!torch.int, !torch.int) -> !torch.list<int>
    // CHECK: %[[int0_3:.*]] = torch.constant.int 0
    // CHECK: %[[int0_4:.*]] = torch.constant.int 0
    // CHECK: %[[list2:.*]] = torch.prim.ListConstruct %[[int0_3]], %[[int0_4]] : (!torch.int, !torch.int) -> !torch.list<int>
    // CHECK: %[[int1_5:.*]] = torch.constant.int 1
    // CHECK: %[[int1_6:.*]] = torch.constant.int 1
    // CHECK: %[[list3:.*]] = torch.prim.ListConstruct %[[int1_5]], %[[int1_6]] : (!torch.int, !torch.int) -> !torch.list<int>
    // CHECK: %[[int1_7:.*]] = torch.constant.int 1
    // CHECK: %[[int1_8:.*]] = torch.constant.int 1
    // CHECK: %[[list4:.*]] = torch.prim.ListConstruct %[[int1_7]], %[[int1_8]] : (!torch.int, !torch.int) -> !torch.list<int>
    // CHECK: %[[FALSE:.*]] = torch.constant.bool false
    // CHECK: %[[FUNC6:.*]] = torch.aten.max_pool2d %[[FUNC1]], %[[list1]], %[[list3]], %[[list2]], %[[list4]], %[[FALSE]] : !torch.vtensor<[1,3,33,33],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,32,32],f32>
    %0 = torch.operator "onnx.MaxPool"(%arg0) {torch.onnx.auto_pad = "SAME_LOWER", torch.onnx.kernel_shape = [2 : si64, 2 : si64]} : (!torch.vtensor<[1,3,32,32],f32>) -> !torch.vtensor<[1,3,32,32],f32>
    return %0 : !torch.vtensor<[1,3,32,32],f32>
}

// -----

// CHECK-LABEL: func.func @test_maxpool_2d_same_upper
func.func @test_maxpool_2d_same_upper(%arg0: !torch.vtensor<[1,3,32,32],f32>) -> !torch.vtensor<[1,3,32,32],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 12 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: %[[int0:.*]] = torch.constant.int 0
    // CHECK: %[[int1:.*]] = torch.constant.int 1
    // CHECK: %[[int0_0:.*]] = torch.constant.int 0
    // CHECK: %[[int1_1:.*]] = torch.constant.int 1
    // CHECK: %[[list0:.*]] = torch.prim.ListConstruct %[[int0]], %[[int1]], %[[int0_0]], %[[int1_1]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    // CHECK: %[[FLOAT0:.*]] = torch.constant.float -1.7976931348623157E+308
    // CHECK: %[[FUNC1:.*]] = torch.aten.constant_pad_nd %arg0, %[[list0]], %[[FLOAT0]] : !torch.vtensor<[1,3,32,32],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[1,3,33,33],f32>
    // CHECK: %[[int2:.*]] = torch.constant.int 2
    // CHECK: %[[int2_2:.*]] = torch.constant.int 2
    // CHECK: %[[list1:.*]] = torch.prim.ListConstruct %[[int2]], %[[int2_2]] : (!torch.int, !torch.int) -> !torch.list<int>
    // CHECK: %[[int0_3:.*]] = torch.constant.int 0
    // CHECK: %[[int0_4:.*]] = torch.constant.int 0
    // CHECK: %[[list2:.*]] = torch.prim.ListConstruct %[[int0_3]], %[[int0_4]] : (!torch.int, !torch.int) -> !torch.list<int>
    // CHECK: %[[int1_5:.*]] = torch.constant.int 1
    // CHECK: %[[int1_6:.*]] = torch.constant.int 1
    // CHECK: %[[list3:.*]] = torch.prim.ListConstruct %[[int1_5]], %[[int1_6]] : (!torch.int, !torch.int) -> !torch.list<int>
    // CHECK: %[[int1_7:.*]] = torch.constant.int 1
    // CHECK: %[[int1_8:.*]] = torch.constant.int 1
    // CHECK: %[[list4:.*]] = torch.prim.ListConstruct %[[int1_7]], %[[int1_8]] : (!torch.int, !torch.int) -> !torch.list<int>
    // CHECK: %[[FALSE:.*]] = torch.constant.bool false
    // CHECK: %[[FUNC6:.*]] = torch.aten.max_pool2d %[[FUNC1]], %[[list1]], %[[list3]], %[[list2]], %[[list4]], %[[FALSE]] : !torch.vtensor<[1,3,33,33],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,32,32],f32>
    %0 = torch.operator "onnx.MaxPool"(%arg0) {torch.onnx.auto_pad = "SAME_UPPER", torch.onnx.kernel_shape = [2 : si64, 2 : si64]} : (!torch.vtensor<[1,3,32,32],f32>) -> !torch.vtensor<[1,3,32,32],f32>
    return %0 : !torch.vtensor<[1,3,32,32],f32>
}

// -----

// CHECK-LABEL: func.func @test_maxpool_2d_precomputed_same_upper
func.func @test_maxpool_2d_precomputed_same_upper(%arg0: !torch.vtensor<[1,1,5,5],f32>) -> !torch.vtensor<[1,1,3,3],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 12 : si64}{
	// CHECK: %[[int3:.*]] = torch.constant.int 3
	// CHECK: %[[int3_0:.*]] = torch.constant.int 3
	// CHECK: %[[list0:.*]] = torch.prim.ListConstruct %[[int3]], %[[int3_0]] : (!torch.int, !torch.int) -> !torch.list<int>
	// CHECK: %[[int1:.*]] = torch.constant.int 1
	// CHECK: %[[int1_1:.*]] = torch.constant.int 1
	// CHECK: %[[list1:.*]] = torch.prim.ListConstruct %[[int1]], %[[int1_1]] : (!torch.int, !torch.int) -> !torch.list<int>
	// CHECK: %[[int2:.*]] = torch.constant.int 2
	// CHECK: %[[int2_2:.*]] = torch.constant.int 2
	// CHECK: %[[list2:.*]] = torch.prim.ListConstruct %[[int2]], %[[int2_2]] : (!torch.int, !torch.int) -> !torch.list<int>
	// CHECK: %[[int1_3:.*]] = torch.constant.int 1
	// CHECK: %[[int1_4:.*]] = torch.constant.int 1
	// CHECK: %[[list3:.*]] = torch.prim.ListConstruct %[[int1_3]], %[[int1_4]] : (!torch.int, !torch.int) -> !torch.list<int>
	// CHECK: %[[FALSE:.*]] = torch.constant.bool false
	// CHECK: %[[FUNC4:.*]] = torch.aten.max_pool2d %arg0, %[[list0]], %[[list2]], %[[list1]], %[[list3]], %[[FALSE]] : !torch.vtensor<[1,1,5,5],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,1,3,3],f32>
%0 = torch.operator "onnx.MaxPool"(%arg0) {torch.onnx.auto_pad = "SAME_UPPER", torch.onnx.kernel_shape = [3 : si64, 3 : si64], torch.onnx.strides = [2 : si64, 2 : si64]} : (!torch.vtensor<[1,1,5,5],f32>) -> !torch.vtensor<[1,1,3,3],f32>
return %0 : !torch.vtensor<[1,1,3,3],f32>
}


// -----

// CHECK-LABEL: func.func @test_maxpool_symmetric_pad
func.func @test_maxpool_symmetric_pad(%arg0: !torch.vtensor<[1,64,112,112],f32>) -> !torch.vtensor<[1,64,56,56],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 12 : si64} {
  // CHECK: %[[INT3:.*]] = torch.constant.int 3
  // CHECK: %[[INT3_0:.*]] = torch.constant.int 3
  // CHECK: %[[LIST:.*]] = torch.prim.ListConstruct %[[INT3]], %[[INT3_0]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[INT1:.*]] = torch.constant.int 1
  // CHECK: %[[INT1_1:.*]] = torch.constant.int 1
  // CHECK: %[[LIST2:.*]] = torch.prim.ListConstruct %[[INT1]], %[[INT1_1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[INT2:.*]] = torch.constant.int 2
  // CHECK: %[[INT2_4:.*]] = torch.constant.int 2
  // CHECK: %[[LIST3:.*]] = torch.prim.ListConstruct %[[INT2]], %[[INT2_4]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[INT1_2:.*]] = torch.constant.int 1
  // CHECK: %[[INT1_3:.*]] = torch.constant.int 1
  // CHECK: %[[DILATION:.*]] = torch.prim.ListConstruct %[[INT1_2]], %[[INT1_3]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[OUT:.*]] = torch.aten.max_pool2d %arg0, %[[LIST]], %[[LIST3]], %[[LIST2]], %[[DILATION]], %[[FALSE]] : !torch.vtensor<[1,64,112,112],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,64,56,56],f32>
  // CHECK: return %[[OUT]] : !torch.vtensor<[1,64,56,56],f32>
  %0 = torch.operator "onnx.MaxPool"(%arg0) {torch.onnx.ceil_mode = 0 : si64, torch.onnx.kernel_shape = [3 : si64, 3 : si64], torch.onnx.pads = [1 : si64, 1 : si64, 1 : si64, 1 : si64], torch.onnx.strides = [2 : si64, 2 : si64]} : (!torch.vtensor<[1,64,112,112],f32>) -> !torch.vtensor<[1,64,56,56],f32>
  return %0 : !torch.vtensor<[1,64,56,56],f32>
}

// -----

// CHECK-LABEL: func.func @test_maxroipool
func.func @test_maxroipool(%arg0: !torch.vtensor<[8,3,32,32],f32>, %arg1: !torch.vtensor<[2,5],f32>) -> !torch.vtensor<[2,3,2,2],f32> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 21 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[INT2:.*]] = torch.constant.int 2
  // CHECK: %[[INT2_0:.*]] = torch.constant.int 2
  // CHECK: %[[LIST0:.*]] = torch.prim.ListConstruct %[[INT2]], %[[INT2_0]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[FLOAT1:.*]] = torch.constant.float 1.000000e+00
  // CHECK: %[[TRUE:.*]] = torch.constant.bool true
  // CHECK: %[[INT0:.*]] = torch.constant.int 0
  // CHECK: %[[INT1:.*]] = torch.constant.int 1
  // CHECK: %[[INT2_1:.*]] = torch.constant.int 2
  // CHECK: %[[INT3:.*]] = torch.constant.int 3
  // CHECK: %[[INT4:.*]] = torch.constant.int 4
  // CHECK: %[[INT5:.*]] = torch.constant.int 5
  // CHECK: %[[INT2_2:.*]] = torch.constant.int 2
  // CHECK: %[[INT1_3:.*]] = torch.constant.int 1
  // CHECK: %[[SELECT1:.*]] = torch.aten.select.int %arg1, %[[INT1]], %[[INT0]] : !torch.vtensor<[2,5],f32>, !torch.int, !torch.int -> !torch.vtensor<[?],f32>
  // CHECK: %[[CAST1:.*]] = torch.aten._cast_Long %[[SELECT1]], %[[TRUE]] : !torch.vtensor<[?],f32>, !torch.bool -> !torch.vtensor<[?],si64>
  // CHECK: %[[SLICE1:.*]] = torch.aten.slice.Tensor %arg1, %[[INT1]], %[[INT1]], %[[INT5]], %[[INT1]] : !torch.vtensor<[2,5],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?,4],f32>
  // CHECK: %[[MUL1:.*]] = torch.aten.mul.Scalar %[[SLICE1]], %[[FLOAT1]] : !torch.vtensor<[?,4],f32>, !torch.float -> !torch.vtensor<[?,4],f32>
  // CHECK: %[[CAST2:.*]] = torch.aten._cast_Long %[[MUL1]], %[[TRUE]] : !torch.vtensor<[?,4],f32>, !torch.bool -> !torch.vtensor<[?,4],si64>
  // CHECK: %[[INT0_4:.*]] = torch.constant.int 0
  // CHECK: %[[SELECT2:.*]] = torch.aten.select.int %[[CAST2]], %[[INT0]], %[[INT0_4]] : !torch.vtensor<[?,4],si64>, !torch.int, !torch.int -> !torch.vtensor<[4],si64>
  // CHECK: %[[SELECT3:.*]] = torch.aten.select.int %[[CAST1]], %[[INT0]], %[[INT0_4]] : !torch.vtensor<[?],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM1:.*]] = torch.aten.item %[[SELECT3]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[SELECT4:.*]] = torch.aten.select.int %[[SELECT2]], %[[INT0]], %[[INT0]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM2:.*]] = torch.aten.item %[[SELECT4]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[SELECT5:.*]] = torch.aten.select.int %[[SELECT2]], %[[INT0]], %[[INT1]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM3:.*]] = torch.aten.item %[[SELECT5]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[SELECT6:.*]] = torch.aten.select.int %[[SELECT2]], %[[INT0]], %[[INT2_1]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM4:.*]] = torch.aten.item %[[SELECT6]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[SELECT7:.*]] = torch.aten.select.int %[[SELECT2]], %[[INT0]], %[[INT3]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM5:.*]] = torch.aten.item %[[SELECT7]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[ADD1:.*]] = torch.aten.add %[[ITEM4]], %[[INT1]] : !torch.int, !torch.int -> !torch.int
  // CHECK: %[[ADD2:.*]] = torch.aten.add %[[ITEM5]], %[[INT1]] : !torch.int, !torch.int -> !torch.int
  // CHECK: %[[SELECT8:.*]] = torch.aten.select.int %arg0, %[[INT0]], %[[ITEM1]] : !torch.vtensor<[8,3,32,32],f32>, !torch.int, !torch.int -> !torch.vtensor<[3,32,32],f32>
  // CHECK: %[[SLICE2:.*]] = torch.aten.slice.Tensor %[[SELECT8]], %[[INT1_3]], %[[ITEM3]], %[[ADD2]], %[[INT1]] : !torch.vtensor<[3,32,32],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[3,?,?],f32>
  // CHECK: %[[SLICE3:.*]] = torch.aten.slice.Tensor %[[SLICE2]], %[[INT2_2]], %[[ITEM2]], %[[ADD1]], %[[INT1]] : !torch.vtensor<[3,?,?],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[3,?,?],f32>
  // CHECK: %[[RESULT0:.*]], %[[RESULT1:.*]] = torch.aten.adaptive_max_pool2d %[[SLICE3]], %[[LIST0]] : !torch.vtensor<[3,?,?],f32>, !torch.list<int> -> !torch.vtensor<[3,2,2],f32>, !torch.vtensor<[3,2,2],si64>
  // CHECK: %[[INT1_5:.*]] = torch.constant.int 1
  // CHECK: %[[SELECT9:.*]] = torch.aten.select.int %[[CAST2]], %[[INT0]], %[[INT1_5]] : !torch.vtensor<[?,4],si64>, !torch.int, !torch.int -> !torch.vtensor<[4],si64>
  // CHECK: %[[SELECT10:.*]] = torch.aten.select.int %[[CAST1]], %[[INT0]], %[[INT1_5]] : !torch.vtensor<[?],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM6:.*]] = torch.aten.item %[[SELECT10]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[SELECT11:.*]] = torch.aten.select.int %[[SELECT9]], %[[INT0]], %[[INT0]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM7:.*]] = torch.aten.item %[[SELECT11]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[SELECT12:.*]] = torch.aten.select.int %[[SELECT9]], %[[INT0]], %[[INT1]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM8:.*]] = torch.aten.item %[[SELECT12]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[SELECT13:.*]] = torch.aten.select.int %[[SELECT9]], %[[INT0]], %[[INT2_1]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM9:.*]] = torch.aten.item %[[SELECT13]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[SELECT14:.*]] = torch.aten.select.int %[[SELECT9]], %[[INT0]], %[[INT3]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM10:.*]] = torch.aten.item %[[SELECT14]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[ADD3:.*]] = torch.aten.add %[[ITEM9]], %[[INT1]] : !torch.int, !torch.int -> !torch.int
  // CHECK: %[[ADD4:.*]] = torch.aten.add %[[ITEM10]], %[[INT1]] : !torch.int, !torch.int -> !torch.int
  // CHECK: %[[SELECT15:.*]] = torch.aten.select.int %arg0, %[[INT0]], %[[ITEM6]] : !torch.vtensor<[8,3,32,32],f32>, !torch.int, !torch.int -> !torch.vtensor<[3,32,32],f32>
  // CHECK: %[[SLICE4:.*]] = torch.aten.slice.Tensor %[[SELECT15]], %[[INT1_3]], %[[ITEM8]], %[[ADD4]], %[[INT1]] : !torch.vtensor<[3,32,32],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[3,?,?],f32>
  // CHECK: %[[SLICE5:.*]] = torch.aten.slice.Tensor %[[SLICE4]], %[[INT2_2]], %[[ITEM7]], %[[ADD3]], %[[INT1]] : !torch.vtensor<[3,?,?],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[3,?,?],f32>
  // CHECK: %[[RESULT0_6:.*]], %[[RESULT1_7:.*]] = torch.aten.adaptive_max_pool2d %[[SLICE5]], %[[LIST0]] : !torch.vtensor<[3,?,?],f32>, !torch.list<int> -> !torch.vtensor<[3,2,2],f32>, !torch.vtensor<[3,2,2],si64>
  // CHECK: %[[LIST1:.*]] = torch.prim.ListConstruct %[[RESULT0]], %[[RESULT0_6]] : (!torch.vtensor<[3,2,2],f32>, !torch.vtensor<[3,2,2],f32>) -> !torch.list<vtensor<[3,2,2],f32>>
  // CHECK: %[[STACK:.*]] = torch.aten.stack %[[LIST1]], %[[INT0]] : !torch.list<vtensor<[3,2,2],f32>>, !torch.int -> !torch.vtensor<[2,3,2,2],f32>
  // CHECK: return %[[STACK]] : !torch.vtensor<[2,3,2,2],f32>
  %0 = torch.operator "onnx.MaxRoiPool"(%arg0, %arg1) {torch.onnx.pooled_shape = [2 : si64, 2 : si64], torch.onnx.spatial_scale = 1.000000e+00 : f32} : (!torch.vtensor<[8,3,32,32],f32>, !torch.vtensor<[2,5],f32>) -> !torch.vtensor<[2,3,2,2],f32>
  return %0 : !torch.vtensor<[2,3,2,2],f32>
}

// -----

// CHECK-LABEL: @test_gelu_default_1
func.func @test_gelu_default_1(%arg0: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 20 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[STR1:.*]] = torch.constant.str "none"
  // CHECK: torch.aten.gelu %arg0, %[[STR1]] : !torch.vtensor<[3],f32>, !torch.str -> !torch.vtensor<[3],f32>
  %0 = torch.operator "onnx.Gelu"(%arg0) : (!torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32>
  return %0 : !torch.vtensor<[3],f32>
}

// -----

// CHECK-LABEL: @test_gelu_default_2
func.func @test_gelu_default_2(%arg0: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 20 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[STR1:.*]] = torch.constant.str "none"
  // CHECK: torch.aten.gelu %arg0, %[[STR1]] : !torch.vtensor<[3,4,5],f32>, !torch.str -> !torch.vtensor<[3,4,5],f32>
  %0 = torch.operator "onnx.Gelu"(%arg0) : (!torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
  return %0 : !torch.vtensor<[3,4,5],f32>
}

// -----

// CHECK-LABEL: @test_gelu_tanh_1
func.func @test_gelu_tanh_1(%arg0: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 20 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[STR1:.*]] = torch.constant.str "tanh"
  // CHECK: torch.aten.gelu %arg0, %[[STR1]] : !torch.vtensor<[3],f32>, !torch.str -> !torch.vtensor<[3],f32>
  %0 = torch.operator "onnx.Gelu"(%arg0) {torch.onnx.approximate = "tanh"} : (!torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32>
  return %0 : !torch.vtensor<[3],f32>
}

// -----

// CHECK-LABEL: @test_gelu_tanh_2
func.func @test_gelu_tanh_2(%arg0: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 20 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[STR1:.*]] = torch.constant.str "tanh"
  // CHECK: torch.aten.gelu %arg0, %[[STR1]] : !torch.vtensor<[3,4,5],f32>, !torch.str -> !torch.vtensor<[3,4,5],f32>
  %0 = torch.operator "onnx.Gelu"(%arg0) {torch.onnx.approximate = "tanh"} : (!torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
  return %0 : !torch.vtensor<[3,4,5],f32>
}

// -----

// CHECK-LABEL: @test_grid_sampler01
// CHECK: %[[INT0:.*]] = torch.constant.int 0
// CHECK: %[[INT0_0:.*]] = torch.constant.int 0
// CHECK: %[[B0:.*]] = torch.constant.bool false
// CHECK: %[[A0:.*]] = torch.aten.grid_sampler %arg0, %arg1, %[[INT0]], %[[INT0_0]], %[[B0]] : !torch.vtensor<[5,10,10,4],f32>
func.func @test_grid_sampler01(%arg0: !torch.vtensor<[5,10,10,4],f32>, %arg1: !torch.vtensor<[5,7,8,2],f32>) -> !torch.vtensor<[?,?,?,?],f32> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 17 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  %0 = torch.operator "onnx.GridSample" (%arg0, %arg1) {torch.onnx.align_corners = 0 : si64, torch.onnx.mode = "linear", torch.onnx.padding_mode = "zeros"} : (!torch.vtensor<[5,10,10,4],f32>, !torch.vtensor<[5,7,8,2],f32>) -> !torch.vtensor<[?,?,?,?],f32>
  return %0 : !torch.vtensor<[?,?,?,?],f32>
}

// -----

// CHECK-LABEL: @test_grid_sampler02
// CHECK: %[[INT0:.*]] = torch.constant.int 0
// CHECK: %[[INT0_0:.*]] = torch.constant.int 0
// CHECK: %[[B0:.*]] = torch.constant.bool true
// CHECK: %[[A0:.*]] = torch.aten.grid_sampler %arg0, %arg1, %[[INT0]], %[[INT0_0]], %[[B0]] : !torch.vtensor<[5,10,10,4],f32>
func.func @test_grid_sampler02(%arg0: !torch.vtensor<[5,10,10,4],f32>, %arg1: !torch.vtensor<[5,7,8,2],f32>) -> !torch.vtensor<[?,?,?,?],f32> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 17 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  %0 = torch.operator "onnx.GridSample" (%arg0, %arg1) {torch.onnx.align_corners = 1 : si64, torch.onnx.padding_mode = "zeros"} : (!torch.vtensor<[5,10,10,4],f32>, !torch.vtensor<[5,7,8,2],f32>) -> !torch.vtensor<[?,?,?,?],f32>
  return %0 : !torch.vtensor<[?,?,?,?],f32>
}

// -----

// CHECK-LABEL: func.func @test_oldest_pad
func.func @test_oldest_pad(%arg0: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[5,4],f32> attributes {torch.onnx_meta.opset_version = 1 : si64} {
  // CHECK: %[[int0:.*]] = torch.constant.int 0
  // CHECK: %[[int0_0:.*]] = torch.constant.int 0
  // CHECK: %[[int2:.*]] = torch.constant.int 2
  // CHECK: %[[int0_1:.*]] = torch.constant.int 0
  // CHECK: %[[float0:.*]] = torch.constant.float 0.000000e+00
  // CHECK: %[[list:.*]] = torch.prim.ListConstruct %[[int0_0]], %[[int0_1]], %[[int0]], %[[int2]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[pad:.*]] = torch.aten.constant_pad_nd %arg0, %[[list]], %[[float0]] : !torch.vtensor<[3,4],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[5,4],f32>
  // CHECK: return %[[pad]] : !torch.vtensor<[5,4],f32>
  %0 = torch.operator "onnx.Pad"(%arg0) {torch.onnx.mode = "constant", torch.onnx.paddings = [0 : si64, 0 : si64, 2 : si64, 0 : si64], torch.onnx.value = 0.000000e+00 : f32} : (!torch.vtensor<[3,4],f32>) -> !torch.vtensor<[5,4],f32>
  return %0 : !torch.vtensor<[5,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_old_pad
func.func @test_old_pad(%arg0: !torch.vtensor<[3,4],f32>) -> !torch.vtensor<[5,4],f32> attributes {torch.onnx_meta.opset_version = 11 : si64} {
  // CHECK: %[[int0:.*]] = torch.constant.int 0
  // CHECK: %[[int0_0:.*]] = torch.constant.int 0
  // CHECK: %[[int2:.*]] = torch.constant.int 2
  // CHECK: %[[int0_1:.*]] = torch.constant.int 0
  // CHECK: %[[float0:.*]] = torch.constant.float 0.000000e+00
  // CHECK: %[[list:.*]] = torch.prim.ListConstruct %[[int0_0]], %[[int0_1]], %[[int0]], %[[int2]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[pad:.*]] = torch.aten.constant_pad_nd %arg0, %[[list]], %[[float0]] : !torch.vtensor<[3,4],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[5,4],f32>
  // CHECK: return %[[pad]] : !torch.vtensor<[5,4],f32>
  %0 = torch.operator "onnx.Pad"(%arg0) {torch.onnx.mode = "constant", torch.onnx.pads = [0 : si64, 0 : si64, 2 : si64, 0 : si64], torch.onnx.value = 0.000000e+00 : f32} : (!torch.vtensor<[3,4],f32>) -> !torch.vtensor<[5,4],f32>
  return %0 : !torch.vtensor<[5,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_pad
func.func @test_pad(%arg0: !torch.vtensor<[3,4],f32>, %arg1: !torch.vtensor<[4], si64>, %arg2: !torch.vtensor<[], f32>) -> !torch.vtensor<[5,4],f32> attributes {torch.onnx_meta.opset_version = 19 : si64} {
  // CHECK: %[[INT0:.+]] = torch.constant.int 0
  // CHECK: %[[INT0_0:.+]] = torch.constant.int 0
  // CHECK: %[[SELECT_0:.+]] = torch.aten.select.int %arg1, %[[INT0]], %[[INT0_0]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM_0:.+]] = torch.aten.item %[[SELECT_0]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[INT1:.+]] = torch.constant.int 1
  // CHECK: %[[SELECT_1:.+]] = torch.aten.select.int %arg1, %[[INT0]], %[[INT1]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM_1:.+]] = torch.aten.item %[[SELECT_1]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[INT2:.+]] = torch.constant.int 2
  // CHECK: %[[SELECT_2:.+]] = torch.aten.select.int %arg1, %[[INT0]], %[[INT2]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM_2:.+]] = torch.aten.item %[[SELECT_2]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[INT3:.+]] = torch.constant.int 3
  // CHECK: %[[SELECT_3:.+]] = torch.aten.select.int %arg1, %[[INT0]], %[[INT3]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM_3:.+]] = torch.aten.item %[[SELECT_3]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[VAL:.+]] = torch.aten.item %arg2 : !torch.vtensor<[],f32> -> !torch.float
  // CHECK: %[[LIST:.+]] = torch.prim.ListConstruct %[[ITEM_1]], %[[ITEM_3]], %[[ITEM_0]], %[[ITEM_2]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[PAD:.+]] = torch.aten.constant_pad_nd %arg0, %[[LIST]], %[[VAL]] : !torch.vtensor<[3,4],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[5,4],f32>
  // CHECK: return %[[PAD]] : !torch.vtensor<[5,4],f32>
  %0 = torch.operator "onnx.Pad"(%arg0, %arg1, %arg2) {torch.onnx.mode = "constant"} : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[4], si64>, !torch.vtensor<[], f32>) -> !torch.vtensor<[5,4],f32>
  return %0 : !torch.vtensor<[5,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_i32pad
func.func @test_i32pad(%arg0: !torch.vtensor<[3,4],si32>, %arg1: !torch.vtensor<[4], si64>, %arg2: !torch.vtensor<[], si32>) -> !torch.vtensor<[5,4],si32> attributes {torch.onnx_meta.opset_version = 19 : si64} {
  // CHECK: %[[INT0:.+]] = torch.constant.int 0
  // CHECK: %[[INT0_0:.+]] = torch.constant.int 0
  // CHECK: %[[SELECT_0:.+]] = torch.aten.select.int %arg1, %[[INT0]], %[[INT0_0]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM_0:.+]] = torch.aten.item %[[SELECT_0]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[INT1:.+]] = torch.constant.int 1
  // CHECK: %[[SELECT_1:.+]] = torch.aten.select.int %arg1, %[[INT0]], %[[INT1]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM_1:.+]] = torch.aten.item %[[SELECT_1]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[INT2:.+]] = torch.constant.int 2
  // CHECK: %[[SELECT_2:.+]] = torch.aten.select.int %arg1, %[[INT0]], %[[INT2]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM_2:.+]] = torch.aten.item %[[SELECT_2]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[INT3:.+]] = torch.constant.int 3
  // CHECK: %[[SELECT_3:.+]] = torch.aten.select.int %arg1, %[[INT0]], %[[INT3]] : !torch.vtensor<[4],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK: %[[ITEM_3:.+]] = torch.aten.item %[[SELECT_3]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK: %[[VAL:.+]] = torch.aten.item %arg2 : !torch.vtensor<[],si32> -> !torch.int
  // CHECK: %[[LIST:.+]] = torch.prim.ListConstruct %[[ITEM_1]], %[[ITEM_3]], %[[ITEM_0]], %[[ITEM_2]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[PAD:.+]] = torch.aten.constant_pad_nd %arg0, %[[LIST]], %[[VAL]] : !torch.vtensor<[3,4],si32>, !torch.list<int>, !torch.int -> !torch.vtensor<[5,4],si32>
  // CHECK: return %[[PAD]] : !torch.vtensor<[5,4],si32>
  %0 = torch.operator "onnx.Pad"(%arg0, %arg1, %arg2) {torch.onnx.mode = "constant"} : (!torch.vtensor<[3,4],si32>, !torch.vtensor<[4], si64>, !torch.vtensor<[], si32>) -> !torch.vtensor<[5,4],si32>
  return %0 : !torch.vtensor<[5,4],si32>
}

// -----

// CHECK-LABEL: @test_pad_optional_constant
// CHECK-SAME:    %[[ARG0:.*]]: !torch.vtensor<[3,4],f32>
// CHECK-SAME:    %[[ARG1:.*]]: !torch.vtensor<[4],si64>
// CHECK: %[[VAL:.+]] = torch.constant.float 0
// CHECK: torch.aten.constant_pad_nd %[[ARG0]], %{{.*}}, %[[VAL]] : !torch.vtensor<[3,4],f32>, !torch.list<int>, !torch.float -> !torch.vtensor<[5,4],f32>

func.func @test_pad_optional_constant(%arg0: !torch.vtensor<[3,4],f32>, %arg1: !torch.vtensor<[4], si64>) -> !torch.vtensor<[5,4],f32> attributes {torch.onnx_meta.opset_version = 19 : si64} {
  %0 = torch.operator "onnx.Pad"(%arg0, %arg1) {torch.onnx.mode = "constant"} : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[4], si64>) -> !torch.vtensor<[5,4],f32>
  return %0 : !torch.vtensor<[5,4],f32>
}

// -----

// CHECK-LABEL: @test_pad_wrap
// CHECK-SAME:    %[[ARG0:.*]]: !torch.vtensor<[3,4],f32>
// CHECK-SAME:    %[[ARG1:.*]]: !torch.vtensor<[4],si64>
// CHECK: %[[VAL:.+]] = torch.constant.none
// CHECK: %[[STR:.+]] = torch.constant.str "circular"
// CHECK: torch.aten.pad %[[ARG0]], %{{.*}}, %[[STR]], %[[VAL]] : !torch.vtensor<[3,4],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[5,4],f32>

func.func @test_pad_wrap(%arg0: !torch.vtensor<[3,4],f32>, %arg1: !torch.vtensor<[4], si64>) -> !torch.vtensor<[5,4],f32> attributes {torch.onnx_meta.opset_version = 19 : si64} {
  %0 = torch.operator "onnx.Pad"(%arg0, %arg1) {torch.onnx.mode = "wrap"} : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[4], si64>) -> !torch.vtensor<[5,4],f32>
  return %0 : !torch.vtensor<[5,4],f32>
}

// -----

// CHECK-LABEL: @test_pad_edge
// CHECK-SAME:    %[[ARG0:.*]]: !torch.vtensor<[3,4],f32>
// CHECK-SAME:    %[[ARG1:.*]]: !torch.vtensor<[4],si64>
// CHECK: %[[VAL:.+]] = torch.constant.none
// CHECK: %[[STR:.+]] = torch.constant.str "replicate"
// CHECK: torch.aten.pad %[[ARG0]], %{{.*}}, %[[STR]], %[[VAL]] : !torch.vtensor<[3,4],f32>, !torch.list<int>, !torch.str, !torch.none -> !torch.vtensor<[5,4],f32>

func.func @test_pad_edge(%arg0: !torch.vtensor<[3,4],f32>, %arg1: !torch.vtensor<[4], si64>) -> !torch.vtensor<[5,4],f32> attributes {torch.onnx_meta.opset_version = 19 : si64} {
  %0 = torch.operator "onnx.Pad"(%arg0, %arg1) {torch.onnx.mode = "edge"} : (!torch.vtensor<[3,4],f32>, !torch.vtensor<[4], si64>) -> !torch.vtensor<[5,4],f32>
  return %0 : !torch.vtensor<[5,4],f32>
}

// -----

func.func @test_center_crop_pad_crop_axes_chw_expanded(%arg0: !torch.vtensor<[4,5],f32>, %arg1: !torch.vtensor<[4],si64>, %arg2: !torch.vtensor<[2],si64>) -> !torch.vtensor<[?,?],f32> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64} {

  // CHECK:  %[[NONE:.+]] = torch.constant.none
  // CHECK:  %[[ZERO:.+]] = torch.constant.int 0

  // CHECK:  %[[IDX:.+]] = torch.constant.int 0
  // CHECK:  %[[SEL:.+]] = torch.aten.select.int %arg1, %[[ZERO]], %[[IDX]]
  // CHECK:  %[[PAD0:.+]] = torch.aten.item %[[SEL]]

  // CHECK:  %[[IDX:.+]] = torch.constant.int 1
  // CHECK:  %[[SEL:.+]] = torch.aten.select.int %arg1, %[[ZERO]], %[[IDX]]
  // CHECK:  %[[PAD1:.+]] = torch.aten.item %[[SEL]]

  // CHECK:  %[[IDX:.+]] = torch.constant.int 2
  // CHECK:  %[[SEL:.+]] = torch.aten.select.int %arg1, %[[ZERO]], %[[IDX]]
  // CHECK:  %[[PAD2:.+]] = torch.aten.item %[[SEL]]

  // CHECK:  %[[IDX:.+]] = torch.constant.int 3
  // CHECK:  %[[SEL:.+]] = torch.aten.select.int %arg1, %[[ZERO]], %[[IDX]]
  // CHECK:  %[[PAD3:.+]] = torch.aten.item %[[SEL]]

  // CHECK:  %[[ZERO:.+]] = torch.constant.int 0
  // CHECK:  %[[RANK:.+]] = torch.constant.int 2

  // CHECK:  %[[IDX:.+]] = torch.constant.int 0
  // CHECK:  %[[SEL:.+]] = torch.aten.select.int %arg2, %[[ZERO]], %[[IDX]]
  // CHECK:  %[[ITEM:.+]] = torch.aten.item %[[SEL]]
  // CHECK:  %[[LT:.+]] = torch.aten.lt.int %[[ITEM]], %[[ZERO]]
  // CHECK:  %[[INT:.+]] = torch.aten.Int.bool %[[LT]]
  // CHECK:  %[[MUL:.+]] = torch.aten.mul.int %[[INT]], %[[RANK]]
  // CHECK:  %[[AXIS0:.+]] = torch.aten.add.int %[[MUL]], %[[ITEM]]

  // CHECK:  %[[IDX:.+]] = torch.constant.int 1
  // CHECK:  %[[SEL:.+]] = torch.aten.select.int %arg2, %[[ZERO]], %[[IDX]]
  // CHECK:  %[[ITEM:.+]] = torch.aten.item %[[SEL]]
  // CHECK:  %[[LT:.+]] = torch.aten.lt.int %[[ITEM]], %[[ZERO]]
  // CHECK:  %[[INT:.+]] = torch.aten.Int.bool %[[LT]]
  // CHECK:  %[[MUL:.+]] = torch.aten.mul.int %[[INT]], %[[RANK]]
  // CHECK:  %[[AXIS1:.+]] = torch.aten.add.int %[[MUL]], %[[ITEM]]


  // CHECK:  %[[AX:.+]] = torch.constant.int 0
  // CHECK:  %[[EQ:.+]] = torch.aten.eq.int %[[AXIS0]], %[[AX]]
  // CHECK:  %[[INT:.+]] = torch.aten.Int.bool %[[EQ]]
  // CHECK:  %[[MUL0:.+]] = torch.aten.mul.int %[[INT]], %[[PAD0]]
  // CHECK:  %[[MUL1:.+]] = torch.aten.mul.int %[[INT]], %[[PAD2]]
  // CHECK:  %[[ADD0:.+]] = torch.aten.add.int %[[ZERO]], %[[MUL0]]
  // CHECK:  %[[ADD1:.+]] = torch.aten.add.int %[[ZERO]], %[[MUL1]]

  // CHECK:  %[[EQ:.+]] = torch.aten.eq.int %[[AXIS1]], %[[AX]]
  // CHECK:  %[[INT:.+]] = torch.aten.Int.bool %[[EQ]]
  // CHECK:  %[[MUL0:.+]] = torch.aten.mul.int %[[INT]], %[[PAD1]]
  // CHECK:  %[[MUL1:.+]] = torch.aten.mul.int %[[INT]], %[[PAD3]]
  // CHECK:  %[[BEGIN0:.+]] = torch.aten.add.int %[[ADD0]], %[[MUL0]]
  // CHECK:  %[[END0:.+]] = torch.aten.add.int %[[ADD1]], %[[MUL1]]

  // CHECK:  %[[AX:.+]] = torch.constant.int 1
  // CHECK:  %[[EQ:.+]] = torch.aten.eq.int %[[AXIS0]], %[[AX]]
  // CHECK:  %[[INT:.+]] = torch.aten.Int.bool %[[EQ]]
  // CHECK:  %[[MUL0:.+]] = torch.aten.mul.int %[[INT]], %[[PAD0]]
  // CHECK:  %[[MUL1:.+]] = torch.aten.mul.int %[[INT]], %[[PAD2]]
  // CHECK:  %[[ADD0:.+]] = torch.aten.add.int %[[ZERO]], %[[MUL0]]
  // CHECK:  %[[ADD1:.+]] = torch.aten.add.int %[[ZERO]], %[[MUL1]]

  // CHECK:  %[[EQ:.+]] = torch.aten.eq.int %[[AXIS1]], %[[AX]]
  // CHECK:  %[[INT:.+]] = torch.aten.Int.bool %[[EQ]]
  // CHECK:  %[[MUL0:.+]] = torch.aten.mul.int %[[INT]], %[[PAD1]]
  // CHECK:  %[[MUL1:.+]] = torch.aten.mul.int %[[INT]], %[[PAD3]]
  // CHECK:  %[[BEGIN1:.+]] = torch.aten.add.int %[[ADD0]], %[[MUL0]]
  // CHECK:  %[[END1:.+]] = torch.aten.add.int %[[ADD1]], %[[MUL1]]

  // CHECK:  %[[LIST:.+]] = torch.prim.ListConstruct %[[BEGIN1]], %[[END1]], %[[BEGIN0]], %[[END0]]
  // CHECK:  %[[MODE:.+]] = torch.constant.str "constant"
  // CHECK:  %[[PAD:.+]] = torch.aten.pad %arg0, %[[LIST]], %[[MODE]], %[[NONE]]
  %none = torch.constant.none
  %0 = torch.operator "onnx.Pad"(%arg0, %arg1, %none, %arg2) : (!torch.vtensor<[4,5],f32>, !torch.vtensor<[4],si64>, !torch.none, !torch.vtensor<[2],si64>) -> !torch.vtensor<[?,?],f32>
  return %0 : !torch.vtensor<[?,?],f32>
}

// -----

// CHECK-LABEL: func.func @test_pow
func.func @test_pow(%arg0: !torch.vtensor<[3,4,5],f32>, %arg1: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 15 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: torch.aten.pow.Tensor_Tensor %arg0, %arg1 : !torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],f32> -> !torch.vtensor<[3,4,5],f32>
  %0 = torch.operator "onnx.Pow"(%arg0, %arg1) : (!torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
  return %0 : !torch.vtensor<[3,4,5],f32>
}

// -----

// CHECK-LABEL: func.func @test_pow_i32
func.func @test_pow_i32(%arg0: !torch.vtensor<[3,4,5],si32>, %arg1: !torch.vtensor<[3,4,5],si32>) -> !torch.vtensor<[3,4,5],si32> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 15 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[FALSE:.+]] = torch.constant.bool false
  // CHECK: %[[NONE:.+]] = torch.constant.none
  // CHECK: %[[POW:.+]] =  torch.aten.pow.Tensor_Tensor %arg0, %arg1 : !torch.vtensor<[3,4,5],si32>, !torch.vtensor<[3,4,5],si32> -> !torch.vtensor<[3,4,5],f64>
  // CHECK: %[[DTY:.+]] = torch.constant.int 3
  // CHECK: %[[ROUND:.+]] = torch.aten.round %[[POW]] : !torch.vtensor<[3,4,5],f64> -> !torch.vtensor<[3,4,5],f64>
  // CHECK: %[[RES:.+]] = torch.aten.to.dtype %[[ROUND]], %[[DTY]], %[[FALSE]], %[[FALSE]], %[[NONE]]
  // CHECK: return %[[RES]]
  %0 = torch.operator "onnx.Pow"(%arg0, %arg1) : (!torch.vtensor<[3,4,5],si32>, !torch.vtensor<[3,4,5],si32>) -> !torch.vtensor<[3,4,5],si32>
  return %0 : !torch.vtensor<[3,4,5],si32>
}

// -----

// CHECK-LABEL: func.func @test_pow_i32_f32_to_i32
func.func @test_pow_i32_f32_to_i32(%arg0: !torch.vtensor<[3,4,5],si32>, %arg1: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],si32> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 15 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[FALSE:.+]] = torch.constant.bool false
  // CHECK: %[[NONE:.+]] = torch.constant.none
  // CHECK: %[[POW:.+]] =  torch.aten.pow.Tensor_Tensor %arg0, %arg1 : !torch.vtensor<[3,4,5],si32>, !torch.vtensor<[3,4,5],f32> -> !torch.vtensor<[3,4,5],f64>
  // CHECK: %[[DTY:.+]] = torch.constant.int 3
  // CHECK: %[[ROUND:.+]] = torch.aten.round %[[POW]] : !torch.vtensor<[3,4,5],f64> -> !torch.vtensor<[3,4,5],f64>
  // CHECK: %[[RES:.+]] = torch.aten.to.dtype %[[ROUND]], %[[DTY]], %[[FALSE]], %[[FALSE]], %[[NONE]]
  // CHECK: return %[[RES]]
  %0 = torch.operator "onnx.Pow"(%arg0, %arg1) : (!torch.vtensor<[3,4,5],si32>, !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],si32>
  return %0 : !torch.vtensor<[3,4,5],si32>
}

// -----

// CHECK-LABEL: @test_hardsigmoid_example
func.func @test_hardsigmoid_example(%arg0: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 6 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[ALPHA_FLOAT:.*]] = torch.constant.float 5.000000e-01
  // CHECK: %[[BETA_FLOAT:.*]] = torch.constant.float 0.60000002384185791
  // CHECK: %[[ALPHA_MULTI_X:.*]] = torch.aten.mul.Scalar %arg0, %[[ALPHA_FLOAT]] : !torch.vtensor<[3],f32>, !torch.float -> !torch.vtensor<[3],f32>
  // CHECK: %[[F1:.*]] = torch.constant.float 1.000000e+00
  // CHECK: %[[ALPHA_MULTI_X_PLUS_BETA:.*]] = torch.aten.add.Scalar %[[ALPHA_MULTI_X]], %[[BETA_FLOAT]], %[[F1]] : !torch.vtensor<[3],f32>, !torch.float, !torch.float -> !torch.vtensor<[3],f32>
  // CHECK: %[[F0:.*]] = torch.constant.float 0.000000e+00
  // CHECK: %[[RESULT:.*]] = torch.aten.clamp %[[ALPHA_MULTI_X_PLUS_BETA]], %[[F0]], %[[F1]] : !torch.vtensor<[3],f32>, !torch.float, !torch.float -> !torch.vtensor<[3],f32>
  // CHECK: return %[[RESULT:.*]] : !torch.vtensor<[3],f32>
  %0 = torch.operator "onnx.HardSigmoid"(%arg0) {torch.onnx.alpha = 5.000000e-01 : f32, torch.onnx.beta = 6.000000e-01 : f32} : (!torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32>
  return %0 : !torch.vtensor<[3],f32>
}

// -----

// CHECK-LABEL: @test_hardsigmoid
func.func @test_hardsigmoid(%arg0: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 6 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: %[[ALPHA_FLOAT:.*]] = torch.constant.float 5.000000e-01
    // CHECK: %[[BETA_FLOAT:.*]] = torch.constant.float 0.60000002384185791
    // CHECK: %[[ALPHA_MULTI_X:.*]] = torch.aten.mul.Scalar %arg0, %[[ALPHA_FLOAT]] : !torch.vtensor<[3,4,5],f32>, !torch.float -> !torch.vtensor<[3,4,5],f32>
    // CHECK: %[[F1:.*]] = torch.constant.float 1.000000e+00
    // CHECK: %[[ALPHA_MULTI_X_PLUS_BETA:.*]] = torch.aten.add.Scalar %[[ALPHA_MULTI_X]], %[[BETA_FLOAT]], %[[F1]] : !torch.vtensor<[3,4,5],f32>, !torch.float, !torch.float -> !torch.vtensor<[3,4,5],f32>
    // CHECK: %[[F0:.*]] = torch.constant.float 0.000000e+00
    // CHECK: %[[RESULT:.*]] = torch.aten.clamp %[[ALPHA_MULTI_X_PLUS_BETA]], %[[F0]], %[[F1]] : !torch.vtensor<[3,4,5],f32>, !torch.float, !torch.float -> !torch.vtensor<[3,4,5],f32>
    // CHECK: return %[[RESULT:.*]] : !torch.vtensor<[3,4,5],f32>
  %0 = torch.operator "onnx.HardSigmoid"(%arg0) {torch.onnx.alpha = 5.000000e-01 : f32, torch.onnx.beta = 6.000000e-01 : f32} : (!torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
  return %0 : !torch.vtensor<[3,4,5],f32>
}

// -----

// CHECK-LABEL: @test_hardsigmoid_default
func.func @test_hardsigmoid_default(%arg0: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 6 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: %[[ALPHA_FLOAT:.*]] = torch.constant.float 0.20000000298023224
    // CHECK: %[[BETA_FLOAT:.*]] = torch.constant.float 5.000000e-01
    // CHECK: %[[ALPHA_MULTI_X:.*]] = torch.aten.mul.Scalar %arg0, %[[ALPHA_FLOAT]] : !torch.vtensor<[3,4,5],f32>, !torch.float -> !torch.vtensor<[3,4,5],f32>
    // CHECK: %[[F1:.*]] = torch.constant.float 1.000000e+00
    // CHECK: %[[ALPHA_MULTI_X_PLUS_BETA:.*]] = torch.aten.add.Scalar %[[ALPHA_MULTI_X]], %[[BETA_FLOAT]], %[[F1]] : !torch.vtensor<[3,4,5],f32>, !torch.float, !torch.float -> !torch.vtensor<[3,4,5],f32>
    // CHECK: %[[F0:.*]] = torch.constant.float 0.000000e+00
    // CHECK: %[[RESULT:.*]] = torch.aten.clamp %[[ALPHA_MULTI_X_PLUS_BETA]], %[[F0]], %[[F1]] : !torch.vtensor<[3,4,5],f32>, !torch.float, !torch.float -> !torch.vtensor<[3,4,5],f32>
  %0 = torch.operator "onnx.HardSigmoid"(%arg0) : (!torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
  return %0 : !torch.vtensor<[3,4,5],f32>
}

// -----

// CHECK-LABEL: @test_globalaveragepool
func.func @test_globalaveragepool(%arg0: !torch.vtensor<[1,3,5,5],f32>) -> !torch.vtensor<[1,3,1,1],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 1 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[C0:.*]] = torch.constant.int 0
  // CHECK: %[[C1:.*]] = torch.constant.int 1
  // CHECK: %[[C5:.*]] = torch.constant.int 5
  // CHECK: %[[C5_0:.*]] = torch.constant.int 5
  // CHECK: %[[KERNELSIZE:.*]] = torch.prim.ListConstruct %[[C5]], %[[C5_0]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[PADDING:.*]] = torch.prim.ListConstruct %[[C0]], %[[C0]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[STRIDE:.*]] = torch.prim.ListConstruct %[[C1]], %[[C1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[NONE:.*]] = torch.constant.none
  // CHECK: torch.aten.avg_pool2d %arg0, %[[KERNELSIZE]], %[[STRIDE]], %[[PADDING]], %[[FALSE]], %[[FALSE]], %[[NONE]] : !torch.vtensor<[1,3,5,5],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,3,1,1],f32>
  %0 = torch.operator "onnx.GlobalAveragePool"(%arg0) : (!torch.vtensor<[1,3,5,5],f32>) -> !torch.vtensor<[1,3,1,1],f32>
  return %0 : !torch.vtensor<[1,3,1,1],f32>
}

// -----

// CHECK-LABEL: @test_globalaveragepool_precomputed
func.func @test_globalaveragepool_precomputed(%arg0: !torch.vtensor<[1,1,3,3],f32>) -> !torch.vtensor<[1,1,1,1],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 1 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[C0:.*]] = torch.constant.int 0
  // CHECK: %[[C1:.*]] = torch.constant.int 1
  // CHECK: %[[C3:.*]] = torch.constant.int 3
  // CHECK: %[[C3_0:.*]] = torch.constant.int 3
  // CHECK: %[[KERNELSIZE:.*]] = torch.prim.ListConstruct %[[C3]], %[[C3_0]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[PADDING:.*]] = torch.prim.ListConstruct %[[C0]], %[[C0]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[STRIDE:.*]] = torch.prim.ListConstruct %[[C1]], %[[C1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[NONE:.*]] = torch.constant.none
  // CHECK: torch.aten.avg_pool2d %arg0, %[[KERNELSIZE]], %[[STRIDE]], %[[PADDING]], %[[FALSE]], %[[FALSE]], %[[NONE]] : !torch.vtensor<[1,1,3,3],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,1,1],f32>
  %0 = torch.operator "onnx.GlobalAveragePool"(%arg0) : (!torch.vtensor<[1,1,3,3],f32>) -> !torch.vtensor<[1,1,1,1],f32>
  return %0 : !torch.vtensor<[1,1,1,1],f32>
}

// -----

// CHECK-LABEL: @test_globalmaxpool
func.func @test_globalmaxpool(%arg0: !torch.vtensor<[1,3,5,5],f32>) -> !torch.vtensor<[1,3,1,1],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 1 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[C0:.*]] = torch.constant.int 0
  // CHECK: %[[C1:.*]] = torch.constant.int 1
  // CHECK: %[[C5:.*]] = torch.constant.int 5
  // CHECK: %[[C5_0:.*]] = torch.constant.int 5
  // CHECK: %[[KERNELSIZE:.*]] = torch.prim.ListConstruct %[[C5]], %[[C5_0]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[PADDING:.*]] = torch.prim.ListConstruct %[[C0]], %[[C0]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[DILATION:.*]] = torch.prim.ListConstruct %[[C1]], %[[C1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[STRIDE:.*]] = torch.prim.ListConstruct %[[C1]], %[[C1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: torch.aten.max_pool2d %arg0, %[[KERNELSIZE]], %[[STRIDE]], %[[PADDING]], %[[DILATION]], %[[FALSE]] : !torch.vtensor<[1,3,5,5],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,3,1,1],f32>
  %0 = torch.operator "onnx.GlobalMaxPool"(%arg0) : (!torch.vtensor<[1,3,5,5],f32>) -> !torch.vtensor<[1,3,1,1],f32>
  return %0 : !torch.vtensor<[1,3,1,1],f32>
}

// -----

// CHECK-LABEL: @test_globalmaxpool_precomputed
func.func @test_globalmaxpool_precomputed(%arg0: !torch.vtensor<[1,1,3,3],f32>) -> !torch.vtensor<[1,1,1,1],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 1 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[C0:.*]] = torch.constant.int 0
  // CHECK: %[[C1:.*]] = torch.constant.int 1
  // CHECK: %[[C3:.*]] = torch.constant.int 3
  // CHECK: %[[C3_0:.*]] = torch.constant.int 3
  // CHECK: %[[KERNELSIZE:.*]] = torch.prim.ListConstruct %[[C3]], %[[C3_0]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[PADDING:.*]] = torch.prim.ListConstruct %[[C0]], %[[C0]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[DILATION:.*]] = torch.prim.ListConstruct %[[C1]], %[[C1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[STRIDE:.*]] = torch.prim.ListConstruct %[[C1]], %[[C1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: torch.aten.max_pool2d %arg0, %[[KERNELSIZE]], %[[STRIDE]], %[[PADDING]], %[[DILATION]], %[[FALSE]] : !torch.vtensor<[1,1,3,3],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,1,1,1],f32>
  %0 = torch.operator "onnx.GlobalMaxPool"(%arg0) : (!torch.vtensor<[1,1,3,3],f32>) -> !torch.vtensor<[1,1,1,1],f32>
  return %0 : !torch.vtensor<[1,1,1,1],f32>
}

// -----

// CHECK-LABEL: @test_globallppool
func.func @test_globallppool(%arg0: !torch.vtensor<[1,3,5,5],f32>) -> !torch.vtensor<[1,3,1,1],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 2 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[C0:.*]] = torch.constant.int 0
  // CHECK: %[[C1:.*]] = torch.constant.int 1
  // CHECK: %[[C5:.*]] = torch.constant.int 5
  // CHECK: %[[E1:.*]] = torch.aten.mul %[[C5]], %[[C1]] : !torch.int, !torch.int -> !torch.int
  // CHECK: %[[C5_0:.*]] = torch.constant.int 5
  // CHECK: %[[E2:.*]] = torch.aten.mul %[[C5_0]], %[[E1]] : !torch.int, !torch.int -> !torch.int
  // CHECK: %[[KERNELSIZE:.*]] = torch.prim.ListConstruct %[[C5]], %[[C5_0]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[PADDING:.*]] = torch.prim.ListConstruct %[[C0]], %[[C0]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[STRIDE:.*]] = torch.prim.ListConstruct %[[C1]], %[[C1]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[ABS:.*]] = torch.aten.abs %arg0 : !torch.vtensor<[1,3,5,5],f32> -> !torch.vtensor<[1,3,5,5],f32>
  // CHECK: %[[CP:.*]] = torch.constant.int 2
  // CHECK: %[[POW1:.*]] = torch.aten.pow.Tensor_Scalar %[[ABS]], %[[CP]] : !torch.vtensor<[1,3,5,5],f32>, !torch.int -> !torch.vtensor<[1,3,5,5],f32>
  // CHECK: %[[AVGPOOL:.*]] = torch.aten.avg_pool2d %[[POW1]], %[[KERNELSIZE]], %[[STRIDE]], %[[PADDING]], %[[FALSE]], %[[FALSE]], %[[C1]] : !torch.vtensor<[1,3,5,5],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.int -> !torch.vtensor<[1,3,1,1],f32>
  // CHECK: %[[INVP:.*]] = torch.constant.float 5.000000e-01
  // CHECK: torch.aten.pow.Tensor_Scalar %[[AVGPOOL]], %[[INVP]] : !torch.vtensor<[1,3,1,1],f32>, !torch.float -> !torch.vtensor<[1,3,1,1],f32>
  %0 = torch.operator "onnx.GlobalLpPool"(%arg0) : (!torch.vtensor<[1,3,5,5],f32>) -> !torch.vtensor<[1,3,1,1],f32>
  return %0 : !torch.vtensor<[1,3,1,1],f32>
}

// -----

// CHECK-LABEL: @test_globallppool_1d
func.func @test_globallppool_1d(%arg0: !torch.vtensor<[1,3,5],f32>) -> !torch.vtensor<[1,3,1],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 2 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[C0:.*]] = torch.constant.int 0
  // CHECK: %[[C1:.*]] = torch.constant.int 1
  // CHECK: %[[C5:.*]] = torch.constant.int 5
  // CHECK: %[[E1:.*]] = torch.aten.mul %[[C5]], %[[C1]] : !torch.int, !torch.int -> !torch.int
  // CHECK: %[[KERNELSIZE:.*]] = torch.prim.ListConstruct %[[C5]] : (!torch.int) -> !torch.list<int>
  // CHECK: %[[PADDING:.*]] = torch.prim.ListConstruct %[[C0]] : (!torch.int) -> !torch.list<int>
  // CHECK: %[[STRIDE:.*]] = torch.prim.ListConstruct %[[C1]] : (!torch.int) -> !torch.list<int>
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[ABS:.*]] = torch.aten.abs %arg0 : !torch.vtensor<[1,3,5],f32> -> !torch.vtensor<[1,3,5],f32>
  // CHECK: %[[CP:.*]] = torch.constant.int 2
  // CHECK: %[[POW1:.*]] = torch.aten.pow.Tensor_Scalar %[[ABS]], %[[CP]] : !torch.vtensor<[1,3,5],f32>, !torch.int -> !torch.vtensor<[1,3,5],f32>
  // CHECK: %[[AVGPOOL:.*]] = torch.aten.avg_pool1d %[[POW1]], %[[KERNELSIZE]], %[[STRIDE]], %[[PADDING]], %[[FALSE]], %[[FALSE]] : !torch.vtensor<[1,3,5],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[1,3,1],f32>
  // CHECK: %[[MUL:.*]] = torch.aten.mul.Scalar %[[AVGPOOL]], %[[E1]] : !torch.vtensor<[1,3,1],f32>, !torch.int -> !torch.vtensor<[1,3,1],f32>
  // CHECK: %[[INVP:.*]] = torch.constant.float 5.000000e-01
  // CHECK: torch.aten.pow.Tensor_Scalar %[[MUL]], %[[INVP]] : !torch.vtensor<[1,3,1],f32>, !torch.float -> !torch.vtensor<[1,3,1],f32>
  %0 = torch.operator "onnx.GlobalLpPool"(%arg0) : (!torch.vtensor<[1,3,5],f32>) -> !torch.vtensor<[1,3,1],f32>
  return %0 : !torch.vtensor<[1,3,1],f32>
}

// -----

// CHECK-LABEL: func.func @test_max_example
  func.func @test_max_example(%arg0: !torch.vtensor<[3],f32>, %arg1: !torch.vtensor<[3],f32>, %arg2: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: torch.aten.maximum %arg0, %arg1 : !torch.vtensor<[3],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[3],f32>
    %0 = torch.operator "onnx.Max"(%arg0, %arg1, %arg2) : (!torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32>
    return %0 : !torch.vtensor<[3],f32>
  }

// -----

// CHECK-LABEL: func.func @test_max_one_input_example
  func.func @test_max_one_input_example(%arg0: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: return %arg0 : !torch.vtensor<[3],f32>
    %0 = torch.operator "onnx.Max"(%arg0) : (!torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32>
    return %0 : !torch.vtensor<[3],f32>
  }

// -----

// CHECK-LABEL: func.func @test_min_example
  func.func @test_min_example(%arg0: !torch.vtensor<[3],f32>, %arg1: !torch.vtensor<[3],f32>, %arg2: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: torch.aten.minimum %arg0, %arg1 : !torch.vtensor<[3],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[3],f32>
    %0 = torch.operator "onnx.Min"(%arg0, %arg1, %arg2) : (!torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32>
    return %0 : !torch.vtensor<[3],f32>
  }

// -----

// CHECK-LABEL: func.func @test_min_one_input_example
  func.func @test_min_one_input_example(%arg0: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: return %arg0 : !torch.vtensor<[3],f32>
    %0 = torch.operator "onnx.Min"(%arg0) : (!torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32>
    return %0 : !torch.vtensor<[3],f32>
  }

// -----

// CHECK-LABEL: func.func @test_mod_int64_fmod
func.func @test_mod_int64_fmod(%arg0: !torch.vtensor<[6],si64>, %arg1: !torch.vtensor<[6],si64>) -> !torch.vtensor<[6],si64> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: torch.aten.fmod.Tensor %arg0, %arg1 : !torch.vtensor<[6],si64>, !torch.vtensor<[6],si64> -> !torch.vtensor<[6],si64>
  %0 = torch.operator "onnx.Mod"(%arg0, %arg1) {torch.onnx.fmod = 1 : si64} : (!torch.vtensor<[6],si64>, !torch.vtensor<[6],si64>) -> !torch.vtensor<[6],si64>
  return %0 : !torch.vtensor<[6],si64>
}

// -----

// CHECK-LABEL: func.func @test_mod_int64_no_fmod
func.func @test_mod_int64_no_fmod(%arg0: !torch.vtensor<[6],si64>, %arg1: !torch.vtensor<[6],si64>) -> !torch.vtensor<[6],si64> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: torch.aten.remainder.Tensor %arg0, %arg1 : !torch.vtensor<[6],si64>, !torch.vtensor<[6],si64> -> !torch.vtensor<[6],si64>
  %0 = torch.operator "onnx.Mod"(%arg0, %arg1) : (!torch.vtensor<[6],si64>, !torch.vtensor<[6],si64>) -> !torch.vtensor<[6],si64>
  return %0 : !torch.vtensor<[6],si64>
}

// -----

// CHECK-LABEL: func.func @test_log
  func.func @test_log(%arg0: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: torch.aten.log %arg0 : !torch.vtensor<[3,4,5],f32> -> !torch.vtensor<[3,4,5],f32>
    %0 = torch.operator "onnx.Log"(%arg0) : (!torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
    return %0 : !torch.vtensor<[3,4,5],f32>
  }

// -----

// CHECK-LABEL: func.func @test_log_softmax_default_axis
  func.func @test_log_softmax_default_axis(%arg0: !torch.vtensor<[1,3],f32>) -> !torch.vtensor<[1,3],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: %[[CIM1:.*]] = torch.constant.int -1
    // CHECK: %[[NONE:.*]] = torch.constant.none
    // CHECK: %[[LSM:.*]] = torch.aten.log_softmax.int %arg0, %[[CIM1]], %[[NONE]] : !torch.vtensor<[1,3],f32>, !torch.int, !torch.none -> !torch.vtensor<[1,3],f32>
    // CHECK: return %[[LSM]] : !torch.vtensor<[1,3],f32>
    %0 = torch.operator "onnx.LogSoftmax"(%arg0) : (!torch.vtensor<[1,3],f32>) -> !torch.vtensor<[1,3],f32>
    return %0 : !torch.vtensor<[1,3],f32>
  }

// -----

// CHECK-LABEL: func.func @test_log_softmax_axis_2
  func.func @test_log_softmax_axis_2(%arg0: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: %[[CI2:.*]] = torch.constant.int 2
    // CHECK: %[[NONE:.*]] = torch.constant.none
    // CHECK: %[[LSM:.*]] = torch.aten.log_softmax.int %arg0, %[[CI2]], %[[NONE]] : !torch.vtensor<[3,4,5],f32>, !torch.int, !torch.none -> !torch.vtensor<[3,4,5],f32>
    // CHECK: return %[[LSM]] : !torch.vtensor<[3,4,5],f32>
    %0 = torch.operator "onnx.LogSoftmax"(%arg0) {torch.onnx.axis = 2 : si64} : (!torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
    return %0 : !torch.vtensor<[3,4,5],f32>
  }

// -----

// CHECK-LABEL: func.func @test_logsoftmax_old_axis_1_dynamic_dim
  func.func @test_logsoftmax_old_axis_1_dynamic_dim(%arg0: !torch.vtensor<[3,4,?],f32>) -> !torch.vtensor<[3,4,?],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 1 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: %[[CI1:.*]] = torch.constant.int 1
    // CHECK: %[[NONE:.*]] = torch.constant.none
    // CHECK: %[[CI2:.*]] = torch.constant.int 2
    // CHECK: %[[CI4:.*]] = torch.constant.int 4
    // CHECK: %[[CIM1:.*]] = torch.constant.int -1
    // CHECK: %[[LIST:.*]] = torch.prim.ListConstruct %[[CI4]], %[[CIM1]] : (!torch.int, !torch.int) -> !torch.list<int>
    // CHECK: %[[FLAT_IN:.*]] = torch.aten.flatten.using_ints %arg0, %[[CI1]], %[[CI2]] : !torch.vtensor<[3,4,?],f32>, !torch.int, !torch.int -> !torch.vtensor<[3,?],f32>
    // CHECK: %[[LSM:.*]] = torch.aten.log_softmax.int %[[FLAT_IN]], %[[CI1]], %[[NONE]] : !torch.vtensor<[3,?],f32>, !torch.int, !torch.none -> !torch.vtensor<[3,?],f32>
    // CHECK: %[[UNFLAT:.*]] = torch.aten.unflatten.int %[[LSM]], %[[CI1]], %[[LIST]] : !torch.vtensor<[3,?],f32>, !torch.int, !torch.list<int> -> !torch.vtensor<[3,4,?],f32>
    // CHECK: return %[[UNFLAT]] : !torch.vtensor<[3,4,?],f32>
    %0 = torch.operator "onnx.LogSoftmax"(%arg0) {torch.onnx.axis = 1 : si64} : (!torch.vtensor<[3,4,?],f32>) -> !torch.vtensor<[3,4,?],f32>
    return %0 : !torch.vtensor<[3,4,?],f32>
  }

// -----

// CHECK-LABEL: func.func @test_logsoftmax_old_axis_1_static
  func.func @test_logsoftmax_old_axis_1_static(%arg0: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 1 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: %[[CI1:.*]] = torch.constant.int 1
    // CHECK: %[[NONE:.*]] = torch.constant.none
    // CHECK: %[[CI2:.*]] = torch.constant.int 2
    // CHECK: %[[CI4:.*]] = torch.constant.int 4
    // CHECK: %[[CI5:.*]] = torch.constant.int 5
    // CHECK: %[[LIST:.*]] = torch.prim.ListConstruct %[[CI4]], %[[CI5]] : (!torch.int, !torch.int) -> !torch.list<int>
    // CHECK: %[[FLAT_IN:.*]] = torch.aten.flatten.using_ints %arg0, %[[CI1]], %[[CI2]] : !torch.vtensor<[3,4,5],f32>, !torch.int, !torch.int -> !torch.vtensor<[3,20],f32>
    // CHECK: %[[LSM:.*]] = torch.aten.log_softmax.int %[[FLAT_IN]], %[[CI1]], %[[NONE]] : !torch.vtensor<[3,20],f32>, !torch.int, !torch.none -> !torch.vtensor<[3,20],f32>
    // CHECK: %[[UNFLAT:.*]] = torch.aten.unflatten.int %[[LSM]], %[[CI1]], %[[LIST]] : !torch.vtensor<[3,20],f32>, !torch.int, !torch.list<int> -> !torch.vtensor<[3,4,5],f32>
    // CHECK: return %[[UNFLAT]] : !torch.vtensor<[3,4,5],f32>
    %0 = torch.operator "onnx.LogSoftmax"(%arg0) {torch.onnx.axis = 1 : si64} : (!torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
    return %0 : !torch.vtensor<[3,4,5],f32>
  }

// -----

// CHECK-LABEL: func.func @test_neg
  func.func @test_neg(%arg0: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: torch.aten.neg %arg0 : !torch.vtensor<[3,4,5],f32> -> !torch.vtensor<[3,4,5],f32>
    %0 = torch.operator "onnx.Neg"(%arg0) : (!torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
    return %0 : !torch.vtensor<[3,4,5],f32>
  }

// -----

// CHECK-LABEL: func.func @test_instancenorm
  func.func @test_instancenorm(%arg0: !torch.vtensor<[1,2,1,3],f32>, %arg1: !torch.vtensor<[2],f32>, %arg2: !torch.vtensor<[2],f32>) -> !torch.vtensor<[1,2,1,3],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 6 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: torch.aten.instance_norm %arg0, %arg1, %arg2, %none, %none, %true, %float0.000000e00, %float9.999990e-06, %false : !torch.vtensor<[1,2,1,3],f32>, !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>, !torch.none, !torch.none, !torch.bool, !torch.float, !torch.float, !torch.bool -> !torch.vtensor<[1,2,1,3],f32>
    %0 = torch.operator "onnx.InstanceNormalization"(%arg0, %arg1, %arg2) : (!torch.vtensor<[1,2,1,3],f32>, !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>) -> !torch.vtensor<[1,2,1,3],f32>
    return %0 : !torch.vtensor<[1,2,1,3],f32>
  }

// -----

// CHECK-LABEL:   func.func @test_meanvarnorm(
func.func @test_meanvarnorm(%arg0: !torch.vtensor<[3,5,2,2],f32>) -> !torch.vtensor<[3,5,2,2],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[3,5,2,2],f32>) -> !torch.vtensor<[3,5,2,2],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK:           %[[VAL_0:.*]] = torch.constant.bool true
  // CHECK:           %[[VAL_1:.*]] = torch.constant.bool false
  // CHECK:           %[[VAL_2:.*]] = torch.constant.none
  // CHECK:           %[[VAL_3:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_4:.*]] = torch.constant.int 2
  // CHECK:           %[[VAL_5:.*]] = torch.constant.int 3
  // CHECK:           %[[VAL_6:.*]] = torch.prim.ListConstruct %[[VAL_3]], %[[VAL_4]], %[[VAL_5]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK:           %[[VAL_7:.*]] = torch.aten.mean.dim %[[ARG0]], %[[VAL_6]], %[[VAL_0]], %[[VAL_2]] : !torch.vtensor<[3,5,2,2],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[1,5,1,1],f32>
  // CHECK:           %[[VAL_8:.*]] = torch.aten.var.dim %[[ARG0]], %[[VAL_6]], %[[VAL_1]], %[[VAL_0]] : !torch.vtensor<[3,5,2,2],f32>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[1,5,1,1],f32>
  // CHECK:           %[[VAL_9:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_10:.*]] = torch.constant.float 1.000000e-09
  // CHECK:           %[[VAL_11:.*]] = torch.aten.add.Scalar %[[VAL_8]], %[[VAL_10]], %[[VAL_9]] : !torch.vtensor<[1,5,1,1],f32>, !torch.float, !torch.int -> !torch.vtensor<[1,5,1,1],f32>
  // CHECK:           %[[VAL_12:.*]] = torch.aten.sqrt %[[VAL_11]] : !torch.vtensor<[1,5,1,1],f32> -> !torch.vtensor<[1,5,1,1],f32>
  // CHECK:           %[[VAL_13:.*]] = torch.aten.sub.Tensor %[[ARG0]], %[[VAL_7]], %[[VAL_9]] : !torch.vtensor<[3,5,2,2],f32>, !torch.vtensor<[1,5,1,1],f32>, !torch.int -> !torch.vtensor<[3,5,2,2],f32>
  // CHECK:           %[[VAL_14:.*]] = torch.aten.div.Tensor %[[VAL_13]], %[[VAL_12]] : !torch.vtensor<[3,5,2,2],f32>, !torch.vtensor<[1,5,1,1],f32> -> !torch.vtensor<[3,5,2,2],f32>
  // CHECK:           return %[[VAL_14]] : !torch.vtensor<[3,5,2,2],f32>
  // CHECK:         }
  %0 = torch.operator "onnx.MeanVarianceNormalization"(%arg0) : (!torch.vtensor<[3,5,2,2],f32>) -> !torch.vtensor<[3,5,2,2],f32>
  return %0 : !torch.vtensor<[3,5,2,2],f32>
}

// -----

// CHECK-LABEL:   func.func @test_meanvarnorm_axes(
func.func @test_meanvarnorm_axes(%arg0: !torch.vtensor<[3,5,2,2],f32>) -> !torch.vtensor<[3,5,2,2],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[3,5,2,2],f32>) -> !torch.vtensor<[3,5,2,2],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK:           %[[VAL_0:.*]] = torch.constant.bool true
  // CHECK:           %[[VAL_1:.*]] = torch.constant.bool false
  // CHECK:           %[[VAL_2:.*]] = torch.constant.none
  // CHECK:           %[[VAL_3:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_4:.*]] = torch.constant.int 3
  // CHECK:           %[[VAL_5:.*]] = torch.prim.ListConstruct %[[VAL_3]], %[[VAL_4]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK:           %[[VAL_6:.*]] = torch.aten.mean.dim %[[ARG0]], %[[VAL_5]], %[[VAL_0]], %[[VAL_2]] : !torch.vtensor<[3,5,2,2],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[3,1,2,1],f32>
  // CHECK:           %[[VAL_7:.*]] = torch.aten.var.dim %[[ARG0]], %[[VAL_5]], %[[VAL_1]], %[[VAL_0]] : !torch.vtensor<[3,5,2,2],f32>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[3,1,2,1],f32>
  // CHECK:           %[[VAL_8:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_9:.*]] = torch.constant.float 1.000000e-09
  // CHECK:           %[[VAL_10:.*]] = torch.aten.add.Scalar %[[VAL_7]], %[[VAL_9]], %[[VAL_8]] : !torch.vtensor<[3,1,2,1],f32>, !torch.float, !torch.int -> !torch.vtensor<[3,1,2,1],f32>
  // CHECK:           %[[VAL_11:.*]] = torch.aten.sqrt %[[VAL_10]] : !torch.vtensor<[3,1,2,1],f32> -> !torch.vtensor<[3,1,2,1],f32>
  // CHECK:           %[[VAL_12:.*]] = torch.aten.sub.Tensor %[[ARG0]], %[[VAL_6]], %[[VAL_8]] : !torch.vtensor<[3,5,2,2],f32>, !torch.vtensor<[3,1,2,1],f32>, !torch.int -> !torch.vtensor<[3,5,2,2],f32>
  // CHECK:           %[[VAL_13:.*]] = torch.aten.div.Tensor %[[VAL_12]], %[[VAL_11]] : !torch.vtensor<[3,5,2,2],f32>, !torch.vtensor<[3,1,2,1],f32> -> !torch.vtensor<[3,5,2,2],f32>
  // CHECK:           return %[[VAL_13]] : !torch.vtensor<[3,5,2,2],f32>
  // CHECK:         }
  %0 = torch.operator "onnx.MeanVarianceNormalization"(%arg0) {torch.onnx.axes = [1 : si64, 3 : si64]} : (!torch.vtensor<[3,5,2,2],f32>) -> !torch.vtensor<[3,5,2,2],f32>
  return %0 : !torch.vtensor<[3,5,2,2],f32>
}

// -----

// CHECK-LABEL:   func.func @test_meanvarnorm_neg_axes(
func.func @test_meanvarnorm_neg_axes(%arg0: !torch.vtensor<[3,5,2,2],f32>) -> !torch.vtensor<[3,5,2,2],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[3,5,2,2],f32>) -> !torch.vtensor<[3,5,2,2],f32> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK:           %[[VAL_0:.*]] = torch.constant.bool true
    // CHECK:           %[[VAL_1:.*]] = torch.constant.bool false
    // CHECK:           %[[VAL_2:.*]] = torch.constant.none
    // CHECK:           %[[VAL_3:.*]] = torch.constant.int -1
    // CHECK:           %[[VAL_4:.*]] = torch.constant.int -3
    // CHECK:           %[[VAL_5:.*]] = torch.prim.ListConstruct %[[VAL_3]], %[[VAL_4]] : (!torch.int, !torch.int) -> !torch.list<int>
    // CHECK:           %[[VAL_6:.*]] = torch.aten.mean.dim %[[ARG0]], %[[VAL_5]], %[[VAL_0]], %[[VAL_2]] : !torch.vtensor<[3,5,2,2],f32>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[3,1,2,1],f32>
    // CHECK:           %[[VAL_7:.*]] = torch.aten.var.dim %[[ARG0]], %[[VAL_5]], %[[VAL_1]], %[[VAL_0]] : !torch.vtensor<[3,5,2,2],f32>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[3,1,2,1],f32>
    // CHECK:           %[[VAL_8:.*]] = torch.constant.int 1
    // CHECK:           %[[VAL_9:.*]] = torch.constant.float 1.000000e-09
    // CHECK:           %[[VAL_10:.*]] = torch.aten.add.Scalar %[[VAL_7]], %[[VAL_9]], %[[VAL_8]] : !torch.vtensor<[3,1,2,1],f32>, !torch.float, !torch.int -> !torch.vtensor<[3,1,2,1],f32>
    // CHECK:           %[[VAL_11:.*]] = torch.aten.sqrt %[[VAL_10]] : !torch.vtensor<[3,1,2,1],f32> -> !torch.vtensor<[3,1,2,1],f32>
    // CHECK:           %[[VAL_12:.*]] = torch.aten.sub.Tensor %[[ARG0]], %[[VAL_6]], %[[VAL_8]] : !torch.vtensor<[3,5,2,2],f32>, !torch.vtensor<[3,1,2,1],f32>, !torch.int -> !torch.vtensor<[3,5,2,2],f32>
    // CHECK:           %[[VAL_13:.*]] = torch.aten.div.Tensor %[[VAL_12]], %[[VAL_11]] : !torch.vtensor<[3,5,2,2],f32>, !torch.vtensor<[3,1,2,1],f32> -> !torch.vtensor<[3,5,2,2],f32>
    // CHECK:           return %[[VAL_13]] : !torch.vtensor<[3,5,2,2],f32>
    // CHECK:         }
  %0 = torch.operator "onnx.MeanVarianceNormalization"(%arg0) {torch.onnx.axes = [-1 : si64, -3 : si64]} : (!torch.vtensor<[3,5,2,2],f32>) -> !torch.vtensor<[3,5,2,2],f32>
  return %0 : !torch.vtensor<[3,5,2,2],f32>
}

// -----

// CHECK-LABEL: func.func @test_not_2d
func.func @test_not_2d(%arg0: !torch.vtensor<[3,4],i1>) -> !torch.vtensor<[3,4],i1> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 1 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: torch.aten.bitwise_not %arg0 : !torch.vtensor<[3,4],i1> -> !torch.vtensor<[3,4],i1>
    %0 = torch.operator "onnx.Not"(%arg0) : (!torch.vtensor<[3,4],i1>) -> !torch.vtensor<[3,4],i1>
    return %0 : !torch.vtensor<[3,4],i1>
  }

// -----

// CHECK-LABEL:   func.func @test_nllloss_ii
func.func @test_nllloss_ii(%arg0: !torch.vtensor<[3,5,2],f32>, %arg1: !torch.vtensor<[3,2],si64>) -> !torch.vtensor<[],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK:           %[[VAL_3:.*]] = torch.constant.none
    // CHECK:           %[[VAL_4:.*]] = torch.constant.int 1
    // CHECK:           %[[VAL_5:.*]] = torch.constant.int 1
    // CHECK:           %[[VAL_6:.*]], %[[VAL_7:.*]] = torch.aten.nll_loss_forward %arg0, %arg1, %[[VAL_3]], %[[VAL_5]], %[[VAL_4]] : !torch.vtensor<[3,5,2],f32>, !torch.vtensor<[3,2],si64>, !torch.none, !torch.int, !torch.int -> !torch.vtensor<[],f32>, !torch.vtensor<[],f32>
    // CHECK:           return %[[VAL_6]] : !torch.vtensor<[],f32>
    %0 = torch.operator "onnx.NegativeLogLikelihoodLoss"(%arg0, %arg1) {torch.onnx.ignore_index = 1 : si64, torch.onnx.reduction = "mean"} : (!torch.vtensor<[3,5,2],f32>, !torch.vtensor<[3,2],si64>) -> !torch.vtensor<[],f32>
    return %0 : !torch.vtensor<[],f32>
  }

// CHECK-LABEL:   func.func @test_nllloss_ii_ignore_default
func.func @test_nllloss_ii_ignore_default(%arg0: !torch.vtensor<[3,5,2],f32>, %arg1: !torch.vtensor<[3,2],si64>) -> !torch.vtensor<[],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK:           %[[VAL_3:.*]] = torch.constant.none
  // CHECK:           %[[VAL_4:.*]] = torch.constant.int -100
  // CHECK:           %[[VAL_5:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_6:.*]], %[[VAL_7:.*]] = torch.aten.nll_loss_forward %arg0, %arg1, %[[VAL_3]], %[[VAL_5]], %[[VAL_4]] : !torch.vtensor<[3,5,2],f32>, !torch.vtensor<[3,2],si64>, !torch.none, !torch.int, !torch.int -> !torch.vtensor<[],f32>, !torch.vtensor<[],f32>
  // CHECK:           return %[[VAL_6]] : !torch.vtensor<[],f32>
  %0 = torch.operator "onnx.NegativeLogLikelihoodLoss"(%arg0, %arg1) {torch.onnx.reduction = "mean"} : (!torch.vtensor<[3,5,2],f32>, !torch.vtensor<[3,2],si64>) -> !torch.vtensor<[],f32>
  return %0 : !torch.vtensor<[],f32>
}

// CHECK-LABEL:   func.func @test_nllloss_ii_reduction_sum
func.func @test_nllloss_ii_reduction_sum(%arg0: !torch.vtensor<[3,5,6,6],f32>, %arg1: !torch.vtensor<[3,6,6],si64>) -> !torch.vtensor<[],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK:           %[[VAL_3:.*]] = torch.constant.none
    // CHECK:           %[[VAL_4:.*]] = torch.constant.int -100
    // CHECK:           %[[VAL_5:.*]] = torch.constant.int 2
    // CHECK:           %[[VAL_6:.*]], %[[VAL_7:.*]] = torch.aten.nll_loss_forward %arg0, %arg1, %[[VAL_3]], %[[VAL_5]], %[[VAL_4]] : !torch.vtensor<[3,5,6,6],f32>, !torch.vtensor<[3,6,6],si64>, !torch.none, !torch.int, !torch.int -> !torch.vtensor<[],f32>, !torch.vtensor<[],f32>
    // CHECK:           return %[[VAL_6]] : !torch.vtensor<[],f32>
    %0 = torch.operator "onnx.NegativeLogLikelihoodLoss"(%arg0, %arg1) {torch.onnx.reduction = "sum"} : (!torch.vtensor<[3,5,6,6],f32>, !torch.vtensor<[3,6,6],si64>) -> !torch.vtensor<[],f32>
    return %0 : !torch.vtensor<[],f32>
}

// CHECK-LABEL:   func.func @test_nllloss_iii_reduction_none_ignore_negative
func.func @test_nllloss_iii_reduction_none_ignore_negative(%arg0: !torch.vtensor<[3,5,6],f32>, %arg1: !torch.vtensor<[3,6],si64>, %arg2: !torch.vtensor<[5],f32>) -> !torch.vtensor<[],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK:           %[[VAL_4:.*]] = torch.constant.int -1
  // CHECK:           %[[VAL_5:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_6:.*]], %[[VAL_7:.*]] = torch.aten.nll_loss_forward %arg0, %arg1, %arg2, %[[VAL_5]], %[[VAL_4]] : !torch.vtensor<[3,5,6],f32>, !torch.vtensor<[3,6],si64>, !torch.vtensor<[5],f32>, !torch.int, !torch.int -> !torch.vtensor<[],f32>, !torch.vtensor<[],f32>
  // CHECK:           return %[[VAL_6]] : !torch.vtensor<[],f32>
  %0 = torch.operator "onnx.NegativeLogLikelihoodLoss"(%arg0, %arg1, %arg2) {torch.onnx.ignore_index = -1 : si64, torch.onnx.reduction = "none"} : (!torch.vtensor<[3,5,6],f32>, !torch.vtensor<[3,6],si64>, !torch.vtensor<[5],f32>) -> !torch.vtensor<[],f32>
  return %0 : !torch.vtensor<[],f32>
}

// -----

func.func @test_nonzero(%arg0: !torch.vtensor<[?],f32>) -> !torch.vtensor<[1,?],si64> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[ZERO:.*]] = torch.constant.int 0
  // CHECK: %[[ONE:.*]] = torch.constant.int 1
  // CHECK: %[[NONZERO:.*]] = torch.aten.nonzero %arg0 : !torch.vtensor<[?],f32> -> !torch.vtensor<[?,1],si64>
  // CHECK: %[[TRANSPOSE:.*]] = torch.aten.transpose.int %[[NONZERO]], %[[ZERO]], %[[ONE]] : !torch.vtensor<[?,1],si64>, !torch.int, !torch.int -> !torch.vtensor<[1,?],si64>
  %0 = torch.operator "onnx.NonZero"(%arg0) : (!torch.vtensor<[?],f32>) -> !torch.vtensor<[1,?],si64>
  return %0 : !torch.vtensor<[1,?],si64>
}

// -----

// CHECK-LABEL: func.func @test_or2d
  func.func @test_or2d(%arg0: !torch.vtensor<[3,4],i1>, %arg1: !torch.vtensor<[3,4],i1>) -> !torch.vtensor<[3,4],i1> attributes {torch.onnx_meta.ir_version = 3 : si64, torch.onnx_meta.opset_version = 7 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: torch.aten.bitwise_or.Tensor %arg0, %arg1 : !torch.vtensor<[3,4],i1>, !torch.vtensor<[3,4],i1> -> !torch.vtensor<[3,4],i1>
    %0 = torch.operator "onnx.Or"(%arg0, %arg1) : (!torch.vtensor<[3,4],i1>, !torch.vtensor<[3,4],i1>) -> !torch.vtensor<[3,4],i1>
    return %0 : !torch.vtensor<[3,4],i1>
  }

// CHECK-LABEL: func.func @test_identity
  func.func @test_identity(%arg0: !torch.vtensor<[3,4], f32>) -> !torch.vtensor<[3,4], f32> attributes {torch.onnx_meta.ir_version = 14 : si64, torch.onnx_meta.opset_version = 14 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: %[[NONE:.*]] = torch.constant.none
    // CHECK: %0 = torch.aten.clone %arg0, %[[NONE]] : !torch.vtensor<[3,4],f32>, !torch.none -> !torch.vtensor<[3,4],f32>
    %0 = torch.operator "onnx.Identity"(%arg0) : (!torch.vtensor<[3,4], f32>) -> !torch.vtensor<[3,4], f32>
    return %0 : !torch.vtensor<[3,4], f32>
  }

// CHECK-LABEL: func.func @test_mean_one_input
  func.func @test_mean_one_input(%arg0: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    %0 = torch.operator "onnx.Mean"(%arg0) : (!torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32>
    return %0 : !torch.vtensor<[3],f32>
  }

// CHECK-LABEL: func.func @test_mean_two_inputs
  func.func @test_mean_two_inputs(%arg0: !torch.vtensor<[3],f32>, %arg1: !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: %[[INT2:.*]] = torch.constant.int 2
    // CHECK: %[[INT1:.*]] = torch.constant.int 1
    // CHECK: torch.aten.add.Tensor %arg0, %arg1, %int1 : !torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>, !torch.int -> !torch.vtensor<[3],f32>
    // CHECK: torch.aten.div.Scalar %0, %int2 : !torch.vtensor<[3],f32>, !torch.int -> !torch.vtensor<[3],f32>
    %0 = torch.operator "onnx.Mean"(%arg0, %arg1) : (!torch.vtensor<[3],f32>, !torch.vtensor<[3],f32>) -> !torch.vtensor<[3],f32>
    return %0 : !torch.vtensor<[3],f32>
  }

// CHECK-LABEL: func.func @test_isinf(
  func.func @test_isinf(%arg0: !torch.vtensor<[6],f32>) -> !torch.vtensor<[6],i1> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 20 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: torch.aten.isinf %arg0 : !torch.vtensor<[6],f32> -> !torch.vtensor<[6],i1>
    %0 = torch.operator "onnx.IsInf"(%arg0) : (!torch.vtensor<[6],f32>) -> !torch.vtensor<[6],i1>
    return %0 : !torch.vtensor<[6],i1>
  }

// CHECK-LABEL: func.func @test_isinf_both(
  func.func @test_isinf_both(%arg0: !torch.vtensor<[6],f32>) -> !torch.vtensor<[6],i1> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 20 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: torch.aten.isinf %arg0 : !torch.vtensor<[6],f32> -> !torch.vtensor<[6],i1>
    %0 = torch.operator "onnx.IsInf"(%arg0) {torch.onnx.detect_negative = 1 : si64, torch.onnx.detect_positive = 1 : si64} : (!torch.vtensor<[6],f32>) -> !torch.vtensor<[6],i1>
    return %0 : !torch.vtensor<[6],i1>
  }

// CHECK-LABEL: func.func @test_isinf_negative
  func.func @test_isinf_negative(%arg0: !torch.vtensor<[6],f32>) -> !torch.vtensor<[6],i1> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 20 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK-NOT: torch.aten.relu
    // CHECK: torch.aten.isneginf %arg0 : !torch.vtensor<[6],f32> -> !torch.vtensor<[6],i1>
    %0 = torch.operator "onnx.IsInf"(%arg0) {torch.onnx.detect_positive = 0 : si64} : (!torch.vtensor<[6],f32>) -> !torch.vtensor<[6],i1>
    return %0 : !torch.vtensor<[6],i1>
  }

// CHECK-LABEL: func.func @test_isinf_positive
  func.func @test_isinf_positive(%arg0: !torch.vtensor<[6],f32>) -> !torch.vtensor<[6],i1> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 20 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK-NOT: torch.aten.relu
    // CHECK: torch.aten.isposinf %arg0 : !torch.vtensor<[6],f32> -> !torch.vtensor<[6],i1>
    %0 = torch.operator "onnx.IsInf"(%arg0) {torch.onnx.detect_negative = 0 : si64} : (!torch.vtensor<[6],f32>) -> !torch.vtensor<[6],i1>
    return %0 : !torch.vtensor<[6],i1>
  }

// CHECK-LABEL: func.func @test_isinf_none
  func.func @test_isinf_none(%arg0: !torch.vtensor<[6],f32>) -> !torch.vtensor<[6],i1> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 20 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: %[[DTYPE:.+]] = torch.constant.int 11
    // CHECK: %[[NONE:.+]] = torch.constant.none
    // CHECK: torch.aten.zeros_like %arg0, %[[DTYPE]], %[[NONE]], %[[NONE]], %[[NONE]], %[[NONE]] : !torch.vtensor<[6],f32>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[6],i1>
    %0 = torch.operator "onnx.IsInf"(%arg0) {torch.onnx.detect_negative = 0 : si64, torch.onnx.detect_positive = 0 : si64} : (!torch.vtensor<[6],f32>) -> !torch.vtensor<[6],i1>
    return %0 : !torch.vtensor<[6],i1>
  }

// CHECK-LABEL: func.func @test_isnan
  func.func @test_isnan(%arg0: !torch.vtensor<[6],f32>) -> !torch.vtensor<[6],i1> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 20 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: torch.aten.isnan %arg0 : !torch.vtensor<[6],f32> -> !torch.vtensor<[6],i1>
    %0 = torch.operator "onnx.IsNaN"(%arg0) : (!torch.vtensor<[6],f32>) -> !torch.vtensor<[6],i1>
    return %0 : !torch.vtensor<[6],i1>
  }

// CHECK-LABEL: func.func @test_prelu_example
  func.func @test_prelu_example(%arg0: !torch.vtensor<[3,4,5],f32>, %arg1: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 16 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: torch.aten.prelu %arg0, %arg1 : !torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],f32> -> !torch.vtensor<[3,4,5],f32>
    %0 = torch.operator "onnx.PRelu"(%arg0, %arg1) : (!torch.vtensor<[3,4,5],f32>, !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
    return %0 : !torch.vtensor<[3,4,5],f32>
  }

// CHECK-LABEL: func.func @test_prelu_broadcast
  func.func @test_prelu_broadcast(%arg0: !torch.vtensor<[3,4,5],f32>, %arg1: !torch.vtensor<[5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 16 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
    // CHECK: torch.aten.prelu %arg0, %arg1 : !torch.vtensor<[3,4,5],f32>, !torch.vtensor<[5],f32> -> !torch.vtensor<[3,4,5],f32>
    %0 = torch.operator "onnx.PRelu"(%arg0, %arg1) : (!torch.vtensor<[3,4,5],f32>, !torch.vtensor<[5],f32>) -> !torch.vtensor<[3,4,5],f32>
    return %0 : !torch.vtensor<[3,4,5],f32>
  }

// -----

// CHECK-LABEL: func.func @test_mish
func.func @test_mish(%arg0: !torch.vtensor<[10000],f32>) -> !torch.vtensor<[10000],f32> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  %none = torch.constant.none
  // CHECK: torch.aten.mish %arg0 : !torch.vtensor<[10000],f32> -> !torch.vtensor<[10000],f32>
  %0 = torch.operator "onnx.Mish"(%arg0) : (!torch.vtensor<[10000],f32>) -> !torch.vtensor<[10000],f32>
  return %0 : !torch.vtensor<[10000],f32>
}

// -----

// CHECK-LABEL: func.func @test_hardswish
func.func @test_hardswish(%arg0: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 14 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: torch.aten.hardswish %arg0 : !torch.vtensor<[3,4,5],f32> -> !torch.vtensor<[3,4,5],f32>
  %0 = torch.operator "onnx.HardSwish"(%arg0) : (!torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
  return %0 : !torch.vtensor<[3,4,5],f32>
}

// -----

// CHECK-LABEL: func.func @test_hardmax
func.func @test_hardmax(%arg0: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 14 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[AXIS:.+]] = torch.constant.int 1
  // CHECK: %[[FALSE]] = torch.constant.bool false
  // CHECK: %[[ARGMAX:.+]] = torch.aten.argmax %arg0, %[[AXIS]], %[[FALSE]]
  // CHECK: %[[CLASSES:.+]] = torch.aten.size.int %arg0, %[[AXIS]]
  // CHECK: %[[ONEHOT:.+]] = torch.aten.one_hot %[[ARGMAX]], %[[CLASSES]]
  // CHECK: %[[PERM0:.+]] = torch.constant.int 0
  // CHECK: %[[PERM2:.+]] = torch.constant.int 2
  // CHECK: %[[PERM1:.+]] = torch.constant.int 1
  // CHECK: %[[LIST:.+]] = torch.prim.ListConstruct %[[PERM0]], %[[PERM2]], %[[PERM1]]
  // CHECK: %[[PERMUTE:.+]] = torch.aten.permute %[[ONEHOT]], %[[LIST]]
  // CHECK: return %[[PERMUTE]]
  %0 = torch.operator "onnx.Hardmax"(%arg0) {torch.onnx.axis = -2 : si64} : (!torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,4,5],f32>
  return %0 : !torch.vtensor<[3,4,5],f32>
}

// -----

// CHECK-LABEL: func.func @test_onehot_negative_indices
func.func @test_onehot_negative_indices(%arg0: !torch.vtensor<[3],si64>, %arg1: !torch.vtensor<[],f32>, %arg2: !torch.vtensor<[2],f32>) -> !torch.vtensor<[10,3],f32> attributes {torch.onnx_meta.ir_version = 6 : si64, torch.onnx_meta.opset_version = 11 : si64} {
  // CHECK: %[[NONE:.*]] = torch.constant.none
  // CHECK: %[[ITEM:.*]] = torch.aten.item %arg1 : !torch.vtensor<[],f32> -> !torch.float
  // CHECK: %[[INT:.*]] = torch.aten.Int.Scalar %[[ITEM]] : !torch.float -> !torch.int
  // CHECK: %[[C0:.*]] = torch.constant.int 0
  // CHECK: %[[C1:.*]]= torch.constant.int 1
  // CHECK: %[[LT:.*]] = torch.aten.lt.Scalar %arg0, %[[C0]] : !torch.vtensor<[3],si64>, !torch.int -> !torch.vtensor<[3],i1>
  // CHECK: %[[ADD:.*]] = torch.aten.add.Scalar %arg0, %[[INT]], %[[C1]]: !torch.vtensor<[3],si64>, !torch.int, !torch.int -> !torch.vtensor<[3],si64>
  // CHECK: %[[WHERE:.*]] = torch.aten.where.self %[[LT]], %[[ADD]], %arg0 : !torch.vtensor<[3],i1>, !torch.vtensor<[3],si64>, !torch.vtensor<[3],si64> -> !torch.vtensor<[3],si64>
  // CHECK: %[[SELECT:.*]] = torch.aten.select.int %arg2, %[[C0]], %[[C0]] : !torch.vtensor<[2],f32>, !torch.int, !torch.int -> !torch.vtensor<[1],f32>
  // CHECK: %[[ITEM_0:.*]] = torch.aten.item %[[SELECT]] : !torch.vtensor<[1],f32> -> !torch.float
  // CHECK: %[[SELECT:.*]] = torch.aten.select.int %arg2, %[[C0]], %[[C1]]: !torch.vtensor<[2],f32>, !torch.int, !torch.int -> !torch.vtensor<[1],f32>
  // CHECK: %[[ITEM_1:.*]] = torch.aten.item %[[SELECT]] : !torch.vtensor<[1],f32> -> !torch.float
  // CHECK: %[[ONEHOT:.*]] = torch.aten.one_hot %[[WHERE]], %[[INT]] : !torch.vtensor<[3],si64>, !torch.int -> !torch.vtensor<[3,?],si32>
  // CHECK: %[[D0:.+]] = torch.constant.int 1
  // CHECK: %[[D1:.+]] = torch.constant.int 0
  // CHECK: %[[TRANS:.+]] = torch.aten.transpose.int %[[ONEHOT]], %[[D1]], %[[D0]]
  // CHECK: %[[C11:.*]] = torch.constant.int 11
  // CHECK: %[[NONE_0:.*]] = torch.constant.none
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[DTYPE:.*]] = torch.aten.to.dtype %[[TRANS]], %[[C11]], %[[FALSE]], %[[FALSE]], %[[NONE_0]] : !torch.vtensor<[?,3],si32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[?,3],i1>
  // CHECK: %[[RESULT:.*]] = torch.aten.where.Scalar %[[DTYPE]], %[[ITEM_1]], %[[ITEM_0]] : !torch.vtensor<[?,3],i1>, !torch.float, !torch.float -> !torch.vtensor<[10,3],f32>
  // CHECK: return %[[RESULT]] : !torch.vtensor<[10,3],f32>
  %none = torch.constant.none
  %0 = torch.operator "onnx.OneHot"(%arg0, %arg1, %arg2) {torch.onnx.axis = 0 : si64} : (!torch.vtensor<[3],si64>, !torch.vtensor<[],f32>, !torch.vtensor<[2],f32>) -> !torch.vtensor<[10,3],f32>
  return %0 : !torch.vtensor<[10,3],f32>
}

// -----

// CHECK-LABEL: @test_lpnormalization
func.func @test_lpnormalization(%arg0: !torch.vtensor<[3,4,5,6,7],f32>) -> !torch.vtensor<[3,4,5,6,7],f32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[CST2:.*]] = torch.constant.int 2
  // CHECK: %[[CST2_0:.*]] = torch.constant.int 2
  // CHECK: %[[TRUE:.*]] = torch.constant.bool true
  // CHECK: %[[DIMS:.*]] = torch.prim.ListConstruct %[[CST2]] : (!torch.int) -> !torch.list<int>
  // CHECK: %[[NORM:.*]] = torch.aten.norm.ScalarOpt_dim %arg0, %[[CST2_0]], %[[DIMS]], %[[TRUE]] : !torch.vtensor<[3,4,5,6,7],f32>, !torch.int, !torch.list<int>, !torch.bool -> !torch.vtensor<[3,4,1,6,7],f32>
  // CHECK: %[[OUT:.*]] = torch.aten.div.Tensor %arg0, %[[NORM]] : !torch.vtensor<[3,4,5,6,7],f32>, !torch.vtensor<[3,4,1,6,7],f32> -> !torch.vtensor<[3,4,5,6,7],f32>
  // CHECK: return %[[OUT]] : !torch.vtensor<[3,4,5,6,7],f32>
  %0 = torch.operator "onnx.LpNormalization"(%arg0) {torch.onnx.axis = 2 : si64, torch.onnx.p = 2 : si64} : (!torch.vtensor<[3,4,5,6,7],f32>) -> !torch.vtensor<[3,4,5,6,7],f32>
  return %0 : !torch.vtensor<[3,4,5,6,7],f32>
}

// -----

// CHECK-LABEL: func.func @test_maxunpool_export_without_output_shape
func.func @test_maxunpool_export_without_output_shape(%arg0: !torch.vtensor<[1,1,2,2],f32>, %arg1: !torch.vtensor<[1,1,2,2],si64>) -> !torch.vtensor<[1,1,4,4],f32> attributes {torch.onnx_meta.ir_version = 6 : si64, torch.onnx_meta.opset_version = 11 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[INT1:.*]] = torch.constant.int 1
  // CHECK: %[[INT1_0:.*]] = torch.constant.int 1
  // CHECK: %[[INT4:.*]] = torch.constant.int 4
  // CHECK: %[[INT4_0:.*]] = torch.constant.int 4
  // CHECK: %[[OUTPUT_SHAPE:.*]] = torch.prim.ListConstruct %[[INT1]], %[[INT1_0]], %[[INT4]], %[[INT4_0]] : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[RESULT:.*]] = torch.aten.max_unpool2d %arg0, %arg1, %[[OUTPUT_SHAPE]] : !torch.vtensor<[1,1,2,2],f32>, !torch.vtensor<[1,1,2,2],si64>, !torch.list<int> -> !torch.vtensor<[1,1,4,4],f32>
  // return %[[RESULT]] : !torch.vtensor<[1,1,4,4],f32>
  %0 = torch.operator "onnx.MaxUnpool"(%arg0, %arg1) {torch.onnx.kernel_shape = [2 : si64, 2 : si64], torch.onnx.strides = [2 : si64, 2 : si64]} : (!torch.vtensor<[1,1,2,2],f32>, !torch.vtensor<[1,1,2,2],si64>) -> !torch.vtensor<[1,1,4,4],f32>
  return %0 : !torch.vtensor<[1,1,4,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_maxunpool3d_export_without_output_shape
func.func @test_maxunpool3d_export_without_output_shape(%arg0: !torch.vtensor<[1,1,2,2,2],f32>, %arg1: !torch.vtensor<[1,1,2,2,2],si64>) -> !torch.vtensor<[1,1,4,4,4],f32> attributes {torch.onnx_meta.ir_version = 6 : si64, torch.onnx_meta.opset_version = 11 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[INT1:.*]] = torch.constant.int 1
  // CHECK: %[[INT1_0:.*]] = torch.constant.int 1
  // CHECK: %[[INT4:.*]] = torch.constant.int 4
  // CHECK: %[[INT4_0:.*]] = torch.constant.int 4
  // CHECK: %[[INT4_1:.*]] = torch.constant.int 4
  // CHECK: %[[OUTPUT_SHAPE:.*]] = torch.prim.ListConstruct %[[INT1]], %[[INT1_0]], %[[INT4]], %[[INT4_0]], %[[INT4_1]] : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[INT0:.*]] = torch.constant.int 0
  // CHECK: %[[INT0_1:.*]] = torch.constant.int 0
  // CHECK: %[[INT0_2:.*]] = torch.constant.int 0
  // CHECK: %[[PADDING:.*]] = torch.prim.ListConstruct %[[INT0]], %[[INT0_1]], %[[INT0_2]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[INT2:.*]] = torch.constant.int 2
  // CHECK: %[[INT2_1:.*]] = torch.constant.int 2
  // CHECK: %[[INT2_2:.*]] = torch.constant.int 2
  // CHECK: %[[STRIDE:.*]] = torch.prim.ListConstruct %[[INT2]], %[[INT2_1]], %[[INT2_2]] : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  // CHECK: %[[RESULT:.*]] = torch.aten.max_unpool3d %arg0, %arg1, %[[OUTPUT_SHAPE]], %[[STRIDE]], %[[PADDING]] : !torch.vtensor<[1,1,2,2,2],f32>, !torch.vtensor<[1,1,2,2,2],si64>, !torch.list<int>, !torch.list<int>, !torch.list<int> -> !torch.vtensor<[1,1,4,4,4],f32>
  // return %[[RESULT]] : !torch.vtensor<[1,1,4,4,4],f32>
  %0 = torch.operator "onnx.MaxUnpool"(%arg0, %arg1) {torch.onnx.kernel_shape = [2 : si64, 2 : si64, 2 : si64], torch.onnx.strides = [2 : si64, 2 : si64, 2 : si64]} : (!torch.vtensor<[1,1,2,2,2],f32>, !torch.vtensor<[1,1,2,2,2],si64>) -> !torch.vtensor<[1,1,4,4,4],f32>
  return %0 : !torch.vtensor<[1,1,4,4,4],f32>
}

// -----

// CHECK-LABEL: func.func @test_group_normalization
func.func @test_group_normalization(%arg0: !torch.vtensor<[3,4,2,2],f32>, %arg1: !torch.vtensor<[4],f32>, %arg2: !torch.vtensor<[4],f32>) -> !torch.vtensor<[3,4,2,2],f32> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[EPSILON:.*]] = torch.constant.float 9.9999997473787516E-6
  // CHECK: %[[INT2:.*]] = torch.constant.int 2
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[RESULT:.*]] = torch.aten.group_norm %arg0, %int2, %arg1, %arg2, %[[EPSILON]], %[[FALSE:.*]] : !torch.vtensor<[3,4,2,2],f32>, !torch.int, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.float, !torch.bool -> !torch.vtensor<[3,4,2,2],f32>
  // CHECK: return %[[RESULT]] : !torch.vtensor<[3,4,2,2],f32>
  %0 = torch.operator "onnx.GroupNormalization"(%arg0, %arg1, %arg2) {torch.onnx.num_groups = 2 : si64} : (!torch.vtensor<[3,4,2,2],f32>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>) -> !torch.vtensor<[3,4,2,2],f32>
  return %0 : !torch.vtensor<[3,4,2,2],f32>
}

// -----

func.func @test_group_normalization_epsilon(%arg0: !torch.vtensor<[3,4,2,2],f32>, %arg1: !torch.vtensor<[4],f32>, %arg2: !torch.vtensor<[4],f32>) -> !torch.vtensor<[3,4,2,2],f32> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[EPSILON:.*]] = torch.constant.float 0.0099999997764825821
  // CHECK: %[[INT2:.*]] = torch.constant.int 2
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[RESULT:.*]] = torch.aten.group_norm %arg0, %int2, %arg1, %arg2, %[[EPSILON]], %[[FALSE:.*]] : !torch.vtensor<[3,4,2,2],f32>, !torch.int, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.float, !torch.bool -> !torch.vtensor<[3,4,2,2],f32>
  // CHECK: return %[[RESULT]] : !torch.vtensor<[3,4,2,2],f32>
  %0 = torch.operator "onnx.GroupNormalization"(%arg0, %arg1, %arg2) {torch.onnx.epsilon = 0.00999999977 : f32, torch.onnx.num_groups = 2 : si64} : (!torch.vtensor<[3,4,2,2],f32>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>) -> !torch.vtensor<[3,4,2,2],f32>
  return %0 : !torch.vtensor<[3,4,2,2],f32>
}

// -----

// CHECK-LABEL: @test_optional
func.func @test_optional(%arg0: !torch.list<vtensor<[5],f32>>) -> !torch.optional<list<vtensor<[5],f32>>> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 15 : si64} {
  // CHECK: %[[RESULT:.*]] = torch.derefine %arg0 : !torch.list<vtensor<[5],f32>> to !torch.optional<list<vtensor<[5],f32>>>
  // CHECK: return %[[RESULT]] : !torch.optional<list<vtensor<[5],f32>>>
  %0 = torch.operator "onnx.Optional"(%arg0) : (!torch.list<vtensor<[5],f32>>) -> !torch.optional<list<vtensor<[5],f32>>>
  return %0 : !torch.optional<list<vtensor<[5],f32>>>
}

// -----

// CHECK-LABEL: @test_optional_get_element_optional_sequence
func.func @test_optional_get_element_optional_sequence(%arg0: !torch.optional<list<vtensor<[4],si32>>>) -> !torch.list<vtensor<[4],si32>> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[RESULT:.*]] = torch.prim.unchecked_cast %arg0 : !torch.optional<list<vtensor<[4],si32>>> -> !torch.list<vtensor<[4],si32>>
  // CHECK: return %[[RESULT]] : !torch.list<vtensor<[4],si32>>
  %0 = torch.operator "onnx.OptionalGetElement"(%arg0) : (!torch.optional<list<vtensor<[4],si32>>>) -> !torch.list<vtensor<[4],si32>>
  return %0 : !torch.list<vtensor<[4],si32>>
}

// -----

// CHECK-LABEL: @test_optional_get_element_optional_tensor
func.func @test_optional_get_element_optional_tensor(%arg0: !torch.optional<vtensor<[4],f32>>) -> !torch.vtensor<[4],f32> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[RESULT:.*]] = torch.prim.unchecked_cast %arg0 : !torch.optional<vtensor<[4],f32>> -> !torch.vtensor<[4],f32>
  // CHECK: return %[[RESULT]] : !torch.vtensor<[4],f32>
  %0 = torch.operator "onnx.OptionalGetElement"(%arg0) : (!torch.optional<vtensor<[4],f32>>) -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

// CHECK-LABEL: @test_optional_get_element_sequence
func.func @test_optional_get_element_sequence(%arg0: !torch.list<vtensor<[4],si32>>) -> !torch.list<vtensor<[4],si32>> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: return %arg0 : !torch.list<vtensor<[4],si32>>
  %0 = torch.operator "onnx.OptionalGetElement"(%arg0) : (!torch.list<vtensor<[4],si32>>) -> !torch.list<vtensor<[4],si32>>
  return %0 : !torch.list<vtensor<[4],si32>>
}

// -----

// CHECK-LABEL: @test_optional_get_element_tensor
func.func @test_optional_get_element_tensor(%arg0: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: return %arg0 : !torch.vtensor<[4],f32>
  %0 = torch.operator "onnx.OptionalGetElement"(%arg0) : (!torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

// CHECK-LABEL: @test_optional_has_element_empty_none_input
func.func @test_optional_has_element_empty_none_input() -> !torch.vtensor<[],i1> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[NONE:.*]] = torch.constant.none
  // CHECK: %[[INT0:.*]] = torch.constant.int 0
  // CHECK: %[[DTYPE:.*]] = torch.constant.int 11
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[NONE_0:.*]] = torch.constant.none
  // CHECK: %[[DATA_LIST:.*]] = torch.prim.ListConstruct %[[INT0]] : (!torch.int) -> !torch.list<int>
  // CHECK: %[[RESULT:.*]] = torch.aten.tensor %[[DATA_LIST]], %[[DTYPE]], %[[NONE_0]], %[[FALSE]] : !torch.list<int>, !torch.int, !torch.none, !torch.bool -> !torch.vtensor<[],i1>
  // CHECK: return %[[RESULT]] : !torch.vtensor<[],i1>
  %none = torch.constant.none
  %0 = torch.operator "onnx.OptionalHasElement"(%none) : (!torch.none) -> !torch.vtensor<[],i1>
  return %0 : !torch.vtensor<[],i1>
}

// -----

// CHECK-LABEL: @test_optional_has_element_empty_no_input
func.func @test_optional_has_element_empty_no_input() -> !torch.vtensor<[],i1> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[INT0:.*]] = torch.constant.int 0
  // CHECK: %[[DTYPE:.*]] = torch.constant.int 11
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[NONE:.*]] = torch.constant.none
  // CHECK: %[[DATA_LIST:.*]] = torch.prim.ListConstruct %[[INT0]] : (!torch.int) -> !torch.list<int>
  // CHECK: %[[RESULT:.*]] = torch.aten.tensor %[[DATA_LIST]], %[[DTYPE]], %[[NONE]], %[[FALSE]] : !torch.list<int>, !torch.int, !torch.none, !torch.bool -> !torch.vtensor<[],i1>
  // CHECK: return %[[RESULT]] : !torch.vtensor<[],i1>
  %0 = torch.operator "onnx.OptionalHasElement"() : () -> !torch.vtensor<[],i1>
  return %0 : !torch.vtensor<[],i1>
}

// -----

// CHECK-LABEL: @test_optional_has_element_empty_optional_input
func.func @test_optional_has_element_empty_optional_input(%arg0: !torch.optional<vtensor<[],si32>>) -> !torch.vtensor<[],i1> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[INT1:.*]] = torch.constant.int 1
  // CHECK: %[[DTYPE:.*]] = torch.constant.int 11
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[NONE:.*]] = torch.constant.none
  // CHECK: %[[DATA_LIST:.*]] = torch.prim.ListConstruct %[[INT1]] : (!torch.int) -> !torch.list<int>
  // CHECK: %[[RESULT:.*]] = torch.aten.tensor %[[DATA_LIST]], %[[DTYPE]], %[[NONE]], %[[FALSE]] : !torch.list<int>, !torch.int, !torch.none, !torch.bool -> !torch.vtensor<[],i1>
  // CHECK: return %[[RESULT]] : !torch.vtensor<[],i1>
  %0 = torch.operator "onnx.OptionalHasElement"(%arg0) : (!torch.optional<vtensor<[],si32>>) -> !torch.vtensor<[],i1>
  return %0 : !torch.vtensor<[],i1>
}

// -----

// CHECK-LABEL: @test_optional_has_element_optional_tensor_input
func.func @test_optional_has_element_optional_tensor_input(%arg0: !torch.optional<vtensor<[4],f32>>) -> !torch.vtensor<[],i1> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[INT1:.*]] = torch.constant.int 1
  // CHECK: %[[DTYPE:.*]] = torch.constant.int 11
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[NONE:.*]] = torch.constant.none
  // CHECK: %[[DATA_LIST:.*]] = torch.prim.ListConstruct %[[INT1]] : (!torch.int) -> !torch.list<int>
  // CHECK: %[[RESULT:.*]] = torch.aten.tensor %[[DATA_LIST]], %[[DTYPE]], %[[NONE]], %[[FALSE]] : !torch.list<int>, !torch.int, !torch.none, !torch.bool -> !torch.vtensor<[],i1>
  // CHECK: return %[[RESULT]] : !torch.vtensor<[],i1>
  %0 = torch.operator "onnx.OptionalHasElement"(%arg0) : (!torch.optional<vtensor<[4],f32>>) -> !torch.vtensor<[],i1>
  return %0 : !torch.vtensor<[],i1>
}

// -----

// CHECK-LABEL: @test_optional_has_element_optional_list_tensor_input
func.func @test_optional_has_element_optional_list_tensor_input(%arg0: !torch.optional<list<vtensor<[4],f32>>>) -> !torch.vtensor<[],i1> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[INT1:.*]] = torch.constant.int 1
  // CHECK: %[[DTYPE:.*]] = torch.constant.int 11
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[NONE:.*]] = torch.constant.none
  // CHECK: %[[DATA_LIST:.*]] = torch.prim.ListConstruct %[[INT1]] : (!torch.int) -> !torch.list<int>
  // CHECK: %[[RESULT:.*]] = torch.aten.tensor %[[DATA_LIST]], %[[DTYPE]], %[[NONE]], %[[FALSE]] : !torch.list<int>, !torch.int, !torch.none, !torch.bool -> !torch.vtensor<[],i1>
  // CHECK: return %[[RESULT]] : !torch.vtensor<[],i1>
  %0 = torch.operator "onnx.OptionalHasElement"(%arg0) : (!torch.optional<list<vtensor<[4],f32>>>) -> !torch.vtensor<[],i1>
  return %0 : !torch.vtensor<[],i1>
}

// -----

// CHECK-LABEL: @test_optional_has_element_tensor_input
func.func @test_optional_has_element_tensor_input(%arg0: !torch.vtensor<[4],f32>) -> !torch.vtensor<[],i1> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[INT1:.*]] = torch.constant.int 1
  // CHECK: %[[DTYPE:.*]] = torch.constant.int 11
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[NONE:.*]] = torch.constant.none
  // CHECK: %[[DATA_LIST:.*]] = torch.prim.ListConstruct %[[INT1]] : (!torch.int) -> !torch.list<int>
  // CHECK: %[[RESULT:.*]] = torch.aten.tensor %[[DATA_LIST]], %[[DTYPE]], %[[NONE]], %[[FALSE]] : !torch.list<int>, !torch.int, !torch.none, !torch.bool -> !torch.vtensor<[],i1>
  // CHECK: return %[[RESULT]] : !torch.vtensor<[],i1>
  %0 = torch.operator "onnx.OptionalHasElement"(%arg0) : (!torch.vtensor<[4],f32>) -> !torch.vtensor<[],i1>
  return %0 : !torch.vtensor<[],i1>
}

// -----

// CHECK-LABEL: @test_optional_has_element_list_tensor_input
func.func @test_optional_has_element_list_tensor_input(%arg0: !torch.list<vtensor<[4],f32>>) -> !torch.vtensor<[],i1> attributes {torch.onnx_meta.ir_version = 8 : si64, torch.onnx_meta.opset_version = 18 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK: %[[INT1:.*]] = torch.constant.int 1
  // CHECK: %[[DTYPE:.*]] = torch.constant.int 11
  // CHECK: %[[FALSE:.*]] = torch.constant.bool false
  // CHECK: %[[NONE:.*]] = torch.constant.none
  // CHECK: %[[DATA_LIST:.*]] = torch.prim.ListConstruct %[[INT1]] : (!torch.int) -> !torch.list<int>
  // CHECK: %[[RESULT:.*]] = torch.aten.tensor %[[DATA_LIST]], %[[DTYPE]], %[[NONE]], %[[FALSE]] : !torch.list<int>, !torch.int, !torch.none, !torch.bool -> !torch.vtensor<[],i1>
  // CHECK: return %[[RESULT]] : !torch.vtensor<[],i1>
  %0 = torch.operator "onnx.OptionalHasElement"(%arg0) : (!torch.list<vtensor<[4],f32>>) -> !torch.vtensor<[],i1>
  return %0 : !torch.vtensor<[],i1>
}

// -----

// CHECK-LABEL:   func.func @test_loop_forlike
func.func @test_loop_forlike(%arg0: !torch.vtensor<[],si64>, %arg1: !torch.vtensor<[],i1>, %arg2: !torch.vtensor<[1],f32>) -> !torch.vtensor<[1],f32> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 13 : si64, torch.onnx_meta.producer_name = "loop_example", torch.onnx_meta.producer_version = ""} {
  // CHECK-SAME:                                 %[[MAX_TRIP_COUNT_INP:.*]]: !torch.vtensor<[],si64>,
  // CHECK-SAME:                                 %[[CONDITION_INP:.*]]: !torch.vtensor<[],i1>,
  // CHECK-SAME:                                 %[[LCD_1:.*]]: !torch.vtensor<[1],f32>
  // CHECK:           %[[NONE_0:.*]] = torch.constant.none
  // CHECK:           %[[MAX_TRIP_COUNT_INT:.*]] = torch.aten.item %[[MAX_TRIP_COUNT_INP]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK:           %[[CONDITION_INT:.*]] = torch.aten.item %[[CONDITION_INP]] : !torch.vtensor<[],i1> -> !torch.int
  // CHECK:           %[[CONDITION_BOOL:.*]] = torch.aten.Bool.int %[[CONDITION_INT]] : !torch.int -> !torch.bool
  // CHECK:           %[[TRUE:.*]] = torch.constant.bool true
  // CHECK:           %[[LOOP:.*]] = torch.prim.Loop %[[MAX_TRIP_COUNT_INT]], %[[TRUE]], init(%[[LCD_1]]) {
  // CHECK:           ^bb0(%[[ITER_NUM:.*]]: !torch.int, %[[LCD_1_BODY:.*]]: !torch.vtensor<[1],f32>):
  // CHECK:             %[[SHAPE:.*]] = torch.prim.ListConstruct : () -> !torch.list
  // CHECK:             %[[NONE_ITER_NUM_T:.*]] = torch.constant.none
  // CHECK:             %[[DTYPE:.*]] = torch.constant.int 4
  // CHECK:             %[[ITER_NUM_T:.*]] = torch.aten.full %[[SHAPE]], %[[ITER_NUM]], %[[DTYPE]], %[[NONE_ITER_NUM_T]], %[[NONE_ITER_NUM_T]], %[[NONE_ITER_NUM_T]] : !torch.list<int>, !torch.int, !torch.int, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[],si64>
  // CHECK:             %[[NONE_1:.*]] = torch.constant.none
  // CHECK:             %[[CLONE_INP_COND:.*]] = torch.aten.clone %[[CONDITION_INP]], %[[NONE_1]] : !torch.vtensor<[],i1>, !torch.none -> !torch.vtensor<[],i1>
  // CHECK:             %[[CONST_ARR:.*]] = torch.vtensor.literal(dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00]> : tensor<5xf32>) : !torch.vtensor<[5],f32>
  // CHECK:             %[[ONE_T:.*]] = torch.vtensor.literal(dense<1> : tensor<si64>) : !torch.vtensor<[],si64>
  // CHECK:             %[[ONE_0:.*]] = torch.constant.int 1
  // CHECK:             %[[ADD_ONE_T:.*]] = torch.aten.add.Tensor %[[ITER_NUM_T]], %[[ONE_T]], %[[ONE_0]] : !torch.vtensor<[],si64>, !torch.vtensor<[],si64>, !torch.int -> !torch.vtensor<[],si64>
  // CHECK:             %[[ZERO_T:.*]] = torch.vtensor.literal(dense<0> : tensor<si64>) : !torch.vtensor<[],si64>
  // CHECK:             %[[ZERO_0:.*]] = torch.constant.int 0
  // CHECK:             %[[ITER_NUM_RT:.*]] = torch.aten.unsqueeze %[[ITER_NUM_T]], %[[ZERO_0]] : !torch.vtensor<[],si64>, !torch.int -> !torch.vtensor<[1],si64>
  // CHECK:             %[[ZERO_1:.*]] = torch.constant.int 0
  // CHECK:             %[[ADD_ONE_RT:.*]] = torch.aten.unsqueeze %[[ADD_ONE_T]], %[[ZERO_1]] : !torch.vtensor<[],si64>, !torch.int -> !torch.vtensor<[1],si64>
  // CHECK:             %[[NONE_2:.*]] = torch.constant.none
  // CHECK:             %[[ONE_1:.*]] = torch.constant.int 1
  // CHECK:             %[[ONE_SIZE_LIST:.*]] = torch.prim.ListConstruct %[[ONE_1]] : (!torch.int) -> !torch.list<int>
  // CHECK:             %[[ONES_T:.*]] = torch.aten.ones %[[ONE_SIZE_LIST]], %[[NONE_2]], %[[NONE_2]], %[[NONE_2]], %[[NONE_2]] : !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[1],si64>
  // CHECK:             %[[ZERO_2:.*]] = torch.constant.int 0
  // CHECK:             %[[ZERO_3:.*]] = torch.constant.int 0
  // CHECK:             %[[ZERO_T_1:.*]] = torch.prim.NumToTensor.Scalar %[[ZERO_3]] : !torch.int -> !torch.vtensor<[1],si64>
  // CHECK:             %[[ITER_NUM_INDEXED:.*]] = torch.aten.index_select %[[ITER_NUM_RT]], %[[ZERO_2]], %[[ZERO_T_1]] : !torch.vtensor<[1],si64>, !torch.int, !torch.vtensor<[1],si64> -> !torch.vtensor<[1],si64>
  // CHECK:             %[[ITER_NUM_INT:.*]] = torch.aten.item %[[ITER_NUM_INDEXED]] : !torch.vtensor<[1],si64> -> !torch.int
  // CHECK:             %[[INC_INDEXED:.*]] = torch.aten.index_select %[[ADD_ONE_RT]], %[[ZERO_2]], %[[ZERO_T_1]] : !torch.vtensor<[1],si64>, !torch.int, !torch.vtensor<[1],si64> -> !torch.vtensor<[1],si64>
  // CHECK:             %[[INC_INT:.*]] = torch.aten.item %[[INC_INDEXED]] : !torch.vtensor<[1],si64> -> !torch.int
  // CHECK:             %[[SLICE_INDEX_T:.*]] = torch.aten.index_select %[[ONES_T]], %[[ZERO_2]], %[[ZERO_T_1]] : !torch.vtensor<[1],si64>, !torch.int, !torch.vtensor<[1],si64> -> !torch.vtensor<[1],si64>
  // CHECK:             %[[INDEX_INT:.*]] = torch.aten.item %[[SLICE_INDEX_T]] : !torch.vtensor<[1],si64> -> !torch.int
  // CHECK:             %[[INPUT_SLICE:.*]] = torch.aten.slice.Tensor %[[CONST_ARR]], %[[ZERO_3]], %[[ITER_NUM_INT]], %[[INC_INT]], %[[INDEX_INT]] : !torch.vtensor<[5],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?],f32>
  // CHECK:             %[[ONE_2:.*]] = torch.constant.int 1
  // CHECK:             %[[INTERM_RES:.*]] = torch.aten.add.Tensor %[[LCD_1_BODY]], %[[INPUT_SLICE]], %[[ONE_2]] : !torch.vtensor<[1],f32>, !torch.vtensor<[?],f32>, !torch.int -> !torch.vtensor<[1],f32>
  // CHECK:             torch.prim.Loop.condition %[[TRUE]], iter(%[[INTERM_RES]] : !torch.vtensor<[1],f32>)
  // CHECK:           } : (!torch.int, !torch.bool, !torch.vtensor<[1],f32>) -> !torch.vtensor<[1],f32>
  // CHECK:           return %[[LOOP]] : !torch.vtensor<[1],f32>
  %none = torch.constant.none
  %0 = torch.operator "onnx.Loop"(%arg0, %arg1, %arg2) : (!torch.vtensor<[],si64>, !torch.vtensor<[],i1>, !torch.vtensor<[1],f32>) -> !torch.vtensor<[1],f32> {
  ^bb0(%arg3: !torch.vtensor<[],si64>, %arg4: !torch.vtensor<[],i1>, %arg5: !torch.vtensor<[1],f32>):
    %1 = torch.operator "onnx.Identity"(%arg4) : (!torch.vtensor<[],i1>) -> !torch.vtensor<[],i1>
    %2 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00]> : tensor<5xf32>} : () -> !torch.vtensor<[5],f32>
    %3 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1> : tensor<si64>} : () -> !torch.vtensor<[],si64>
    %4 = torch.operator "onnx.Add"(%arg3, %3) : (!torch.vtensor<[],si64>, !torch.vtensor<[],si64>) -> !torch.vtensor<[],si64>
    %5 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<si64>} : () -> !torch.vtensor<[],si64>
    %6 = torch.operator "onnx.Unsqueeze"(%arg3, %5) : (!torch.vtensor<[],si64>, !torch.vtensor<[],si64>) -> !torch.vtensor<[1],si64>
    %7 = torch.operator "onnx.Unsqueeze"(%4, %5) : (!torch.vtensor<[],si64>, !torch.vtensor<[],si64>) -> !torch.vtensor<[1],si64>
    %8 = torch.operator "onnx.Slice"(%2, %6, %7) : (!torch.vtensor<[5],f32>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],si64>) -> !torch.vtensor<[?],f32>
    %9 = torch.operator "onnx.Add"(%arg5, %8) : (!torch.vtensor<[1],f32>, !torch.vtensor<[?],f32>) -> !torch.vtensor<[1],f32>
    torch.operator_terminator %1, %9 : !torch.vtensor<[],i1>, !torch.vtensor<[1],f32>
  }
  return %0 : !torch.vtensor<[1],f32>
}

// -----

// CHECK-LABEL:   func.func @test_nonmaxsuppression_identical_boxes(
// CHECK-SAME:                                                      %[[VAL_0:.*]]: !torch.vtensor<[1,10,4],f32>,
// CHECK-SAME:                                                      %[[VAL_1:.*]]: !torch.vtensor<[1,1,10],f32>,
// CHECK-SAME:                                                      %[[VAL_2:.*]]: !torch.vtensor<[1],si64>,
// CHECK-SAME:                                                      %[[VAL_3:.*]]: !torch.vtensor<[1],f32>,
// CHECK-SAME:                                                      %[[VAL_4:.*]]: !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,3],si64> attributes {torch.onnx_meta.ir_version = 6 : si64, torch.onnx_meta.opset_version = 11 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
func.func @test_nonmaxsuppression_identical_boxes(%arg0: !torch.vtensor<[1,10,4],f32>, %arg1: !torch.vtensor<[1,1,10],f32>, %arg2: !torch.vtensor<[1],si64>, %arg3: !torch.vtensor<[1],f32>, %arg4: !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,3],si64> attributes {torch.onnx_meta.ir_version = 6 : si64, torch.onnx_meta.opset_version = 11 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK:           %[[VAL_5:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_6:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_7:.*]] = torch.aten.size.int %[[VAL_0]], %[[VAL_5]] : !torch.vtensor<[1,10,4],f32>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_8:.*]] = torch.aten.eq.int %[[VAL_7]], %[[VAL_6]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           torch.runtime.assert %[[VAL_8]], "squeeze operation possible for dim only when input_shape[dim] == 1."
  // CHECK:           %[[VAL_9:.*]] = torch.aten.squeeze.dim %[[VAL_0]], %[[VAL_5]] : !torch.vtensor<[1,10,4],f32>, !torch.int -> !torch.vtensor<[10,4],f32>
  // CHECK:           %[[VAL_10:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_11:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_12:.*]] = torch.aten.size.int %[[VAL_1]], %[[VAL_10]] : !torch.vtensor<[1,1,10],f32>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_13:.*]] = torch.aten.eq.int %[[VAL_12]], %[[VAL_11]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           torch.runtime.assert %[[VAL_13]], "squeeze operation possible for dim only when input_shape[dim] == 1."
  // CHECK:           %[[VAL_14:.*]] = torch.aten.squeeze.dim %[[VAL_1]], %[[VAL_10]] : !torch.vtensor<[1,1,10],f32>, !torch.int -> !torch.vtensor<[1,10],f32>
  // CHECK:           %[[VAL_15:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_16:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_17:.*]] = torch.aten.size.int %[[VAL_14]], %[[VAL_15]] : !torch.vtensor<[1,10],f32>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_18:.*]] = torch.aten.eq.int %[[VAL_17]], %[[VAL_16]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           torch.runtime.assert %[[VAL_18]], "squeeze operation possible for dim only when input_shape[dim] == 1."
  // CHECK:           %[[VAL_19:.*]] = torch.aten.squeeze.dim %[[VAL_14]], %[[VAL_15]] : !torch.vtensor<[1,10],f32>, !torch.int -> !torch.vtensor<[10],f32>
  // CHECK:           %[[VAL_20:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_21:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_22:.*]] = torch.constant.float 0.000000e+00
  // CHECK:           %[[VAL_23:.*]] = torch.aten.item %arg3 : !torch.vtensor<[1],f32> -> !torch.float
  // CHECK:           %[[VAL_24:.*]] = torch.aten.item %arg2 : !torch.vtensor<[1],si64> -> !torch.int
  // CHECK:           %[[THRESHOLD:.*]] = torch.aten.item %[[VAL_4]] : !torch.vtensor<[1],f32> -> !torch.float
  // CHECK:           %[[ABOVE_THRESHOLD:.*]] = torch.aten.gt.Scalar %[[VAL_19]], %[[THRESHOLD]] : !torch.vtensor<[10],f32>, !torch.float -> !torch.vtensor<[10],i1>
  // CHECK:           %[[NONZERO:.*]] = torch.aten.nonzero %[[ABOVE_THRESHOLD]] : !torch.vtensor<[10],i1> -> !torch.vtensor<[?,1],si64>
  // CHECK:           %[[KEPT_INDICES:.*]] = torch.aten.squeeze.dim %[[NONZERO]], %[[VAL_21]] : !torch.vtensor<[?,1],si64>, !torch.int -> !torch.vtensor<[?],si64>
  // CHECK:           %[[KEPT_BOXES:.*]] = torch.aten.index_select %[[VAL_9]], %[[VAL_20]], %[[KEPT_INDICES]] : !torch.vtensor<[10,4],f32>, !torch.int, !torch.vtensor<[?],si64> -> !torch.vtensor<[?,4],f32>
  // CHECK:           %[[KEPT_SCORES:.*]] = torch.aten.index_select %[[VAL_19]], %[[VAL_20]], %[[KEPT_INDICES]] : !torch.vtensor<[10],f32>, !torch.int, !torch.vtensor<[?],si64> -> !torch.vtensor<[?],f32>
  // CHECK:           %[[VAL_25:.*]] = torch.torchvision.nms %[[KEPT_BOXES]], %[[KEPT_SCORES]], %[[VAL_23]] : !torch.vtensor<[?,4],f32>, !torch.vtensor<[?],f32>, !torch.float -> !torch.vtensor<[?],si64>
  // CHECK:           %[[FILTERED:.*]] = torch.aten.index_select %[[KEPT_INDICES]], %[[VAL_20]], %[[VAL_25]] : !torch.vtensor<[?],si64>, !torch.int, !torch.vtensor<[?],si64> -> !torch.vtensor<[?],si64>
  // CHECK:           %[[VAL_26:.*]] = torch.aten.size.int %[[FILTERED]], %[[VAL_20]] : !torch.vtensor<[?],si64>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_27:.*]] = torch.aten.gt.int %[[VAL_26]], %[[VAL_24]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           %[[VAL_28:.*]] = torch.prim.If %[[VAL_27]] -> (!torch.vtensor<[1],si64>)
  // CHECK:             %[[SLICE:.*]] = torch.aten.slice.Tensor %[[FILTERED]], %[[VAL_20]], %[[VAL_20]], %[[VAL_24]], %[[VAL_21]] : !torch.vtensor<[?],si64>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[1],si64>
  // CHECK:             torch.prim.If.yield %[[SLICE]] : !torch.vtensor<[1],si64>
  // CHECK:           } else {
  // CHECK:             %[[CAST:.*]] = torch.tensor_static_info_cast %[[FILTERED]] : !torch.vtensor<[?],si64> to !torch.vtensor<[1],si64>
  // CHECK:             torch.prim.If.yield %[[CAST]] : !torch.vtensor<[1],si64>
  // CHECK:           }
  // CHECK:           %[[VAL_29:.*]] = torch.aten.unsqueeze %[[VAL_28]], %[[VAL_21]] : !torch.vtensor<[1],si64>, !torch.int -> !torch.vtensor<[1,1],si64>
  // CHECK:           %[[VAL_30:.*]] = torch.aten.size.int %[[VAL_29]], %[[VAL_20]] : !torch.vtensor<[1,1],si64>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_31:.*]] = torch.constant.int 2
  // CHECK:           %[[VAL_32:.*]] = torch.prim.ListConstruct %[[VAL_30]], %[[VAL_31]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK:           %[[VAL_33:.*]] = torch.constant.none
  // CHECK:           %[[VAL_34:.*]] = torch.aten.zeros %[[VAL_32]], %[[VAL_33]], %[[VAL_33]], %[[VAL_33]], %[[VAL_33]] : !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[1,2],si64>
  // CHECK:           %[[VAL_35:.*]] = torch.prim.ListConstruct %[[VAL_34]], %[[VAL_29]] : (!torch.vtensor<[1,2],si64>, !torch.vtensor<[1,1],si64>) -> !torch.list<vtensor>
  // CHECK:           %[[VAL_36:.*]] = torch.aten.cat %[[VAL_35]], %[[VAL_21]] : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[1,3],si64>
  // CHECK:           return %[[VAL_36]] : !torch.vtensor<[1,3],si64>
  %0 = torch.operator "onnx.NonMaxSuppression"(%arg0, %arg1, %arg2, %arg3, %arg4) : (!torch.vtensor<[1,10,4],f32>, !torch.vtensor<[1,1,10],f32>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,3],si64>
  return %0 : !torch.vtensor<[1,3],si64>
}

// -----

// CHECK-LABEL:   func.func @test_nonmaxsuppression_single_box(
// CHECK-SAME:                                                 %[[VAL_0:.*]]: !torch.vtensor<[1,1,4],f32>,
// CHECK-SAME:                                                 %[[VAL_1:.*]]: !torch.vtensor<[1,1,1],f32>,
// CHECK-SAME:                                                 %[[VAL_2:.*]]: !torch.vtensor<[1],si64>,
// CHECK-SAME:                                                 %[[VAL_3:.*]]: !torch.vtensor<[1],f32>,
// CHECK-SAME:                                                 %[[VAL_4:.*]]: !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,3],si64> attributes {torch.onnx_meta.ir_version = 6 : si64, torch.onnx_meta.opset_version = 11 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""}
func.func @test_nonmaxsuppression_single_box(%arg0: !torch.vtensor<[1,1,4],f32>, %arg1: !torch.vtensor<[1,1,1],f32>, %arg2: !torch.vtensor<[1],si64>, %arg3: !torch.vtensor<[1],f32>, %arg4: !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,3],si64> attributes {torch.onnx_meta.ir_version = 6 : si64, torch.onnx_meta.opset_version = 11 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK:           %[[VAL_5:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_6:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_7:.*]] = torch.aten.size.int %[[VAL_0]], %[[VAL_5]] : !torch.vtensor<[1,1,4],f32>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_8:.*]] = torch.aten.eq.int %[[VAL_7]], %[[VAL_6]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           torch.runtime.assert %[[VAL_8]], "squeeze operation possible for dim only when input_shape[dim] == 1."
  // CHECK:           %[[VAL_9:.*]] = torch.aten.squeeze.dim %[[VAL_0]], %[[VAL_5]] : !torch.vtensor<[1,1,4],f32>, !torch.int -> !torch.vtensor<[1,4],f32>
  // CHECK:           %[[VAL_10:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_11:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_12:.*]] = torch.aten.size.int %[[VAL_1]], %[[VAL_10]] : !torch.vtensor<[1,1,1],f32>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_13:.*]] = torch.aten.eq.int %[[VAL_12]], %[[VAL_11]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           torch.runtime.assert %[[VAL_13]], "squeeze operation possible for dim only when input_shape[dim] == 1."
  // CHECK:           %[[VAL_14:.*]] = torch.aten.squeeze.dim %[[VAL_1]], %[[VAL_10]] : !torch.vtensor<[1,1,1],f32>, !torch.int -> !torch.vtensor<[1,1],f32>
  // CHECK:           %[[VAL_15:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_16:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_17:.*]] = torch.aten.size.int %[[VAL_14]], %[[VAL_15]] : !torch.vtensor<[1,1],f32>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_18:.*]] = torch.aten.eq.int %[[VAL_17]], %[[VAL_16]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           torch.runtime.assert %[[VAL_18]], "squeeze operation possible for dim only when input_shape[dim] == 1."
  // CHECK:           %[[VAL_19:.*]] = torch.aten.squeeze.dim %[[VAL_14]], %[[VAL_15]] : !torch.vtensor<[1,1],f32>, !torch.int -> !torch.vtensor<[1],f32>
  // CHECK:           %[[VAL_20:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_21:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_22:.*]] = torch.constant.float 0.000000e+00
  // CHECK:           %[[VAL_23:.*]] = torch.aten.item %arg3 : !torch.vtensor<[1],f32> -> !torch.float
  // CHECK:           %[[VAL_24:.*]] = torch.aten.item %arg2 : !torch.vtensor<[1],si64> -> !torch.int
  // CHECK:           %[[THRESHOLD:.*]] = torch.aten.item %[[VAL_4]] : !torch.vtensor<[1],f32> -> !torch.float
  // CHECK:           %[[ABOVE_THRESHOLD:.*]] = torch.aten.gt.Scalar %[[VAL_19]], %[[THRESHOLD]] : !torch.vtensor<[1],f32>, !torch.float -> !torch.vtensor<[1],i1>
  // CHECK:           %[[NONZERO:.*]] = torch.aten.nonzero %[[ABOVE_THRESHOLD]] : !torch.vtensor<[1],i1> -> !torch.vtensor<[?,1],si64>
  // CHECK:           %[[KEPT_INDICES:.*]] = torch.aten.squeeze.dim %[[NONZERO]], %[[VAL_21]] : !torch.vtensor<[?,1],si64>, !torch.int -> !torch.vtensor<[?],si64>
  // CHECK:           %[[KEPT_BOXES:.*]] = torch.aten.index_select %[[VAL_9]], %[[VAL_20]], %[[KEPT_INDICES]] : !torch.vtensor<[1,4],f32>, !torch.int, !torch.vtensor<[?],si64> -> !torch.vtensor<[?,4],f32>
  // CHECK:           %[[KEPT_SCORES:.*]] = torch.aten.index_select %[[VAL_19]], %[[VAL_20]], %[[KEPT_INDICES]] : !torch.vtensor<[1],f32>, !torch.int, !torch.vtensor<[?],si64> -> !torch.vtensor<[?],f32>
  // CHECK:           %[[VAL_25:.*]] = torch.torchvision.nms %[[KEPT_BOXES]], %[[KEPT_SCORES]], %[[VAL_23]] : !torch.vtensor<[?,4],f32>, !torch.vtensor<[?],f32>, !torch.float -> !torch.vtensor<[?],si64>
  // CHECK:           %[[FILTERED:.*]] = torch.aten.index_select %[[KEPT_INDICES]], %[[VAL_20]], %[[VAL_25]] : !torch.vtensor<[?],si64>, !torch.int, !torch.vtensor<[?],si64> -> !torch.vtensor<[?],si64>
  // CHECK:           %[[VAL_26:.*]] = torch.aten.size.int %[[FILTERED]], %[[VAL_20]] : !torch.vtensor<[?],si64>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_27:.*]] = torch.aten.gt.int %[[VAL_26]], %[[VAL_24]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           %[[VAL_28:.*]] = torch.prim.If %[[VAL_27]] -> (!torch.vtensor<[1],si64>)
  // CHECK:             %[[SLICE:.*]] = torch.aten.slice.Tensor %[[FILTERED]], %[[VAL_20]], %[[VAL_20]], %[[VAL_24]], %[[VAL_21]] : !torch.vtensor<[?],si64>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[1],si64>
  // CHECK:             torch.prim.If.yield %[[SLICE]] : !torch.vtensor<[1],si64>
  // CHECK:           } else {
  // CHECK:             %[[CAST:.*]] = torch.tensor_static_info_cast %[[FILTERED]] : !torch.vtensor<[?],si64> to !torch.vtensor<[1],si64>
  // CHECK:             torch.prim.If.yield %[[CAST]] : !torch.vtensor<[1],si64>
  // CHECK:           }
  // CHECK:           %[[VAL_29:.*]] = torch.aten.unsqueeze %[[VAL_28]], %[[VAL_21]] : !torch.vtensor<[1],si64>, !torch.int -> !torch.vtensor<[1,1],si64>
  // CHECK:           %[[VAL_30:.*]] = torch.aten.size.int %[[VAL_29]], %[[VAL_20]] : !torch.vtensor<[1,1],si64>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_31:.*]] = torch.constant.int 2
  // CHECK:           %[[VAL_32:.*]] = torch.prim.ListConstruct %[[VAL_30]], %[[VAL_31]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK:           %[[VAL_33:.*]] = torch.constant.none
  // CHECK:           %[[VAL_34:.*]] = torch.aten.zeros %[[VAL_32]], %[[VAL_33]], %[[VAL_33]], %[[VAL_33]], %[[VAL_33]] : !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[1,2],si64>
  // CHECK:           %[[VAL_35:.*]] = torch.prim.ListConstruct %[[VAL_34]], %[[VAL_29]] : (!torch.vtensor<[1,2],si64>, !torch.vtensor<[1,1],si64>) -> !torch.list<vtensor>
  // CHECK:           %[[VAL_36:.*]] = torch.aten.cat %[[VAL_35]], %[[VAL_21]] : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[1,3],si64>
  // CHECK:           return %[[VAL_36]] : !torch.vtensor<[1,3],si64>
  %0 = torch.operator "onnx.NonMaxSuppression"(%arg0, %arg1, %arg2, %arg3, %arg4) : (!torch.vtensor<[1,1,4],f32>, !torch.vtensor<[1,1,1],f32>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,3],si64>
  return %0 : !torch.vtensor<[1,3],si64>
}

// CHECK-LABEL:   func.func @test_nonmaxsuppression_center_point_box(
// CHECK-SAME:                                                       %[[VAL_0:.*]]: !torch.vtensor<[1,1,4],f32>,
// CHECK-SAME:                                                       %[[VAL_1:.*]]: !torch.vtensor<[1,1,1],f32>,
// CHECK-SAME:                                                       %[[VAL_2:.*]]: !torch.vtensor<[1],si64>,
// CHECK-SAME:                                                       %[[VAL_3:.*]]: !torch.vtensor<[1],f32>,
// CHECK-SAME:                                                       %[[VAL_4:.*]]: !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,3],si64> attributes {torch.onnx_meta.ir_version = 6 : si64, torch.onnx_meta.opset_version = 11 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
func.func @test_nonmaxsuppression_center_point_box(%arg0: !torch.vtensor<[1,1,4],f32>, %arg1: !torch.vtensor<[1,1,1],f32>, %arg2: !torch.vtensor<[1],si64>, %arg3: !torch.vtensor<[1],f32>, %arg4: !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,3],si64> attributes {torch.onnx_meta.ir_version = 6 : si64, torch.onnx_meta.opset_version = 11 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK:           %[[VAL_5:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_6:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_7:.*]] = torch.aten.size.int %[[VAL_0]], %[[VAL_5]] : !torch.vtensor<[1,1,4],f32>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_8:.*]] = torch.aten.eq.int %[[VAL_7]], %[[VAL_6]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           torch.runtime.assert %[[VAL_8]], "squeeze operation possible for dim only when input_shape[dim] == 1."
  // CHECK:           %[[VAL_9:.*]] = torch.aten.squeeze.dim %[[VAL_0]], %[[VAL_5]] : !torch.vtensor<[1,1,4],f32>, !torch.int -> !torch.vtensor<[1,4],f32>
  // CHECK:           %[[VAL_10:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_11:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_12:.*]] = torch.aten.size.int %[[VAL_1]], %[[VAL_10]] : !torch.vtensor<[1,1,1],f32>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_13:.*]] = torch.aten.eq.int %[[VAL_12]], %[[VAL_11]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           torch.runtime.assert %[[VAL_13]], "squeeze operation possible for dim only when input_shape[dim] == 1."
  // CHECK:           %[[VAL_14:.*]] = torch.aten.squeeze.dim %[[VAL_1]], %[[VAL_10]] : !torch.vtensor<[1,1,1],f32>, !torch.int -> !torch.vtensor<[1,1],f32>
  // CHECK:           %[[VAL_15:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_16:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_17:.*]] = torch.aten.size.int %[[VAL_14]], %[[VAL_15]] : !torch.vtensor<[1,1],f32>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_18:.*]] = torch.aten.eq.int %[[VAL_17]], %[[VAL_16]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           torch.runtime.assert %[[VAL_18]], "squeeze operation possible for dim only when input_shape[dim] == 1."
  // CHECK:           %[[VAL_19:.*]] = torch.aten.squeeze.dim %[[VAL_14]], %[[VAL_15]] : !torch.vtensor<[1,1],f32>, !torch.int -> !torch.vtensor<[1],f32>
  // CHECK:           %[[VAL_20:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_21:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_22:.*]] = torch.constant.int 2
  // CHECK:           %[[VAL_23:.*]] = torch.constant.int 4
  // CHECK:           %[[VAL_24:.*]] = torch.constant.float 2.000000e+00
  // CHECK:           %[[VAL_25:.*]] = torch.aten.slice.Tensor %[[VAL_9]], %[[VAL_21]], %[[VAL_20]], %[[VAL_22]], %[[VAL_21]] : !torch.vtensor<[1,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?,2],f32>
  // CHECK:           %[[VAL_26:.*]] = torch.aten.slice.Tensor %[[VAL_9]], %[[VAL_21]], %[[VAL_22]], %[[VAL_23]], %[[VAL_21]] : !torch.vtensor<[1,4],f32>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[?,2],f32>
  // CHECK:           %[[VAL_27:.*]] = torch.aten.div.Scalar %[[VAL_26]], %[[VAL_24]] : !torch.vtensor<[?,2],f32>, !torch.float -> !torch.vtensor<[?,2],f32>
  // CHECK:           %[[VAL_28:.*]] = torch.aten.sub.Tensor %[[VAL_25]], %[[VAL_27]], %[[VAL_21]] : !torch.vtensor<[?,2],f32>, !torch.vtensor<[?,2],f32>, !torch.int -> !torch.vtensor<[?,2],f32>
  // CHECK:           %[[VAL_29:.*]] = torch.aten.add.Tensor %[[VAL_25]], %[[VAL_27]], %[[VAL_21]] : !torch.vtensor<[?,2],f32>, !torch.vtensor<[?,2],f32>, !torch.int -> !torch.vtensor<[?,2],f32>
  // CHECK:           %[[VAL_30:.*]] = torch.prim.ListConstruct %[[VAL_28]], %[[VAL_29]] : (!torch.vtensor<[?,2],f32>, !torch.vtensor<[?,2],f32>) -> !torch.list<vtensor>
  // CHECK:           %[[VAL_31:.*]] = torch.aten.cat %[[VAL_30]], %[[VAL_21]] : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[1,4],f32>
  // CHECK:           %[[VAL_32:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_33:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_34:.*]] = torch.constant.float 0.000000e+00
  // CHECK:           %[[VAL_35:.*]] = torch.aten.item %[[VAL_3]] : !torch.vtensor<[1],f32> -> !torch.float
  // CHECK:           %[[VAL_36:.*]] = torch.aten.item %[[VAL_2]] : !torch.vtensor<[1],si64> -> !torch.int
  // CHECK:           %[[THRESHOLD:.*]] = torch.aten.item %[[VAL_4]] : !torch.vtensor<[1],f32> -> !torch.float
  // CHECK:           %[[ABOVE_THRESHOLD:.*]] = torch.aten.gt.Scalar %[[VAL_19]], %[[THRESHOLD]] : !torch.vtensor<[1],f32>, !torch.float -> !torch.vtensor<[1],i1>
  // CHECK:           %[[NONZERO:.*]] = torch.aten.nonzero %[[ABOVE_THRESHOLD]] : !torch.vtensor<[1],i1> -> !torch.vtensor<[?,1],si64>
  // CHECK:           %[[KEPT_INDICES:.*]] = torch.aten.squeeze.dim %[[NONZERO]], %[[VAL_33]] : !torch.vtensor<[?,1],si64>, !torch.int -> !torch.vtensor<[?],si64>
  // CHECK:           %[[KEPT_BOXES:.*]] = torch.aten.index_select %[[VAL_31]], %[[VAL_32]], %[[KEPT_INDICES]] : !torch.vtensor<[1,4],f32>, !torch.int, !torch.vtensor<[?],si64> -> !torch.vtensor<[?,4],f32>
  // CHECK:           %[[KEPT_SCORES:.*]] = torch.aten.index_select %[[VAL_19]], %[[VAL_32]], %[[KEPT_INDICES]] : !torch.vtensor<[1],f32>, !torch.int, !torch.vtensor<[?],si64> -> !torch.vtensor<[?],f32>
  // CHECK:           %[[VAL_37:.*]] = torch.torchvision.nms %[[KEPT_BOXES]], %[[KEPT_SCORES]], %[[VAL_35]] : !torch.vtensor<[?,4],f32>, !torch.vtensor<[?],f32>, !torch.float -> !torch.vtensor<[?],si64>
  // CHECK:           %[[FILTERED:.*]] = torch.aten.index_select %[[KEPT_INDICES]], %[[VAL_32]], %[[VAL_37]] : !torch.vtensor<[?],si64>, !torch.int, !torch.vtensor<[?],si64> -> !torch.vtensor<[?],si64>
  // CHECK:           %[[VAL_38:.*]] = torch.aten.size.int %[[FILTERED]], %[[VAL_32]] : !torch.vtensor<[?],si64>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_39:.*]] = torch.aten.gt.int %[[VAL_38]], %[[VAL_36]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           %[[VAL_40:.*]] = torch.prim.If %[[VAL_39]] -> (!torch.vtensor<[1],si64>) {
  // CHECK:             %[[VAL_41:.*]] = torch.aten.slice.Tensor %[[FILTERED]], %[[VAL_32]], %[[VAL_32]], %[[VAL_36]], %[[VAL_33]] : !torch.vtensor<[?],si64>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[1],si64>
  // CHECK:             torch.prim.If.yield %[[VAL_41]] : !torch.vtensor<[1],si64>
  // CHECK:           } else {
  // CHECK:             %[[VAL_42:.*]] = torch.tensor_static_info_cast %[[FILTERED]] : !torch.vtensor<[?],si64> to !torch.vtensor<[1],si64>
  // CHECK:             torch.prim.If.yield %[[VAL_42]] : !torch.vtensor<[1],si64>
  // CHECK:           }
  // CHECK:           %[[VAL_43:.*]] = torch.aten.unsqueeze %[[VAL_40]], %[[VAL_33]] : !torch.vtensor<[1],si64>, !torch.int -> !torch.vtensor<[1,1],si64>
  // CHECK:           %[[VAL_44:.*]] = torch.aten.size.int %[[VAL_43]], %[[VAL_32]] : !torch.vtensor<[1,1],si64>, !torch.int -> !torch.int
  // CHECK:           %[[VAL_45:.*]] = torch.constant.int 2
  // CHECK:           %[[VAL_46:.*]] = torch.prim.ListConstruct %[[VAL_44]], %[[VAL_45]] : (!torch.int, !torch.int) -> !torch.list<int>
  // CHECK:           %[[VAL_47:.*]] = torch.constant.none
  // CHECK:           %[[VAL_48:.*]] = torch.aten.zeros %[[VAL_46]], %[[VAL_47]], %[[VAL_47]], %[[VAL_47]], %[[VAL_47]] : !torch.list<int>, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[1,2],si64>
  // CHECK:           %[[VAL_49:.*]] = torch.prim.ListConstruct %[[VAL_48]], %[[VAL_43]] : (!torch.vtensor<[1,2],si64>, !torch.vtensor<[1,1],si64>) -> !torch.list<vtensor>
  // CHECK:           %[[VAL_50:.*]] = torch.aten.cat %[[VAL_49]], %[[VAL_33]] : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[1,3],si64>
  // CHECK:           return %[[VAL_50]] : !torch.vtensor<[1,3],si64>
  %0 = torch.operator "onnx.NonMaxSuppression"(%arg0, %arg1, %arg2, %arg3, %arg4) {torch.onnx.center_point_box = 1 : si64} : (!torch.vtensor<[1,1,4],f32>, !torch.vtensor<[1,1,1],f32>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>) -> !torch.vtensor<[1,3],si64>
  return %0 : !torch.vtensor<[1,3],si64>
}
// -----

// CHECK-LABEL:   func.func @test_nonmaxsuppression_dynamic_batch(
// CHECK-SAME:                                                    %[[BOXES:.*]]: !torch.vtensor<[?,6,4],f32>,
// CHECK-SAME:                                                    %[[SCORES:.*]]: !torch.vtensor<[?,1,6],f32>,
func.func @test_nonmaxsuppression_dynamic_batch(%arg0: !torch.vtensor<[?,6,4],f32>, %arg1: !torch.vtensor<[?,1,6],f32>, %arg2: !torch.vtensor<[1],si64>, %arg3: !torch.vtensor<[1],f32>) -> !torch.vtensor<[3,3],si64> attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 21 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK:           %[[INT0:.*]] = torch.constant.int 0
  // CHECK:           %[[INT1:.*]] = torch.constant.int 1
  // CHECK:           %[[BATCH:.*]] = torch.aten.size.int %[[BOXES]], %[[INT0]] : !torch.vtensor<[?,6,4],f32>, !torch.int -> !torch.int
  // CHECK:           %[[IS_ONE:.*]] = torch.aten.eq.int %[[BATCH]], %[[INT1]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           torch.runtime.assert %[[IS_ONE]], "squeeze operation possible for dim only when input_shape[dim] == 1."
  // CHECK:           %[[SQUEEZED_BOXES:.*]] = torch.aten.squeeze.dim %[[BOXES]], %[[INT0]] : !torch.vtensor<[?,6,4],f32>, !torch.int -> !torch.vtensor<[6,4],f32>
  // CHECK:           %[[INT0_0:.*]] = torch.constant.int 0
  // CHECK:           %[[INT1_0:.*]] = torch.constant.int 1
  // CHECK:           %[[SCORES_BATCH:.*]] = torch.aten.size.int %[[SCORES]], %[[INT0_0]] : !torch.vtensor<[?,1,6],f32>, !torch.int -> !torch.int
  // CHECK:           %[[SCORES_IS_ONE:.*]] = torch.aten.eq.int %[[SCORES_BATCH]], %[[INT1_0]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           torch.runtime.assert %[[SCORES_IS_ONE]], "squeeze operation possible for dim only when input_shape[dim] == 1."
  // CHECK:           %[[SQUEEZED_SCORES:.*]] = torch.aten.squeeze.dim %[[SCORES]], %[[INT0_0]] : !torch.vtensor<[?,1,6],f32>, !torch.int -> !torch.vtensor<[1,6],f32>
  // CHECK:           %[[INT0_1:.*]] = torch.constant.int 0
  // CHECK:           %[[INT1_1:.*]] = torch.constant.int 1
  // CHECK:           %[[CLASSES:.*]] = torch.aten.size.int %[[SQUEEZED_SCORES]], %[[INT0_1]] : !torch.vtensor<[1,6],f32>, !torch.int -> !torch.int
  // CHECK:           %[[CLASSES_IS_ONE:.*]] = torch.aten.eq.int %[[CLASSES]], %[[INT1_1]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           torch.runtime.assert %[[CLASSES_IS_ONE]], "squeeze operation possible for dim only when input_shape[dim] == 1."
  // CHECK:           %[[SCORES_1D:.*]] = torch.aten.squeeze.dim %[[SQUEEZED_SCORES]], %[[INT0_1]] : !torch.vtensor<[1,6],f32>, !torch.int -> !torch.vtensor<[6],f32>
  // CHECK:           %[[NMS:.*]] = torch.torchvision.nms %[[SQUEEZED_BOXES]], %[[SCORES_1D]], %{{.*}} : !torch.vtensor<[6,4],f32>, !torch.vtensor<[6],f32>, !torch.float -> !torch.vtensor<[?],si64>
  // CHECK:           torch.aten.size.int %[[NMS]], %{{.*}} : !torch.vtensor<[?],si64>, !torch.int -> !torch.int
  // CHECK:           torch.aten.slice.Tensor %[[NMS]], {{.*}} -> !torch.vtensor<[3],si64>
  // CHECK:           torch.tensor_static_info_cast %[[NMS]] : !torch.vtensor<[?],si64> to !torch.vtensor<[3],si64>
  %0 = torch.operator "onnx.NonMaxSuppression"(%arg0, %arg1, %arg2, %arg3) : (!torch.vtensor<[?,6,4],f32>, !torch.vtensor<[?,1,6],f32>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],f32>) -> !torch.vtensor<[3,3],si64>
  return %0 : !torch.vtensor<[3,3],si64>
}

// -----

// CHECK-LABEL:   func.func @test_nonmaxsuppression_none_score_threshold(
// CHECK-SAME:                                                           %[[BOXES:.*]]: !torch.vtensor<[1,6,4],f32>,
// CHECK-SAME:                                                           %[[SCORES:.*]]: !torch.vtensor<[1,1,6],f32>,
func.func @test_nonmaxsuppression_none_score_threshold(%arg0: !torch.vtensor<[1,6,4],f32>, %arg1: !torch.vtensor<[1,1,6],f32>, %arg2: !torch.vtensor<[1],si64>, %arg3: !torch.vtensor<[1],f32>) -> !torch.vtensor<[3,3],si64> attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 21 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK:           %[[SQUEEZED_BOXES:.*]] = torch.aten.squeeze.dim %[[BOXES]], %{{.*}} : !torch.vtensor<[1,6,4],f32>, !torch.int -> !torch.vtensor<[6,4],f32>
  // CHECK:           %[[SQUEEZED_SCORES:.*]] = torch.aten.squeeze.dim %[[SCORES]], %{{.*}} : !torch.vtensor<[1,1,6],f32>, !torch.int -> !torch.vtensor<[1,6],f32>
  // CHECK:           %[[SCORES_1D:.*]] = torch.aten.squeeze.dim %[[SQUEEZED_SCORES]], %{{.*}} : !torch.vtensor<[1,6],f32>, !torch.int -> !torch.vtensor<[6],f32>
  // CHECK:           %[[NMS:.*]] = torch.torchvision.nms %[[SQUEEZED_BOXES]], %[[SCORES_1D]], %{{.*}} : !torch.vtensor<[6,4],f32>, !torch.vtensor<[6],f32>, !torch.float -> !torch.vtensor<[?],si64>
  // CHECK:           torch.aten.size.int %[[NMS]], %{{.*}} : !torch.vtensor<[?],si64>, !torch.int -> !torch.int
  // CHECK:           torch.aten.slice.Tensor %[[NMS]], {{.*}} -> !torch.vtensor<[3],si64>
  // CHECK:           torch.tensor_static_info_cast %[[NMS]] : !torch.vtensor<[?],si64> to !torch.vtensor<[3],si64>
  %none = torch.constant.none
  %0 = torch.operator "onnx.NonMaxSuppression"(%arg0, %arg1, %arg2, %arg3, %none) : (!torch.vtensor<[1,6,4],f32>, !torch.vtensor<[1,1,6],f32>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],f32>, !torch.none) -> !torch.vtensor<[3,3],si64>
  return %0 : !torch.vtensor<[3,3],si64>
}

// -----

// CHECK-LABEL:   func.func @test_nonmaxsuppression_dynamic_class(
// CHECK-SAME:                                                    %[[BOXES:.*]]: !torch.vtensor<[1,6,4],f32>,
// CHECK-SAME:                                                    %[[SCORES:.*]]: !torch.vtensor<[1,?,6],f32>,
func.func @test_nonmaxsuppression_dynamic_class(%arg0: !torch.vtensor<[1,6,4],f32>, %arg1: !torch.vtensor<[1,?,6],f32>, %arg2: !torch.vtensor<[1],si64>, %arg3: !torch.vtensor<[1],f32>) -> !torch.vtensor<[3,3],si64> attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 21 : si64, torch.onnx_meta.producer_name = "backend-test", torch.onnx_meta.producer_version = ""} {
  // CHECK:           %[[SQUEEZED_BOXES:.*]] = torch.aten.squeeze.dim %[[BOXES]], %{{.*}} : !torch.vtensor<[1,6,4],f32>, !torch.int -> !torch.vtensor<[6,4],f32>
  // CHECK:           %[[SQUEEZED_SCORES:.*]] = torch.aten.squeeze.dim %[[SCORES]], %{{.*}} : !torch.vtensor<[1,?,6],f32>, !torch.int -> !torch.vtensor<[?,6],f32>
  // CHECK:           %[[INT0:.*]] = torch.constant.int 0
  // CHECK:           %[[INT1:.*]] = torch.constant.int 1
  // CHECK:           %[[CLASSES:.*]] = torch.aten.size.int %[[SQUEEZED_SCORES]], %[[INT0]] : !torch.vtensor<[?,6],f32>, !torch.int -> !torch.int
  // CHECK:           %[[CLASSES_IS_ONE:.*]] = torch.aten.eq.int %[[CLASSES]], %[[INT1]] : !torch.int, !torch.int -> !torch.bool
  // CHECK:           torch.runtime.assert %[[CLASSES_IS_ONE]], "squeeze operation possible for dim only when input_shape[dim] == 1."
  // CHECK:           %[[SCORES_1D:.*]] = torch.aten.squeeze.dim %[[SQUEEZED_SCORES]], %[[INT0]] : !torch.vtensor<[?,6],f32>, !torch.int -> !torch.vtensor<[6],f32>
  // CHECK:           torch.torchvision.nms %[[SQUEEZED_BOXES]], %[[SCORES_1D]], %{{.*}} : !torch.vtensor<[6,4],f32>, !torch.vtensor<[6],f32>, !torch.float -> !torch.vtensor<[?],si64>
  %0 = torch.operator "onnx.NonMaxSuppression"(%arg0, %arg1, %arg2, %arg3) : (!torch.vtensor<[1,6,4],f32>, !torch.vtensor<[1,?,6],f32>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],f32>) -> !torch.vtensor<[3,3],si64>
  return %0 : !torch.vtensor<[3,3],si64>
}

// -----

// CHECK-LABEL:   func.func @test_mwm
func.func @test_mwm(%arg0: !torch.vtensor<[],si64>, %arg1: !torch.vtensor<[],si64>, %arg2: !torch.vtensor<[],si64>, %arg3: !torch.vtensor<[],f32>, %arg4: !torch.vtensor<[],f32>) -> !torch.vtensor<[9,8],f32> attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 17 : si64, torch.onnx_meta.producer_name = "test_mwm", torch.onnx_meta.producer_version = ""} {
  // CHECK-SAME:                           %[[NUM_MEL_BINS_ARG:.*]]: !torch.vtensor<[],si64>, %[[DFT_LENGTH_ARG:.*]]: !torch.vtensor<[],si64>, %[[SAMPLE_RATE_ARG:.*]]: !torch.vtensor<[],si64>,
  // CHECK-SAME:                           %[[LOWER_EDGE_HZ_ARG:.*]]: !torch.vtensor<[],f32>,
  // CHECK-SAME:                           %[[UPPER_EDGE_HZ_ARG:.*]]: !torch.vtensor<[],f32>
  // CHECK:           %[[VAL_5:.*]] = torch.constant.none
  // CHECK:           %[[NUM_MEL_BINS_ITEM:.*]] = torch.aten.item %[[NUM_MEL_BINS_ARG]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK:           %[[SAMPLE_RATE_ITEM:.*]] = torch.aten.item %[[SAMPLE_RATE_ARG]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK:           %[[LOWER_EDGE_HZ_ITEM:.*]] = torch.aten.item %[[LOWER_EDGE_HZ_ARG]] : !torch.vtensor<[],f32> -> !torch.float
  // CHECK:           %[[UPPER_EDGE_HZ_ITEM:.*]] = torch.aten.item %[[UPPER_EDGE_HZ_ARG]] : !torch.vtensor<[],f32> -> !torch.float
  // CHECK:           %[[VAL_10:.*]] = torch.constant.none
  // CHECK:           %[[VAL_11:.*]] = torch.constant.int 0
  // CHECK:           %[[VAL_12:.*]] = torch.constant.int 1
  // CHECK:           %[[VAL_13:.*]] = torch.constant.int 2
  // CHECK:           %[[VAL_14:.*]] = torch.constant.int 3
  // CHECK:           %[[VAL_15:.*]] = torch.constant.int 6
  // CHECK:           %[[VAL_16:.*]] = torch.aten.floor_divide.Scalar %[[DFT_LENGTH_ARG]], %[[VAL_13]] : !torch.vtensor<[],si64>, !torch.int -> !torch.vtensor<[],si64>
  // CHECK:           %[[VAL_17:.*]] = torch.aten.add.Scalar %[[VAL_16]], %[[VAL_12]], %[[VAL_12]] : !torch.vtensor<[],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK:           %[[NUM_SPECTROGRAM_BINS_ITEM:.*]] = torch.aten.item %[[VAL_17]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK:           %[[VAL_19:.*]] = torch.constant.float 2.595000e+03
  // CHECK:           %[[VAL_20:.*]] = torch.constant.float 7.000000e+02
  // CHECK:           %[[VAL_21:.*]] = torch.constant.float 1.000000e+01
  // CHECK:           %[[VAL_22:.*]] = torch.constant.float 1.000000e+00
  // CHECK:           %[[CONST_LN_TO_LOG10:.*]] = torch.constant.float 0.43429448190325182
  // CHECK:           %[[VAL_24:.*]] = torch.aten.div.float %[[LOWER_EDGE_HZ_ITEM]], %[[VAL_20]] : !torch.float, !torch.float -> !torch.float
  // CHECK:           %[[VAL_25:.*]] = torch.prim.NumToTensor.Scalar %[[VAL_24]] : !torch.float -> !torch.vtensor<[],f32>
  // CHECK:           %[[VAL_26:.*]] = torch.aten.add.Scalar %[[VAL_25]], %[[VAL_12]], %[[VAL_12]] : !torch.vtensor<[],f32>, !torch.int, !torch.int -> !torch.vtensor<[],f32>
  // CHECK:           %[[VAL_27:.*]] = torch.aten.log %[[VAL_26]] : !torch.vtensor<[],f32> -> !torch.vtensor<[],f32>
  // CHECK:           %[[VAL_28:.*]] = torch.aten.mul.Scalar %[[VAL_27]], %[[CONST_LN_TO_LOG10]] : !torch.vtensor<[],f32>, !torch.float -> !torch.vtensor<[],f32>
  // CHECK:           %[[LOW_FREQ_MEL:.*]] = torch.aten.mul.Scalar %[[VAL_28]], %[[VAL_19]] : !torch.vtensor<[],f32>, !torch.float -> !torch.vtensor<[],f32>
  // CHECK:           %[[VAL_30:.*]] = torch.aten.div.float %[[UPPER_EDGE_HZ_ITEM]], %[[VAL_20]] : !torch.float, !torch.float -> !torch.float
  // CHECK:           %[[VAL_31:.*]] = torch.prim.NumToTensor.Scalar %[[VAL_30]] : !torch.float -> !torch.vtensor<[],f32>
  // CHECK:           %[[VAL_32:.*]] = torch.aten.add.Scalar %[[VAL_31]], %[[VAL_12]], %[[VAL_12]] : !torch.vtensor<[],f32>, !torch.int, !torch.int -> !torch.vtensor<[],f32>
  // CHECK:           %[[VAL_33:.*]] = torch.aten.log %[[VAL_32]] : !torch.vtensor<[],f32> -> !torch.vtensor<[],f32>
  // CHECK:           %[[VAL_34:.*]] = torch.aten.mul.Scalar %[[VAL_33]], %[[CONST_LN_TO_LOG10]] : !torch.vtensor<[],f32>, !torch.float -> !torch.vtensor<[],f32>
  // CHECK:           %[[HIGH_FREQ_MEL:.*]] = torch.aten.mul.Scalar %[[VAL_34]], %[[VAL_19]] : !torch.vtensor<[],f32>, !torch.float -> !torch.vtensor<[],f32>
  // CHECK:           %[[VAL_36:.*]] = torch.aten.sub.Tensor %[[HIGH_FREQ_MEL]], %[[LOW_FREQ_MEL]], %[[VAL_12]] : !torch.vtensor<[],f32>, !torch.vtensor<[],f32>, !torch.int -> !torch.vtensor<[],f32>
  // CHECK:           %[[VAL_37:.*]] = torch.aten.add.int %[[NUM_MEL_BINS_ITEM]], %[[VAL_13]] : !torch.int, !torch.int -> !torch.int
  // CHECK:           %[[MEL_STEP:.*]] = torch.aten.div.Scalar %[[VAL_36]], %[[VAL_37]] : !torch.vtensor<[],f32>, !torch.int -> !torch.vtensor<[],f32>
  // CHECK:           %[[LOW_BINS_INIT:.*]] = torch.aten.arange %[[NUM_MEL_BINS_ITEM]], %[[VAL_14]], %[[VAL_10]], %[[VAL_10]], %[[VAL_10]] : !torch.int, !torch.int, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[8],si32>
  // CHECK:           %[[CENTER_BINS_INIT:.*]] = torch.aten.arange %[[NUM_MEL_BINS_ITEM]], %[[VAL_14]], %[[VAL_10]], %[[VAL_10]], %[[VAL_10]] : !torch.int, !torch.int, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[8],si32>
  // CHECK:           %[[HIGH_BINS_INIT:.*]] = torch.aten.arange %[[NUM_MEL_BINS_ITEM]], %[[VAL_14]], %[[VAL_10]], %[[VAL_10]], %[[VAL_10]] : !torch.int, !torch.int, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[8],si32>
  // CHECK:           %[[VAL_42:.*]] = torch.aten.add.Scalar %[[DFT_LENGTH_ARG]], %[[VAL_12]], %[[VAL_12]] : !torch.vtensor<[],si64>, !torch.int, !torch.int -> !torch.vtensor<[],si64>
  // CHECK:           %[[VAL_43:.*]] = torch.aten.item %[[VAL_42]] : !torch.vtensor<[],si64> -> !torch.int
  // CHECK:           %[[VAL_44:.*]] = torch.constant.bool false
  // CHECK:           %[[VAL_45:.*]] = torch.aten.mul.Tensor %[[LOW_BINS_INIT]], %[[MEL_STEP]] : !torch.vtensor<[8],si32>, !torch.vtensor<[],f32> -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_46:.*]] = torch.aten.add.Tensor %[[VAL_45]], %[[LOW_FREQ_MEL]], %[[VAL_12]] : !torch.vtensor<[8],f32>, !torch.vtensor<[],f32>, !torch.int -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_47:.*]] = torch.aten.div.Scalar %[[VAL_46]], %[[VAL_19]] : !torch.vtensor<[8],f32>, !torch.float -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_48:.*]] = torch.aten.clone %[[VAL_46]], %[[VAL_10]] : !torch.vtensor<[8],f32>, !torch.none -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_49:.*]] = torch.aten.fill.Scalar %[[VAL_48]], %[[VAL_21]] : !torch.vtensor<[8],f32>, !torch.float -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_50:.*]] = torch.aten.pow.Tensor_Tensor %[[VAL_49]], %[[VAL_47]] : !torch.vtensor<[8],f32>, !torch.vtensor<[8],f32> -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_51:.*]] = torch.aten.sub.Scalar %[[VAL_50]], %[[VAL_12]], %[[VAL_12]] : !torch.vtensor<[8],f32>, !torch.int, !torch.int -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_52:.*]] = torch.aten.mul.Scalar %[[VAL_51]], %[[VAL_20]] : !torch.vtensor<[8],f32>, !torch.float -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_53:.*]] = torch.aten.mul.Scalar %[[VAL_52]], %[[VAL_43]] : !torch.vtensor<[8],f32>, !torch.int -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_54:.*]] = torch.aten.div.Scalar %[[VAL_53]], %[[SAMPLE_RATE_ITEM]] : !torch.vtensor<[8],f32>, !torch.int -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_55:.*]] = torch.aten.to.dtype %[[VAL_54]], %[[VAL_14]], %[[VAL_44]], %[[VAL_44]], %[[VAL_10]] : !torch.vtensor<[8],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[8],si32>
  // CHECK:           %[[LOW_BINS:.*]] = torch.aten.unsqueeze %[[VAL_55]], %[[VAL_11]] : !torch.vtensor<[8],si32>, !torch.int -> !torch.vtensor<[1,8],si32>
  // CHECK:           %[[VAL_57:.*]] = torch.aten.add.Scalar %[[CENTER_BINS_INIT]], %[[VAL_12]], %[[VAL_12]] : !torch.vtensor<[8],si32>, !torch.int, !torch.int -> !torch.vtensor<[8],si32>
  // CHECK:           %[[VAL_58:.*]] = torch.aten.mul.Tensor %[[VAL_57]], %[[MEL_STEP]] : !torch.vtensor<[8],si32>, !torch.vtensor<[],f32> -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_59:.*]] = torch.aten.add.Tensor %[[VAL_58]], %[[LOW_FREQ_MEL]], %[[VAL_12]] : !torch.vtensor<[8],f32>, !torch.vtensor<[],f32>, !torch.int -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_60:.*]] = torch.aten.div.Scalar %[[VAL_59]], %[[VAL_19]] : !torch.vtensor<[8],f32>, !torch.float -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_61:.*]] = torch.aten.clone %[[VAL_59]], %[[VAL_10]] : !torch.vtensor<[8],f32>, !torch.none -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_62:.*]] = torch.aten.fill.Scalar %[[VAL_61]], %[[VAL_21]] : !torch.vtensor<[8],f32>, !torch.float -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_63:.*]] = torch.aten.pow.Tensor_Tensor %[[VAL_62]], %[[VAL_60]] : !torch.vtensor<[8],f32>, !torch.vtensor<[8],f32> -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_64:.*]] = torch.aten.sub.Scalar %[[VAL_63]], %[[VAL_12]], %[[VAL_12]] : !torch.vtensor<[8],f32>, !torch.int, !torch.int -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_65:.*]] = torch.aten.mul.Scalar %[[VAL_64]], %[[VAL_20]] : !torch.vtensor<[8],f32>, !torch.float -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_66:.*]] = torch.aten.mul.Scalar %[[VAL_65]], %[[VAL_43]] : !torch.vtensor<[8],f32>, !torch.int -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_67:.*]] = torch.aten.div.Scalar %[[VAL_66]], %[[SAMPLE_RATE_ITEM]] : !torch.vtensor<[8],f32>, !torch.int -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_68:.*]] = torch.aten.to.dtype %[[VAL_67]], %[[VAL_14]], %[[VAL_44]], %[[VAL_44]], %[[VAL_10]] : !torch.vtensor<[8],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[8],si32>
  // CHECK:           %[[CENTER_BINS:.*]] = torch.aten.unsqueeze %[[VAL_68]], %[[VAL_11]] : !torch.vtensor<[8],si32>, !torch.int -> !torch.vtensor<[1,8],si32>
  // CHECK:           %[[VAL_70:.*]] = torch.aten.add.Scalar %[[HIGH_BINS_INIT]], %[[VAL_13]], %[[VAL_12]] : !torch.vtensor<[8],si32>, !torch.int, !torch.int -> !torch.vtensor<[8],si32>
  // CHECK:           %[[VAL_71:.*]] = torch.aten.mul.Tensor %[[VAL_70]], %[[MEL_STEP]] : !torch.vtensor<[8],si32>, !torch.vtensor<[],f32> -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_72:.*]] = torch.aten.add.Tensor %[[VAL_71]], %[[LOW_FREQ_MEL]], %[[VAL_12]] : !torch.vtensor<[8],f32>, !torch.vtensor<[],f32>, !torch.int -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_73:.*]] = torch.aten.div.Scalar %[[VAL_72]], %[[VAL_19]] : !torch.vtensor<[8],f32>, !torch.float -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_74:.*]] = torch.aten.clone %[[VAL_72]], %[[VAL_10]] : !torch.vtensor<[8],f32>, !torch.none -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_75:.*]] = torch.aten.fill.Scalar %[[VAL_74]], %[[VAL_21]] : !torch.vtensor<[8],f32>, !torch.float -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_76:.*]] = torch.aten.pow.Tensor_Tensor %[[VAL_75]], %[[VAL_73]] : !torch.vtensor<[8],f32>, !torch.vtensor<[8],f32> -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_77:.*]] = torch.aten.sub.Scalar %[[VAL_76]], %[[VAL_12]], %[[VAL_12]] : !torch.vtensor<[8],f32>, !torch.int, !torch.int -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_78:.*]] = torch.aten.mul.Scalar %[[VAL_77]], %[[VAL_20]] : !torch.vtensor<[8],f32>, !torch.float -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_79:.*]] = torch.aten.mul.Scalar %[[VAL_78]], %[[VAL_43]] : !torch.vtensor<[8],f32>, !torch.int -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_80:.*]] = torch.aten.div.Scalar %[[VAL_79]], %[[SAMPLE_RATE_ITEM]] : !torch.vtensor<[8],f32>, !torch.int -> !torch.vtensor<[8],f32>
  // CHECK:           %[[VAL_81:.*]] = torch.aten.to.dtype %[[VAL_80]], %[[VAL_14]], %[[VAL_44]], %[[VAL_44]], %[[VAL_10]] : !torch.vtensor<[8],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[8],si32>
  // CHECK:           %[[HIGH_BINS:.*]] = torch.aten.unsqueeze %[[VAL_81]], %[[VAL_11]] : !torch.vtensor<[8],si32>, !torch.int -> !torch.vtensor<[1,8],si32>
  // CHECK:           %[[IOTA_INIT:.*]] = torch.aten.arange %[[NUM_SPECTROGRAM_BINS_ITEM]], %[[VAL_14]], %[[VAL_10]], %[[VAL_10]], %[[VAL_10]] : !torch.int, !torch.int, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[9],si32>
  // CHECK:           %[[IOTA:.*]] = torch.aten.unsqueeze %[[IOTA_INIT]], %[[VAL_12]] : !torch.vtensor<[9],si32>, !torch.int -> !torch.vtensor<[9,1],si32>
  // CHECK:           %[[LOW_TO_CENTER:.*]] = torch.aten.sub.Tensor %[[CENTER_BINS]], %[[LOW_BINS]], %[[VAL_12]] : !torch.vtensor<[1,8],si32>, !torch.vtensor<[1,8],si32>, !torch.int -> !torch.vtensor<[1,8],si32>
  // CHECK:           %[[CENTER_TO_HIGH:.*]] = torch.aten.sub.Tensor %[[HIGH_BINS]], %[[CENTER_BINS]], %[[VAL_12]] : !torch.vtensor<[1,8],si32>, !torch.vtensor<[1,8],si32>, !torch.int -> !torch.vtensor<[1,8],si32>
  // CHECK:           %[[VAL_87:.*]] = torch.prim.ListConstruct  : () -> !torch.list<int>
  // CHECK:           %[[VAL_88:.*]] = torch.constant.none
  // CHECK:           %[[VAL_89:.*]] = torch.constant.int 6
  // CHECK:           %[[VAL_90:.*]] = torch.aten.full %[[VAL_87]], %[[VAL_12]], %[[VAL_89]], %[[VAL_88]], %[[VAL_88]], %[[VAL_88]] : !torch.list<int>, !torch.int, !torch.int, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[],f32>
  // CHECK:           %[[VAL_91:.*]] = torch.aten.maximum %[[VAL_90]], %[[LOW_TO_CENTER]] : !torch.vtensor<[],f32>, !torch.vtensor<[1,8],si32> -> !torch.vtensor<[1,8],si32>
  // CHECK:           %[[UP_SCALE:.*]] = torch.aten.to.dtype %[[VAL_91]], %[[VAL_15]], %[[VAL_44]], %[[VAL_44]], %[[VAL_10]] : !torch.vtensor<[1,8],si32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,8],f32>
  // CHECK:           %[[VAL_93:.*]] = torch.aten.maximum %[[VAL_90]], %[[CENTER_TO_HIGH]] : !torch.vtensor<[],f32>, !torch.vtensor<[1,8],si32> -> !torch.vtensor<[1,8],si32>
  // CHECK:           %[[DOWN_SCALE:.*]] = torch.aten.to.dtype %[[VAL_93]], %[[VAL_15]], %[[VAL_44]], %[[VAL_44]], %[[VAL_10]] : !torch.vtensor<[1,8],si32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,8],f32>
  // CHECK:           %[[VAL_95:.*]] = torch.aten.sub.Tensor %[[IOTA]], %[[LOW_BINS]], %[[VAL_12]] : !torch.vtensor<[9,1],si32>, !torch.vtensor<[1,8],si32>, !torch.int -> !torch.vtensor<[9,8],si32>
  // CHECK:           %[[VAL_96:.*]] = torch.aten.to.dtype %[[VAL_95]], %[[VAL_15]], %[[VAL_44]], %[[VAL_44]], %[[VAL_10]] : !torch.vtensor<[9,8],si32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[9,8],f32>
  // CHECK:           %[[RAMP_UP:.*]] = torch.aten.div.Tensor %[[VAL_96]], %[[UP_SCALE]] : !torch.vtensor<[9,8],f32>, !torch.vtensor<[1,8],f32> -> !torch.vtensor<[9,8],f32>
  // CHECK:           %[[VAL_98:.*]] = torch.aten.sub.Tensor %[[HIGH_BINS]], %[[IOTA]], %[[VAL_12]] : !torch.vtensor<[1,8],si32>, !torch.vtensor<[9,1],si32>, !torch.int -> !torch.vtensor<[9,8],si32>
  // CHECK:           %[[VAL_99:.*]] = torch.aten.to.dtype %[[VAL_98]], %[[VAL_15]], %[[VAL_44]], %[[VAL_44]], %[[VAL_10]] : !torch.vtensor<[9,8],si32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[9,8],f32>
  // CHECK:           %[[RAMP_DOWN:.*]] = torch.aten.div.Tensor %[[VAL_99]], %[[DOWN_SCALE]] : !torch.vtensor<[9,8],f32>, !torch.vtensor<[1,8],f32> -> !torch.vtensor<[9,8],f32>
  // CHECK:           %[[VAL_101:.*]] = torch.aten.ge.Tensor %[[IOTA]], %[[CENTER_BINS]] : !torch.vtensor<[9,1],si32>, !torch.vtensor<[1,8],si32> -> !torch.vtensor<[9,8],i1>
  // CHECK:           %[[VAL_102:.*]] = torch.aten.eq.Tensor %[[IOTA]], %[[CENTER_BINS]] : !torch.vtensor<[9,1],si32>, !torch.vtensor<[1,8],si32> -> !torch.vtensor<[9,8],i1>
  // CHECK:           %[[VAL_103:.*]] = torch.aten.lt.Tensor %[[IOTA]], %[[LOW_BINS]] : !torch.vtensor<[9,1],si32>, !torch.vtensor<[1,8],si32> -> !torch.vtensor<[9,8],i1>
  // CHECK:           %[[VAL_104:.*]] = torch.aten.gt.Tensor %[[IOTA]], %[[HIGH_BINS]] : !torch.vtensor<[9,1],si32>, !torch.vtensor<[1,8],si32> -> !torch.vtensor<[9,8],i1>
  // CHECK:           %[[RAMP_INIT:.*]] = torch.aten.where.self %[[VAL_101]], %[[RAMP_DOWN]], %[[RAMP_UP]] : !torch.vtensor<[9,8],i1>, !torch.vtensor<[9,8],f32>, !torch.vtensor<[9,8],f32> -> !torch.vtensor<[9,8],f32>
  // CHECK:           %[[VAL_106:.*]] = torch.aten.where.ScalarSelf %[[VAL_103]], %[[VAL_11]], %[[RAMP_INIT]] : !torch.vtensor<[9,8],i1>, !torch.int, !torch.vtensor<[9,8],f32> -> !torch.vtensor<[9,8],f32>
  // CHECK:           %[[VAL_107:.*]] = torch.aten.where.ScalarSelf %[[VAL_104]], %[[VAL_11]], %[[VAL_106]] : !torch.vtensor<[9,8],i1>, !torch.int, !torch.vtensor<[9,8],f32> -> !torch.vtensor<[9,8],f32>
  // CHECK:           %[[VAL_108:.*]] = torch.aten.eq.Scalar %[[CENTER_TO_HIGH]], %[[VAL_11]] : !torch.vtensor<[1,8],si32>, !torch.int -> !torch.vtensor<[1,8],i1>
  // CHECK:           %[[CORNER_CASES:.*]] = torch.aten.logical_and %[[VAL_102]], %[[VAL_108]] : !torch.vtensor<[9,8],i1>, !torch.vtensor<[1,8],i1> -> !torch.vtensor<[9,8],i1>
  // CHECK:           %[[RAMP:.*]] = torch.aten.where.ScalarSelf %[[CORNER_CASES]], %[[VAL_22]], %[[VAL_107]] : !torch.vtensor<[9,8],i1>, !torch.float, !torch.vtensor<[9,8],f32> -> !torch.vtensor<[9,8],f32>
  // CHECK:           %[[VAL_111:.*]] = torch.constant.int 6
  // CHECK:           %[[OUTPUT:.*]] = torch.aten.to.dtype %[[RAMP]], %[[VAL_111]], %[[VAL_44]], %[[VAL_44]], %[[VAL_10]] : !torch.vtensor<[9,8],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[9,8],f32>
  // CHECK:           return %[[OUTPUT]] : !torch.vtensor<[9,8],f32>
  %none = torch.constant.none
  %0 = torch.operator "onnx.MelWeightMatrix"(%arg0, %arg1, %arg2, %arg3, %arg4) : (!torch.vtensor<[],si64>, !torch.vtensor<[],si64>, !torch.vtensor<[],si64>, !torch.vtensor<[],f32>, !torch.vtensor<[],f32>) -> !torch.vtensor<[9,8],f32>
  return %0 : !torch.vtensor<[9,8],f32>
}

// -----

// A first prompt over an empty past cache attends to the new keys and values,
// which are also the present caches.
// CHECK-LABEL: func.func @test_group_query_attention
// CHECK:      %[[NONE:.+]] = torch.constant.none
// CHECK:      %[[FALSE:.+]] = torch.constant.bool false
// CHECK:      %[[Q_HEADS:.+]] = torch.aten.unflatten.int %arg0, {{.*}} -> !torch.vtensor<[1,1,2,8],f32>
// CHECK:      %[[Q:.+]] = torch.aten.transpose.int %[[Q_HEADS]], {{.*}} -> !torch.vtensor<[1,2,1,8],f32>
// CHECK:      %[[K_HEADS:.+]] = torch.aten.unflatten.int %arg1,
// CHECK:      %[[K:.+]] = torch.aten.transpose.int %[[K_HEADS]],
// CHECK:      %[[V_HEADS:.+]] = torch.aten.unflatten.int %arg2,
// CHECK:      %[[V:.+]] = torch.aten.transpose.int %[[V_HEADS]],
// CHECK-NOT:  torch.aten.scatter.src
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor
// CHECK:      %[[DROPOUT:.+]] = torch.constant.float 0.000000e+00
// CHECK:      %[[ATTENTION:.+]] = torch.aten.scaled_dot_product_attention %[[Q]], %[[K]], %[[V]], %[[VALID]], %[[DROPOUT]], %[[FALSE]], %[[NONE]], %{{.+}} :
// CHECK-DAG:  %[[DIM1:.+]] = torch.constant.int 1{{$}}
// CHECK-DAG:  %[[DIM2:.+]] = torch.constant.int 2{{$}}
// CHECK:      %[[OUT_HEADS:.+]] = torch.aten.transpose.int %[[ATTENTION]], %[[DIM1]], %[[DIM2]] : {{.*}} -> !torch.vtensor<[1,1,2,8],f32>
// CHECK-DAG:  %[[FLAT_START:.+]] = torch.constant.int 2{{$}}
// CHECK-DAG:  %[[FLAT_END:.+]] = torch.constant.int 3{{$}}
// CHECK:      %[[OUTPUT:.+]] = torch.aten.flatten.using_ints %[[OUT_HEADS]], %[[FLAT_START]], %[[FLAT_END]] : {{.*}} -> !torch.vtensor<[1,1,16],f32>
// CHECK:      return %[[OUTPUT]], %[[K]], %[[V]] :
func.func @test_group_query_attention(%arg0: !torch.vtensor<[1,1,16],f32>, %arg1: !torch.vtensor<[1,1,16],f32>, %arg2: !torch.vtensor<[1,1,16],f32>) -> (!torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<> : tensor<1x2x0x8xf32>} : () -> !torch.vtensor<[1,2,0,8],f32>
  %1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<> : tensor<1x2x0x8xf32>} : () -> !torch.vtensor<[1,2,0,8],f32>
  %2 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %3 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %4:3 = torch.operator "onnx.GroupQueryAttention"(%arg0, %arg1, %arg2, %0, %1, %2, %3) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 2 : si64} : (!torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %4#0, %4#1, %4#2 : !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// scaled_dot_product_attention keeps the f16 query dtype and leaves the
// accumulation type to the attention lowering.
// CHECK-LABEL: func.func @test_group_query_attention_f16
// CHECK-NOT:   f32
// CHECK:       torch.aten.scaled_dot_product_attention {{.*}} : !torch.vtensor<[1,2,1,8],f16>, !torch.vtensor<[1,2,1,8],f16>, !torch.vtensor<[1,2,1,8],f16>, {{.*}} -> !torch.vtensor<[1,2,1,8],f16>
// CHECK-NOT:   f32
// CHECK:       return
func.func @test_group_query_attention_f16(%arg0: !torch.vtensor<[1,1,16],f16>, %arg1: !torch.vtensor<[1,1,16],f16>, %arg2: !torch.vtensor<[1,1,16],f16>) -> (!torch.vtensor<[1,1,16],f16>, !torch.vtensor<[1,2,1,8],f16>, !torch.vtensor<[1,2,1,8],f16>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<> : tensor<1x2x0x8xf16>} : () -> !torch.vtensor<[1,2,0,8],f16>
  %1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<> : tensor<1x2x0x8xf16>} : () -> !torch.vtensor<[1,2,0,8],f16>
  %2 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %3 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %4:3 = torch.operator "onnx.GroupQueryAttention"(%arg0, %arg1, %arg2, %0, %1, %2, %3) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 2 : si64} : (!torch.vtensor<[1,1,16],f16>, !torch.vtensor<[1,1,16],f16>, !torch.vtensor<[1,1,16],f16>, !torch.vtensor<[1,2,0,8],f16>, !torch.vtensor<[1,2,0,8],f16>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,16],f16>, !torch.vtensor<[1,2,1,8],f16>, !torch.vtensor<[1,2,1,8],f16>)
  return %4#0, %4#1, %4#2 : !torch.vtensor<[1,1,16],f16>, !torch.vtensor<[1,2,1,8],f16>, !torch.vtensor<[1,2,1,8],f16>
}

// -----

// CHECK-LABEL: func.func @test_group_query_attention_dynamic_seq
// CHECK:      %[[TOTAL_SEQ_LEN_1D:.+]] = torch.vtensor.literal(dense<1> : tensor<1xsi32>)
// CHECK:      %[[SEQ_LEN:.+]] = torch.aten.size.int %arg0, %{{.+}} : !torch.vtensor<[1,?,16],f32>
// CHECK:      %[[TOTAL_SEQ_LEN:.+]] = torch.aten.select.int %[[TOTAL_SEQ_LEN_1D]], {{.*}} -> !torch.vtensor<[],si32>
// CHECK:      %[[TOTAL:.+]] = torch.aten.add.Scalar
// CHECK:      torch.aten.eq.Scalar %[[TOTAL_SEQ_LEN]], %[[SEQ_LEN]] :
// CHECK:      torch.aten.sub.Scalar %[[TOTAL]], %[[SEQ_LEN]], %{{.+}} :
// CHECK:      %[[QUERY_ROWS:.+]] = torch.aten.arange %[[SEQ_LEN]],
// CHECK:      torch.aten.view %[[QUERY_ROWS]], {{.*}} -> !torch.vtensor<[1,1,?,1],si64>
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[1,1,?,?],i1>
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %{{.+}}, %{{.+}}, %[[VALID]], {{.*}} -> !torch.vtensor<[1,2,?,8],f32>
func.func @test_group_query_attention_dynamic_seq(%arg0: !torch.vtensor<[1,?,16],f32>, %arg1: !torch.vtensor<[1,?,16],f32>, %arg2: !torch.vtensor<[1,?,16],f32>) -> (!torch.vtensor<[1,?,16],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,?,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<> : tensor<1x2x0x8xf32>} : () -> !torch.vtensor<[1,2,0,8],f32>
  %1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<> : tensor<1x2x0x8xf32>} : () -> !torch.vtensor<[1,2,0,8],f32>
  %2 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %3 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %4:3 = torch.operator "onnx.GroupQueryAttention"(%arg0, %arg1, %arg2, %0, %1, %2, %3) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 2 : si64} : (!torch.vtensor<[1,?,16],f32>, !torch.vtensor<[1,?,16],f32>, !torch.vtensor<[1,?,16],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,?,16],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,?,8],f32>)
  return %4#0, %4#1, %4#2 : !torch.vtensor<[1,?,16],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,?,8],f32>
}

// -----

// With dynamic batch, sequence and present sizes, each batch entry writes its
// key rows from its past length on, and attention reads the first
// total_sequence_length rows of the present cache.
// CHECK-LABEL: func.func @test_group_query_attention_dynamic_batch_seq
// CHECK:      %[[FALSE:.+]] = torch.constant.bool false
// CHECK-NEXT: %[[ZERO:.+]] = torch.constant.int 0{{$}}
// CHECK-NEXT: %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK-NEXT: %[[BATCH_DIM:.+]] = torch.constant.int 0{{$}}
// CHECK-NEXT: %[[BATCH:.+]] = torch.aten.size.int %arg0, %[[BATCH_DIM]] :
// CHECK:      %[[TOTAL_SEQ_LEN:.+]] = torch.aten.select.int %arg6, %[[ZERO]], %[[ZERO]] :
// CHECK:      %[[Q:.+]] = torch.aten.transpose.int {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
// CHECK:      %[[PAST_TOKENS:.+]] = torch.aten.where.ScalarSelf
// CHECK:      %[[KEY_LEN:.+]] = torch.aten.size.int %arg1,
// CHECK:      %[[TOTAL_LEN:.+]] = torch.aten.item %[[TOTAL_SEQ_LEN]] :
// CHECK:      %[[BATCH_RANGE:.+]] = torch.aten.arange %[[BATCH]],
// CHECK:      %[[BATCH_INDEX:.+]] = torch.aten.view %[[BATCH_RANGE]], {{.*}} -> !torch.vtensor<[?,1,1],si64>
// CHECK:      %[[HEAD_INDEX:.+]] = torch.aten.view {{.*}} -> !torch.vtensor<[1,2,1],si64>
// CHECK:      %[[KEY_RANGE:.+]] = torch.aten.arange %[[KEY_LEN]],
// CHECK:      %[[NEW_ROWS:.+]] = torch.aten.view %[[KEY_RANGE]], {{.*}} -> !torch.vtensor<[1,1,?],si64>
// CHECK:      %[[WRITE_START:.+]] = torch.aten.view %[[PAST_TOKENS]], {{.*}} -> !torch.vtensor<[?,1,1],si64>
// CHECK:      %[[WRITE_ROWS:.+]] = torch.aten.add.Tensor %[[WRITE_START]], %[[NEW_ROWS]], %[[ONE]] : {{.*}} -> !torch.vtensor<[?,1,?],si64>
// CHECK:      %[[INDICES:.+]] = torch.prim.ListConstruct %[[BATCH_INDEX]], %[[HEAD_INDEX]], %[[WRITE_ROWS]] :
// CHECK:      %[[K_PADDED:.+]] = torch.aten.constant_pad_nd %arg3, {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
// CHECK:      %[[K_CACHE:.+]] = torch.aten.index_put.hacked_twin %[[K_PADDED]], %[[INDICES]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
// CHECK:      %[[V_PADDED:.+]] = torch.aten.constant_pad_nd %arg4, {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
// CHECK:      %[[V_CACHE:.+]] = torch.aten.index_put.hacked_twin %[[V_PADDED]], %[[INDICES]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
// CHECK:      %[[KEYS:.+]] = torch.aten.slice.Tensor %[[K_CACHE]], %{{.+}}, %[[ZERO]], %[[TOTAL_LEN]], %{{.+}} : {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
// CHECK:      %[[VALUES:.+]] = torch.aten.slice.Tensor %[[V_CACHE]], %{{.+}}, %[[ZERO]], %[[TOTAL_LEN]], %{{.+}} : {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
// CHECK:      %[[ROWS:.+]] = torch.aten.arange %[[TOTAL_LEN]],
// CHECK:      %[[IS_TOKEN_ROW:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[?,1,?,1],i1>
// CHECK-NEXT: %[[NO_TOKEN:.+]] = torch.constant.float 0.000000e+00
// CHECK-NEXT: %[[K_ATTENDED:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[KEYS]], %[[NO_TOKEN]] :
// CHECK-NEXT: %[[V_ATTENDED:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[VALUES]], %[[NO_TOKEN]] :
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[?,1,?,?],i1>
// CHECK:      torch.aten.scaled_dot_product_attention %[[Q]], %[[K_ATTENDED]], %[[V_ATTENDED]], %[[VALID]], {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
// CHECK:      return %{{.+}}, %[[K_CACHE]], %[[V_CACHE]] :
func.func @test_group_query_attention_dynamic_batch_seq(%arg0: !torch.vtensor<[?,?,16],f32>, %arg1: !torch.vtensor<[?,?,16],f32>, %arg2: !torch.vtensor<[?,?,16],f32>, %past_key: !torch.vtensor<[?,2,0,8],f32>, %past_value: !torch.vtensor<[?,2,0,8],f32>, %seqlens_k: !torch.vtensor<[?],si32>, %total_seq_length: !torch.vtensor<[?],si32>) -> (!torch.vtensor<[?,?,16],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?,2,?,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %4:3 = torch.operator "onnx.GroupQueryAttention"(%arg0, %arg1, %arg2, %past_key, %past_value, %seqlens_k, %total_seq_length) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 2 : si64} : (!torch.vtensor<[?,?,16],f32>, !torch.vtensor<[?,?,16],f32>, !torch.vtensor<[?,?,16],f32>, !torch.vtensor<[?,2,0,8],f32>, !torch.vtensor<[?,2,0,8],f32>, !torch.vtensor<[?],si32>, !torch.vtensor<[?],si32>) -> (!torch.vtensor<[?,?,16],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?,2,?,8],f32>)
  return %4#0, %4#1, %4#2 : !torch.vtensor<[?,?,16],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?,2,?,8],f32>
}

// -----

// Without a static present length, the present cache holds
// max(total_sequence_length, past length) rows, of which attention reads the
// first total_sequence_length. A key of dynamic length may be empty at
// runtime: it then writes no row, and the past cache keeps all its tokens.
// CHECK-LABEL: func.func @test_group_query_attention_dynamic
// CHECK:      %[[FALSE:.+]] = torch.constant.bool false
// CHECK-NEXT: %[[ZERO:.+]] = torch.constant.int 0{{$}}
// CHECK-NEXT: %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK:      %[[TOTAL_SEQ_LEN:.+]] = torch.aten.select.int %arg6, %[[ZERO]], %[[ZERO]] :
// CHECK:      %[[PAST_TOKENS:.+]] = torch.aten.where.ScalarSelf
// CHECK:      %[[PAST_DIM:.+]] = torch.constant.int 2{{$}}
// CHECK-NEXT: %[[PAST_LEN:.+]] = torch.aten.size.int %arg3, %[[PAST_DIM]] :
// CHECK-NEXT: %[[KEY_DIM:.+]] = torch.constant.int 1{{$}}
// CHECK-NEXT: %[[KEY_LEN:.+]] = torch.aten.size.int %arg1, %[[KEY_DIM]] :
// CHECK-NEXT: %[[TOTAL_LEN:.+]] = torch.aten.item %[[TOTAL_SEQ_LEN]] :
// CHECK-NEXT: %[[PRESENT_LEN:.+]] = torch.prim.max.int %[[TOTAL_LEN]], %[[PAST_LEN]] :
// CHECK-NEXT: %[[PAD_ROWS:.+]] = torch.aten.sub.int %[[PRESENT_LEN]], %[[PAST_LEN]] :
// CHECK:      %[[KEY_RANGE:.+]] = torch.aten.arange %[[KEY_LEN]],
// CHECK:      %[[NEW_ROWS:.+]] = torch.aten.view %[[KEY_RANGE]], {{.*}} -> !torch.vtensor<[1,1,?],si64>
// CHECK:      %[[WRITE_START:.+]] = torch.aten.view %[[PAST_TOKENS]], {{.*}} -> !torch.vtensor<[?,1,1],si64>
// CHECK:      %[[WRITE_ROWS:.+]] = torch.aten.add.Tensor %[[WRITE_START]], %[[NEW_ROWS]], %[[ONE]] :
// CHECK:      %[[INDICES:.+]] = torch.prim.ListConstruct %{{.+}}, %{{.+}}, %[[WRITE_ROWS]] :
// CHECK-NEXT: %[[FILL:.+]] = torch.constant.float 0.000000e+00
// CHECK-NEXT: %[[PAD:.+]] = torch.prim.ListConstruct %[[ZERO]], %[[ZERO]], %[[ZERO]], %[[PAD_ROWS]] :
// CHECK-NEXT: %[[K_PADDED:.+]] = torch.aten.constant_pad_nd %arg3, %[[PAD]], %[[FILL]] : {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
// CHECK-NEXT: %[[K_CACHE:.+]] = torch.aten.index_put.hacked_twin %[[K_PADDED]], %[[INDICES]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
// CHECK:      %[[V_CACHE:.+]] = torch.aten.index_put.hacked_twin %{{.+}}, %[[INDICES]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
// CHECK:      %[[KEYS:.+]] = torch.aten.slice.Tensor %[[K_CACHE]], %{{.+}}, %[[ZERO]], %[[TOTAL_LEN]], %{{.+}} : {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
// CHECK:      %[[VALUES:.+]] = torch.aten.slice.Tensor %[[V_CACHE]], %{{.+}}, %[[ZERO]], %[[TOTAL_LEN]], %{{.+}} : {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
// CHECK:      %[[IS_TOKEN_ROW:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[?,1,?,1],i1>
// CHECK-NEXT: %[[NO_TOKEN:.+]] = torch.constant.float 0.000000e+00
// CHECK-NEXT: %[[K_ATTENDED:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[KEYS]], %[[NO_TOKEN]] :
// CHECK-NEXT: %[[V_ATTENDED:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[VALUES]], %[[NO_TOKEN]] :
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %[[K_ATTENDED]], %[[V_ATTENDED]],
// CHECK:      return %{{.+}}, %[[K_CACHE]], %[[V_CACHE]] :
func.func @test_group_query_attention_dynamic(%query: !torch.vtensor<[?,?,32],f32>, %key: !torch.vtensor<[?,?,16],f32>, %value: !torch.vtensor<[?,?,16],f32>, %past_key: !torch.vtensor<[?,2,?,8],f32>, %past_value: !torch.vtensor<[?,2,?,8],f32>, %seqlens_k: !torch.vtensor<[?],si32>, %total_seq_len: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[?,?,32],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?,2,?,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[?,?,32],f32>, !torch.vtensor<[?,?,16],f32>, !torch.vtensor<[?,?,16],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[?,?,32],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?,2,?,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[?,?,32],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?,2,?,8],f32>
}

// -----

// A growing cache is padded by the new row, which is written at the past
// length of the batch entry. Attention reads the whole cache, which holds the
// total_sequence_length rows, as 0 past the tokens of the batch entry. The
// present cache keeps those rows as they are.
// CHECK-LABEL: func.func @test_group_query_attention_kv_cache
// CHECK:      %[[FALSE:.+]] = torch.constant.bool false
// CHECK-NEXT: %[[ZERO:.+]] = torch.constant.int 0{{$}}
// CHECK-NEXT: %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK:      %[[Q:.+]] = torch.aten.transpose.int {{.*}} -> !torch.vtensor<[1,2,1,8],f32>
// CHECK:      %[[K_NEW:.+]] = torch.aten.transpose.int {{.*}} -> !torch.vtensor<[1,2,1,8],f32>
// CHECK:      %[[V_NEW:.+]] = torch.aten.transpose.int {{.*}} -> !torch.vtensor<[1,2,1,8],f32>
// CHECK:      %[[TOTAL:.+]] = torch.aten.add.Scalar {{.*}} -> !torch.vtensor<[1],si64>
// CHECK:      %[[PAST_TOKENS:.+]] = torch.aten.where.ScalarSelf
// CHECK:      %[[PRESENT_LEN:.+]] = torch.constant.int 5{{$}}
// CHECK-NEXT: %[[PAD_ROWS:.+]] = torch.constant.int 1{{$}}
// CHECK:      %[[BATCH_RANGE:.+]] = torch.aten.arange {{.*}} -> !torch.vtensor<[1],si64>
// CHECK:      %[[BATCH_INDEX:.+]] = torch.aten.view %[[BATCH_RANGE]], {{.*}} -> !torch.vtensor<[1,1,1],si64>
// CHECK:      %[[HEAD_RANGE:.+]] = torch.aten.arange {{.*}} -> !torch.vtensor<[2],si64>
// CHECK:      %[[HEAD_INDEX:.+]] = torch.aten.view %[[HEAD_RANGE]], {{.*}} -> !torch.vtensor<[1,2,1],si64>
// CHECK:      %[[NEW_ROW_RANGE:.+]] = torch.aten.view {{.*}} -> !torch.vtensor<[1,1,1],si64>
// CHECK:      %[[WRITE_START:.+]] = torch.aten.view %[[PAST_TOKENS]], {{.*}} -> !torch.vtensor<[1,1,1],si64>
// CHECK:      %[[WRITE_ROWS:.+]] = torch.aten.add.Tensor %[[WRITE_START]], %[[NEW_ROW_RANGE]], %[[ONE]] :
// CHECK:      %[[INDICES:.+]] = torch.prim.ListConstruct %[[BATCH_INDEX]], %[[HEAD_INDEX]], %[[WRITE_ROWS]] :
// CHECK:      %[[FILL:.+]] = torch.constant.float 0.000000e+00
// CHECK-NEXT: %[[PAD:.+]] = torch.prim.ListConstruct %[[ZERO]], %[[ZERO]], %[[ZERO]], %[[PAD_ROWS]] :
// CHECK-NEXT: %[[K_PADDED:.+]] = torch.aten.constant_pad_nd %arg3, %[[PAD]], %[[FILL]] : {{.*}} -> !torch.vtensor<[1,2,5,8],f32>
// CHECK-NEXT: %[[K_CACHE:.+]] = torch.aten.index_put.hacked_twin %[[K_PADDED]], %[[INDICES]], %[[K_NEW]], %[[FALSE]] : {{.*}} -> !torch.vtensor<[1,2,5,8],f32>
// CHECK:      %[[V_PADDED:.+]] = torch.aten.constant_pad_nd %arg4, %{{.+}}, %[[FILL]] : {{.*}} -> !torch.vtensor<[1,2,5,8],f32>
// CHECK-NEXT: %[[V_CACHE:.+]] = torch.aten.index_put.hacked_twin %[[V_PADDED]], %[[INDICES]], %[[V_NEW]], %[[FALSE]] : {{.*}} -> !torch.vtensor<[1,2,5,8],f32>
// CHECK-NOT:  torch.aten.slice.Tensor
// CHECK:      %[[ROWS:.+]] = torch.aten.arange %[[PRESENT_LEN]],
// CHECK:      %[[ROWS_4D:.+]] = torch.aten.view %[[ROWS]], {{.*}} -> !torch.vtensor<[1,1,5,1],si64>
// CHECK:      %[[TOKENS:.+]] = torch.aten.view %[[TOTAL]], {{.*}} -> !torch.vtensor<[1,1,1,1],si64>
// CHECK-NEXT: %[[IS_TOKEN_ROW:.+]] = torch.aten.lt.Tensor %[[ROWS_4D]], %[[TOKENS]] : {{.*}} -> !torch.vtensor<[1,1,5,1],i1>
// CHECK-NEXT: %[[NO_TOKEN:.+]] = torch.constant.float 0.000000e+00
// CHECK-NEXT: %[[KEYS:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[K_CACHE]], %[[NO_TOKEN]] :
// CHECK-NEXT: %[[VALUES:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[V_CACHE]], %[[NO_TOKEN]] :
// CHECK:      %[[COLUMNS:.+]] = torch.aten.view %[[ROWS]], {{.*}} -> !torch.vtensor<[1,1,1,5],si64>
// CHECK:      torch.aten.scaled_dot_product_attention %[[Q]], %[[KEYS]], %[[VALUES]],
// CHECK:      return %{{.+}}, %[[K_CACHE]], %[[V_CACHE]] :
func.func @test_group_query_attention_kv_cache(%query: !torch.vtensor<[1,1,16],f32>, %key: !torch.vtensor<[1,1,16],f32>, %value: !torch.vtensor<[1,1,16],f32>, %past_key: !torch.vtensor<[1,2,4,8],f32>, %past_value: !torch.vtensor<[1,2,4,8],f32>) -> (!torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %seqlens_k = torch.operator "onnx.Constant"() {torch.onnx.value = dense<4> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %total_seq_len = torch.operator "onnx.Constant"() {torch.onnx.value = dense<5> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 2 : si64} : (!torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>
}

// -----

// seqlens_k holds the total length - 1 of each batch entry, so each entry
// writes its new rows at its own past length: the index rows pair each batch
// entry with its own write row. A first prompt (total_sequence_length ==
// sequence length) follows no cached tokens.
// CHECK-LABEL: func.func @test_group_query_attention_variable_seqlens_k
// CHECK:      %[[TOTAL_SEQ_LEN_1D:.+]] = torch.vtensor.literal(dense<5> : tensor<1xsi32>)
// CHECK:      %[[FALSE:.+]] = torch.constant.bool false
// CHECK-NEXT: %[[ZERO:.+]] = torch.constant.int 0{{$}}
// CHECK-NEXT: %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK:      %[[TOTAL_SEQ_LEN:.+]] = torch.aten.select.int %[[TOTAL_SEQ_LEN_1D]], %[[ZERO]], %[[ZERO]] : {{.*}} -> !torch.vtensor<[],si32>
// CHECK:      %[[SEQLENS:.+]] = torch.aten.to.dtype %arg5, {{.*}} -> !torch.vtensor<[2],si64>
// CHECK:      %[[TOTAL:.+]] = torch.aten.add.Scalar %[[SEQLENS]], %[[ONE]], %[[ONE]] :
// CHECK:      %[[IS_FIRST_PROMPT:.+]] = torch.aten.eq.Scalar %[[TOTAL_SEQ_LEN]], %[[SEQ_LEN:[^ ,]+]] :
// CHECK:      %[[PAST:.+]] = torch.aten.sub.Scalar %[[TOTAL]], %[[SEQ_LEN]], %[[ONE]] :
// CHECK:      %[[CLAMPED:.+]] = torch.aten.clamp_min %[[PAST]], %[[ZERO]] :
// CHECK:      %[[PAST_LEN:.+]] = torch.aten.where.ScalarSelf %[[IS_FIRST_PROMPT]], %[[ZERO]], %[[CLAMPED]] : {{.*}} -> !torch.vtensor<[2],si64>
// CHECK:      %[[BATCH_RANGE:.+]] = torch.aten.arange {{.*}} -> !torch.vtensor<[2],si64>
// CHECK:      %[[BATCH_INDEX:.+]] = torch.aten.view %[[BATCH_RANGE]], {{.*}} -> !torch.vtensor<[2,1,1],si64>
// CHECK:      %[[HEAD_INDEX:.+]] = torch.aten.view {{.*}} -> !torch.vtensor<[1,2,1],si64>
// CHECK:      %[[NEW_ROWS:.+]] = torch.aten.view {{.*}} -> !torch.vtensor<[1,1,1],si64>
// CHECK:      %[[WRITE_START:.+]] = torch.aten.view %[[PAST_LEN]], {{.*}} -> !torch.vtensor<[2,1,1],si64>
// CHECK-NEXT: %[[WRITE_ROWS:.+]] = torch.aten.add.Tensor %[[WRITE_START]], %[[NEW_ROWS]], %[[ONE]] : {{.*}} -> !torch.vtensor<[2,1,1],si64>
// CHECK-NEXT: %[[INDICES:.+]] = torch.prim.ListConstruct %[[BATCH_INDEX]], %[[HEAD_INDEX]], %[[WRITE_ROWS]] :
// CHECK:      %[[K_CACHE:.+]] = torch.aten.index_put.hacked_twin %{{.+}}, %[[INDICES]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[2,2,5,8],f32>
// CHECK:      %[[V_CACHE:.+]] = torch.aten.index_put.hacked_twin %{{.+}}, %[[INDICES]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[2,2,5,8],f32>
// CHECK:      %[[IS_TOKEN_ROW:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[2,1,5,1],i1>
// CHECK-NEXT: %[[NO_TOKEN:.+]] = torch.constant.float 0.000000e+00
// CHECK-NEXT: %[[K_ATTENDED:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[K_CACHE]], %[[NO_TOKEN]] :
// CHECK-NEXT: %[[V_ATTENDED:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[V_CACHE]], %[[NO_TOKEN]] :
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %[[K_ATTENDED]], %[[V_ATTENDED]],
// CHECK:      return %{{.+}}, %[[K_CACHE]], %[[V_CACHE]] :
func.func @test_group_query_attention_variable_seqlens_k(%query: !torch.vtensor<[2,1,16],f32>, %key: !torch.vtensor<[2,1,16],f32>, %value: !torch.vtensor<[2,1,16],f32>, %past_key: !torch.vtensor<[2,2,4,8],f32>, %past_value: !torch.vtensor<[2,2,4,8],f32>, %seqlens_k: !torch.vtensor<[2],si32>) -> (!torch.vtensor<[2,1,16],f32>, !torch.vtensor<[2,2,5,8],f32>, !torch.vtensor<[2,2,5,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %total_seq_len = torch.operator "onnx.Constant"() {torch.onnx.value = dense<5> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 2 : si64} : (!torch.vtensor<[2,1,16],f32>, !torch.vtensor<[2,1,16],f32>, !torch.vtensor<[2,1,16],f32>, !torch.vtensor<[2,2,4,8],f32>, !torch.vtensor<[2,2,4,8],f32>, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,1,16],f32>, !torch.vtensor<[2,2,5,8],f32>, !torch.vtensor<[2,2,5,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,1,16],f32>, !torch.vtensor<[2,2,5,8],f32>, !torch.vtensor<[2,2,5,8],f32>
}

// -----

// seqlens_k of shape [batch, 1], which older model builders emit.
// CHECK-LABEL: func.func @test_group_query_attention_seqlens_k_unit_dims
// CHECK:      %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK:      %[[FLAT:.+]] = torch.constant.int -1{{$}}
// CHECK:      %[[SHAPE:.+]] = torch.prim.ListConstruct %[[FLAT]] :
// CHECK:      %[[SEQLENS:.+]] = torch.aten.view %arg5, %[[SHAPE]] : {{.*}} -> !torch.vtensor<[1],si32>
// CHECK:      %[[SI64:.+]] = torch.constant.int 4{{$}}
// CHECK:      %[[SEQLENS_SI64:.+]] = torch.aten.to.dtype %[[SEQLENS]], %[[SI64]], {{.*}} -> !torch.vtensor<[1],si64>
// CHECK:      torch.aten.add.Scalar %[[SEQLENS_SI64]], %[[ONE]], %[[ONE]] :
func.func @test_group_query_attention_seqlens_k_unit_dims(%query: !torch.vtensor<[1,1,32],f32>, %key: !torch.vtensor<[1,1,16],f32>, %value: !torch.vtensor<[1,1,16],f32>, %past_key: !torch.vtensor<[1,2,3,8],f32>, %past_value: !torch.vtensor<[1,2,3,8],f32>, %seqlens_k: !torch.vtensor<[1,1],si32>, %total_seq_len: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,3,8],f32>, !torch.vtensor<[1,2,3,8],f32>, !torch.vtensor<[1,1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>
}

// -----

// Query i reads the rows before past length + i + 1.
// CHECK-LABEL: func.func @test_group_query_attention_prefill_mask_shape
// CHECK:      %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK:      %[[SEQ_LEN:.+]] = torch.constant.int 2{{$}}
// CHECK:      %[[PAST_LEN:.+]] = torch.aten.where.ScalarSelf
// CHECK:      %[[COLUMNS:.+]] = torch.aten.view {{.*}} -> !torch.vtensor<[1,1,1,5],si64>
// CHECK-DAG:  %[[QUERY_ROWS:.+]] = torch.aten.arange %[[SEQ_LEN]],
// CHECK-DAG:  %[[QUERY_ROWS_4D:.+]] = torch.aten.view %[[QUERY_ROWS]], {{.*}} -> !torch.vtensor<[1,1,2,1],si64>
// CHECK-DAG:  %[[PAST_4D:.+]] = torch.aten.view %[[PAST_LEN]], {{.*}} -> !torch.vtensor<[1,1,1,1],si64>
// CHECK-DAG:  %[[QUERY_ENDS:.+]] = torch.aten.add.Scalar %[[QUERY_ROWS_4D]], %[[ONE]], %[[ONE]] :
// CHECK:      %[[CAUSAL_END:.+]] = torch.aten.add.Tensor %[[PAST_4D]], %[[QUERY_ENDS]], %[[ONE]] :
// CHECK:      %[[END:.+]] = torch.aten.minimum %[[CAUSAL_END]], %{{.+}} :
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor %[[COLUMNS]], %[[END]] : {{.*}} -> !torch.vtensor<[1,1,2,5],i1>
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %{{.+}}, %{{.+}}, %[[VALID]],
func.func @test_group_query_attention_prefill_mask_shape(%query: !torch.vtensor<[1,2,16],f32>, %key: !torch.vtensor<[1,2,16],f32>, %value: !torch.vtensor<[1,2,16],f32>, %past_key: !torch.vtensor<[1,2,3,8],f32>, %past_value: !torch.vtensor<[1,2,3,8],f32>) -> (!torch.vtensor<[1,2,16],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %seqlens_k = torch.operator "onnx.Constant"() {torch.onnx.value = dense<4> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %total_seq_len = torch.operator "onnx.Constant"() {torch.onnx.value = dense<5> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 2 : si64} : (!torch.vtensor<[1,2,16],f32>, !torch.vtensor<[1,2,16],f32>, !torch.vtensor<[1,2,16],f32>, !torch.vtensor<[1,2,3,8],f32>, !torch.vtensor<[1,2,3,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,2,16],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,2,16],f32>, !torch.vtensor<[1,2,5,8],f32>, !torch.vtensor<[1,2,5,8],f32>
}

// -----

// The buffer rows from seqlens_k + 1 on hold no token and are masked.
// CHECK-LABEL: func.func @test_group_query_attention_seqlens_k_mask
// CHECK:      %[[SEQLENS_K:.+]] = torch.vtensor.literal(dense<6> : tensor<1xsi32>)
// CHECK:      %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK:      %[[SEQLENS:.+]] = torch.aten.to.dtype %[[SEQLENS_K]],
// CHECK:      %[[TOTAL:.+]] = torch.aten.add.Scalar %[[SEQLENS]], %[[ONE]], %[[ONE]] :
// CHECK:      %[[PRESENT_LEN:.+]] = torch.constant.int 7{{$}}
// CHECK:      %[[ROWS:.+]] = torch.aten.arange %[[PRESENT_LEN]],
// CHECK:      %[[COLUMNS:.+]] = torch.aten.view %[[ROWS]], {{.*}} -> !torch.vtensor<[1,1,1,7],si64>
// CHECK:      %[[TOTAL_END:.+]] = torch.aten.view %[[TOTAL]], {{.*}} -> !torch.vtensor<[1,1,1,1],si64>
// CHECK:      %[[END:.+]] = torch.aten.minimum %{{.+}}, %[[TOTAL_END]] : {{.*}} -> !torch.vtensor<[1,1,4,1],si64>
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor %[[COLUMNS]], %[[END]] : {{.*}} -> !torch.vtensor<[1,1,4,7],i1>
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %{{.+}}, %{{.+}}, %[[VALID]],
func.func @test_group_query_attention_seqlens_k_mask(%query: !torch.vtensor<[1,4,16],f32>, %key: !torch.vtensor<[1,4,16],f32>, %value: !torch.vtensor<[1,4,16],f32>, %past_key: !torch.vtensor<[1,2,3,8],f32>, %past_value: !torch.vtensor<[1,2,3,8],f32>) -> (!torch.vtensor<[1,4,16],f32>, !torch.vtensor<[1,2,7,8],f32>, !torch.vtensor<[1,2,7,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %seqlens_k = torch.operator "onnx.Constant"() {torch.onnx.value = dense<6> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %total_seq_len = torch.operator "onnx.Constant"() {torch.onnx.value = dense<7> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 2 : si64} : (!torch.vtensor<[1,4,16],f32>, !torch.vtensor<[1,4,16],f32>, !torch.vtensor<[1,4,16],f32>, !torch.vtensor<[1,2,3,8],f32>, !torch.vtensor<[1,2,3,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,4,16],f32>, !torch.vtensor<[1,2,7,8],f32>, !torch.vtensor<[1,2,7,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,4,16],f32>, !torch.vtensor<[1,2,7,8],f32>, !torch.vtensor<[1,2,7,8],f32>
}

// -----

// Without position_ids, the positions count up from the past length of each
// batch entry.
// CHECK-LABEL: func.func @test_group_query_attention_with_rotary_embedding
// CHECK:      %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK:      %[[Q:.+]] = torch.aten.transpose.int {{.*}} -> !torch.vtensor<[1,2,1,16],f32>
// CHECK:      %[[K:.+]] = torch.aten.transpose.int {{.*}} -> !torch.vtensor<[1,2,1,16],f32>
// CHECK:      %[[V:.+]] = torch.aten.transpose.int {{.*}} -> !torch.vtensor<[1,2,1,16],f32>
// CHECK:      torch.aten.eq.Scalar %{{.+}}, %[[SEQ_LEN:[^ ,]+]] :
// CHECK:      %[[PAST_LEN:.+]] = torch.aten.where.ScalarSelf
// CHECK-DAG:  %[[STEPS:.+]] = torch.aten.arange %[[SEQ_LEN]],
// CHECK-DAG:  %[[STEPS_2D:.+]] = torch.aten.view %[[STEPS]], {{.*}} -> !torch.vtensor<[1,1],si64>
// CHECK-DAG:  %[[PAST_2D:.+]] = torch.aten.view %[[PAST_LEN]], {{.*}} -> !torch.vtensor<[1,1],si64>
// CHECK:      %[[POSITIONS:.+]] = torch.aten.add.Tensor %[[PAST_2D]], %[[STEPS_2D]], %[[ONE]] :
// CHECK:      %[[Q_ROTARY:.+]] = torch.onnx.rotary_embedding %[[Q]], %[[POSITIONS]], %arg3, %arg4,
// CHECK:      %[[K_ROTARY:.+]] = torch.onnx.rotary_embedding %[[K]], %[[POSITIONS]], %arg3, %arg4,
// CHECK:      torch.aten.scaled_dot_product_attention %[[Q_ROTARY]], %[[K_ROTARY]], %[[V]],
func.func @test_group_query_attention_with_rotary_embedding(%query: !torch.vtensor<[1,1,32],f32>, %key: !torch.vtensor<[1,1,32],f32>, %value: !torch.vtensor<[1,1,32],f32>, %cos_cache: !torch.vtensor<[2,8],f32>, %sin_cache: !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<> : tensor<1x2x0x16xf32>} : () -> !torch.vtensor<[1,2,0,16],f32>
  %1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<> : tensor<1x2x0x16xf32>} : () -> !torch.vtensor<[1,2,0,16],f32>
  %2 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %3 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %none = torch.constant.none
  %4:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %0, %1, %2, %3, %cos_cache, %sin_cache) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 2 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %4#0, %4#1, %4#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// cos_cache [2, 8] rotates only the first 16 of the 32 values of each head.
// The 4 query heads share the 2 KV heads.
// CHECK-LABEL: func.func @test_group_query_attention_gqa_rotary
// CHECK:      %[[ZERO:.+]] = torch.constant.int 0{{$}}
// CHECK:      %[[Q:.+]] = torch.aten.transpose.int {{.*}} -> !torch.vtensor<[1,4,1,32],f32>
// CHECK:      %[[K:.+]] = torch.aten.transpose.int {{.*}} -> !torch.vtensor<[1,2,1,32],f32>
// CHECK:      %[[INTERLEAVED:.+]] = torch.constant.int 0{{$}}
// CHECK-NEXT: %[[ROTARY_DIM:.+]] = torch.constant.int 16{{$}}
// CHECK-NEXT: %[[SCALE:.+]] = torch.constant.float 1.000000e+00
// CHECK-NEXT: %[[HEADS:.+]] = torch.constant.int 4{{$}}
// CHECK-NEXT: %[[Q_ROTARY:.+]] = torch.onnx.rotary_embedding %[[Q]], %{{.+}}, %arg3, %arg4, %[[INTERLEAVED]], %[[ZERO]], %[[HEADS]], %[[ROTARY_DIM]], %[[SCALE]] :
// CHECK-NEXT: %[[KV_HEADS:.+]] = torch.constant.int 2{{$}}
// CHECK-NEXT: torch.onnx.rotary_embedding %[[K]], %{{.+}}, %arg3, %arg4, %[[INTERLEAVED]], %[[ZERO]], %[[KV_HEADS]], %[[ROTARY_DIM]], %[[SCALE]] :
// CHECK:      %[[ENABLE_GQA:.+]] = torch.constant.bool true
// CHECK:      torch.aten.scaled_dot_product_attention %[[Q_ROTARY]], {{.*}}, %[[ENABLE_GQA]] : !torch.vtensor<[1,4,1,32],f32>, !torch.vtensor<[1,2,1,32],f32>, !torch.vtensor<[1,2,1,32],f32>,
func.func @test_group_query_attention_gqa_rotary(%query: !torch.vtensor<[1,1,128],f32>, %key: !torch.vtensor<[1,1,64],f32>, %value: !torch.vtensor<[1,1,64],f32>, %cos_cache: !torch.vtensor<[2,8],f32>, %sin_cache: !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[1,1,128],f32>, !torch.vtensor<[1,2,1,32],f32>, !torch.vtensor<[1,2,1,32],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<> : tensor<1x2x0x32xf32>} : () -> !torch.vtensor<[1,2,0,32],f32>
  %1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<> : tensor<1x2x0x32xf32>} : () -> !torch.vtensor<[1,2,0,32],f32>
  %2 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %3 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %4:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %0, %1, %2, %3, %cos_cache, %sin_cache) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,0,32],f32>, !torch.vtensor<[1,2,0,32],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[1,1,128],f32>, !torch.vtensor<[1,2,1,32],f32>, !torch.vtensor<[1,2,1,32],f32>)
  return %4#0, %4#1, %4#2 : !torch.vtensor<[1,1,128],f32>, !torch.vtensor<[1,2,1,32],f32>, !torch.vtensor<[1,2,1,32],f32>
}

// -----

// onnxruntime reads the first batch * sequence_length position_ids in order,
// also from a wider tensor, and on a first prompt (sequence length ==
// total_sequence_length) only position_ids[0, 0], counting up from it.
// CHECK-LABEL: func.func @test_group_query_attention_position_ids
// CHECK:      %[[ZERO:.+]] = torch.constant.int 0{{$}}
// CHECK:      %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK:      %[[BATCH:.+]] = torch.constant.int 3{{$}}
// CHECK:      %[[SEQ_LEN:.+]] = torch.constant.int 2{{$}}
// CHECK:      %[[TOTAL_SEQ_LEN:.+]] = torch.aten.select.int %arg6, %[[ZERO]], %[[ZERO]] : {{.*}} -> !torch.vtensor<[],si32>
// CHECK:      %[[IS_FIRST_PROMPT:.+]] = torch.aten.eq.Scalar %[[TOTAL_SEQ_LEN]], %[[SEQ_LEN]] :
// CHECK:      %[[STEPS:.+]] = torch.aten.view {{.*}} -> !torch.vtensor<[1,2],si64>
// CHECK-DAG:  %[[ROW_DIM:.+]] = torch.constant.int 0{{$}}
// CHECK:      %[[ROW:.+]] = torch.aten.slice.Tensor %arg9, %[[ROW_DIM]], %[[ZERO]], %[[ONE]], %{{.+}} : {{.*}} -> !torch.vtensor<[1,3],si64>
// CHECK:      %[[FIRST:.+]] = torch.aten.slice.Tensor %[[ROW]], %{{.+}}, %[[ZERO]], %[[ONE]], %{{.+}} : {{.*}} -> !torch.vtensor<[1,1],si64>
// CHECK:      %[[FIRST_PROMPT:.+]] = torch.aten.add.Tensor %[[FIRST]], %[[STEPS]], %[[ONE]] : {{.*}} -> !torch.vtensor<[1,2],si64>
// CHECK:      %[[FLAT:.+]] = torch.aten.flatten.using_ints %arg9, %[[ZERO]], %[[ONE]] :
// CHECK:      %[[COUNT:.+]] = torch.constant.int 6{{$}}
// CHECK:      %[[LEADING:.+]] = torch.aten.slice.Tensor %[[FLAT]], %{{.+}}, %[[ZERO]], %[[COUNT]], %{{.+}} :
// CHECK:      %[[SHAPE:.+]] = torch.prim.ListConstruct %[[BATCH]], %[[SEQ_LEN]] :
// CHECK:      %[[LATER:.+]] = torch.aten.view %[[LEADING]], %[[SHAPE]] : {{.*}} -> !torch.vtensor<[3,2],si64>
// CHECK:      %[[POSITIONS:.+]] = torch.aten.where.self %[[IS_FIRST_PROMPT]], %[[FIRST_PROMPT]], %[[LATER]] :
// CHECK:      torch.onnx.rotary_embedding %{{.+}}, %[[POSITIONS]], %arg7, %arg8,
func.func @test_group_query_attention_position_ids(%query: !torch.vtensor<[3,2,128],f32>, %key: !torch.vtensor<[3,2,64],f32>, %value: !torch.vtensor<[3,2,64],f32>, %past_key: !torch.vtensor<[3,2,3,32],f32>, %past_value: !torch.vtensor<[3,2,3,32],f32>, %seqlens_k: !torch.vtensor<[3],si32>, %total_seq_len: !torch.vtensor<[1],si32>, %cos_cache: !torch.vtensor<[8,16],f32>, %sin_cache: !torch.vtensor<[8,16],f32>, %position_ids: !torch.vtensor<[3,3],si64>) -> (!torch.vtensor<[3,2,128],f32>, !torch.vtensor<[3,2,3,32],f32>, !torch.vtensor<[3,2,3,32],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len, %cos_cache, %sin_cache, %position_ids) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[3,2,128],f32>, !torch.vtensor<[3,2,64],f32>, !torch.vtensor<[3,2,64],f32>, !torch.vtensor<[3,2,3,32],f32>, !torch.vtensor<[3,2,3,32],f32>, !torch.vtensor<[3],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[8,16],f32>, !torch.vtensor<[8,16],f32>, !torch.vtensor<[3,3],si64>) -> (!torch.vtensor<[3,2,128],f32>, !torch.vtensor<[3,2,3,32],f32>, !torch.vtensor<[3,2,3,32],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[3,2,128],f32>, !torch.vtensor<[3,2,3,32],f32>, !torch.vtensor<[3,2,3,32],f32>
}

// -----

// Without key and value, the query holds Q, K and V along the last dim:
// 4 * 8 query values, then 2 * 8 key and 2 * 8 value values.
// CHECK-LABEL: func.func @test_group_query_attention_packed_qkv_no_rotary
// CHECK:      %[[ZERO:.+]] = torch.constant.int 0{{$}}
// CHECK:      %[[Q_END:.+]] = torch.constant.int 32{{$}}
// CHECK-NEXT: %[[K_END:.+]] = torch.constant.int 48{{$}}
// CHECK-NEXT: %[[V_END:.+]] = torch.constant.int 64{{$}}
// CHECK-NEXT: %[[Q_DIM:.+]] = torch.constant.int 2{{$}}
// CHECK-NEXT: %[[Q_STEP:.+]] = torch.constant.int 1{{$}}
// CHECK-NEXT: torch.aten.slice.Tensor %arg0, %[[Q_DIM]], %[[ZERO]], %[[Q_END]], %[[Q_STEP]] : {{.*}} -> !torch.vtensor<[1,1,32],f32>
// CHECK-NEXT: %[[K_DIM:.+]] = torch.constant.int 2{{$}}
// CHECK-NEXT: %[[K_STEP:.+]] = torch.constant.int 1{{$}}
// CHECK-NEXT: torch.aten.slice.Tensor %arg0, %[[K_DIM]], %[[Q_END]], %[[K_END]], %[[K_STEP]] : {{.*}} -> !torch.vtensor<[1,1,16],f32>
// CHECK-NEXT: %[[V_DIM:.+]] = torch.constant.int 2{{$}}
// CHECK-NEXT: %[[V_STEP:.+]] = torch.constant.int 1{{$}}
// CHECK-NEXT: torch.aten.slice.Tensor %arg0, %[[V_DIM]], %[[K_END]], %[[V_END]], %[[V_STEP]] : {{.*}} -> !torch.vtensor<[1,1,16],f32>
// CHECK-NOT:  torch.onnx.rotary_embedding
// CHECK:      return
func.func @test_group_query_attention_packed_qkv_no_rotary(%packed_qkv: !torch.vtensor<[1,1,64],f32>, %past_key: !torch.vtensor<[1,2,0,8],f32>, %past_value: !torch.vtensor<[1,2,0,8],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %none = torch.constant.none
  %2:3 = torch.operator "onnx.GroupQueryAttention"(%packed_qkv, %none, %none, %past_key, %past_value, %0, %1) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %2#0, %2#1, %2#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// RoPE rotates the query and key parts of the packed input, not the value
// part.
// CHECK-LABEL: func.func @test_group_query_attention_packed_qkv_rotary
// CHECK:      %[[Q_SLICE:.+]] = torch.aten.slice.Tensor %arg0, {{.*}} -> !torch.vtensor<[1,1,64],f32>
// CHECK:      %[[K_SLICE:.+]] = torch.aten.slice.Tensor %arg0, {{.*}} -> !torch.vtensor<[1,1,32],f32>
// CHECK:      %[[V_SLICE:.+]] = torch.aten.slice.Tensor %arg0, {{.*}} -> !torch.vtensor<[1,1,32],f32>
// CHECK:      %[[Q_HEADS:.+]] = torch.aten.unflatten.int %[[Q_SLICE]],
// CHECK:      %[[Q:.+]] = torch.aten.transpose.int %[[Q_HEADS]],
// CHECK:      %[[K_HEADS:.+]] = torch.aten.unflatten.int %[[K_SLICE]],
// CHECK:      %[[K:.+]] = torch.aten.transpose.int %[[K_HEADS]],
// CHECK:      %[[V_HEADS:.+]] = torch.aten.unflatten.int %[[V_SLICE]],
// CHECK:      %[[V:.+]] = torch.aten.transpose.int %[[V_HEADS]],
// CHECK:      %[[Q_ROTARY:.+]] = torch.onnx.rotary_embedding %[[Q]], %{{.+}}, %arg3, %arg4,
// CHECK:      %[[K_ROTARY:.+]] = torch.onnx.rotary_embedding %[[K]], %{{.+}}, %arg3, %arg4,
// CHECK:      torch.aten.scaled_dot_product_attention %[[Q_ROTARY]], %[[K_ROTARY]], %[[V]],
func.func @test_group_query_attention_packed_qkv_rotary(%packed_qkv: !torch.vtensor<[1,1,128],f32>, %past_key: !torch.vtensor<[1,2,0,16],f32>, %past_value: !torch.vtensor<[1,2,0,16],f32>, %cos_cache: !torch.vtensor<[2,8],f32>, %sin_cache: !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %none = torch.constant.none
  %2:3 = torch.operator "onnx.GroupQueryAttention"(%packed_qkv, %none, %none, %past_key, %past_value, %0, %1, %cos_cache, %sin_cache) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %2#0, %2#1, %2#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// cos_cache and sin_cache of dynamic length, as for caches that a model selects
// by sequence length, rotate twice the static cos_cache width.
// CHECK-LABEL: func.func @test_group_query_attention_rotary_dynamic_cache
// CHECK:      %[[POSITIONS:.+]] = torch.aten.add.Tensor {{.+}} -> !torch.vtensor<[1,1],si64>
// CHECK-NEXT: %[[INTERLEAVED:.+]] = torch.constant.int 0
// CHECK-NEXT: %[[ROTARY_DIM:.+]] = torch.constant.int 16
// CHECK:      torch.onnx.rotary_embedding %{{.+}}, %[[POSITIONS]], %arg3, %arg4, %[[INTERLEAVED]], %{{.+}}, %{{.+}}, %[[ROTARY_DIM]], %{{.+}} : !torch.vtensor<[1,4,1,16],f32>
// CHECK:      torch.onnx.rotary_embedding %{{.+}}, %[[POSITIONS]], %arg3, %arg4, %[[INTERLEAVED]], %{{.+}}, %{{.+}}, %[[ROTARY_DIM]], %{{.+}} : !torch.vtensor<[1,2,1,16],f32>
func.func @test_group_query_attention_rotary_dynamic_cache(%packed_qkv: !torch.vtensor<[1,1,128],f32>, %past_key: !torch.vtensor<[1,2,0,16],f32>, %past_value: !torch.vtensor<[1,2,0,16],f32>, %cos_cache: !torch.vtensor<[?,8],f32>, %sin_cache: !torch.vtensor<[?,8],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %none = torch.constant.none
  %2:3 = torch.operator "onnx.GroupQueryAttention"(%packed_qkv, %none, %none, %past_key, %past_value, %0, %1, %cos_cache, %sin_cache) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[?,8],f32>, !torch.vtensor<[?,8],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %2#0, %2#1, %2#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// The packed key always has the query length, so each batch entry writes
// sequence length rows from its past length on. Attention reads the first
// total_sequence_length rows of the dynamically long present cache.
// CHECK-LABEL: func.func @test_group_query_attention_packed_qkv_dynamic
// CHECK:      %[[FALSE:.+]] = torch.constant.bool false
// CHECK-NEXT: %[[ZERO:.+]] = torch.constant.int 0{{$}}
// CHECK:      torch.aten.size.int %arg0,
// CHECK-NEXT: %[[SEQ_DIM_0:.+]] = torch.constant.int 1{{$}}
// CHECK-NEXT: %[[SEQ_LEN:.+]] = torch.aten.size.int %arg0, %[[SEQ_DIM_0]] :
// CHECK:      %[[Q_SLICE:.+]] = torch.aten.slice.Tensor %arg0, {{.*}} -> !torch.vtensor<[?,?,4096],f32>
// CHECK:      torch.aten.slice.Tensor %arg0, {{.*}} -> !torch.vtensor<[?,?,1024],f32>
// CHECK:      torch.aten.slice.Tensor %arg0, {{.*}} -> !torch.vtensor<[?,?,1024],f32>
// CHECK-DAG:  %[[SPLIT_DIM:.+]] = torch.constant.int 2{{$}}
// CHECK-DAG:  %[[HEADS:.+]] = torch.constant.int 32{{$}}
// CHECK-DAG:  %[[HEAD_SIZE:.+]] = torch.constant.int 128{{$}}
// CHECK-DAG:  %[[SPLIT:.+]] = torch.prim.ListConstruct %[[HEADS]], %[[HEAD_SIZE]] :
// CHECK:      %[[Q_HEADS:.+]] = torch.aten.unflatten.int %[[Q_SLICE]], %[[SPLIT_DIM]], %[[SPLIT]] : {{.*}} -> !torch.vtensor<[?,?,32,128],f32>
// CHECK-DAG:  %[[SEQ_DIM:.+]] = torch.constant.int 1{{$}}
// CHECK-DAG:  %[[HEAD_DIM:.+]] = torch.constant.int 2{{$}}
// CHECK:      torch.aten.transpose.int %[[Q_HEADS]], %[[SEQ_DIM]], %[[HEAD_DIM]] : {{.*}} -> !torch.vtensor<[?,32,?,128],f32>
// CHECK:      torch.aten.eq.Scalar %arg4, %[[SEQ_LEN]] : !torch.vtensor<[],si32>
// CHECK:      %[[PAST_LEN:.+]] = torch.aten.where.ScalarSelf
// CHECK:      %[[TOTAL_LEN:.+]] = torch.aten.item %arg4 :
// CHECK:      %[[HEAD_INDEX:.+]] = torch.aten.view {{.*}} -> !torch.vtensor<[1,8,1],si64>
// CHECK:      %[[KEY_RANGE:.+]] = torch.aten.arange %[[SEQ_LEN]],
// CHECK:      %[[NEW_ROWS:.+]] = torch.aten.view %[[KEY_RANGE]], {{.*}} -> !torch.vtensor<[1,1,?],si64>
// CHECK:      %[[WRITE_START:.+]] = torch.aten.view %[[PAST_LEN]], {{.*}} -> !torch.vtensor<[?,1,1],si64>
// CHECK-NEXT: %[[WRITE_ROWS:.+]] = torch.aten.add.Tensor %[[WRITE_START]], %[[NEW_ROWS]], %{{.+}} : {{.*}} -> !torch.vtensor<[?,1,?],si64>
// CHECK-NEXT: %[[INDICES:.+]] = torch.prim.ListConstruct %{{.+}}, %[[HEAD_INDEX]], %[[WRITE_ROWS]] :
// CHECK:      %[[K_CACHE:.+]] = torch.aten.index_put.hacked_twin %{{.+}}, %[[INDICES]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[?,8,?,128],f32>
// CHECK:      %[[V_CACHE:.+]] = torch.aten.index_put.hacked_twin %{{.+}}, %[[INDICES]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[?,8,?,128],f32>
// CHECK:      %[[KEYS:.+]] = torch.aten.slice.Tensor %[[K_CACHE]], %{{.+}}, %[[ZERO]], %[[TOTAL_LEN]], %{{.+}} :
// CHECK:      %[[VALUES:.+]] = torch.aten.slice.Tensor %[[V_CACHE]], %{{.+}}, %[[ZERO]], %[[TOTAL_LEN]], %{{.+}} :
// CHECK:      %[[IS_TOKEN_ROW:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[?,1,?,1],i1>
// CHECK-NEXT: %[[NO_TOKEN:.+]] = torch.constant.float 0.000000e+00
// CHECK-NEXT: %[[K_ATTENDED:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[KEYS]], %[[NO_TOKEN]] :
// CHECK-NEXT: %[[V_ATTENDED:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[VALUES]], %[[NO_TOKEN]] :
// CHECK:      %[[SCALE:.+]] = torch.constant.float 0.088388353586196899
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %[[K_ATTENDED]], %[[V_ATTENDED]], %{{.+}}, %{{.+}}, %{{.+}}, %[[SCALE]], %{{.+}} :
// CHECK:      return %{{.+}}, %[[K_CACHE]], %[[V_CACHE]] :
func.func @test_group_query_attention_packed_qkv_dynamic(%packed_qkv: !torch.vtensor<[?,?,6144],f32>, %past_key: !torch.vtensor<[?,8,?,128],f32>, %past_value: !torch.vtensor<[?,8,?,128],f32>, %seqlens_k: !torch.vtensor<[?],si32>, %total_seq_len: !torch.vtensor<[],si32>, %cos_cache: !torch.vtensor<[131072,64],f32>, %sin_cache: !torch.vtensor<[131072,64],f32>) -> (!torch.vtensor<[?,?,4096],f32>, !torch.vtensor<[?,8,?,128],f32>, !torch.vtensor<[?,8,?,128],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %none = torch.constant.none
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%packed_qkv, %none, %none, %past_key, %past_value, %seqlens_k, %total_seq_len, %cos_cache, %sin_cache) {torch.onnx.kv_num_heads = 8 : si64, torch.onnx.num_heads = 32 : si64, torch.onnx.do_rotary = 1 : si64, torch.onnx.smooth_softmax = -1 : si64, torch.onnx.scale = 8.838835e-02 : f32} : (!torch.vtensor<[?,?,6144],f32>, !torch.none, !torch.none, !torch.vtensor<[?,8,?,128],f32>, !torch.vtensor<[?,8,?,128],f32>, !torch.vtensor<[?],si32>, !torch.vtensor<[],si32>, !torch.vtensor<[131072,64],f32>, !torch.vtensor<[131072,64],f32>) -> (!torch.vtensor<[?,?,4096],f32>, !torch.vtensor<[?,8,?,128],f32>, !torch.vtensor<[?,8,?,128],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[?,?,4096],f32>, !torch.vtensor<[?,8,?,128],f32>, !torch.vtensor<[?,8,?,128],f32>
}

// -----

// The new row is written into the fixed-capacity 8-row cache in place, and
// attention reads its first total_sequence_length = 4 rows, which all hold a
// token of the single batch entry, as they are. attention_bias spans the same
// 4 rows, so it is masked into a float attention mask as it is.
// CHECK-LABEL: func.func @test_group_query_attention_attention_bias
// CHECK:      %[[FALSE:.+]] = torch.constant.bool false
// CHECK:      %[[ZERO:.+]] = torch.constant.int 0{{$}}
// CHECK:      %[[TOTAL_SEQ_LEN:.+]] = torch.aten.select.int %arg6, %[[ZERO]], %[[ZERO]] :
// CHECK-NOT:  torch.aten.constant_pad_nd
// CHECK:      %[[K_CACHE:.+]] = torch.aten.index_put.hacked_twin %arg3, %[[INDICES:[^ ,]+]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[1,2,8,8],f32>
// CHECK-NEXT: %[[V_CACHE:.+]] = torch.aten.index_put.hacked_twin %arg4, %[[INDICES]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[1,2,8,8],f32>
// CHECK-NEXT: %[[TOTAL_LEN:.+]] = torch.aten.item %[[TOTAL_SEQ_LEN]] :
// CHECK:      %[[KEYS:.+]] = torch.aten.slice.Tensor %[[K_CACHE]], %{{.+}}, %[[ZERO]], %[[TOTAL_LEN]], %{{.+}} : {{.*}} -> !torch.vtensor<[1,2,?,8],f32>
// CHECK:      %[[VALUES:.+]] = torch.aten.slice.Tensor %[[V_CACHE]], %{{.+}}, %[[ZERO]], %[[TOTAL_LEN]], %{{.+}} : {{.*}} -> !torch.vtensor<[1,2,?,8],f32>
// CHECK:      %[[COLUMNS:.+]] = torch.aten.arange %[[TOTAL_LEN]],
// CHECK-NOT:  torch.aten.where.ScalarOther %{{.+}}, %[[KEYS]],
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[1,1,1,?],i1>
// CHECK-NOT:  torch.aten.constant_pad_nd
// CHECK:      %[[NEG_INF:.+]] = torch.constant.float 0xFFF0000000000000
// CHECK-NEXT: %[[MASK:.+]] = torch.aten.where.ScalarOther %[[VALID]], %arg7, %[[NEG_INF]] : {{.*}} -> !torch.vtensor<[1,4,1,?],f32>
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %[[KEYS]], %[[VALUES]], %[[MASK]],
// CHECK:      return %{{.+}}, %[[K_CACHE]], %[[V_CACHE]] :
func.func @test_group_query_attention_attention_bias(%query: !torch.vtensor<[1,1,32],f32>, %key: !torch.vtensor<[1,1,16],f32>, %value: !torch.vtensor<[1,1,16],f32>, %past_key: !torch.vtensor<[1,2,8,8],f32>, %past_value: !torch.vtensor<[1,2,8,8],f32>, %seqlens_k: !torch.vtensor<[1],si32>, %total_seq_len: !torch.vtensor<[1],si32>, %attention_bias: !torch.vtensor<[1,4,1,4],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,8,8],f32>, !torch.vtensor<[1,2,8,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %none = torch.constant.none
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len, %none, %none, %none, %attention_bias) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,8,8],f32>, !torch.vtensor<[1,2,8,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1,4,1,4],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,8,8],f32>, !torch.vtensor<[1,2,8,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,8,8],f32>, !torch.vtensor<[1,2,8,8],f32>
}

// -----

// qk_output 2 reports the probabilities over the total_sequence_length = 4
// rows of the 8-row cache that attention reads, which all hold a token of the
// single batch entry. In f16, the scores, their softmax and the weighted sum
// run in f32 and are rounded once to f16.
// CHECK-LABEL: func.func @test_group_query_attention_qk_output_after_softmax
// CHECK:      %[[ZERO:.+]] = torch.constant.int 0{{$}}
// CHECK:      %[[TOTAL_SEQ_LEN:.+]] = torch.aten.select.int %arg6, %[[ZERO]], %[[ZERO]] :
// CHECK:      %[[K_CACHE:.+]] = torch.aten.index_put.hacked_twin %arg3, {{.*}} -> !torch.vtensor<[1,2,8,8],f16>
// CHECK-NEXT: %[[V_CACHE:.+]] = torch.aten.index_put.hacked_twin %arg4, {{.*}} -> !torch.vtensor<[1,2,8,8],f16>
// CHECK-NEXT: %[[TOTAL_LEN:.+]] = torch.aten.item %[[TOTAL_SEQ_LEN]] :
// CHECK:      %[[KEYS:.+]] = torch.aten.slice.Tensor %[[K_CACHE]], %{{.+}}, %[[ZERO]], %[[TOTAL_LEN]], %{{.+}} : {{.*}} -> !torch.vtensor<[1,2,?,8],f16>
// CHECK:      %[[VALUES:.+]] = torch.aten.slice.Tensor %[[V_CACHE]], %{{.+}}, %[[ZERO]], %[[TOTAL_LEN]], %{{.+}} : {{.*}} -> !torch.vtensor<[1,2,?,8],f16>
// CHECK-NOT:  torch.aten.where.ScalarOther %{{.+}}, %[[KEYS]],
// CHECK:      %[[Q:.+]] = torch.aten.to.dtype {{.*}} -> !torch.vtensor<[1,4,1,8],f32>
// CHECK:      %[[K_F32:.+]] = torch.aten.to.dtype %[[KEYS]], {{.*}} -> !torch.vtensor<[1,2,?,8],f32>
// CHECK:      %[[V_F32:.+]] = torch.aten.to.dtype %[[VALUES]], {{.*}} -> !torch.vtensor<[1,2,?,8],f32>
// CHECK:      %[[KEYS_T:.+]] = torch.aten.transpose.int %[[K_F32]], {{.*}} -> !torch.vtensor<[1,2,8,?],f32>
// CHECK:      %[[Q_SPLIT:.+]] = torch.aten.unflatten.int %[[Q]], {{.*}} -> !torch.vtensor<[1,2,2,1,8],f32>
// CHECK:      %[[Q_GROUPED:.+]] = torch.aten.flatten.using_ints %[[Q_SPLIT]], {{.*}} -> !torch.vtensor<[1,2,2,8],f32>
// CHECK:      torch.aten.matmul %[[Q_GROUPED]], %[[KEYS_T]] : {{.*}} -> !torch.vtensor<[1,2,2,?],f32>
// CHECK:      %[[PROBABILITIES:.+]] = torch.aten.softmax.int {{.*}} -> !torch.vtensor<[1,4,1,?],f32>
// CHECK:      %[[P_SPLIT:.+]] = torch.aten.unflatten.int %[[PROBABILITIES]], {{.*}} -> !torch.vtensor<[1,2,2,1,?],f32>
// CHECK:      %[[P_GROUPED:.+]] = torch.aten.flatten.using_ints %[[P_SPLIT]], {{.*}} -> !torch.vtensor<[1,2,2,?],f32>
// CHECK:      %[[GROUPED_ATTENTION:.+]] = torch.aten.matmul %[[P_GROUPED]], %[[V_F32]] : {{.*}} -> !torch.vtensor<[1,2,2,8],f32>
// CHECK:      %[[ATTENTION_SPLIT:.+]] = torch.aten.unflatten.int %[[GROUPED_ATTENTION]], {{.*}} -> !torch.vtensor<[1,2,2,1,8],f32>
// CHECK:      %[[ATTENTION:.+]] = torch.aten.flatten.using_ints %[[ATTENTION_SPLIT]], {{.*}} -> !torch.vtensor<[1,4,1,8],f32>
// CHECK:      torch.aten.to.dtype %[[ATTENTION]], {{.*}} -> !torch.vtensor<[1,4,1,8],f16>
// CHECK:      %[[QK_F16:.+]] = torch.aten.to.dtype %[[PROBABILITIES]], {{.*}} -> !torch.vtensor<[1,4,1,?],f16>
// CHECK-NOT:  torch.aten.slice.Tensor
// CHECK:      %[[QK:.+]] = torch.tensor_static_info_cast %[[QK_F16]] : !torch.vtensor<[1,4,1,?],f16> to !torch.vtensor<[1,4,1,4],f16>
// CHECK:      return %{{.+}}, %[[K_CACHE]], %[[V_CACHE]], %[[QK]] :
func.func @test_group_query_attention_qk_output_after_softmax(%query: !torch.vtensor<[1,1,32],f16>, %key: !torch.vtensor<[1,1,16],f16>, %value: !torch.vtensor<[1,1,16],f16>, %past_key: !torch.vtensor<[1,2,8,8],f16>, %past_value: !torch.vtensor<[1,2,8,8],f16>, %seqlens_k: !torch.vtensor<[1],si32>, %total_seq_len: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f16>, !torch.vtensor<[1,2,8,8],f16>, !torch.vtensor<[1,2,8,8],f16>, !torch.vtensor<[1,4,1,4],f16>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:4 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.qk_output = 2 : si64} : (!torch.vtensor<[1,1,32],f16>, !torch.vtensor<[1,1,16],f16>, !torch.vtensor<[1,1,16],f16>, !torch.vtensor<[1,2,8,8],f16>, !torch.vtensor<[1,2,8,8],f16>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f16>, !torch.vtensor<[1,2,8,8],f16>, !torch.vtensor<[1,2,8,8],f16>, !torch.vtensor<[1,4,1,4],f16>)
  return %0#0, %0#1, %0#2, %0#3 : !torch.vtensor<[1,1,32],f16>, !torch.vtensor<[1,2,8,8],f16>, !torch.vtensor<[1,2,8,8],f16>, !torch.vtensor<[1,4,1,4],f16>
}

// -----

// smooth_softmax adds a zero sink to the softmax denominator: exp(0 - shift)
// with the shift max(row max, 0).
// CHECK-LABEL: func.func @test_group_query_attention_smooth_softmax
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[1,1,1,4],i1>
// CHECK-NEXT: %[[NONE:.+]] = torch.constant.none
// CHECK-NEXT: %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK:      %[[SCALE:.+]] = torch.constant.float 0.35355338454246521
// CHECK:      %[[SCALED:.+]] = torch.aten.mul.Scalar %{{.+}}, %[[SCALE]] :
// CHECK:      %[[NEG_INF:.+]] = torch.constant.float 0xFFF0000000000000
// CHECK:      %[[SCORES:.+]] = torch.aten.where.ScalarOther %[[VALID]], %[[SCALED]], %[[NEG_INF]] :
// CHECK-NEXT: %[[LAST_DIM:.+]] = torch.constant.int 3{{$}}
// CHECK-NEXT: %[[LAST_DIMS:.+]] = torch.prim.ListConstruct %[[LAST_DIM]] :
// CHECK-NEXT: %[[KEEP_DIM:.+]] = torch.constant.bool true
// CHECK-NEXT: %[[ROW_MAX:.+]] = torch.aten.amax %[[SCORES]], %[[LAST_DIMS]], %[[KEEP_DIM]] : {{.*}} -> !torch.vtensor<[1,4,1,1],f32>
// CHECK-NEXT: %[[ZERO_SINK:.+]] = torch.constant.float 0.000000e+00
// CHECK-NEXT: %[[SHIFT:.+]] = torch.aten.clamp_min %[[ROW_MAX]], %[[ZERO_SINK]] :
// CHECK-NEXT: %[[SHIFTED:.+]] = torch.aten.sub.Tensor %[[SCORES]], %[[SHIFT]], %[[ONE]] :
// CHECK-NEXT: %[[EXPS:.+]] = torch.aten.exp %[[SHIFTED]] :
// CHECK-NEXT: %[[SUM:.+]] = torch.aten.sum.dim_IntList %[[EXPS]], %[[LAST_DIMS]], %[[KEEP_DIM]], %[[NONE]] : {{.*}} -> !torch.vtensor<[1,4,1,1],f32>
// CHECK-NEXT: %[[SHIFTED_SINK:.+]] = torch.aten.neg %[[SHIFT]] :
// CHECK-NEXT: %[[SINK_EXP:.+]] = torch.aten.exp %[[SHIFTED_SINK]] :
// CHECK-NEXT: %[[DENOMINATOR:.+]] = torch.aten.add.Tensor %[[SUM]], %[[SINK_EXP]], %[[ONE]] :
// CHECK-NEXT: %[[PROBABILITIES:.+]] = torch.aten.div.Tensor %[[EXPS]], %[[DENOMINATOR]] : {{.*}} -> !torch.vtensor<[1,4,1,4],f32>
// CHECK:      torch.aten.unflatten.int %[[PROBABILITIES]],
func.func @test_group_query_attention_smooth_softmax(%query: !torch.vtensor<[1,1,32],f32>, %key: !torch.vtensor<[1,1,16],f32>, %value: !torch.vtensor<[1,1,16],f32>, %past_key: !torch.vtensor<[1,2,3,8],f32>, %past_value: !torch.vtensor<[1,2,3,8],f32>, %seqlens_k: !torch.vtensor<[1],si32>, %total_seq_len: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.smooth_softmax = 1 : si64} : (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,3,8],f32>, !torch.vtensor<[1,2,3,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,4,8],f32>, !torch.vtensor<[1,2,4,8],f32>
}

// -----

// Test that the attributes onnxruntime documents as optional may be omitted:
// do_rotary and rotary_interleaved default to 0, causal to 1 and the KV cache
// quantization types to NONE.
// CHECK-LABEL: func.func @test_group_query_attention_default_attributes
func.func @test_group_query_attention_default_attributes(%packed_qkv: !torch.vtensor<[1,1,64],f32>, %past_key: !torch.vtensor<[1,2,0,8],f32>, %past_value: !torch.vtensor<[1,2,0,8],f32>, %seqlens_k: !torch.vtensor<[1],si32>, %total: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  // CHECK: torch.aten.scaled_dot_product_attention
  // CHECK-NOT: onnx.GroupQueryAttention
  %none = torch.constant.none
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%packed_qkv, %none, %none, %past_key, %past_value, %seqlens_k, %total) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.causal = 1 : si64, torch.onnx.k_quant_type = "NONE", torch.onnx.v_quant_type = "NONE"} : (!torch.vtensor<[1,1,64],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// Test GroupQueryAttention with separate Q, K, V, no rotary embedding, and
// absent trailing optional inputs (imported as torch.constant.none).
// CHECK-LABEL: func.func @test_group_query_attention_trailing_none
func.func @test_group_query_attention_trailing_none(%query: !torch.vtensor<[1,1,16],f32>, %key: !torch.vtensor<[1,1,16],f32>, %value: !torch.vtensor<[1,1,16],f32>, %past_key: !torch.vtensor<[1,2,0,8],f32>, %past_value: !torch.vtensor<[1,2,0,8],f32>) -> (!torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  // CHECK-NOT: torch.onnx.rotary_embedding
  // CHECK: torch.aten.scaled_dot_product_attention
  // CHECK-NOT: onnx.GroupQueryAttention
  %0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %none = torch.constant.none
  %2:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %0, %1, %none, %none) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 2 : si64} : (!torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1,2,0,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none) -> (!torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>)
  return %2#0, %2#1, %2#2 : !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[1,2,1,8],f32>, !torch.vtensor<[1,2,1,8],f32>
}

// -----

// Test GroupQueryAttention with separate Q, K, V, rotary embedding, and an
// absent trailing optional input (imported as torch.constant.none).
// CHECK-LABEL: func.func @test_group_query_attention_rotary_trailing_none
func.func @test_group_query_attention_rotary_trailing_none(%query: !torch.vtensor<[1,1,32],f32>, %key: !torch.vtensor<[1,1,32],f32>, %value: !torch.vtensor<[1,1,32],f32>, %past_key: !torch.vtensor<[1,2,0,16],f32>, %past_value: !torch.vtensor<[1,2,0,16],f32>, %cos_cache: !torch.vtensor<[2,8],f32>, %sin_cache: !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  // CHECK: torch.onnx.rotary_embedding {{.*}} %arg5, %arg6
  // CHECK: torch.onnx.rotary_embedding {{.*}} %arg5, %arg6
  // CHECK: torch.aten.scaled_dot_product_attention
  // CHECK-NOT: onnx.GroupQueryAttention
  %0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %none = torch.constant.none
  %2:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %0, %1, %cos_cache, %sin_cache, %none) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 2 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>, !torch.none) -> (!torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %2#0, %2#1, %2#2 : !torch.vtensor<[1,1,32],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// Test GroupQueryAttention with packed QKV, rotary embedding and absent
// trailing optional inputs (e.g. position_ids, attention_bias), which are
// imported as torch.constant.none and must be ignored.
// CHECK-LABEL: func.func @test_group_query_attention_packed_qkv_trailing_none
func.func @test_group_query_attention_packed_qkv_trailing_none(%packed_qkv: !torch.vtensor<[1,1,128],f32>, %past_key: !torch.vtensor<[1,2,0,16],f32>, %past_value: !torch.vtensor<[1,2,0,16],f32>, %cos_cache: !torch.vtensor<[2,8],f32>, %sin_cache: !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  // CHECK: torch.aten.slice.Tensor %arg0, {{.*}} -> !torch.vtensor<[1,1,64],f32>
  // CHECK: torch.onnx.rotary_embedding
  // CHECK: torch.aten.scaled_dot_product_attention
  // CHECK-NOT: onnx.GroupQueryAttention
  %0 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<0> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %1 = torch.operator "onnx.Constant"() {torch.onnx.value = dense<1> : tensor<1xsi32>} : () -> !torch.vtensor<[1],si32>
  %none = torch.constant.none
  %2:3 = torch.operator "onnx.GroupQueryAttention"(%packed_qkv, %none, %none, %past_key, %past_value, %0, %1, %cos_cache, %sin_cache, %none, %none) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>, !torch.none, !torch.none) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %2#0, %2#1, %2#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// Test GroupQueryAttention with the 12-input layout emitted by the
// onnxruntime-genai model builder: packed QKV, rotary embedding and empty
// key, value, position_ids, attention_bias and head_sink inputs.
// CHECK-LABEL: func.func @test_group_query_attention_genai_layout
func.func @test_group_query_attention_genai_layout(%packed_qkv: !torch.vtensor<[1,1,128],f32>, %past_key: !torch.vtensor<[1,2,0,16],f32>, %past_value: !torch.vtensor<[1,2,0,16],f32>, %seqlens_k: !torch.vtensor<[1],si32>, %total: !torch.vtensor<[1],si32>, %cos_cache: !torch.vtensor<[2,8],f32>, %sin_cache: !torch.vtensor<[2,8],f32>) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  // CHECK: torch.aten.slice.Tensor %arg0, {{.*}} -> !torch.vtensor<[1,1,64],f32>
  // CHECK: torch.onnx.rotary_embedding
  // CHECK: torch.aten.scaled_dot_product_attention
  // CHECK-NOT: onnx.GroupQueryAttention
  %none = torch.constant.none
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%packed_qkv, %none, %none, %past_key, %past_value, %seqlens_k, %total, %cos_cache, %sin_cache, %none, %none, %none) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.do_rotary = 1 : si64, torch.onnx.rotary_interleaved = 0 : si64, torch.onnx.scale = 2.500000e-01 : f32, torch.onnx.softcap = 0.000000e+00 : f32, torch.onnx.local_window_size = -1 : si64} : (!torch.vtensor<[1,1,128],f32>, !torch.none, !torch.none, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1,2,0,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[2,8],f32>, !torch.vtensor<[2,8],f32>, !torch.none, !torch.none, !torch.none) -> (!torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,1,64],f32>, !torch.vtensor<[1,2,1,16],f32>, !torch.vtensor<[1,2,1,16],f32>
}

// -----

// The present keeps the past capacity of 11 rows and drops whole blocks of
// 11 - 5 + 1 = 7 rows. Attention reads a 14-row buffer: the resident rows,
// then the 3 new ones written after them, and the rows after those as 0. The
// present rows past the residents hold no token and read a clamped row of the
// buffer as it is.
// CHECK-LABEL: func.func @test_group_query_attention_sliding_window_cache
// CHECK:      %[[FALSE:.+]] = torch.constant.bool false
// CHECK:      %[[SEQ_LEN:.+]] = torch.constant.int 3{{$}}
// CHECK:      %[[BLOCK:.+]] = torch.constant.int 7{{$}}
// CHECK:      torch.aten.floor_divide.Scalar %{{.+}}, %[[BLOCK]] :
// CHECK:      %[[RESIDENT_BEFORE:.+]] = torch.aten.sub.Tensor {{.*}} -> !torch.vtensor<[2],si64>
// CHECK:      %[[ATTENDED_ROWS:.+]] = torch.aten.add.Scalar %[[RESIDENT_BEFORE]], %[[SEQ_LEN]], %{{.+}} : {{.*}} -> !torch.vtensor<[2],si64>
// CHECK:      %[[PRESENT_ROWS:.+]] = torch.aten.view {{.*}} -> !torch.vtensor<[1,1,11,1],si64>
// CHECK:      %[[SOURCE_ROWS:.+]] = torch.aten.add.Tensor %[[PRESENT_ROWS]], %{{.+}} -> !torch.vtensor<[2,1,11,1],si64>
// CHECK:      %[[LAST_ROW:.+]] = torch.constant.int 13{{$}}
// CHECK:      %[[CLAMPED:.+]] = torch.aten.clamp %[[SOURCE_ROWS]], %none, %[[LAST_ROW]] :
// CHECK:      %[[COMPACT:.+]] = torch.aten.expand %[[CLAMPED]], {{.*}} -> !torch.vtensor<[2,2,11,8],si64>
// CHECK:      %[[WRITE_ROWS:.+]] = torch.aten.add.Tensor {{.*}} -> !torch.vtensor<[2,1,3],si64>
// CHECK-NEXT: %[[INDICES:.+]] = torch.prim.ListConstruct %{{.+}}, %{{.+}}, %[[WRITE_ROWS]] :
// CHECK-NEXT: %[[FILL:.+]] = torch.constant.float 0.000000e+00
// CHECK:      %[[K_PADDED:.+]] = torch.aten.constant_pad_nd %arg3, %{{.+}}, %[[FILL]] : {{.*}} -> !torch.vtensor<[2,2,14,8],f32>
// CHECK-NEXT: %[[K_BUFFER:.+]] = torch.aten.index_put.hacked_twin %[[K_PADDED]], %[[INDICES]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[2,2,14,8],f32>
// CHECK:      %[[V_BUFFER:.+]] = torch.aten.index_put.hacked_twin %{{.+}}, %[[INDICES]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[2,2,14,8],f32>
// CHECK-NOT:  torch.aten.slice.Tensor
// CHECK:      %[[ROWS:.+]] = torch.aten.view {{.*}} -> !torch.vtensor<[1,1,14,1],si64>
// CHECK:      %[[TOKENS:.+]] = torch.aten.view %[[ATTENDED_ROWS]], {{.*}} -> !torch.vtensor<[2,1,1,1],si64>
// CHECK-NEXT: %[[IS_TOKEN_ROW:.+]] = torch.aten.lt.Tensor %[[ROWS]], %[[TOKENS]] : {{.*}} -> !torch.vtensor<[2,1,14,1],i1>
// CHECK-NEXT: %[[NO_TOKEN:.+]] = torch.constant.float 0.000000e+00
// CHECK-NEXT: %[[KEYS:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[K_BUFFER]], %[[NO_TOKEN]] : {{.*}} -> !torch.vtensor<[2,2,14,8],f32>
// CHECK-NEXT: %[[VALUES:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[V_BUFFER]], %[[NO_TOKEN]] : {{.*}} -> !torch.vtensor<[2,2,14,8],f32>
// CHECK:      %[[K_PRESENT:.+]] = torch.aten.gather %[[K_BUFFER]], %{{.+}}, %[[COMPACT]], %[[FALSE]] : {{.*}} -> !torch.vtensor<[2,2,11,8],f32>
// CHECK:      %[[V_PRESENT:.+]] = torch.aten.gather %[[V_BUFFER]], %{{.+}}, %[[COMPACT]], %[[FALSE]] : {{.*}} -> !torch.vtensor<[2,2,11,8],f32>
// CHECK-NOT:  torch.aten.where.ScalarOther
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %[[KEYS]], %[[VALUES]],
// CHECK:      return %{{.+}}, %[[K_PRESENT]], %[[V_PRESENT]] :
func.func @test_group_query_attention_sliding_window_cache(%query: !torch.vtensor<[2,3,32],f32>, %key: !torch.vtensor<[2,3,16],f32>, %value: !torch.vtensor<[2,3,16],f32>, %past_key: !torch.vtensor<[2,2,11,8],f32>, %past_value: !torch.vtensor<[2,2,11,8],f32>, %seqlens_k: !torch.vtensor<[2],si32>, %total_seq_len: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,11,8],f32>, !torch.vtensor<[2,2,11,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.local_window_size = 5 : si64, torch.onnx.sliding_window_cache = 1 : si64} : (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,2,11,8],f32>, !torch.vtensor<[2,2,11,8],f32>, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,11,8],f32>, !torch.vtensor<[2,2,11,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,11,8],f32>, !torch.vtensor<[2,2,11,8],f32>
}

// -----

// CHECK-LABEL: func.func @test_group_query_attention_int8_per_tensor
// CHECK:      %[[K_SCALE:.+]] = torch.aten.view %arg7, {{.*}} -> !torch.vtensor<[1,1,1,1],f32>
// CHECK:      %[[ZERO:.+]] = torch.constant.float 0.000000e+00
// CHECK:      %[[IS_NONZERO:.+]] = torch.aten.ne.Scalar %[[K_SCALE]], %[[ZERO]] :
// CHECK:      %[[ONE:.+]] = torch.constant.float 1.000000e+00
// CHECK:      %[[SAFE_SCALE:.+]] = torch.aten.where.ScalarOther %[[IS_NONZERO]], %[[K_SCALE]], %[[ONE]] :
// CHECK:      %[[INV_SCALE:.+]] = torch.aten.reciprocal %[[SAFE_SCALE]] :
// CHECK:      %[[SCALED:.+]] = torch.aten.mul.Tensor %{{.+}}, %[[INV_SCALE]] : !torch.vtensor<[2,2,3,8],f32>
// CHECK:      %[[ROUNDED:.+]] = torch.aten.round %[[SCALED]] :
// CHECK:      %[[MIN:.+]] = torch.constant.int -128
// CHECK:      %[[MAX:.+]] = torch.constant.int 127
// CHECK:      %[[CLAMPED:.+]] = torch.aten.clamp %[[ROUNDED]], %[[MIN]], %[[MAX]] :
// CHECK:      %[[K_NEW:.+]] = torch.aten.to.dtype %[[CLAMPED]], {{.*}} -> !torch.vtensor<[2,2,3,8],si8>
// CHECK:      %[[K_CACHE:.+]] = torch.aten.index_put.hacked_twin %{{.+}}, %{{.+}}, %[[K_NEW]], %{{.+}} : {{.*}} -> !torch.vtensor<[2,2,9,8],si8>
// CHECK:      %[[K_STORED:.+]] = torch.aten.to.dtype %[[K_CACHE]], {{.*}} -> !torch.vtensor<[2,2,9,8],f32>
// CHECK-NEXT: %[[KEYS:.+]] = torch.aten.mul.Tensor %[[K_STORED]], %[[K_SCALE]] : !torch.vtensor<[2,2,9,8],f32>
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %[[KEYS]],
// CHECK:      return %{{.+}}, %[[K_CACHE]], %{{.+}} :
func.func @test_group_query_attention_int8_per_tensor(%query: !torch.vtensor<[2,3,32],f32>, %key: !torch.vtensor<[2,3,16],f32>, %value: !torch.vtensor<[2,3,16],f32>, %past_key: !torch.vtensor<[2,2,6,8],si8>, %past_value: !torch.vtensor<[2,2,6,8],si8>, %seqlens_k: !torch.vtensor<[2],si32>, %total_seq_len: !torch.vtensor<[1],si32>, %k_scale: !torch.vtensor<[1],f32>, %v_scale: !torch.vtensor<[1],f32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],si8>, !torch.vtensor<[2,2,9,8],si8>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %none = torch.constant.none
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len, %none, %none, %none, %none, %none, %k_scale, %v_scale) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.k_quant_type = "PER_TENSOR", torch.onnx.v_quant_type = "PER_TENSOR", torch.onnx.kv_cache_bit_width = 8 : si64} : (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,2,6,8],si8>, !torch.vtensor<[2,2,6,8],si8>, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],si8>, !torch.vtensor<[2,2,9,8],si8>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],si8>, !torch.vtensor<[2,2,9,8],si8>
}

// -----

// The 4-bit caches stay packed: only the new rows are packed and written, and
// attention unpacks the whole growing cache.
// CHECK-LABEL: func.func @test_group_query_attention_int4_per_channel
// CHECK:      %[[K_SCALE:.+]] = torch.aten.view %arg7, {{.*}} -> !torch.vtensor<[1,2,1,8],f32>
// CHECK:      %[[MIN:.+]] = torch.constant.int -8
// CHECK:      %[[MAX:.+]] = torch.constant.int 7
// CHECK:      %[[CLAMPED:.+]] = torch.aten.clamp %{{.+}}, %[[MIN]], %[[MAX]] :
// CHECK:      %[[BIAS:.+]] = torch.constant.float 8.000000e+00
// CHECK:      %[[BIASED:.+]] = torch.aten.add.Scalar %[[CLAMPED]], %[[BIAS]],
// CHECK:      %[[K_NEW:.+]] = torch.aten.to.dtype %[[BIASED]], {{.*}} -> !torch.vtensor<[2,2,3,8],ui8>
// CHECK:      %[[K_PAST:.+]] = torch.aten.constant_pad_nd %arg3, {{.*}} -> !torch.vtensor<[2,2,9,4],ui8>
// CHECK:      %[[PAIRS:.+]] = torch.aten.unflatten.int %[[K_NEW]], {{.*}} -> !torch.vtensor<[2,2,3,4,2],ui8>
// CHECK:      %[[SHIFTS:.+]] = torch.vtensor.literal(dense<[0, 4]> : tensor<2xui8>)
// CHECK:      torch.aten.bitwise_left_shift.Tensor %[[PAIRS]], %[[SHIFTS]] :
// CHECK:      %[[K_NEW_PACKED:.+]] = torch.aten.bitwise_or.Tensor {{.*}} -> !torch.vtensor<[2,2,3,4],ui8>
// CHECK-NEXT: %[[K_CACHE:.+]] = torch.aten.index_put.hacked_twin %[[K_PAST]], %{{.+}}, %[[K_NEW_PACKED]], %{{.+}} : {{.*}} -> !torch.vtensor<[2,2,9,4],ui8>
// CHECK:      %[[K_BYTES:.+]] = torch.aten.unsqueeze %[[K_CACHE]], {{.*}} -> !torch.vtensor<[2,2,9,4,1],ui8>
// CHECK:      torch.aten.bitwise_right_shift.Tensor %[[K_BYTES]], {{.*}} -> !torch.vtensor<[2,2,9,4,2],ui8>
// CHECK:      %[[UNBIAS:.+]] = torch.constant.float 8.000000e+00
// CHECK:      %[[K_VALUES:.+]] = torch.aten.sub.Scalar %{{.+}}, %[[UNBIAS]], {{.*}} -> !torch.vtensor<[2,2,9,8],f32>
// CHECK:      torch.aten.mul.Tensor %[[K_VALUES]], %[[K_SCALE]] :
// CHECK:      return %{{.+}}, %[[K_CACHE]], %{{.+}} :
func.func @test_group_query_attention_int4_per_channel(%query: !torch.vtensor<[2,3,32],f32>, %key: !torch.vtensor<[2,3,16],f32>, %value: !torch.vtensor<[2,3,16],f32>, %past_key: !torch.vtensor<[2,2,6,4],ui8>, %past_value: !torch.vtensor<[2,2,6,4],ui8>, %seqlens_k: !torch.vtensor<[2],si32>, %total_seq_len: !torch.vtensor<[1],si32>, %k_scale: !torch.vtensor<[16],f32>, %v_scale: !torch.vtensor<[16],f32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,4],ui8>, !torch.vtensor<[2,2,9,4],ui8>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %none = torch.constant.none
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len, %none, %none, %none, %none, %none, %k_scale, %v_scale) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.k_quant_type = "PER_CHANNEL", torch.onnx.v_quant_type = "PER_CHANNEL", torch.onnx.kv_cache_bit_width = 4 : si64} : (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,2,6,4],ui8>, !torch.vtensor<[2,2,6,4],ui8>, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[16],f32>, !torch.vtensor<[16],f32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,4],ui8>, !torch.vtensor<[2,2,9,4],ui8>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,4],ui8>, !torch.vtensor<[2,2,9,4],ui8>
}

// -----

// A fixed-capacity 4-bit cache: the new rows are packed and written in place,
// and attention unpacks only its first total_sequence_length rows. A quantized
// cache holds no NaN, so attention reads its rows as they are.
// CHECK-LABEL: func.func @test_group_query_attention_int4_fixed_capacity
// CHECK:      %[[FALSE:.+]] = torch.constant.bool false
// CHECK-NEXT: %[[ZERO:.+]] = torch.constant.int 0{{$}}
// CHECK:      %[[TOTAL_SEQ_LEN:.+]] = torch.aten.select.int %arg6, %[[ZERO]], %[[ZERO]] :
// CHECK:      %[[K_SCALE:.+]] = torch.aten.view %arg7, {{.*}} -> !torch.vtensor<[1,2,1,8],f32>
// CHECK-NOT:  torch.aten.constant_pad_nd
// CHECK:      %[[K_CACHE:.+]] = torch.aten.index_put.hacked_twin %arg3, %[[INDICES:[^ ,]+]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[2,2,8,4],ui8>
// CHECK:      %[[V_CACHE:.+]] = torch.aten.index_put.hacked_twin %arg4, %[[INDICES]], %{{.+}}, %[[FALSE]] : {{.*}} -> !torch.vtensor<[2,2,8,4],ui8>
// CHECK-NEXT: %[[TOTAL_LEN:.+]] = torch.aten.item %[[TOTAL_SEQ_LEN]] :
// CHECK:      %[[K_ROWS:.+]] = torch.aten.slice.Tensor %[[K_CACHE]], %{{.+}}, %[[ZERO]], %[[TOTAL_LEN]], %{{.+}} : {{.*}} -> !torch.vtensor<[2,2,?,4],ui8>
// CHECK:      %[[V_ROWS:.+]] = torch.aten.slice.Tensor %[[V_CACHE]], %{{.+}}, %[[ZERO]], %[[TOTAL_LEN]], %{{.+}} : {{.*}} -> !torch.vtensor<[2,2,?,4],ui8>
// CHECK:      %[[K_BYTES:.+]] = torch.aten.unsqueeze %[[K_ROWS]], {{.*}} -> !torch.vtensor<[2,2,?,4,1],ui8>
// CHECK:      torch.aten.bitwise_right_shift.Tensor %[[K_BYTES]], {{.*}} -> !torch.vtensor<[2,2,?,4,2],ui8>
// CHECK:      %[[V_BYTES:.+]] = torch.aten.unsqueeze %[[V_ROWS]], {{.*}} -> !torch.vtensor<[2,2,?,4,1],ui8>
// CHECK:      %[[K_VALUES:.+]] = torch.aten.sub.Scalar {{.*}} -> !torch.vtensor<[2,2,?,8],f32>
// CHECK-NEXT: %[[KEYS:.+]] = torch.aten.mul.Tensor %[[K_VALUES]], %[[K_SCALE]] :
// CHECK-NOT:  torch.aten.where.ScalarOther
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %[[KEYS]],
// CHECK:      return %{{.+}}, %[[K_CACHE]], %[[V_CACHE]] :
func.func @test_group_query_attention_int4_fixed_capacity(%query: !torch.vtensor<[2,1,32],f32>, %key: !torch.vtensor<[2,1,16],f32>, %value: !torch.vtensor<[2,1,16],f32>, %past_key: !torch.vtensor<[2,2,8,4],ui8>, %past_value: !torch.vtensor<[2,2,8,4],ui8>, %seqlens_k: !torch.vtensor<[2],si32>, %total_seq_len: !torch.vtensor<[1],si32>, %k_scale: !torch.vtensor<[16],f32>, %v_scale: !torch.vtensor<[16],f32>) -> (!torch.vtensor<[2,1,32],f32>, !torch.vtensor<[2,2,8,4],ui8>, !torch.vtensor<[2,2,8,4],ui8>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %none = torch.constant.none
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len, %none, %none, %none, %none, %none, %k_scale, %v_scale) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.k_quant_type = "PER_CHANNEL", torch.onnx.v_quant_type = "PER_CHANNEL", torch.onnx.kv_cache_bit_width = 4 : si64} : (!torch.vtensor<[2,1,32],f32>, !torch.vtensor<[2,1,16],f32>, !torch.vtensor<[2,1,16],f32>, !torch.vtensor<[2,2,8,4],ui8>, !torch.vtensor<[2,2,8,4],ui8>, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[16],f32>, !torch.vtensor<[16],f32>) -> (!torch.vtensor<[2,1,32],f32>, !torch.vtensor<[2,2,8,4],ui8>, !torch.vtensor<[2,2,8,4],ui8>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,1,32],f32>, !torch.vtensor<[2,2,8,4],ui8>, !torch.vtensor<[2,2,8,4],ui8>
}

// -----

// With k_quant_type NONE, onnxruntime keeps a float cache and ignores
// v_quant_type, k_scale and v_scale.
// CHECK-LABEL: func.func @test_group_query_attention_unquantized_with_scales
// CHECK:      torch.constant.none
// CHECK-NOT:  {{%arg7|%arg8|torch.aten.round}}
// CHECK:      %[[K_CACHE:.+]] = torch.aten.index_put.hacked_twin {{.*}} -> !torch.vtensor<[2,2,9,8],f32>
// CHECK-NOT:  {{%arg7|%arg8|torch.aten.round}}
// CHECK:      %[[V_CACHE:.+]] = torch.aten.index_put.hacked_twin {{.*}} -> !torch.vtensor<[2,2,9,8],f32>
// CHECK:      %[[IS_TOKEN_ROW:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[2,1,9,1],i1>
// CHECK-NEXT: %[[NO_TOKEN:.+]] = torch.constant.float 0.000000e+00
// CHECK-NEXT: %[[K_ATTENDED:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[K_CACHE]], %[[NO_TOKEN]] :
// CHECK-NEXT: %[[V_ATTENDED:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[V_CACHE]], %[[NO_TOKEN]] :
// CHECK-NOT:  {{%arg7|%arg8|torch.aten.round}}
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %[[K_ATTENDED]], %[[V_ATTENDED]],
// CHECK-NOT:  {{%arg7|%arg8|torch.aten.round}}
// CHECK:      return %{{.+}}, %[[K_CACHE]], %[[V_CACHE]] :
func.func @test_group_query_attention_unquantized_with_scales(%query: !torch.vtensor<[2,3,32],f32>, %key: !torch.vtensor<[2,3,16],f32>, %value: !torch.vtensor<[2,3,16],f32>, %past_key: !torch.vtensor<[2,2,6,8],f32>, %past_value: !torch.vtensor<[2,2,6,8],f32>, %seqlens_k: !torch.vtensor<[2],si32>, %total_seq_len: !torch.vtensor<[1],si32>, %k_scale: !torch.vtensor<[1],f32>, %v_scale: !torch.vtensor<[1],f32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %none = torch.constant.none
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len, %none, %none, %none, %none, %none, %k_scale, %v_scale) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.k_quant_type = "NONE", torch.onnx.v_quant_type = "PER_TENSOR"} : (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[1],f32>, !torch.vtensor<[1],f32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>
}

// -----

// softcap applies before the mask, so masked scores stay -inf. The 8 query
// heads share 2 KV heads, so the matmuls read the 4 query heads of each KV
// head as one sequence of 4 * 3 rows.
// CHECK-LABEL: func.func @test_group_query_attention_softcap
// CHECK:      %[[K_CACHE:.+]] = torch.aten.index_put.hacked_twin {{.*}} -> !torch.vtensor<[2,2,9,8],f32>
// CHECK:      %[[V_CACHE:.+]] = torch.aten.index_put.hacked_twin {{.*}} -> !torch.vtensor<[2,2,9,8],f32>
// CHECK:      %[[IS_TOKEN_ROW:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[2,1,9,1],i1>
// CHECK-NEXT: %[[NO_TOKEN:.+]] = torch.constant.float 0.000000e+00
// CHECK-NEXT: %[[K_ATTENDED:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[K_CACHE]], %[[NO_TOKEN]] :
// CHECK-NEXT: %[[V_ATTENDED:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[V_CACHE]], %[[NO_TOKEN]] :
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[2,1,3,9],i1>
// CHECK:      %[[ROW_DIM:.+]] = torch.constant.int 2{{$}}
// CHECK-NEXT: %[[CHANNEL_DIM:.+]] = torch.constant.int 3{{$}}
// CHECK-NEXT: %[[KEYS_T:.+]] = torch.aten.transpose.int %[[K_ATTENDED]], %[[ROW_DIM]], %[[CHANNEL_DIM]] : {{.*}} -> !torch.vtensor<[2,2,8,9],f32>
// CHECK-NEXT: %[[HEAD_DIM:.+]] = torch.constant.int 1{{$}}
// CHECK-NEXT: %[[KV_HEADS:.+]] = torch.constant.int 2{{$}}
// CHECK-NEXT: %[[GROUPS:.+]] = torch.constant.int 4{{$}}
// CHECK-NEXT: %[[HEAD_SIZES:.+]] = torch.prim.ListConstruct %[[KV_HEADS]], %[[GROUPS]] :
// CHECK-NEXT: %[[Q_SPLIT:.+]] = torch.aten.unflatten.int %{{.+}}, %[[HEAD_DIM]], %[[HEAD_SIZES]] : !torch.vtensor<[2,8,3,8],f32>, {{.*}} -> !torch.vtensor<[2,2,4,3,8],f32>
// CHECK-NEXT: %[[GROUP_DIM:.+]] = torch.constant.int 2{{$}}
// CHECK-NEXT: %[[SEQUENCE_DIM:.+]] = torch.constant.int 3{{$}}
// CHECK-NEXT: %[[Q_GROUPED:.+]] = torch.aten.flatten.using_ints %[[Q_SPLIT]], %[[GROUP_DIM]], %[[SEQUENCE_DIM]] : {{.*}} -> !torch.vtensor<[2,2,12,8],f32>
// CHECK-NEXT: %[[GROUPED_QK:.+]] = torch.aten.matmul %[[Q_GROUPED]], %[[KEYS_T]] : {{.*}} -> !torch.vtensor<[2,2,12,9],f32>
// CHECK-NEXT: %[[GROUPED_DIM:.+]] = torch.constant.int 2{{$}}
// CHECK-NEXT: %[[ROW_GROUPS:.+]] = torch.constant.int 4{{$}}
// CHECK-NEXT: %[[ROW_SEQUENCE:.+]] = torch.constant.int 3{{$}}
// CHECK-NEXT: %[[ROW_SIZES:.+]] = torch.prim.ListConstruct %[[ROW_GROUPS]], %[[ROW_SEQUENCE]] :
// CHECK-NEXT: %[[QK_SPLIT:.+]] = torch.aten.unflatten.int %[[GROUPED_QK]], %[[GROUPED_DIM]], %[[ROW_SIZES]] : {{.*}} -> !torch.vtensor<[2,2,4,3,9],f32>
// CHECK-NEXT: %[[KV_HEAD_DIM:.+]] = torch.constant.int 1{{$}}
// CHECK-NEXT: %[[SPLIT_GROUP_DIM:.+]] = torch.constant.int 2{{$}}
// CHECK-NEXT: %[[QK:.+]] = torch.aten.flatten.using_ints %[[QK_SPLIT]], %[[KV_HEAD_DIM]], %[[SPLIT_GROUP_DIM]] : {{.*}} -> !torch.vtensor<[2,8,3,9],f32>
// CHECK:      %[[SCALE:.+]] = torch.constant.float 0.35355338454246521
// CHECK:      %[[SCORES:.+]] = torch.aten.mul.Scalar %[[QK]], %[[SCALE]] :
// CHECK:      %[[SOFTCAP:.+]] = torch.constant.float 2.500000e+00
// CHECK:      %[[CAPPED:.+]] = torch.aten.div.Scalar %[[SCORES]], %[[SOFTCAP]] :
// CHECK:      %[[TANH:.+]] = torch.aten.tanh %[[CAPPED]] :
// CHECK:      %[[SOFTCAPPED:.+]] = torch.aten.mul.Scalar %[[TANH]], %[[SOFTCAP]] :
// CHECK:      %[[NEG_INF:.+]] = torch.constant.float 0xFFF0000000000000
// CHECK:      %[[MASKED:.+]] = torch.aten.where.ScalarOther %[[VALID]], %[[SOFTCAPPED]], %[[NEG_INF]] :
// CHECK:      %[[PROBABILITIES:.+]] = torch.aten.softmax.int %[[MASKED]],
// CHECK:      %[[P_SPLIT:.+]] = torch.aten.unflatten.int %[[PROBABILITIES]], {{.*}} -> !torch.vtensor<[2,2,4,3,9],f32>
// CHECK:      %[[P_GROUPED:.+]] = torch.aten.flatten.using_ints %[[P_SPLIT]], {{.*}} -> !torch.vtensor<[2,2,12,9],f32>
// CHECK:      %[[GROUPED_ATTENTION:.+]] = torch.aten.matmul %[[P_GROUPED]], %[[V_ATTENDED]] : {{.*}} -> !torch.vtensor<[2,2,12,8],f32>
// CHECK:      %[[ATTENTION_SPLIT:.+]] = torch.aten.unflatten.int %[[GROUPED_ATTENTION]], {{.*}} -> !torch.vtensor<[2,2,4,3,8],f32>
// CHECK:      torch.aten.flatten.using_ints %[[ATTENTION_SPLIT]], {{.*}} -> !torch.vtensor<[2,8,3,8],f32>
// CHECK-NOT:  torch.aten.scaled_dot_product_attention
// CHECK:      return %{{.+}}, %[[K_CACHE]], %[[V_CACHE]] :
func.func @test_group_query_attention_softcap(%query: !torch.vtensor<[2,3,64],f32>, %key: !torch.vtensor<[2,3,16],f32>, %value: !torch.vtensor<[2,3,16],f32>, %past_key: !torch.vtensor<[2,2,6,8],f32>, %past_value: !torch.vtensor<[2,2,6,8],f32>, %seqlens_k: !torch.vtensor<[2],si32>, %total_seq_len: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,64],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 8 : si64, torch.onnx.softcap = 2.500000e+00 : f32} : (!torch.vtensor<[2,3,64],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,64],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,3,64],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>
}

// -----

// head_sink adds exp(sink) to the softmax denominator. The shift
// max(row max, sink) keeps the exponentials finite.
// CHECK-LABEL: func.func @test_group_query_attention_head_sink
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[2,1,3,9],i1>
// CHECK-NEXT: %[[NONE:.+]] = torch.constant.none
// CHECK-NEXT: %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK:      %[[MASKED:.+]] = torch.aten.where.ScalarOther %[[VALID]], {{.*}} -> !torch.vtensor<[2,4,3,9],f32>
// CHECK-NEXT: %[[LAST_DIM:.+]] = torch.constant.int 3{{$}}
// CHECK-NEXT: %[[LAST_DIMS:.+]] = torch.prim.ListConstruct %[[LAST_DIM]] :
// CHECK-NEXT: %[[KEEP_DIM:.+]] = torch.constant.bool true
// CHECK-NEXT: %[[ROW_MAX:.+]] = torch.aten.amax %[[MASKED]], %[[LAST_DIMS]], %[[KEEP_DIM]] : {{.*}} -> !torch.vtensor<[2,4,3,1],f32>
// CHECK:      %[[SINK:.+]] = torch.aten.view %arg7, {{.*}} -> !torch.vtensor<[1,4,1,1],f32>
// CHECK-NEXT: %[[SHIFT:.+]] = torch.aten.maximum %[[ROW_MAX]], %[[SINK]] : {{.*}} -> !torch.vtensor<[2,4,3,1],f32>
// CHECK-NEXT: %[[SHIFTED:.+]] = torch.aten.sub.Tensor %[[MASKED]], %[[SHIFT]], %[[ONE]] :
// CHECK-NEXT: %[[EXPS:.+]] = torch.aten.exp %[[SHIFTED]] :
// CHECK-NEXT: %[[SUM:.+]] = torch.aten.sum.dim_IntList %[[EXPS]], %[[LAST_DIMS]], %[[KEEP_DIM]], %[[NONE]] : {{.*}} -> !torch.vtensor<[2,4,3,1],f32>
// CHECK-NEXT: %[[SHIFTED_SINK:.+]] = torch.aten.sub.Tensor %[[SINK]], %[[SHIFT]], %[[ONE]] :
// CHECK-NEXT: %[[SINK_EXP:.+]] = torch.aten.exp %[[SHIFTED_SINK]] :
// CHECK-NEXT: %[[DENOMINATOR:.+]] = torch.aten.add.Tensor %[[SUM]], %[[SINK_EXP]], %[[ONE]] :
// CHECK-NEXT: %[[PROBABILITIES:.+]] = torch.aten.div.Tensor %[[EXPS]], %[[DENOMINATOR]] : {{.*}} -> !torch.vtensor<[2,4,3,9],f32>
// CHECK:      torch.aten.unflatten.int %[[PROBABILITIES]],
func.func @test_group_query_attention_head_sink(%query: !torch.vtensor<[2,3,32],f32>, %key: !torch.vtensor<[2,3,16],f32>, %value: !torch.vtensor<[2,3,16],f32>, %past_key: !torch.vtensor<[2,2,6,8],f32>, %past_value: !torch.vtensor<[2,2,6,8],f32>, %seqlens_k: !torch.vtensor<[2],si32>, %total_seq_len: !torch.vtensor<[1],si32>, %head_sink: !torch.vtensor<[4],f32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %none = torch.constant.none
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len, %none, %none, %none, %none, %head_sink) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.none, !torch.vtensor<[4],f32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>
}

// -----

// CHECK-LABEL: func.func @test_group_query_attention_local_window_size
// CHECK:      %[[COLUMNS:.+]] = torch.aten.view {{.*}} -> !torch.vtensor<[1,1,1,9],si64>
// CHECK:      %[[VISIBLE_END:.+]] = torch.aten.minimum
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor %[[COLUMNS]], %[[VISIBLE_END]] :
// CHECK:      %[[WINDOW:.+]] = torch.constant.int 5{{$}}
// CHECK:      %[[WINDOW_START:.+]] = torch.aten.sub.Scalar %[[VISIBLE_END]], %[[WINDOW]],
// CHECK:      %[[IN_WINDOW:.+]] = torch.aten.ge.Tensor %[[COLUMNS]], %[[WINDOW_START]] :
// CHECK:      %[[MASK:.+]] = torch.aten.logical_and %[[VALID]], %[[IN_WINDOW]] : {{.*}} -> !torch.vtensor<[2,1,3,9],i1>
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %{{.+}}, %{{.+}}, %[[MASK]],
func.func @test_group_query_attention_local_window_size(%query: !torch.vtensor<[2,3,32],f32>, %key: !torch.vtensor<[2,3,16],f32>, %value: !torch.vtensor<[2,3,16],f32>, %past_key: !torch.vtensor<[2,2,6,8],f32>, %past_value: !torch.vtensor<[2,2,6,8],f32>, %seqlens_k: !torch.vtensor<[2],si32>, %total_seq_len: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.local_window_size = 5 : si64} : (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>
}

// -----

// Without causal, every query reads the first total length rows, so the mask
// has one query row.
// CHECK-LABEL: func.func @test_group_query_attention_non_causal
// CHECK:      %[[TOTAL:.+]] = torch.aten.add.Scalar {{.*}} -> !torch.vtensor<[2],si64>
// CHECK:      %[[COLUMNS:.+]] = torch.aten.view {{.*}} -> !torch.vtensor<[1,1,1,9],si64>
// CHECK:      %[[VISIBLE_END:.+]] = torch.aten.view %[[TOTAL]], {{.*}} -> !torch.vtensor<[2,1,1,1],si64>
// CHECK-NOT:  torch.aten.minimum
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor %[[COLUMNS]], %[[VISIBLE_END]] : {{.*}} -> !torch.vtensor<[2,1,1,9],i1>
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %{{.+}}, %{{.+}}, %[[VALID]],
func.func @test_group_query_attention_non_causal(%query: !torch.vtensor<[2,3,32],f32>, %key: !torch.vtensor<[2,3,16],f32>, %value: !torch.vtensor<[2,3,16],f32>, %past_key: !torch.vtensor<[2,2,6,8],f32>, %past_value: !torch.vtensor<[2,2,6,8],f32>, %seqlens_k: !torch.vtensor<[2],si32>, %total_seq_len: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.causal = 0 : si64} : (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>
}

// -----

// Empty key and value add no rows: the past already holds all
// total_sequence_length rows and is returned as the present cache unchanged.
// Attention reads its first total_sequence_length rows, as 0 past the tokens
// of each batch entry, so that a NaN in a masked row does not reach the
// output.
// CHECK-LABEL: func.func @test_group_query_attention_shared_kv
// CHECK-NOT:  torch.aten.unflatten.int %arg1,
// CHECK:      %[[ZERO:.+]] = torch.constant.int 0{{$}}
// CHECK:      %[[TOTAL_SEQ_LEN:.+]] = torch.aten.select.int %arg6, %[[ZERO]], %[[ZERO]] :
// CHECK:      %[[TOTAL:.+]] = torch.aten.add.Scalar {{.*}} -> !torch.vtensor<[2],si64>
// CHECK:      %[[TOTAL_LEN:.+]] = torch.aten.item %[[TOTAL_SEQ_LEN]] :
// CHECK-NEXT: %[[ROW_DIM:.+]] = torch.constant.int 2{{$}}
// CHECK-NEXT: %[[STEP:.+]] = torch.constant.int 1{{$}}
// CHECK-NEXT: %[[K_ROWS:.+]] = torch.aten.slice.Tensor %arg3, %[[ROW_DIM]], %[[ZERO]], %[[TOTAL_LEN]], %[[STEP]] : {{.*}} -> !torch.vtensor<[2,2,?,8],f32>
// CHECK:      %[[V_ROWS:.+]] = torch.aten.slice.Tensor %arg4, %{{.+}}, %[[ZERO]], %[[TOTAL_LEN]], %{{.+}} : {{.*}} -> !torch.vtensor<[2,2,?,8],f32>
// CHECK:      %[[ROWS:.+]] = torch.aten.arange %[[TOTAL_LEN]],
// CHECK:      %[[ROWS_4D:.+]] = torch.aten.view %[[ROWS]], {{.*}} -> !torch.vtensor<[1,1,?,1],si64>
// CHECK:      %[[TOKENS:.+]] = torch.aten.view %[[TOTAL]], {{.*}} -> !torch.vtensor<[2,1,1,1],si64>
// CHECK-NEXT: %[[IS_TOKEN_ROW:.+]] = torch.aten.lt.Tensor %[[ROWS_4D]], %[[TOKENS]] : {{.*}} -> !torch.vtensor<[2,1,?,1],i1>
// CHECK-NEXT: %[[NO_TOKEN:.+]] = torch.constant.float 0.000000e+00
// CHECK-NEXT: %[[KEYS:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[K_ROWS]], %[[NO_TOKEN]] : {{.*}} -> !torch.vtensor<[2,2,?,8],f32>
// CHECK-NEXT: %[[VALUES:.+]] = torch.aten.where.ScalarOther %[[IS_TOKEN_ROW]], %[[V_ROWS]], %[[NO_TOKEN]] : {{.*}} -> !torch.vtensor<[2,2,?,8],f32>
// CHECK:      %[[COLUMNS:.+]] = torch.aten.view %[[ROWS]], {{.*}} -> !torch.vtensor<[1,1,1,?],si64>
// CHECK-NOT:  torch.aten.index_put
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %[[KEYS]], %[[VALUES]], {{.*}} -> !torch.vtensor<[2,4,3,8],f32>
// CHECK:      return %{{.+}}, %arg3, %arg4 :
func.func @test_group_query_attention_shared_kv(%query: !torch.vtensor<[2,3,32],f32>, %key: !torch.vtensor<[2,0,16],f32>, %value: !torch.vtensor<[2,0,16],f32>, %past_key: !torch.vtensor<[2,2,6,8],f32>, %past_value: !torch.vtensor<[2,2,6,8],f32>, %seqlens_k: !torch.vtensor<[2],si32>, %total_seq_len: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2,2,6,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,0,16],f32>, !torch.vtensor<[2,0,16],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2,2,6,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,6,8],f32>, !torch.vtensor<[2,2,6,8],f32>
}

// -----

// CHECK-LABEL: func.func @test_group_query_attention_no_past
// CHECK:      %[[K_HEADS:.+]] = torch.aten.unflatten.int %arg1,
// CHECK:      %[[K:.+]] = torch.aten.transpose.int %[[K_HEADS]], {{.*}} -> !torch.vtensor<[2,2,3,8],f32>
// CHECK:      %[[V_HEADS:.+]] = torch.aten.unflatten.int %arg2,
// CHECK:      %[[V:.+]] = torch.aten.transpose.int %[[V_HEADS]], {{.*}} -> !torch.vtensor<[2,2,3,8],f32>
// CHECK-NOT:  torch.aten.scatter.src
// CHECK:      %[[COLUMNS:.+]] = torch.aten.view {{.*}} -> !torch.vtensor<[1,1,1,3],si64>
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor %[[COLUMNS]], {{.*}} -> !torch.vtensor<[2,1,3,3],i1>
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %[[K]], %[[V]], %[[VALID]],
// CHECK:      return %{{.+}}, %[[K]], %[[V]] :
func.func @test_group_query_attention_no_past(%query: !torch.vtensor<[2,3,32],f32>, %key: !torch.vtensor<[2,3,16],f32>, %value: !torch.vtensor<[2,3,16],f32>, %seqlens_k: !torch.vtensor<[2],si32>, %total_seq_len: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,3,8],f32>, !torch.vtensor<[2,2,3,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %none = torch.constant.none
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %none, %none, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,3,16],f32>, !torch.none, !torch.none, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,3,8],f32>, !torch.vtensor<[2,2,3,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,3,8],f32>, !torch.vtensor<[2,2,3,8],f32>
}

// -----

// qk_output 1 reports the scaled scores, with masked ones as 0, over the
// total_sequence_length = 7 rows of the 9-row cache that attention reads.
// CHECK-LABEL: func.func @test_group_query_attention_qk_output_before_softmax
// CHECK:      %[[ZERO_INT:.+]] = torch.constant.int 0{{$}}
// CHECK:      %[[TOTAL_SEQ_LEN:.+]] = torch.aten.select.int %arg6, %[[ZERO_INT]], %[[ZERO_INT]] :
// CHECK:      %[[TOTAL_LEN:.+]] = torch.aten.item %[[TOTAL_SEQ_LEN]] :
// CHECK:      %[[KEYS:.+]] = torch.aten.slice.Tensor %{{.+}}, %{{.+}}, %[[ZERO_INT]], %[[TOTAL_LEN]], %{{.+}} : {{.*}} -> !torch.vtensor<[2,2,?,8],f32>
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[2,1,3,?],i1>
// CHECK:      %[[SCORES:.+]] = torch.aten.mul.Scalar {{.*}} -> !torch.vtensor<[2,4,3,?],f32>
// CHECK:      %[[ZERO:.+]] = torch.constant.float 0.000000e+00
// CHECK:      %[[QK_ALL:.+]] = torch.aten.where.ScalarOther %[[VALID]], %[[SCORES]], %[[ZERO]] :
// CHECK:      %[[NEG_INF:.+]] = torch.constant.float 0xFFF0000000000000
// CHECK:      %[[MASKED:.+]] = torch.aten.where.ScalarOther %[[VALID]], %[[SCORES]], %[[NEG_INF]] :
// CHECK:      torch.aten.softmax.int %[[MASKED]],
// CHECK-NOT:  torch.aten.slice.Tensor
// CHECK:      %[[QK:.+]] = torch.tensor_static_info_cast %[[QK_ALL]] : !torch.vtensor<[2,4,3,?],f32> to !torch.vtensor<[2,4,3,7],f32>
// CHECK:      return %{{.+}}, %{{.+}}, %{{.+}}, %[[QK]] :
func.func @test_group_query_attention_qk_output_before_softmax(%query: !torch.vtensor<[2,3,32],f32>, %key: !torch.vtensor<[2,3,16],f32>, %value: !torch.vtensor<[2,3,16],f32>, %past_key: !torch.vtensor<[2,2,9,8],f32>, %past_value: !torch.vtensor<[2,2,9,8],f32>, %seqlens_k: !torch.vtensor<[2],si32>, %total_seq_len: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,4,3,7],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:4 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.qk_output = 1 : si64} : (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,3,16],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,4,3,7],f32>)
  return %0#0, %0#1, %0#2, %0#3 : !torch.vtensor<[2,3,32],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,2,9,8],f32>, !torch.vtensor<[2,4,3,7],f32>
}

// -----

// The windowed cache drops capacity - local_window_size + 1 rows at a time, so
// a dynamic capacity is checked against local_window_size at runtime.
// CHECK-LABEL: func.func @test_group_query_attention_sliding_window_cache_dynamic
// CHECK:      %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK:      %[[SEQ_DIM:.+]] = torch.constant.int 1{{$}}
// CHECK-NEXT: %[[SEQ:.+]] = torch.aten.size.int %arg0, %[[SEQ_DIM]] :
// CHECK:      %[[PAST:.+]] = torch.aten.clamp_min
// CHECK:      %[[ROW_DIM:.+]] = torch.constant.int 2{{$}}
// CHECK-NEXT: %[[CAPACITY:.+]] = torch.aten.size.int %arg3, %[[ROW_DIM]] :
// CHECK:      %[[WINDOW:.+]] = torch.constant.int 5{{$}}
// CHECK-NEXT: %[[FITS_WINDOW:.+]] = torch.aten.ge.int %[[CAPACITY]], %[[WINDOW]] :
// CHECK-NEXT: torch.runtime.assert %[[FITS_WINDOW]], "expected a past capacity of at least local_window_size with sliding_window_cache"
// CHECK-NEXT: %[[BLOCK_MINUS_ONE:.+]] = torch.aten.sub.int %[[CAPACITY]], %[[WINDOW]] :
// CHECK-NEXT: %[[BLOCK:.+]] = torch.aten.add.int %[[BLOCK_MINUS_ONE]], %[[ONE]] :
// CHECK:      torch.aten.sub.Scalar %[[PAST]], %[[CAPACITY]],
// CHECK:      %[[ROUNDED:.+]] = torch.aten.add.Scalar %{{.+}}, %[[BLOCK_MINUS_ONE]],
// CHECK-NEXT: %[[BLOCKS:.+]] = torch.aten.floor_divide.Scalar %[[ROUNDED]], %[[BLOCK]] :
// CHECK-NEXT: %[[DROPPED:.+]] = torch.aten.mul.Scalar %[[BLOCKS]], %[[BLOCK]] :
// CHECK-NEXT: torch.aten.sub.Tensor %[[PAST]], %[[DROPPED]],
// CHECK:      torch.aten.add.int %[[CAPACITY]], %[[SEQ]] :
// CHECK:      %[[PAD:.+]] = torch.prim.ListConstruct %{{.+}}, %{{.+}}, %{{.+}}, %[[SEQ]] :
// CHECK:      torch.aten.constant_pad_nd %arg3, %[[PAD]], {{.*}} -> !torch.vtensor<[?,2,?,8],f32>
func.func @test_group_query_attention_sliding_window_cache_dynamic(%query: !torch.vtensor<[?,?,32],f32>, %key: !torch.vtensor<[?,?,16],f32>, %value: !torch.vtensor<[?,?,16],f32>, %past_key: !torch.vtensor<[?,2,?,8],f32>, %past_value: !torch.vtensor<[?,2,?,8],f32>, %seqlens_k: !torch.vtensor<[?],si32>, %total_seq_len: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[?,?,32],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?,2,?,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.local_window_size = 5 : si64, torch.onnx.sliding_window_cache = 1 : si64} : (!torch.vtensor<[?,?,32],f32>, !torch.vtensor<[?,?,16],f32>, !torch.vtensor<[?,?,16],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[?,?,32],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?,2,?,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[?,?,32],f32>, !torch.vtensor<[?,2,?,8],f32>, !torch.vtensor<[?,2,?,8],f32>
}

// -----

// A windowed cache counts its tokens from seqlens_k alone, also on the first
// prompt (total_sequence_length == sequence_length), but its rotary positions
// follow the first-prompt rule as in onnxruntime.
// CHECK-LABEL: func.func @test_group_query_attention_sliding_window_cache_rotary
// CHECK:      %[[ZERO:.+]] = torch.constant.int 0{{$}}
// CHECK:      %[[ONE:.+]] = torch.constant.int 1{{$}}
// CHECK:      %[[SEQ_LEN:.+]] = torch.constant.int 2{{$}}
// CHECK:      %[[IS_FIRST_PROMPT:.+]] = torch.aten.eq.Scalar %{{.+}}, %[[SEQ_LEN]] :
// CHECK-NEXT: %[[TOKENS_BEFORE:.+]] = torch.aten.sub.Scalar %{{.+}}, %[[SEQ_LEN]], %[[ONE]] :
// CHECK-NEXT: %[[CACHED:.+]] = torch.aten.clamp_min %[[TOKENS_BEFORE]], %[[ZERO]] :
// CHECK-NEXT: %[[PAST:.+]] = torch.aten.where.ScalarSelf %[[IS_FIRST_PROMPT]], %[[ZERO]], %[[CACHED]] :
// CHECK:      %[[PAST_2D:.+]] = torch.aten.view %[[PAST]], {{.*}} -> !torch.vtensor<[1,1],si64>
// CHECK:      %[[POSITIONS:.+]] = torch.aten.add.Tensor %[[PAST_2D]], %{{.+}}, %[[ONE]] : {{.*}} -> !torch.vtensor<[1,2],si64>
// CHECK:      torch.onnx.rotary_embedding %{{.+}}, %[[POSITIONS]],
// CHECK:      torch.onnx.rotary_embedding %{{.+}}, %[[POSITIONS]],
// CHECK:      %[[CAPACITY:.+]] = torch.constant.int 4{{$}}
// CHECK:      torch.aten.sub.Scalar %[[CACHED]], %[[CAPACITY]],
func.func @test_group_query_attention_sliding_window_cache_rotary(%query: !torch.vtensor<[1,2,64],f32>, %key: !torch.vtensor<[1,2,32],f32>, %value: !torch.vtensor<[1,2,32],f32>, %past_key: !torch.vtensor<[1,2,4,16],f32>, %past_value: !torch.vtensor<[1,2,4,16],f32>, %seqlens_k: !torch.vtensor<[1],si32>, %total_seq_len: !torch.vtensor<[1],si32>, %cos_cache: !torch.vtensor<[8,8],f32>, %sin_cache: !torch.vtensor<[8,8],f32>) -> (!torch.vtensor<[1,2,64],f32>, !torch.vtensor<[1,2,4,16],f32>, !torch.vtensor<[1,2,4,16],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len, %cos_cache, %sin_cache) {torch.onnx.do_rotary = 1 : si64, torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64, torch.onnx.local_window_size = 4 : si64, torch.onnx.sliding_window_cache = 1 : si64} : (!torch.vtensor<[1,2,64],f32>, !torch.vtensor<[1,2,32],f32>, !torch.vtensor<[1,2,32],f32>, !torch.vtensor<[1,2,4,16],f32>, !torch.vtensor<[1,2,4,16],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>, !torch.vtensor<[8,8],f32>, !torch.vtensor<[8,8],f32>) -> (!torch.vtensor<[1,2,64],f32>, !torch.vtensor<[1,2,4,16],f32>, !torch.vtensor<[1,2,4,16],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,2,64],f32>, !torch.vtensor<[1,2,4,16],f32>, !torch.vtensor<[1,2,4,16],f32>
}

// -----

// With a dynamic sequence length, the grouped rows of the explicit scores
// unflatten into [groups, -1], whose sequence size unflatten infers.
// CHECK-LABEL: func.func @test_group_query_attention_softcap_dynamic_seq
// CHECK:      %[[GROUPED_QK:.+]] = torch.aten.matmul {{.*}} -> !torch.vtensor<[1,2,?,?],f32>
// CHECK-NEXT: %[[ROWS_DIM:.+]] = torch.constant.int 2{{$}}
// CHECK-NEXT: %[[GROUPS:.+]] = torch.constant.int 4{{$}}
// CHECK-NEXT: %[[INFERRED:.+]] = torch.constant.int -1{{$}}
// CHECK-NEXT: %[[ROW_SIZES:.+]] = torch.prim.ListConstruct %[[GROUPS]], %[[INFERRED]] :
// CHECK-NEXT: %[[QK_SPLIT:.+]] = torch.aten.unflatten.int %[[GROUPED_QK]], %[[ROWS_DIM]], %[[ROW_SIZES]] : {{.*}} -> !torch.vtensor<[1,2,4,?,?],f32>
// CHECK:      torch.aten.flatten.using_ints %[[QK_SPLIT]], {{.*}} -> !torch.vtensor<[1,8,?,?],f32>
func.func @test_group_query_attention_softcap_dynamic_seq(%query: !torch.vtensor<[1,?,64],f32>, %key: !torch.vtensor<[1,?,16],f32>, %value: !torch.vtensor<[1,?,16],f32>, %past_key: !torch.vtensor<[1,2,?,8],f32>, %past_value: !torch.vtensor<[1,2,?,8],f32>, %seqlens_k: !torch.vtensor<[1],si32>, %total_seq_len: !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,?,64],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,?,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 8 : si64, torch.onnx.softcap = 2.500000e+00 : f32} : (!torch.vtensor<[1,?,64],f32>, !torch.vtensor<[1,?,16],f32>, !torch.vtensor<[1,?,16],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1],si32>, !torch.vtensor<[1],si32>) -> (!torch.vtensor<[1,?,64],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,?,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[1,?,64],f32>, !torch.vtensor<[1,2,?,8],f32>, !torch.vtensor<[1,2,?,8],f32>
}

// -----

// Dynamic batch and head dims of attention_bias hold 1 or the full size at
// runtime. The elementwise lowerings broadcast only static unit dims, so both
// are expanded before the mask.
// CHECK-LABEL: func.func @test_group_query_attention_attention_bias_dynamic_dims
// CHECK:      %[[BATCH:.+]] = torch.constant.int 2{{$}}
// CHECK:      %[[VALID:.+]] = torch.aten.lt.Tensor {{.*}} -> !torch.vtensor<[2,1,1,?],i1>
// CHECK-NEXT: %[[KEEP:.+]] = torch.constant.int -1{{$}}
// CHECK-NEXT: %[[HEADS:.+]] = torch.constant.int 4{{$}}
// CHECK-NEXT: %[[SIZES:.+]] = torch.prim.ListConstruct %[[BATCH]], %[[HEADS]], %[[KEEP]], %[[KEEP]] :
// CHECK-NEXT: %[[BIAS:.+]] = torch.aten.expand %arg7, %[[SIZES]], %{{.+}} : !torch.vtensor<[?,?,1,8],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[2,4,1,8],f32>
// CHECK:      %[[MASK:.+]] = torch.aten.where.ScalarOther %[[VALID]], %[[BIAS]], %float-Inf : {{.*}} -> !torch.vtensor<[2,4,1,?],f32>
// CHECK:      torch.aten.scaled_dot_product_attention %{{.+}}, %{{.+}}, %{{.+}}, %[[MASK]],
func.func @test_group_query_attention_attention_bias_dynamic_dims(%query: !torch.vtensor<[2,1,32],f32>, %key: !torch.vtensor<[2,1,16],f32>, %value: !torch.vtensor<[2,1,16],f32>, %past_key: !torch.vtensor<[2,2,8,8],f32>, %past_value: !torch.vtensor<[2,2,8,8],f32>, %seqlens_k: !torch.vtensor<[2],si32>, %total_seq_len: !torch.vtensor<[1],si32>, %attention_bias: !torch.vtensor<[?,?,1,8],f32>) -> (!torch.vtensor<[2,1,32],f32>, !torch.vtensor<[2,2,8,8],f32>, !torch.vtensor<[2,2,8,8],f32>) attributes {torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, torch.onnx_meta.producer_name = "", torch.onnx_meta.producer_version = ""} {
  %none = torch.constant.none
  %0:3 = torch.operator "onnx.GroupQueryAttention"(%query, %key, %value, %past_key, %past_value, %seqlens_k, %total_seq_len, %none, %none, %none, %attention_bias) {torch.onnx.kv_num_heads = 2 : si64, torch.onnx.num_heads = 4 : si64} : (!torch.vtensor<[2,1,32],f32>, !torch.vtensor<[2,1,16],f32>, !torch.vtensor<[2,1,16],f32>, !torch.vtensor<[2,2,8,8],f32>, !torch.vtensor<[2,2,8,8],f32>, !torch.vtensor<[2],si32>, !torch.vtensor<[1],si32>, !torch.none, !torch.none, !torch.none, !torch.vtensor<[?,?,1,8],f32>) -> (!torch.vtensor<[2,1,32],f32>, !torch.vtensor<[2,2,8,8],f32>, !torch.vtensor<[2,2,8,8],f32>)
  return %0#0, %0#1, %0#2 : !torch.vtensor<[2,1,32],f32>, !torch.vtensor<[2,2,8,8],f32>, !torch.vtensor<[2,2,8,8],f32>
}
