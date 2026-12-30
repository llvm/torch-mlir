// RUN: torch-mlir-opt <%s --split-input-file -convert-torch-onnx-to-torch -cse | FileCheck %s
// COM: -cse leaves one torch.constant.int per value (the conversion emits one
// COM: per use), so the checks can capture the dim constant that each
// COM: aten.size.int reads.

// Static shapes: every size folds to a constant. The input projection runs once
// before the loop on flattened [seq * batch, input], and z and r share one
// recurrence matmul and one activation inside the loop.

// CHECK-LABEL:   func.func @test_gru_static(
// CHECK-NOT:       torch.aten.size.int
// CHECK:           %[[C1:.*]] = torch.constant.int 1{{$}}
// CHECK:           %[[C2:.*]] = torch.constant.int 2{{$}}
// CHECK:           %[[C4:.*]] = torch.constant.int 4{{$}}
// CHECK:           %[[H0_SHAPE:.*]] = torch.prim.ListConstruct %[[C1]], %[[C2]], %[[C4]] : {{.*}} -> !torch.list<int>
// CHECK:           %[[H0_ZEROS:.*]] = torch.aten.zeros %[[H0_SHAPE]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:           %[[C0:.*]] = torch.constant.int 0{{$}}
// CHECK:           %[[W:.*]] = torch.aten.select.int %arg1, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[12,5],f32>
// CHECK:           %[[R:.*]] = torch.aten.select.int %arg2, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[12,4],f32>
// CHECK:           %[[B:.*]] = torch.aten.select.int %arg3, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[24],f32>
// CHECK:           %[[C12:.*]] = torch.constant.int 12{{$}}
// CHECK:           %[[WB:.*]] = torch.aten.slice.Tensor %[[B]], %[[C0]], %[[C0]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[12],f32>
// CHECK:           %[[C8:.*]] = torch.constant.int 8{{$}}
// CHECK:           %[[R_ZR:.*]] = torch.aten.slice.Tensor %[[R]], %[[C0]], %[[C0]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[8,4],f32>
// CHECK:           %[[C20:.*]] = torch.constant.int 20{{$}}
// CHECK:           %[[RB_ZR:.*]] = torch.aten.slice.Tensor %[[B]], %[[C0]], %[[C12]], %[[C20]], %[[C1]] : {{.*}} -> !torch.vtensor<[8],f32>
// CHECK:           %[[R_H:.*]] = torch.aten.slice.Tensor %[[R]], %[[C0]], %[[C8]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[4,4],f32>
// CHECK:           %[[C24:.*]] = torch.constant.int 24{{$}}
// CHECK:           %[[RB_H:.*]] = torch.aten.slice.Tensor %[[B]], %[[C0]], %[[C20]], %[[C24]], %[[C1]] : {{.*}} -> !torch.vtensor<[4],f32>
// CHECK:           %[[H0:.*]] = torch.aten.select.int %[[H0_ZEROS]], %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:           %[[X_FLAT:.*]] = torch.aten.flatten.using_ints %arg0, %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[6,5],f32>
// CHECK:           %[[XP_FLAT:.*]] = torch.aten.linear %[[X_FLAT]], %[[W]], %[[WB]] : {{.*}} -> !torch.vtensor<[6,12],f32>
// CHECK:           %[[C3:.*]] = torch.constant.int 3{{$}}
// CHECK:           %[[XP_SIZES:.*]] = torch.prim.ListConstruct %[[C3]], %[[C2]] : {{.*}} -> !torch.list<int>
// CHECK:           %[[X_PROJ:.*]] = torch.aten.unflatten.int %[[XP_FLAT]], %[[C0]], %[[XP_SIZES]] : {{.*}} -> !torch.vtensor<[3,2,12],f32>
// CHECK:           %[[Y_SHAPE:.*]] = torch.prim.ListConstruct %[[C3]], %[[C2]], %[[C4]] : {{.*}} -> !torch.list<int>
// CHECK:           %[[Y_INIT:.*]] = torch.aten.zeros %[[Y_SHAPE]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : {{.*}} -> !torch.vtensor<[3,2,4],f32>
// CHECK:           %[[LOOP:.*]]:2 = torch.prim.Loop %[[C3]], %{{.*}}, init(%[[Y_INIT]], %[[H0]]) {
// CHECK:           ^bb0(%[[T:.*]]: !torch.int, %[[Y_PREV:.*]]: !torch.vtensor<[3,2,4],f32>, %[[H_PREV:.*]]: !torch.vtensor<[2,4],f32>):
// CHECK:             %[[XT:.*]] = torch.aten.select.int %[[X_PROJ]], %[[C0]], %[[T]] : {{.*}} -> !torch.vtensor<[2,12],f32>
// CHECK:             %[[HR:.*]] = torch.aten.linear %[[H_PREV]], %[[R_ZR]], %[[RB_ZR]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_IN:.*]] = torch.aten.slice.Tensor %[[XT]], %[[C1]], %[[C0]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_PRE:.*]] = torch.aten.add.Tensor %[[ZR_IN]], %[[HR]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR:.*]] = torch.aten.sigmoid %[[ZR_PRE]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[Z:.*]] = torch.aten.slice.Tensor %[[ZR]], %[[C1]], %[[C0]], %[[C4]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[R_GATE:.*]] = torch.aten.slice.Tensor %[[ZR]], %[[C1]], %[[C4]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_IN:.*]] = torch.aten.slice.Tensor %[[XT]], %[[C1]], %[[C8]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_RESET:.*]] = torch.aten.mul.Tensor %[[H_PREV]], %[[R_GATE]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_R:.*]] = torch.aten.linear %[[H_RESET]], %[[R_H]], %[[RB_H]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_PRE:.*]] = torch.aten.add.Tensor %[[H_IN]], %[[H_R]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[HT:.*]] = torch.aten.tanh %[[H_PRE]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[ONE_MINUS_Z:.*]] = torch.aten.rsub.Scalar %[[Z]], %[[C1]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[HT_SCALED:.*]] = torch.aten.mul.Tensor %[[ONE_MINUS_Z]], %[[HT]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_SCALED:.*]] = torch.aten.mul.Tensor %[[H_PREV]], %[[Z]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_NEW:.*]] = torch.aten.add.Tensor %[[HT_SCALED]], %[[H_SCALED]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_UNSQ:.*]] = torch.aten.unsqueeze %[[H_NEW]], %[[C0]] : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:             %[[NEXT:.*]] = torch.aten.add.int %[[T]], %[[C1]] : {{.*}} -> !torch.int
// CHECK:             %[[Y_NEW:.*]] = torch.aten.slice_scatter %[[Y_PREV]], %[[H_UNSQ]], %[[C0]], %[[T]], %[[NEXT]], %[[C1]] : {{.*}} -> !torch.vtensor<[3,2,4],f32>
// CHECK:             torch.prim.Loop.condition %{{.*}}, iter(%[[Y_NEW]], %[[H_NEW]] :
// CHECK:           %[[Y_H:.*]] = torch.aten.unsqueeze %[[LOOP]]#1, %[[C0]] : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:           %[[Y:.*]] = torch.aten.unsqueeze %[[LOOP]]#0, %[[C1]] : {{.*}} -> !torch.vtensor<[3,1,2,4],f32>
// CHECK:           return %[[Y]], %[[Y_H]] : !torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>

func.func @test_gru_static(%arg0: !torch.vtensor<[3,2,5],f32>, %arg1: !torch.vtensor<[1,12,5],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3) {torch.onnx.hidden_size = 4 : si64} : (!torch.vtensor<[3,2,5],f32>, !torch.vtensor<[1,12,5],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>
}

// -----

// Dynamic seq: the size of X dim 0 sizes the Y buffer and is the trip count.

// CHECK-LABEL:   func.func @test_gru_dynamic_seq(
// CHECK:           %[[C2:.*]] = torch.constant.int 2{{$}}
// CHECK:           %[[C0:.*]] = torch.constant.int 0{{$}}
// CHECK:           %[[X_FLAT:.*]] = torch.aten.flatten.using_ints %arg0, {{.*}} -> !torch.vtensor<[?,5],f32>
// CHECK:           %[[XP_FLAT:.*]] = torch.aten.linear %[[X_FLAT]], {{.*}} -> !torch.vtensor<[?,12],f32>
// CHECK:           %[[SEQ_X:.*]] = torch.aten.size.int %arg0, %[[C0]] : !torch.vtensor<[?,2,5],f32>, !torch.int -> !torch.int
// CHECK:           %[[XP_SIZES:.*]] = torch.prim.ListConstruct %[[SEQ_X]], %[[C2]] :
// CHECK:           %[[XPROJ:.*]] = torch.aten.unflatten.int %[[XP_FLAT]], %[[C0]], %[[XP_SIZES]] : {{.*}} -> !torch.vtensor<[?,2,12],f32>
// CHECK:           %[[SEQ:.*]] = torch.aten.size.int %[[XPROJ]], %[[C0]] : !torch.vtensor<[?,2,12],f32>, !torch.int -> !torch.int
// CHECK:           %[[Y_SHAPE:.*]] = torch.prim.ListConstruct %[[SEQ]], %{{.*}}, %{{.*}} :
// CHECK:           %[[Y0:.*]] = torch.aten.zeros %[[Y_SHAPE]], {{.*}} -> !torch.vtensor<[?,2,4],f32>
// CHECK:           torch.prim.Loop %[[SEQ]], %{{.*}}, init(%[[Y0]], %{{.*}}) {
// CHECK:           ^bb0(%{{.*}}: !torch.int, %{{.*}}: !torch.vtensor<[?,2,4],f32>, %{{.*}}: !torch.vtensor<[2,4],f32>):
// CHECK:           return %{{.*}}, %{{.*}} : !torch.vtensor<[?,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>

func.func @test_gru_dynamic_seq(%arg0: !torch.vtensor<[?,2,5],f32>, %arg1: !torch.vtensor<[1,12,5],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[?,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3) {torch.onnx.hidden_size = 4 : si64} : (!torch.vtensor<[?,2,5],f32>, !torch.vtensor<[1,12,5],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[?,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[?,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>
}

// -----

// Dynamic batch, no initial_h: the size of X dim 1 sizes the default initial_h
// and the Y buffer.

// CHECK-LABEL:   func.func @test_gru_dynamic_batch(
// CHECK-DAG:       %[[C1:.*]] = torch.constant.int 1
// CHECK:           %[[BATCH:.*]] = torch.aten.size.int %arg0, %[[C1]] : !torch.vtensor<[3,?,5],f32>, !torch.int -> !torch.int
// CHECK:           %[[H_SHAPE:.*]] = torch.prim.ListConstruct %{{.*}}, %[[BATCH]], %{{.*}} :
// CHECK:           torch.aten.zeros %[[H_SHAPE]], {{.*}} -> !torch.vtensor<[1,?,4],f32>
// CHECK:           %[[C0:.*]] = torch.constant.int 0{{$}}
// CHECK:           %[[X_FLAT:.*]] = torch.aten.flatten.using_ints %arg0, {{.*}} -> !torch.vtensor<[?,5],f32>
// CHECK:           %[[XP_FLAT:.*]] = torch.aten.linear %[[X_FLAT]], {{.*}} -> !torch.vtensor<[?,12],f32>
// CHECK:           %[[C3:.*]] = torch.constant.int 3{{$}}
// CHECK:           %[[BATCH_X:.*]] = torch.aten.size.int %arg0, %[[C1]] : !torch.vtensor<[3,?,5],f32>, !torch.int -> !torch.int
// CHECK:           %[[XP_SIZES:.*]] = torch.prim.ListConstruct %[[C3]], %[[BATCH_X]] :
// CHECK:           %[[XPROJ:.*]] = torch.aten.unflatten.int %[[XP_FLAT]], %[[C0]], %[[XP_SIZES]] : {{.*}} -> !torch.vtensor<[3,?,12],f32>
// CHECK:           %[[BATCH_L:.*]] = torch.aten.size.int %[[XPROJ]], %[[C1]] : !torch.vtensor<[3,?,12],f32>, !torch.int -> !torch.int
// CHECK:           %[[Y_SHAPE:.*]] = torch.prim.ListConstruct %{{.*}}, %[[BATCH_L]], %{{.*}} :
// CHECK:           torch.aten.zeros %[[Y_SHAPE]], {{.*}} -> !torch.vtensor<[3,?,4],f32>
// CHECK:           ^bb0(%{{.*}}: !torch.int, %{{.*}}: !torch.vtensor<[3,?,4],f32>, %{{.*}}: !torch.vtensor<[?,4],f32>):
// CHECK:           return %{{.*}}, %{{.*}} : !torch.vtensor<[3,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>

func.func @test_gru_dynamic_batch(%arg0: !torch.vtensor<[3,?,5],f32>, %arg1: !torch.vtensor<[1,12,5],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[3,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3) {torch.onnx.hidden_size = 4 : si64} : (!torch.vtensor<[3,?,5],f32>, !torch.vtensor<[1,12,5],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[3,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>
}

// -----

// layout = 1 (X is [batch, seq, input]) with a dynamic batch: the default
// initial_h takes its batch from dim 0 of the original X; after the layout
// transpose to [seq, batch, input] the layer reads batch from dim 1, and seq
// stays static.

// CHECK-LABEL:   func.func @test_gru_layout1_dynamic_batch(
// CHECK-DAG:       %[[C0:.*]] = torch.constant.int 0
// CHECK-DAG:       %[[C1:.*]] = torch.constant.int 1
// CHECK:           %[[BATCH:.*]] = torch.aten.size.int %arg0, %[[C0]] : !torch.vtensor<[?,3,5],f32>, !torch.int -> !torch.int
// CHECK:           %[[H_SHAPE:.*]] = torch.prim.ListConstruct %{{.*}}, %[[BATCH]], %{{.*}} :
// CHECK:           torch.aten.zeros %[[H_SHAPE]], {{.*}} -> !torch.vtensor<[1,?,4],f32>
// CHECK:           %[[XT:.*]] = torch.aten.transpose.int %arg0, {{.*}} -> !torch.vtensor<[3,?,5],f32>
// CHECK:           %[[X_FLAT:.*]] = torch.aten.flatten.using_ints %[[XT]], {{.*}} -> !torch.vtensor<[?,5],f32>
// CHECK:           %[[XP_FLAT:.*]] = torch.aten.linear %[[X_FLAT]], {{.*}} -> !torch.vtensor<[?,12],f32>
// CHECK:           %[[C3:.*]] = torch.constant.int 3{{$}}
// CHECK:           %[[BATCH_X:.*]] = torch.aten.size.int %[[XT]], %[[C1]] : !torch.vtensor<[3,?,5],f32>, !torch.int -> !torch.int
// CHECK:           %[[XP_SIZES:.*]] = torch.prim.ListConstruct %[[C3]], %[[BATCH_X]] :
// CHECK:           %[[XPROJ:.*]] = torch.aten.unflatten.int %[[XP_FLAT]], %[[C0]], %[[XP_SIZES]] : {{.*}} -> !torch.vtensor<[3,?,12],f32>
// CHECK:           %[[BATCH_L:.*]] = torch.aten.size.int %[[XPROJ]], %[[C1]] : !torch.vtensor<[3,?,12],f32>, !torch.int -> !torch.int
// CHECK:           %[[Y_SHAPE:.*]] = torch.prim.ListConstruct %{{.*}}, %[[BATCH_L]], %{{.*}} :
// CHECK:           %[[LOOP:.*]]:2 = torch.prim.Loop
// CHECK:           ^bb0(%{{.*}}: !torch.int, %{{.*}}: !torch.vtensor<[3,?,4],f32>, %{{.*}}: !torch.vtensor<[?,4],f32>):
// CHECK:           %[[YH_U:.*]] = torch.aten.unsqueeze %[[LOOP]]#1, %[[C0]] : !torch.vtensor<[?,4],f32>, !torch.int -> !torch.vtensor<[1,?,4],f32>
// CHECK:           %[[Y_U:.*]] = torch.aten.unsqueeze %[[LOOP]]#0, %[[C1]] : !torch.vtensor<[3,?,4],f32>, !torch.int -> !torch.vtensor<[3,1,?,4],f32>
// CHECK-DAG:       %[[C2:.*]] = torch.constant.int 2
// CHECK:           %[[Y_T:.*]] = torch.aten.transpose.int %[[Y_U]], %[[C1]], %[[C2]] : {{.*}} -> !torch.vtensor<[3,?,1,4],f32>
// CHECK:           %[[Y:.*]] = torch.aten.transpose.int %[[Y_T]], %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[?,3,1,4],f32>
// CHECK:           %[[YH:.*]] = torch.aten.transpose.int %[[YH_U]], %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[?,1,4],f32>
// CHECK:           return %[[Y]], %[[YH]] : !torch.vtensor<[?,3,1,4],f32>, !torch.vtensor<[?,1,4],f32>

func.func @test_gru_layout1_dynamic_batch(%arg0: !torch.vtensor<[?,3,5],f32>, %arg1: !torch.vtensor<[1,12,5],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[?,3,1,4],f32>, !torch.vtensor<[?,1,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3) {torch.onnx.hidden_size = 4 : si64, torch.onnx.layout = 1 : si64} : (!torch.vtensor<[?,3,5],f32>, !torch.vtensor<[1,12,5],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[?,3,1,4],f32>, !torch.vtensor<[?,1,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[?,3,1,4],f32>, !torch.vtensor<[?,1,4],f32>
}

// -----

// layout = 1 with a dynamic seq: after the layout transpose the layer reads seq
// from dim 0 and uses it as the trip count; batch stays static.

// CHECK-LABEL:   func.func @test_gru_layout1_dynamic_seq(
// CHECK-DAG:       %[[C0:.*]] = torch.constant.int 0
// CHECK-DAG:       %[[C1:.*]] = torch.constant.int 1
// CHECK-DAG:       %[[C2:.*]] = torch.constant.int 2
// CHECK:           %[[XT:.*]] = torch.aten.transpose.int %arg0, {{.*}} -> !torch.vtensor<[?,2,5],f32>
// CHECK:           %[[X_FLAT:.*]] = torch.aten.flatten.using_ints %[[XT]], {{.*}} -> !torch.vtensor<[?,5],f32>
// CHECK:           %[[XP_FLAT:.*]] = torch.aten.linear %[[X_FLAT]], {{.*}} -> !torch.vtensor<[?,12],f32>
// CHECK:           %[[SEQ_X:.*]] = torch.aten.size.int %[[XT]], %[[C0]] : !torch.vtensor<[?,2,5],f32>, !torch.int -> !torch.int
// CHECK:           %[[XP_SIZES:.*]] = torch.prim.ListConstruct %[[SEQ_X]], %[[C2]] :
// CHECK:           %[[XPROJ:.*]] = torch.aten.unflatten.int %[[XP_FLAT]], %[[C0]], %[[XP_SIZES]] : {{.*}} -> !torch.vtensor<[?,2,12],f32>
// CHECK:           %[[SEQ:.*]] = torch.aten.size.int %[[XPROJ]], %[[C0]] : !torch.vtensor<[?,2,12],f32>, !torch.int -> !torch.int
// CHECK:           %[[Y_SHAPE:.*]] = torch.prim.ListConstruct %[[SEQ]], %{{.*}}, %{{.*}} :
// CHECK:           %[[LOOP:.*]]:2 = torch.prim.Loop %[[SEQ]], %{{.*}}, init(
// CHECK:           ^bb0(%{{.*}}: !torch.int, %{{.*}}: !torch.vtensor<[?,2,4],f32>, %{{.*}}: !torch.vtensor<[2,4],f32>):
// CHECK:           %[[YH_U:.*]] = torch.aten.unsqueeze %[[LOOP]]#1, %[[C0]] : !torch.vtensor<[2,4],f32>, !torch.int -> !torch.vtensor<[1,2,4],f32>
// CHECK:           %[[Y_U:.*]] = torch.aten.unsqueeze %[[LOOP]]#0, %[[C1]] : !torch.vtensor<[?,2,4],f32>, !torch.int -> !torch.vtensor<[?,1,2,4],f32>
// CHECK:           %[[Y_T:.*]] = torch.aten.transpose.int %[[Y_U]], %[[C1]], %[[C2]] : {{.*}} -> !torch.vtensor<[?,2,1,4],f32>
// CHECK:           %[[Y:.*]] = torch.aten.transpose.int %[[Y_T]], %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,?,1,4],f32>
// CHECK:           %[[YH:.*]] = torch.aten.transpose.int %[[YH_U]], %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,1,4],f32>
// CHECK:           return %[[Y]], %[[YH]] : !torch.vtensor<[2,?,1,4],f32>, !torch.vtensor<[2,1,4],f32>

func.func @test_gru_layout1_dynamic_seq(%arg0: !torch.vtensor<[2,?,5],f32>, %arg1: !torch.vtensor<[1,12,5],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[2,?,1,4],f32>, !torch.vtensor<[2,1,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3) {torch.onnx.hidden_size = 4 : si64, torch.onnx.layout = 1 : si64} : (!torch.vtensor<[2,?,5],f32>, !torch.vtensor<[1,12,5],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[2,?,1,4],f32>, !torch.vtensor<[2,1,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[2,?,1,4],f32>, !torch.vtensor<[2,1,4],f32>
}

// -----

// A static batch-1 initial_h with a dynamic X batch: the state is cast to the
// dynamic-batch type before the loop, so the loop-carried state is not baked to
// batch 1.

// CHECK-LABEL:   func.func @test_gru_static_batch_initial_h_dynamic_x(
// CHECK:           %[[H0_DIR:.*]] = torch.aten.select.int %arg4, %{{.*}}, %{{.*}} : !torch.vtensor<[1,1,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,4],f32>
// CHECK:           %[[H0:.*]] = torch.tensor_static_info_cast %[[H0_DIR]] : !torch.vtensor<[1,4],f32> to !torch.vtensor<[?,4],f32>
// CHECK:           torch.prim.Loop %{{.*}}, %{{.*}}, init(%{{.*}}, %[[H0]])
// CHECK:           ^bb0(%{{.*}}: !torch.int, %{{.*}}: !torch.vtensor<[?,?,4],f32>, %{{.*}}: !torch.vtensor<[?,4],f32>):

func.func @test_gru_static_batch_initial_h_dynamic_x(%arg0: !torch.vtensor<[?,?,5],f32>, %arg1: !torch.vtensor<[1,12,5],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>, %arg4: !torch.vtensor<[1,1,4],f32>) -> (!torch.vtensor<[?,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3, %none, %arg4) {torch.onnx.hidden_size = 4 : si64} : (!torch.vtensor<[?,?,5],f32>, !torch.vtensor<[1,12,5],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>, !torch.none, !torch.vtensor<[1,1,4],f32>) -> (!torch.vtensor<[?,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[?,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>
}

// -----

// Dynamic input size in X with a static W: checked at run time against W's
// input size.

// CHECK-LABEL:   func.func @test_gru_dynamic_input_size(
// CHECK-DAG:       %[[C2:.*]] = torch.constant.int 2
// CHECK:           %[[IN:.*]] = torch.aten.size.int %arg0, %[[C2]] : !torch.vtensor<[?,?,?],f32>, !torch.int -> !torch.int
// CHECK-DAG:       %[[C5:.*]] = torch.constant.int 5
// CHECK:           %[[EQ:.*]] = torch.aten.eq.int %[[IN]], %[[C5]] : !torch.int, !torch.int -> !torch.bool
// CHECK:           torch.runtime.assert %[[EQ]], "The input_size of W must equal X."
// CHECK:           ^bb0(%{{.*}}: !torch.int, %{{.*}}: !torch.vtensor<[?,?,4],f32>, %{{.*}}: !torch.vtensor<[?,4],f32>):

func.func @test_gru_dynamic_input_size(%arg0: !torch.vtensor<[?,?,?],f32>, %arg1: !torch.vtensor<[1,12,5],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[?,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3) {torch.onnx.hidden_size = 4 : si64} : (!torch.vtensor<[?,?,?],f32>, !torch.vtensor<[1,12,5],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[?,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[?,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>
}

// -----

// initial_h with a dynamic hidden dim: refined to the hidden_size attribute.

// CHECK-LABEL:   func.func @test_gru_dynamic_initial_h(
// CHECK:           %[[H0:.*]] = torch.tensor_static_info_cast %arg4 : !torch.vtensor<[?,?,?],f32> to !torch.vtensor<[?,?,4],f32>
// CHECK:           torch.aten.select.int %[[H0]], %{{.*}}, %{{.*}} : !torch.vtensor<[?,?,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[?,4],f32>
// CHECK:           ^bb0(%{{.*}}: !torch.int, %{{.*}}: !torch.vtensor<[?,?,4],f32>, %{{.*}}: !torch.vtensor<[?,4],f32>):

func.func @test_gru_dynamic_initial_h(%arg0: !torch.vtensor<[?,?,5],f32>, %arg1: !torch.vtensor<[1,12,5],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>, %arg4: !torch.vtensor<[?,?,?],f32>) -> (!torch.vtensor<[?,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3, %none, %arg4) {torch.onnx.hidden_size = 4 : si64} : (!torch.vtensor<[?,?,5],f32>, !torch.vtensor<[1,12,5],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>, !torch.none, !torch.vtensor<[?,?,?],f32>) -> (!torch.vtensor<[?,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[?,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>
}

// -----

// A declared Y more static than the computed one (a static Y for a dynamic X):
// Y is cast to the declared type; Y_h already matches and is not cast.

// CHECK-LABEL:   func.func @test_gru_static_result_dynamic_x(
// CHECK:           %[[YH:.*]] = torch.aten.unsqueeze %{{.*}}#1, %{{.*}} : !torch.vtensor<[3,4],f32>, !torch.int -> !torch.vtensor<[1,3,4],f32>
// CHECK:           %[[Y:.*]] = torch.tensor_static_info_cast %{{.*}} : !torch.vtensor<[?,1,3,4],f32> to !torch.vtensor<[2,1,3,4],f32>
// CHECK:           return %[[Y]], %[[YH]] : !torch.vtensor<[2,1,3,4],f32>, !torch.vtensor<[1,3,4],f32>

func.func @test_gru_static_result_dynamic_x(%arg0: !torch.vtensor<[?,3,5],f32>, %arg1: !torch.vtensor<[1,12,5],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[2,1,3,4],f32>, !torch.vtensor<[1,3,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3) {torch.onnx.hidden_size = 4 : si64} : (!torch.vtensor<[?,3,5],f32>, !torch.vtensor<[1,12,5],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[2,1,3,4],f32>, !torch.vtensor<[1,3,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[2,1,3,4],f32>, !torch.vtensor<[1,3,4],f32>
}

// -----

// Dynamic input size in both X and W: the two sizes are checked at run time.

// CHECK-LABEL:   func.func @test_gru_dynamic_input_size_dynamic_w(
// CHECK-DAG:       %[[C2:.*]] = torch.constant.int 2
// CHECK:           %[[IN:.*]] = torch.aten.size.int %arg0, %[[C2]] : !torch.vtensor<[?,?,?],f32>, !torch.int -> !torch.int
// CHECK:           %[[W_IN:.*]] = torch.aten.size.int %arg1, %[[C2]] : {{.*}} -> !torch.int
// CHECK:           %[[EQ:.*]] = torch.aten.eq.int %[[IN]], %[[W_IN]] : !torch.int, !torch.int -> !torch.bool
// CHECK:           torch.runtime.assert %[[EQ]], "The input_size of W must equal X."
// CHECK:           torch.prim.Loop

func.func @test_gru_dynamic_input_size_dynamic_w(%arg0: !torch.vtensor<[?,?,?],f32>, %arg1: !torch.vtensor<[1,12,?],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[?,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3) {torch.onnx.hidden_size = 4 : si64} : (!torch.vtensor<[?,?,?],f32>, !torch.vtensor<[1,12,?],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[?,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[?,1,?,4],f32>, !torch.vtensor<[1,?,4],f32>
}

// -----

// Static input size in X with a dynamic W: W's input size is checked at run
// time against X's.

// CHECK-LABEL:   func.func @test_gru_static_input_size_dynamic_w(
// CHECK-DAG:       %[[C2:.*]] = torch.constant.int 2
// CHECK-DAG:       %[[C5:.*]] = torch.constant.int 5
// CHECK:           %[[W_IN:.*]] = torch.aten.size.int %arg1, %[[C2]] : {{.*}} -> !torch.int
// CHECK:           %[[EQ:.*]] = torch.aten.eq.int %[[C5]], %[[W_IN]] : !torch.int, !torch.int -> !torch.bool
// CHECK:           torch.runtime.assert %[[EQ]], "The input_size of W must equal X."
// CHECK:           torch.prim.Loop

func.func @test_gru_static_input_size_dynamic_w(%arg0: !torch.vtensor<[3,2,5],f32>, %arg1: !torch.vtensor<[1,12,?],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3) {torch.onnx.hidden_size = 4 : si64} : (!torch.vtensor<[3,2,5],f32>, !torch.vtensor<[1,12,?],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>
}

// -----

// layout = 1 with a provided initial_h [batch, num_directions, hidden] that has
// a static batch 1 and a dynamic hidden dim: initial_h is transposed to layout
// 0, its hidden dim is refined to hidden_size, and the per-direction state is
// cast to X's dynamic batch.

// CHECK-LABEL:   func.func @test_gru_layout1_initial_h(
// CHECK-DAG:       %[[C0:.*]] = torch.constant.int 0
// CHECK-DAG:       %[[C1:.*]] = torch.constant.int 1
// CHECK:           %[[H0_T:.*]] = torch.aten.transpose.int %arg4, %[[C0]], %[[C1]] : !torch.vtensor<[1,1,?],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,1,?],f32>
// CHECK:           %[[H0_R:.*]] = torch.tensor_static_info_cast %[[H0_T]] : !torch.vtensor<[1,1,?],f32> to !torch.vtensor<[1,1,4],f32>
// CHECK:           %[[H0_DIR:.*]] = torch.aten.select.int %[[H0_R]], %[[C0]], %[[C0]] : !torch.vtensor<[1,1,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,4],f32>
// CHECK:           %[[H0:.*]] = torch.tensor_static_info_cast %[[H0_DIR]] : !torch.vtensor<[1,4],f32> to !torch.vtensor<[?,4],f32>
// CHECK:           torch.prim.Loop %{{.*}}, %{{.*}}, init(%{{.*}}, %[[H0]])
// CHECK:           ^bb0(%{{.*}}: !torch.int, %{{.*}}: !torch.vtensor<[3,?,4],f32>, %{{.*}}: !torch.vtensor<[?,4],f32>):

func.func @test_gru_layout1_initial_h(%arg0: !torch.vtensor<[?,3,5],f32>, %arg1: !torch.vtensor<[1,12,5],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>, %arg4: !torch.vtensor<[1,1,?],f32>) -> (!torch.vtensor<[?,3,1,4],f32>, !torch.vtensor<[?,1,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3, %none, %arg4) {torch.onnx.hidden_size = 4 : si64, torch.onnx.layout = 1 : si64} : (!torch.vtensor<[?,3,5],f32>, !torch.vtensor<[1,12,5],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>, !torch.none, !torch.vtensor<[1,1,?],f32>) -> (!torch.vtensor<[?,3,1,4],f32>, !torch.vtensor<[?,1,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[?,3,1,4],f32>, !torch.vtensor<[?,1,4],f32>
}

// -----

// A reverse GRU runs the layer with the direction-0 parameters on X flipped
// along the seq dim, then flips Y back.

// CHECK-LABEL:   func.func @test_gru_reverse(
// CHECK-DAG:       %[[C0:.*]] = torch.constant.int 0
// CHECK:           %[[W0:.*]] = torch.aten.select.int %arg1, %[[C0]], %[[C0]] : !torch.vtensor<[1,12,5],f32>, !torch.int, !torch.int -> !torch.vtensor<[12,5],f32>
// CHECK:           %[[H0:.*]] = torch.aten.select.int %arg4, %[[C0]], %[[C0]] : !torch.vtensor<[1,2,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[2,4],f32>
// CHECK:           %[[DIMS:.*]] = torch.prim.ListConstruct %[[C0]] : (!torch.int) -> !torch.list<int>
// CHECK:           %[[X_REV:.*]] = torch.aten.flip %arg0, %[[DIMS]] : !torch.vtensor<[3,2,5],f32>, !torch.list<int> -> !torch.vtensor<[3,2,5],f32>
// CHECK:           %[[X_FLAT:.*]] = torch.aten.flatten.using_ints %[[X_REV]], {{.*}} -> !torch.vtensor<[6,5],f32>
// CHECK:           %[[XP_FLAT:.*]] = torch.aten.linear %[[X_FLAT]], %[[W0]], {{.*}} -> !torch.vtensor<[6,12],f32>
// CHECK:           %[[X_PROJ:.*]] = torch.aten.unflatten.int %[[XP_FLAT]], {{.*}} -> !torch.vtensor<[3,2,12],f32>
// CHECK:           %[[LOOP:.*]]:2 = torch.prim.Loop %{{.*}}, %{{.*}}, init(%{{.*}}, %[[H0]])
// CHECK:             torch.aten.select.int %[[X_PROJ]], %{{.*}}, %{{.*}} : !torch.vtensor<[3,2,12],f32>, !torch.int, !torch.int -> !torch.vtensor<[2,12],f32>
// CHECK:           %[[Y_H:.*]] = torch.aten.unsqueeze %[[LOOP]]#1, %{{.*}} : !torch.vtensor<[2,4],f32>, !torch.int -> !torch.vtensor<[1,2,4],f32>
// CHECK:           %[[Y_U:.*]] = torch.aten.unsqueeze %[[LOOP]]#0, %{{.*}} : !torch.vtensor<[3,2,4],f32>, !torch.int -> !torch.vtensor<[3,1,2,4],f32>
// CHECK:           %[[Y:.*]] = torch.aten.flip %[[Y_U]], %[[DIMS]] : !torch.vtensor<[3,1,2,4],f32>, !torch.list<int> -> !torch.vtensor<[3,1,2,4],f32>
// CHECK:           return %[[Y]], %[[Y_H]]

func.func @test_gru_reverse(%arg0: !torch.vtensor<[3,2,5],f32>, %arg1: !torch.vtensor<[1,12,5],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>, %arg4: !torch.vtensor<[1,2,4],f32>) -> (!torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3, %none, %arg4) {torch.onnx.direction = "reverse", torch.onnx.hidden_size = 4 : si64} : (!torch.vtensor<[3,2,5],f32>, !torch.vtensor<[1,12,5],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>, !torch.none, !torch.vtensor<[1,2,4],f32>) -> (!torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>
}

// -----

// A bidirectional GRU runs direction 0 forward and direction 1 in reverse,
// each with its own slice of W, R, B and initial_h, and stacks the results
// forward first.

// CHECK-LABEL:   func.func @test_gru_bidirectional(
// CHECK:           %[[C0:.*]] = torch.constant.int 0{{$}}
// CHECK:           %[[W_F:.*]] = torch.aten.select.int %arg1, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[12,5],f32>
// CHECK:           %[[R_F:.*]] = torch.aten.select.int %arg2, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[12,4],f32>
// CHECK:           %[[B_F:.*]] = torch.aten.select.int %arg3, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[24],f32>
// CHECK:           %[[C12:.*]] = torch.constant.int 12{{$}}
// CHECK:           %[[C1:.*]] = torch.constant.int 1{{$}}
// CHECK:           %[[WB_F:.*]] = torch.aten.slice.Tensor %[[B_F]], %[[C0]], %[[C0]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[12],f32>
// CHECK:           %[[C8:.*]] = torch.constant.int 8{{$}}
// CHECK:           %[[R_ZR_F:.*]] = torch.aten.slice.Tensor %[[R_F]], %[[C0]], %[[C0]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[8,4],f32>
// CHECK:           %[[C20:.*]] = torch.constant.int 20{{$}}
// CHECK:           %[[RB_ZR_F:.*]] = torch.aten.slice.Tensor %[[B_F]], %[[C0]], %[[C12]], %[[C20]], %[[C1]] : {{.*}} -> !torch.vtensor<[8],f32>
// CHECK:           %[[R_H_F:.*]] = torch.aten.slice.Tensor %[[R_F]], %[[C0]], %[[C8]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[4,4],f32>
// CHECK:           %[[C24:.*]] = torch.constant.int 24{{$}}
// CHECK:           %[[RB_H_F:.*]] = torch.aten.slice.Tensor %[[B_F]], %[[C0]], %[[C20]], %[[C24]], %[[C1]] : {{.*}} -> !torch.vtensor<[4],f32>
// CHECK:           %[[H0_F:.*]] = torch.aten.select.int %arg4, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:           %[[W_B:.*]] = torch.aten.select.int %arg1, %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[12,5],f32>
// CHECK:           %[[R_B:.*]] = torch.aten.select.int %arg2, %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[12,4],f32>
// CHECK:           %[[B_B:.*]] = torch.aten.select.int %arg3, %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[24],f32>
// CHECK:           %[[WB_B:.*]] = torch.aten.slice.Tensor %[[B_B]], %[[C0]], %[[C0]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[12],f32>
// CHECK:           %[[R_ZR_B:.*]] = torch.aten.slice.Tensor %[[R_B]], %[[C0]], %[[C0]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[8,4],f32>
// CHECK:           %[[RB_ZR_B:.*]] = torch.aten.slice.Tensor %[[B_B]], %[[C0]], %[[C12]], %[[C20]], %[[C1]] : {{.*}} -> !torch.vtensor<[8],f32>
// CHECK:           %[[R_H_B:.*]] = torch.aten.slice.Tensor %[[R_B]], %[[C0]], %[[C8]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[4,4],f32>
// CHECK:           %[[RB_H_B:.*]] = torch.aten.slice.Tensor %[[B_B]], %[[C0]], %[[C20]], %[[C24]], %[[C1]] : {{.*}} -> !torch.vtensor<[4],f32>
// CHECK:           %[[H0_B:.*]] = torch.aten.select.int %arg4, %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:           %[[X_FLAT_F:.*]] = torch.aten.flatten.using_ints %arg0, %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[6,5],f32>
// CHECK:           %[[XP_FLAT_F:.*]] = torch.aten.linear %[[X_FLAT_F]], %[[W_F]], %[[WB_F]] : {{.*}} -> !torch.vtensor<[6,12],f32>
// CHECK:           %[[C3:.*]] = torch.constant.int 3{{$}}
// CHECK:           %[[C2:.*]] = torch.constant.int 2{{$}}
// CHECK:           %[[XP_SIZES:.*]] = torch.prim.ListConstruct %[[C3]], %[[C2]] : {{.*}} -> !torch.list<int>
// CHECK:           %[[X_PROJ_F:.*]] = torch.aten.unflatten.int %[[XP_FLAT_F]], %[[C0]], %[[XP_SIZES]] : {{.*}} -> !torch.vtensor<[3,2,12],f32>
// CHECK:           %[[C4:.*]] = torch.constant.int 4{{$}}
// CHECK:           %[[Y_SHAPE:.*]] = torch.prim.ListConstruct %[[C3]], %[[C2]], %[[C4]] : {{.*}} -> !torch.list<int>
// CHECK:           %[[Y_INIT_F:.*]] = torch.aten.zeros %[[Y_SHAPE]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : {{.*}} -> !torch.vtensor<[3,2,4],f32>
// CHECK:           %[[LOOP_F:.*]]:2 = torch.prim.Loop %[[C3]], %{{.*}}, init(%[[Y_INIT_F]], %[[H0_F]]) {
// CHECK:           ^bb0(%[[T_F:.*]]: !torch.int, %[[Y_PREV_F:.*]]: !torch.vtensor<[3,2,4],f32>, %[[H_PREV_F:.*]]: !torch.vtensor<[2,4],f32>):
// CHECK:             %[[XT_F:.*]] = torch.aten.select.int %[[X_PROJ_F]], %[[C0]], %[[T_F]] : {{.*}} -> !torch.vtensor<[2,12],f32>
// CHECK:             %[[HR_F:.*]] = torch.aten.linear %[[H_PREV_F]], %[[R_ZR_F]], %[[RB_ZR_F]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_IN_F:.*]] = torch.aten.slice.Tensor %[[XT_F]], %[[C1]], %[[C0]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_PRE_F:.*]] = torch.aten.add.Tensor %[[ZR_IN_F]], %[[HR_F]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_F:.*]] = torch.aten.sigmoid %[[ZR_PRE_F]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[Z_F:.*]] = torch.aten.slice.Tensor %[[ZR_F]], %[[C1]], %[[C0]], %[[C4]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[R_GATE_F:.*]] = torch.aten.slice.Tensor %[[ZR_F]], %[[C1]], %[[C4]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_IN_F:.*]] = torch.aten.slice.Tensor %[[XT_F]], %[[C1]], %[[C8]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_RESET_F:.*]] = torch.aten.mul.Tensor %[[H_PREV_F]], %[[R_GATE_F]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_R_F:.*]] = torch.aten.linear %[[H_RESET_F]], %[[R_H_F]], %[[RB_H_F]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_PRE_F:.*]] = torch.aten.add.Tensor %[[H_IN_F]], %[[H_R_F]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[HT_F:.*]] = torch.aten.tanh %[[H_PRE_F]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[ONE_MINUS_Z_F:.*]] = torch.aten.rsub.Scalar %[[Z_F]], %[[C1]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[HT_SCALED_F:.*]] = torch.aten.mul.Tensor %[[ONE_MINUS_Z_F]], %[[HT_F]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_SCALED_F:.*]] = torch.aten.mul.Tensor %[[H_PREV_F]], %[[Z_F]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_NEW_F:.*]] = torch.aten.add.Tensor %[[HT_SCALED_F]], %[[H_SCALED_F]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_UNSQ_F:.*]] = torch.aten.unsqueeze %[[H_NEW_F]], %[[C0]] : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:             %[[NEXT_F:.*]] = torch.aten.add.int %[[T_F]], %[[C1]] : {{.*}} -> !torch.int
// CHECK:             %[[Y_NEW_F:.*]] = torch.aten.slice_scatter %[[Y_PREV_F]], %[[H_UNSQ_F]], %[[C0]], %[[T_F]], %[[NEXT_F]], %[[C1]] : {{.*}} -> !torch.vtensor<[3,2,4],f32>
// CHECK:             torch.prim.Loop.condition %{{.*}}, iter(%[[Y_NEW_F]], %[[H_NEW_F]] :
// CHECK:           %[[Y_H_F:.*]] = torch.aten.unsqueeze %[[LOOP_F]]#1, %[[C0]] : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:           %[[Y_F:.*]] = torch.aten.unsqueeze %[[LOOP_F]]#0, %[[C1]] : {{.*}} -> !torch.vtensor<[3,1,2,4],f32>
// CHECK:           %[[DIMS:.*]] = torch.prim.ListConstruct %[[C0]] : {{.*}} -> !torch.list<int>
// CHECK:           %[[X_REV:.*]] = torch.aten.flip %arg0, %[[DIMS]] : {{.*}} -> !torch.vtensor<[3,2,5],f32>
// CHECK:           %[[X_FLAT_B:.*]] = torch.aten.flatten.using_ints %[[X_REV]], %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[6,5],f32>
// CHECK:           %[[XP_FLAT_B:.*]] = torch.aten.linear %[[X_FLAT_B]], %[[W_B]], %[[WB_B]] : {{.*}} -> !torch.vtensor<[6,12],f32>
// CHECK:           %[[X_PROJ_B:.*]] = torch.aten.unflatten.int %[[XP_FLAT_B]], %[[C0]], %[[XP_SIZES]] : {{.*}} -> !torch.vtensor<[3,2,12],f32>
// CHECK:           %[[Y_INIT_B:.*]] = torch.aten.zeros %[[Y_SHAPE]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : {{.*}} -> !torch.vtensor<[3,2,4],f32>
// CHECK:           %[[LOOP_B:.*]]:2 = torch.prim.Loop %[[C3]], %{{.*}}, init(%[[Y_INIT_B]], %[[H0_B]]) {
// CHECK:           ^bb0(%[[T_B:.*]]: !torch.int, %[[Y_PREV_B:.*]]: !torch.vtensor<[3,2,4],f32>, %[[H_PREV_B:.*]]: !torch.vtensor<[2,4],f32>):
// CHECK:             %[[XT_B:.*]] = torch.aten.select.int %[[X_PROJ_B]], %[[C0]], %[[T_B]] : {{.*}} -> !torch.vtensor<[2,12],f32>
// CHECK:             %[[HR_B:.*]] = torch.aten.linear %[[H_PREV_B]], %[[R_ZR_B]], %[[RB_ZR_B]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_IN_B:.*]] = torch.aten.slice.Tensor %[[XT_B]], %[[C1]], %[[C0]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_PRE_B:.*]] = torch.aten.add.Tensor %[[ZR_IN_B]], %[[HR_B]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_B:.*]] = torch.aten.sigmoid %[[ZR_PRE_B]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[Z_B:.*]] = torch.aten.slice.Tensor %[[ZR_B]], %[[C1]], %[[C0]], %[[C4]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[R_GATE_B:.*]] = torch.aten.slice.Tensor %[[ZR_B]], %[[C1]], %[[C4]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_IN_B:.*]] = torch.aten.slice.Tensor %[[XT_B]], %[[C1]], %[[C8]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_RESET_B:.*]] = torch.aten.mul.Tensor %[[H_PREV_B]], %[[R_GATE_B]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_R_B:.*]] = torch.aten.linear %[[H_RESET_B]], %[[R_H_B]], %[[RB_H_B]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_PRE_B:.*]] = torch.aten.add.Tensor %[[H_IN_B]], %[[H_R_B]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[HT_B:.*]] = torch.aten.tanh %[[H_PRE_B]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[ONE_MINUS_Z_B:.*]] = torch.aten.rsub.Scalar %[[Z_B]], %[[C1]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[HT_SCALED_B:.*]] = torch.aten.mul.Tensor %[[ONE_MINUS_Z_B]], %[[HT_B]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_SCALED_B:.*]] = torch.aten.mul.Tensor %[[H_PREV_B]], %[[Z_B]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_NEW_B:.*]] = torch.aten.add.Tensor %[[HT_SCALED_B]], %[[H_SCALED_B]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_UNSQ_B:.*]] = torch.aten.unsqueeze %[[H_NEW_B]], %[[C0]] : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:             %[[NEXT_B:.*]] = torch.aten.add.int %[[T_B]], %[[C1]] : {{.*}} -> !torch.int
// CHECK:             %[[Y_NEW_B:.*]] = torch.aten.slice_scatter %[[Y_PREV_B]], %[[H_UNSQ_B]], %[[C0]], %[[T_B]], %[[NEXT_B]], %[[C1]] : {{.*}} -> !torch.vtensor<[3,2,4],f32>
// CHECK:             torch.prim.Loop.condition %{{.*}}, iter(%[[Y_NEW_B]], %[[H_NEW_B]] :
// CHECK:           %[[Y_H_B:.*]] = torch.aten.unsqueeze %[[LOOP_B]]#1, %[[C0]] : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:           %[[Y_REV_B:.*]] = torch.aten.unsqueeze %[[LOOP_B]]#0, %[[C1]] : {{.*}} -> !torch.vtensor<[3,1,2,4],f32>
// CHECK:           %[[Y_B:.*]] = torch.aten.flip %[[Y_REV_B]], %[[DIMS]] : {{.*}} -> !torch.vtensor<[3,1,2,4],f32>
// CHECK:           %[[Y_LIST:.*]] = torch.prim.ListConstruct %[[Y_F]], %[[Y_B]] : {{.*}} -> !torch.list<vtensor<[3,1,2,4],f32>>
// CHECK:           %[[Y:.*]] = torch.aten.cat %[[Y_LIST]], %[[C1]] : {{.*}} -> !torch.vtensor<[3,2,2,4],f32>
// CHECK:           %[[Y_H_LIST:.*]] = torch.prim.ListConstruct %[[Y_H_F]], %[[Y_H_B]] : {{.*}} -> !torch.list<vtensor<[1,2,4],f32>>
// CHECK:           %[[Y_H:.*]] = torch.aten.cat %[[Y_H_LIST]], %[[C0]] : {{.*}} -> !torch.vtensor<[2,2,4],f32>
// CHECK:           return %[[Y]], %[[Y_H]] : !torch.vtensor<[3,2,2,4],f32>, !torch.vtensor<[2,2,4],f32>

func.func @test_gru_bidirectional(%arg0: !torch.vtensor<[3,2,5],f32>, %arg1: !torch.vtensor<[2,12,5],f32>, %arg2: !torch.vtensor<[2,12,4],f32>, %arg3: !torch.vtensor<[2,24],f32>, %arg4: !torch.vtensor<[2,2,4],f32>) -> (!torch.vtensor<[3,2,2,4],f32>, !torch.vtensor<[2,2,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3, %none, %arg4) {torch.onnx.direction = "bidirectional", torch.onnx.hidden_size = 4 : si64} : (!torch.vtensor<[3,2,5],f32>, !torch.vtensor<[2,12,5],f32>, !torch.vtensor<[2,12,4],f32>, !torch.vtensor<[2,24],f32>, !torch.none, !torch.vtensor<[2,2,4],f32>) -> (!torch.vtensor<[3,2,2,4],f32>, !torch.vtensor<[2,2,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,2,2,4],f32>, !torch.vtensor<[2,2,4],f32>
}

// -----

// Dynamic dim 1 of W: only a static size is checked against 3 * hidden_size.
// CHECK-LABEL: func.func @test_gru_dynamic_w_hidden
// CHECK-NOT: torch.operator
// CHECK: torch.prim.Loop
func.func @test_gru_dynamic_w_hidden(%arg0: !torch.vtensor<[3,2,5],f32>, %arg1: !torch.vtensor<[1,?,5],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3) {torch.onnx.hidden_size = 4 : si64} : (!torch.vtensor<[3,2,5],f32>, !torch.vtensor<[1,?,5],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>
}

// -----

// CHECK-LABEL:   func.func @test_gru_bidirectional_y_only
// CHECK:           %[[Y:.*]] = torch.aten.cat %{{.*}} : !torch.list<vtensor<[3,1,2,3],f32>>, !torch.int -> !torch.vtensor<[3,2,2,3],f32>
// CHECK:           return %[[Y]] : !torch.vtensor<[3,2,2,3],f32>

func.func @test_gru_bidirectional_y_only(%arg0: !torch.vtensor<[3,2,4],f32>, %arg1: !torch.vtensor<[2,9,4],f32>, %arg2: !torch.vtensor<[2,9,3],f32>) -> !torch.vtensor<[3,2,2,3],f32> attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %0 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2) {torch.onnx.direction = "bidirectional", torch.onnx.hidden_size = 3 : si64} : (!torch.vtensor<[3,2,4],f32>, !torch.vtensor<[2,9,4],f32>, !torch.vtensor<[2,9,3],f32>) -> !torch.vtensor<[3,2,2,3],f32>
  return %0 : !torch.vtensor<[3,2,2,3],f32>
}

// -----

// With linear_before_reset = 1, H.Rh^T + Rbh joins the z and r matmul, so the
// loop body has only one aten.linear and one f activation.

// CHECK-LABEL:   func.func @test_gru_linear_before_reset(
// CHECK:           %[[C1:.*]] = torch.constant.int 1{{$}}
// CHECK:           %[[C2:.*]] = torch.constant.int 2{{$}}
// CHECK:           %[[C4:.*]] = torch.constant.int 4{{$}}
// CHECK:           %[[H0_SHAPE:.*]] = torch.prim.ListConstruct %[[C1]], %[[C2]], %[[C4]] : {{.*}} -> !torch.list<int>
// CHECK:           %[[H0_ZEROS:.*]] = torch.aten.zeros %[[H0_SHAPE]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:           %[[C0:.*]] = torch.constant.int 0{{$}}
// CHECK:           %[[W:.*]] = torch.aten.select.int %arg1, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[12,5],f32>
// CHECK:           %[[R:.*]] = torch.aten.select.int %arg2, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[12,4],f32>
// CHECK:           %[[B:.*]] = torch.aten.select.int %arg3, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[24],f32>
// CHECK:           %[[C12:.*]] = torch.constant.int 12{{$}}
// CHECK:           %[[WB:.*]] = torch.aten.slice.Tensor %[[B]], %[[C0]], %[[C0]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[12],f32>
// CHECK:           %[[C24:.*]] = torch.constant.int 24{{$}}
// CHECK:           %[[RB:.*]] = torch.aten.slice.Tensor %[[B]], %[[C0]], %[[C12]], %[[C24]], %[[C1]] : {{.*}} -> !torch.vtensor<[12],f32>
// CHECK:           %[[H0:.*]] = torch.aten.select.int %[[H0_ZEROS]], %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:           %[[X_FLAT:.*]] = torch.aten.flatten.using_ints %arg0, %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[6,5],f32>
// CHECK:           %[[XP_FLAT:.*]] = torch.aten.linear %[[X_FLAT]], %[[W]], %[[WB]] : {{.*}} -> !torch.vtensor<[6,12],f32>
// CHECK:           %[[C3:.*]] = torch.constant.int 3{{$}}
// CHECK:           %[[XP_SIZES:.*]] = torch.prim.ListConstruct %[[C3]], %[[C2]] : {{.*}} -> !torch.list<int>
// CHECK:           %[[X_PROJ:.*]] = torch.aten.unflatten.int %[[XP_FLAT]], %[[C0]], %[[XP_SIZES]] : {{.*}} -> !torch.vtensor<[3,2,12],f32>
// CHECK:           %[[Y_SHAPE:.*]] = torch.prim.ListConstruct %[[C3]], %[[C2]], %[[C4]] : {{.*}} -> !torch.list<int>
// CHECK:           %[[Y_INIT:.*]] = torch.aten.zeros %[[Y_SHAPE]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : {{.*}} -> !torch.vtensor<[3,2,4],f32>
// CHECK:           %[[LOOP:.*]]:2 = torch.prim.Loop %[[C3]], %{{.*}}, init(%[[Y_INIT]], %[[H0]]) {
// CHECK:           ^bb0(%[[T:.*]]: !torch.int, %[[Y_PREV:.*]]: !torch.vtensor<[3,2,4],f32>, %[[H_PREV:.*]]: !torch.vtensor<[2,4],f32>):
// CHECK:             %[[XT:.*]] = torch.aten.select.int %[[X_PROJ]], %[[C0]], %[[T]] : {{.*}} -> !torch.vtensor<[2,12],f32>
// CHECK:             %[[HR:.*]] = torch.aten.linear %[[H_PREV]], %[[R]], %[[RB]] : {{.*}} -> !torch.vtensor<[2,12],f32>
// CHECK:             %[[C8:.*]] = torch.constant.int 8{{$}}
// CHECK:             %[[ZR_IN:.*]] = torch.aten.slice.Tensor %[[XT]], %[[C1]], %[[C0]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_REC:.*]] = torch.aten.slice.Tensor %[[HR]], %[[C1]], %[[C0]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_PRE:.*]] = torch.aten.add.Tensor %[[ZR_IN]], %[[ZR_REC]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR:.*]] = torch.aten.sigmoid %[[ZR_PRE]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[Z:.*]] = torch.aten.slice.Tensor %[[ZR]], %[[C1]], %[[C0]], %[[C4]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[R_GATE:.*]] = torch.aten.slice.Tensor %[[ZR]], %[[C1]], %[[C4]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_IN:.*]] = torch.aten.slice.Tensor %[[XT]], %[[C1]], %[[C8]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_REC:.*]] = torch.aten.slice.Tensor %[[HR]], %[[C1]], %[[C8]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_R:.*]] = torch.aten.mul.Tensor %[[H_REC]], %[[R_GATE]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_PRE:.*]] = torch.aten.add.Tensor %[[H_IN]], %[[H_R]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[HT:.*]] = torch.aten.tanh %[[H_PRE]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[ONE_MINUS_Z:.*]] = torch.aten.rsub.Scalar %[[Z]], %[[C1]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[HT_SCALED:.*]] = torch.aten.mul.Tensor %[[ONE_MINUS_Z]], %[[HT]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_SCALED:.*]] = torch.aten.mul.Tensor %[[H_PREV]], %[[Z]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_NEW:.*]] = torch.aten.add.Tensor %[[HT_SCALED]], %[[H_SCALED]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_UNSQ:.*]] = torch.aten.unsqueeze %[[H_NEW]], %[[C0]] : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:             %[[NEXT:.*]] = torch.aten.add.int %[[T]], %[[C1]] : {{.*}} -> !torch.int
// CHECK:             %[[Y_NEW:.*]] = torch.aten.slice_scatter %[[Y_PREV]], %[[H_UNSQ]], %[[C0]], %[[T]], %[[NEXT]], %[[C1]] : {{.*}} -> !torch.vtensor<[3,2,4],f32>
// CHECK:             torch.prim.Loop.condition %{{.*}}, iter(%[[Y_NEW]], %[[H_NEW]] :
// CHECK:           %[[Y_H:.*]] = torch.aten.unsqueeze %[[LOOP]]#1, %[[C0]] : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:           %[[Y:.*]] = torch.aten.unsqueeze %[[LOOP]]#0, %[[C1]] : {{.*}} -> !torch.vtensor<[3,1,2,4],f32>
// CHECK:           return %[[Y]], %[[Y_H]] : !torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>

func.func @test_gru_linear_before_reset(%arg0: !torch.vtensor<[3,2,5],f32>, %arg1: !torch.vtensor<[1,12,5],f32>, %arg2: !torch.vtensor<[1,12,4],f32>, %arg3: !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3) {torch.onnx.hidden_size = 4 : si64, torch.onnx.linear_before_reset = 1 : si64} : (!torch.vtensor<[3,2,5],f32>, !torch.vtensor<[1,12,5],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,24],f32>) -> (!torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,1,2,4],f32>, !torch.vtensor<[1,2,4],f32>
}

// -----

// Bidirectional with linear_before_reset = 1: each direction keeps its full R
// and Rb slice and runs one recurrence aten.linear and one f activation per
// loop body.

// CHECK-LABEL:   func.func @test_gru_bidirectional_linear_before_reset(
// CHECK:           %[[C0:.*]] = torch.constant.int 0{{$}}
// CHECK:           %[[W_F:.*]] = torch.aten.select.int %arg1, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[12,5],f32>
// CHECK:           %[[R_F:.*]] = torch.aten.select.int %arg2, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[12,4],f32>
// CHECK:           %[[B_F:.*]] = torch.aten.select.int %arg3, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[24],f32>
// CHECK:           %[[C12:.*]] = torch.constant.int 12{{$}}
// CHECK:           %[[C1:.*]] = torch.constant.int 1{{$}}
// CHECK:           %[[WB_F:.*]] = torch.aten.slice.Tensor %[[B_F]], %[[C0]], %[[C0]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[12],f32>
// CHECK:           %[[C24:.*]] = torch.constant.int 24{{$}}
// CHECK:           %[[RB_F:.*]] = torch.aten.slice.Tensor %[[B_F]], %[[C0]], %[[C12]], %[[C24]], %[[C1]] : {{.*}} -> !torch.vtensor<[12],f32>
// CHECK:           %[[H0_F:.*]] = torch.aten.select.int %arg4, %[[C0]], %[[C0]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:           %[[W_B:.*]] = torch.aten.select.int %arg1, %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[12,5],f32>
// CHECK:           %[[R_B:.*]] = torch.aten.select.int %arg2, %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[12,4],f32>
// CHECK:           %[[B_B:.*]] = torch.aten.select.int %arg3, %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[24],f32>
// CHECK:           %[[WB_B:.*]] = torch.aten.slice.Tensor %[[B_B]], %[[C0]], %[[C0]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[12],f32>
// CHECK:           %[[RB_B:.*]] = torch.aten.slice.Tensor %[[B_B]], %[[C0]], %[[C12]], %[[C24]], %[[C1]] : {{.*}} -> !torch.vtensor<[12],f32>
// CHECK:           %[[H0_B:.*]] = torch.aten.select.int %arg4, %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:           %[[X_FLAT_F:.*]] = torch.aten.flatten.using_ints %arg0, %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[6,5],f32>
// CHECK:           %[[XP_FLAT_F:.*]] = torch.aten.linear %[[X_FLAT_F]], %[[W_F]], %[[WB_F]] : {{.*}} -> !torch.vtensor<[6,12],f32>
// CHECK:           %[[C3:.*]] = torch.constant.int 3{{$}}
// CHECK:           %[[C2:.*]] = torch.constant.int 2{{$}}
// CHECK:           %[[XP_SIZES:.*]] = torch.prim.ListConstruct %[[C3]], %[[C2]] : {{.*}} -> !torch.list<int>
// CHECK:           %[[X_PROJ_F:.*]] = torch.aten.unflatten.int %[[XP_FLAT_F]], %[[C0]], %[[XP_SIZES]] : {{.*}} -> !torch.vtensor<[3,2,12],f32>
// CHECK:           %[[C4:.*]] = torch.constant.int 4{{$}}
// CHECK:           %[[Y_SHAPE:.*]] = torch.prim.ListConstruct %[[C3]], %[[C2]], %[[C4]] : {{.*}} -> !torch.list<int>
// CHECK:           %[[Y_INIT_F:.*]] = torch.aten.zeros %[[Y_SHAPE]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : {{.*}} -> !torch.vtensor<[3,2,4],f32>
// CHECK:           %[[LOOP_F:.*]]:2 = torch.prim.Loop %[[C3]], %{{.*}}, init(%[[Y_INIT_F]], %[[H0_F]]) {
// CHECK:           ^bb0(%[[T_F:.*]]: !torch.int, %[[Y_PREV_F:.*]]: !torch.vtensor<[3,2,4],f32>, %[[H_PREV_F:.*]]: !torch.vtensor<[2,4],f32>):
// CHECK:             %[[XT_F:.*]] = torch.aten.select.int %[[X_PROJ_F]], %[[C0]], %[[T_F]] : {{.*}} -> !torch.vtensor<[2,12],f32>
// CHECK:             %[[HR_F:.*]] = torch.aten.linear %[[H_PREV_F]], %[[R_F]], %[[RB_F]] : {{.*}} -> !torch.vtensor<[2,12],f32>
// CHECK:             %[[C8:.*]] = torch.constant.int 8{{$}}
// CHECK:             %[[ZR_IN_F:.*]] = torch.aten.slice.Tensor %[[XT_F]], %[[C1]], %[[C0]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_REC_F:.*]] = torch.aten.slice.Tensor %[[HR_F]], %[[C1]], %[[C0]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_PRE_F:.*]] = torch.aten.add.Tensor %[[ZR_IN_F]], %[[ZR_REC_F]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_F:.*]] = torch.aten.sigmoid %[[ZR_PRE_F]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[Z_F:.*]] = torch.aten.slice.Tensor %[[ZR_F]], %[[C1]], %[[C0]], %[[C4]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[R_GATE_F:.*]] = torch.aten.slice.Tensor %[[ZR_F]], %[[C1]], %[[C4]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_IN_F:.*]] = torch.aten.slice.Tensor %[[XT_F]], %[[C1]], %[[C8]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_REC_F:.*]] = torch.aten.slice.Tensor %[[HR_F]], %[[C1]], %[[C8]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_R_F:.*]] = torch.aten.mul.Tensor %[[H_REC_F]], %[[R_GATE_F]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_PRE_F:.*]] = torch.aten.add.Tensor %[[H_IN_F]], %[[H_R_F]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[HT_F:.*]] = torch.aten.tanh %[[H_PRE_F]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[ONE_MINUS_Z_F:.*]] = torch.aten.rsub.Scalar %[[Z_F]], %[[C1]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[HT_SCALED_F:.*]] = torch.aten.mul.Tensor %[[ONE_MINUS_Z_F]], %[[HT_F]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_SCALED_F:.*]] = torch.aten.mul.Tensor %[[H_PREV_F]], %[[Z_F]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_NEW_F:.*]] = torch.aten.add.Tensor %[[HT_SCALED_F]], %[[H_SCALED_F]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_UNSQ_F:.*]] = torch.aten.unsqueeze %[[H_NEW_F]], %[[C0]] : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:             %[[NEXT_F:.*]] = torch.aten.add.int %[[T_F]], %[[C1]] : {{.*}} -> !torch.int
// CHECK:             %[[Y_NEW_F:.*]] = torch.aten.slice_scatter %[[Y_PREV_F]], %[[H_UNSQ_F]], %[[C0]], %[[T_F]], %[[NEXT_F]], %[[C1]] : {{.*}} -> !torch.vtensor<[3,2,4],f32>
// CHECK:             torch.prim.Loop.condition %{{.*}}, iter(%[[Y_NEW_F]], %[[H_NEW_F]] :
// CHECK:           %[[Y_H_F:.*]] = torch.aten.unsqueeze %[[LOOP_F]]#1, %[[C0]] : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:           %[[Y_F:.*]] = torch.aten.unsqueeze %[[LOOP_F]]#0, %[[C1]] : {{.*}} -> !torch.vtensor<[3,1,2,4],f32>
// CHECK:           %[[DIMS:.*]] = torch.prim.ListConstruct %[[C0]] : {{.*}} -> !torch.list<int>
// CHECK:           %[[X_REV:.*]] = torch.aten.flip %arg0, %[[DIMS]] : {{.*}} -> !torch.vtensor<[3,2,5],f32>
// CHECK:           %[[X_FLAT_B:.*]] = torch.aten.flatten.using_ints %[[X_REV]], %[[C0]], %[[C1]] : {{.*}} -> !torch.vtensor<[6,5],f32>
// CHECK:           %[[XP_FLAT_B:.*]] = torch.aten.linear %[[X_FLAT_B]], %[[W_B]], %[[WB_B]] : {{.*}} -> !torch.vtensor<[6,12],f32>
// CHECK:           %[[X_PROJ_B:.*]] = torch.aten.unflatten.int %[[XP_FLAT_B]], %[[C0]], %[[XP_SIZES]] : {{.*}} -> !torch.vtensor<[3,2,12],f32>
// CHECK:           %[[Y_INIT_B:.*]] = torch.aten.zeros %[[Y_SHAPE]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : {{.*}} -> !torch.vtensor<[3,2,4],f32>
// CHECK:           %[[LOOP_B:.*]]:2 = torch.prim.Loop %[[C3]], %{{.*}}, init(%[[Y_INIT_B]], %[[H0_B]]) {
// CHECK:           ^bb0(%[[T_B:.*]]: !torch.int, %[[Y_PREV_B:.*]]: !torch.vtensor<[3,2,4],f32>, %[[H_PREV_B:.*]]: !torch.vtensor<[2,4],f32>):
// CHECK:             %[[XT_B:.*]] = torch.aten.select.int %[[X_PROJ_B]], %[[C0]], %[[T_B]] : {{.*}} -> !torch.vtensor<[2,12],f32>
// CHECK:             %[[HR_B:.*]] = torch.aten.linear %[[H_PREV_B]], %[[R_B]], %[[RB_B]] : {{.*}} -> !torch.vtensor<[2,12],f32>
// CHECK:             %[[C8:.*]] = torch.constant.int 8{{$}}
// CHECK:             %[[ZR_IN_B:.*]] = torch.aten.slice.Tensor %[[XT_B]], %[[C1]], %[[C0]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_REC_B:.*]] = torch.aten.slice.Tensor %[[HR_B]], %[[C1]], %[[C0]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_PRE_B:.*]] = torch.aten.add.Tensor %[[ZR_IN_B]], %[[ZR_REC_B]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[ZR_B:.*]] = torch.aten.sigmoid %[[ZR_PRE_B]] : {{.*}} -> !torch.vtensor<[2,8],f32>
// CHECK:             %[[Z_B:.*]] = torch.aten.slice.Tensor %[[ZR_B]], %[[C1]], %[[C0]], %[[C4]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[R_GATE_B:.*]] = torch.aten.slice.Tensor %[[ZR_B]], %[[C1]], %[[C4]], %[[C8]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_IN_B:.*]] = torch.aten.slice.Tensor %[[XT_B]], %[[C1]], %[[C8]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_REC_B:.*]] = torch.aten.slice.Tensor %[[HR_B]], %[[C1]], %[[C8]], %[[C12]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_R_B:.*]] = torch.aten.mul.Tensor %[[H_REC_B]], %[[R_GATE_B]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_PRE_B:.*]] = torch.aten.add.Tensor %[[H_IN_B]], %[[H_R_B]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[HT_B:.*]] = torch.aten.tanh %[[H_PRE_B]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[ONE_MINUS_Z_B:.*]] = torch.aten.rsub.Scalar %[[Z_B]], %[[C1]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[HT_SCALED_B:.*]] = torch.aten.mul.Tensor %[[ONE_MINUS_Z_B]], %[[HT_B]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_SCALED_B:.*]] = torch.aten.mul.Tensor %[[H_PREV_B]], %[[Z_B]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_NEW_B:.*]] = torch.aten.add.Tensor %[[HT_SCALED_B]], %[[H_SCALED_B]], %[[C1]] : {{.*}} -> !torch.vtensor<[2,4],f32>
// CHECK:             %[[H_UNSQ_B:.*]] = torch.aten.unsqueeze %[[H_NEW_B]], %[[C0]] : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:             %[[NEXT_B:.*]] = torch.aten.add.int %[[T_B]], %[[C1]] : {{.*}} -> !torch.int
// CHECK:             %[[Y_NEW_B:.*]] = torch.aten.slice_scatter %[[Y_PREV_B]], %[[H_UNSQ_B]], %[[C0]], %[[T_B]], %[[NEXT_B]], %[[C1]] : {{.*}} -> !torch.vtensor<[3,2,4],f32>
// CHECK:             torch.prim.Loop.condition %{{.*}}, iter(%[[Y_NEW_B]], %[[H_NEW_B]] :
// CHECK:           %[[Y_H_B:.*]] = torch.aten.unsqueeze %[[LOOP_B]]#1, %[[C0]] : {{.*}} -> !torch.vtensor<[1,2,4],f32>
// CHECK:           %[[Y_REV_B:.*]] = torch.aten.unsqueeze %[[LOOP_B]]#0, %[[C1]] : {{.*}} -> !torch.vtensor<[3,1,2,4],f32>
// CHECK:           %[[Y_B:.*]] = torch.aten.flip %[[Y_REV_B]], %[[DIMS]] : {{.*}} -> !torch.vtensor<[3,1,2,4],f32>
// CHECK:           %[[Y_LIST:.*]] = torch.prim.ListConstruct %[[Y_F]], %[[Y_B]] : {{.*}} -> !torch.list<vtensor<[3,1,2,4],f32>>
// CHECK:           %[[Y:.*]] = torch.aten.cat %[[Y_LIST]], %[[C1]] : {{.*}} -> !torch.vtensor<[3,2,2,4],f32>
// CHECK:           %[[Y_H_LIST:.*]] = torch.prim.ListConstruct %[[Y_H_F]], %[[Y_H_B]] : {{.*}} -> !torch.list<vtensor<[1,2,4],f32>>
// CHECK:           %[[Y_H:.*]] = torch.aten.cat %[[Y_H_LIST]], %[[C0]] : {{.*}} -> !torch.vtensor<[2,2,4],f32>
// CHECK:           return %[[Y]], %[[Y_H]] : !torch.vtensor<[3,2,2,4],f32>, !torch.vtensor<[2,2,4],f32>

func.func @test_gru_bidirectional_linear_before_reset(%arg0: !torch.vtensor<[3,2,5],f32>, %arg1: !torch.vtensor<[2,12,5],f32>, %arg2: !torch.vtensor<[2,12,4],f32>, %arg3: !torch.vtensor<[2,24],f32>, %arg4: !torch.vtensor<[2,2,4],f32>) -> (!torch.vtensor<[3,2,2,4],f32>, !torch.vtensor<[2,2,4],f32>) attributes {torch.onnx_meta.ir_version = 9 : si64, torch.onnx_meta.opset_version = 22 : si64} {
  %none = torch.constant.none
  %0:2 = torch.operator "onnx.GRU"(%arg0, %arg1, %arg2, %arg3, %none, %arg4) {torch.onnx.direction = "bidirectional", torch.onnx.hidden_size = 4 : si64, torch.onnx.linear_before_reset = 1 : si64} : (!torch.vtensor<[3,2,5],f32>, !torch.vtensor<[2,12,5],f32>, !torch.vtensor<[2,12,4],f32>, !torch.vtensor<[2,24],f32>, !torch.none, !torch.vtensor<[2,2,4],f32>) -> (!torch.vtensor<[3,2,2,4],f32>, !torch.vtensor<[2,2,4],f32>)
  return %0#0, %0#1 : !torch.vtensor<[3,2,2,4],f32>, !torch.vtensor<[2,2,4],f32>
}
