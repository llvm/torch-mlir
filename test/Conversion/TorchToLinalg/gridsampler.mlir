// RUN: torch-mlir-opt <%s -convert-torch-to-linalg -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func @grid_sampler(
// CHECK-DAG: %[[INPUT:.*]] = torch_c.to_builtin_tensor %arg0
// CHECK-DAG: %[[ALIGN:.*]] = torch_c.to_i1
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1.000000e+00 : f32
// CHECK-DAG: %[[TWO:.*]] = arith.constant 2.000000e+00 : f32
// CHECK: %[[H:.*]] = tensor.dim %[[INPUT]], %{{.*}} : tensor<4x10x10x4xf32>
// CHECK: %[[W:.*]] = tensor.dim %[[INPUT]], %{{.*}} : tensor<4x10x10x4xf32>
// CHECK-NEXT: %[[HM1:.*]] = arith.subi %[[H]], %{{.*}} : index
// CHECK-NEXT: %[[WM1:.*]] = arith.subi %[[W]], %{{.*}} : index
// CHECK-NEXT: %[[HM1I:.*]] = arith.index_cast %[[HM1]] : index to i64
// CHECK-NEXT: %[[WM1I:.*]] = arith.index_cast %[[WM1]] : index to i64
// CHECK-NEXT: %[[HM1F:.*]] = arith.sitofp %[[HM1I]] : i64 to f32
// CHECK-NEXT: %[[WM1F:.*]] = arith.sitofp %[[WM1I]] : i64 to f32
// CHECK-NEXT: %[[HHALF:.*]] = arith.divf %[[HM1F]], %[[TWO]] : f32
// CHECK-NEXT: %[[WHALF:.*]] = arith.divf %[[WM1F]], %[[TWO]] : f32
// CHECK-NEXT: %[[HI:.*]] = arith.index_cast %[[H]] : index to i64
// CHECK-NEXT: %[[WI:.*]] = arith.index_cast %[[W]] : index to i64
// CHECK-NEXT: %[[HF:.*]] = arith.sitofp %[[HI]] : i64 to f32
// CHECK-NEXT: %[[WF:.*]] = arith.sitofp %[[WI]] : i64 to f32
// CHECK: linalg.generic
// CHECK-NEXT: ^bb0(%[[GX:.*]]: f32, %[[GY:.*]]: f32, %{{.*}}: f32):
// CHECK-NEXT: %[[GYP1:.*]] = arith.addf %[[GY]], %[[ONE]] : f32
// CHECK-NEXT: %[[GXP1:.*]] = arith.addf %[[GX]], %[[ONE]] : f32
// CHECK-NEXT: %[[AY:.*]] = arith.mulf %[[GYP1]], %[[HHALF]] : f32
// CHECK-NEXT: %[[AX:.*]] = arith.mulf %[[GXP1]], %[[WHALF]] : f32
// CHECK-NEXT: %[[MY:.*]] = arith.mulf %[[GYP1]], %[[HF]] : f32
// CHECK-NEXT: %[[MX:.*]] = arith.mulf %[[GXP1]], %[[WF]] : f32
// CHECK-NEXT: %[[SY:.*]] = arith.subf %[[MY]], %[[ONE]] : f32
// CHECK-NEXT: %[[SX:.*]] = arith.subf %[[MX]], %[[ONE]] : f32
// CHECK-NEXT: %[[UY:.*]] = arith.divf %[[SY]], %[[TWO]] : f32
// CHECK-NEXT: %[[UX:.*]] = arith.divf %[[SX]], %[[TWO]] : f32
// CHECK-NEXT: %[[COORD0:.*]] = arith.select %[[ALIGN]], %[[AY]], %[[UY]] : f32
// CHECK-NEXT: %[[COORD1:.*]] = arith.select %[[ALIGN]], %[[AX]], %[[UX]] : f32
// CHECK-NEXT: %[[LOWERF0:.*]] = math.floor %[[COORD0]] : f32
// CHECK-NEXT: %[[LOWERF1:.*]] = math.floor %[[COORD1]] : f32
// CHECK-NEXT: %[[LOWER0:.*]] = arith.fptosi %[[LOWERF0]] : f32 to i64
// CHECK-NEXT: %[[LOWER1:.*]] = arith.fptosi %[[LOWERF1]] : f32 to i64
// CHECK-NEXT: %[[C0I:.*]] = arith.constant 0 : i64
// CHECK-NEXT: %[[C1I:.*]] = arith.constant 1 : i64
// CHECK-NEXT: %[[UPPER0:.*]] = arith.addi %[[LOWER0]], %[[C1I]] : i64
// CHECK-NEXT: %[[UPPER1:.*]] = arith.addi %[[LOWER1]], %[[C1I]] : i64
// CHECK-NEXT: %[[LGE0:.*]] = arith.cmpi sge, %[[LOWER0]], %[[C0I]] : i64
// CHECK-NEXT: %[[LLE0:.*]] = arith.cmpi sle, %[[LOWER0]], %[[HM1I]] : i64
// CHECK-NEXT: %[[LIN0:.*]] = arith.andi %[[LGE0]], %[[LLE0]] : i1
// CHECK-NEXT: %[[LGE1:.*]] = arith.cmpi sge, %[[LOWER1]], %[[C0I]] : i64
// CHECK-NEXT: %[[LLE1:.*]] = arith.cmpi sle, %[[LOWER1]], %[[WM1I]] : i64
// CHECK-NEXT: %[[LIN1:.*]] = arith.andi %[[LGE1]], %[[LLE1]] : i1
// CHECK-NEXT: %[[UGE0:.*]] = arith.cmpi sge, %[[UPPER0]], %[[C0I]] : i64
// CHECK-NEXT: %[[ULE0:.*]] = arith.cmpi sle, %[[UPPER0]], %[[HM1I]] : i64
// CHECK-NEXT: %[[UIN0:.*]] = arith.andi %[[UGE0]], %[[ULE0]] : i1
// CHECK-NEXT: %[[UGE1:.*]] = arith.cmpi sge, %[[UPPER1]], %[[C0I]] : i64
// CHECK-NEXT: %[[ULE1:.*]] = arith.cmpi sle, %[[UPPER1]], %[[WM1I]] : i64
// CHECK-NEXT: %[[UIN1:.*]] = arith.andi %[[UGE1]], %[[ULE1]] : i1
// CHECK-NEXT: %[[LMAX0:.*]] = arith.maxsi %[[LOWER0]], %[[C0I]] : i64
// CHECK-NEXT: %[[LMIN0:.*]] = arith.minsi %[[LMAX0]], %[[HM1I]] : i64
// CHECK-NEXT: %[[LW0:.*]] = arith.index_cast %[[LMIN0]] : i64 to index
// CHECK-NEXT: %[[LMAX1:.*]] = arith.maxsi %[[LOWER1]], %[[C0I]] : i64
// CHECK-NEXT: %[[LMIN1:.*]] = arith.minsi %[[LMAX1]], %[[WM1I]] : i64
// CHECK-NEXT: %[[LW1:.*]] = arith.index_cast %[[LMIN1]] : i64 to index
// CHECK-NEXT: %[[UMAX0:.*]] = arith.maxsi %[[UPPER0]], %[[C0I]] : i64
// CHECK-NEXT: %[[UMIN0:.*]] = arith.minsi %[[UMAX0]], %[[HM1I]] : i64
// CHECK-NEXT: %[[UP0:.*]] = arith.index_cast %[[UMIN0]] : i64 to index
// CHECK-NEXT: %[[UMAX1:.*]] = arith.maxsi %[[UPPER1]], %[[C0I]] : i64
// CHECK-NEXT: %[[UMIN1:.*]] = arith.minsi %[[UMAX1]], %[[WM1I]] : i64
// CHECK-NEXT: %[[UP1:.*]] = arith.index_cast %[[UMIN1]] : i64 to index
// CHECK-NEXT: %[[N:.*]] = linalg.index 0 : index
// CHECK-NEXT: %[[C:.*]] = linalg.index 1 : index
// CHECK-NEXT: %[[M00:.*]] = arith.andi %[[LIN0]], %[[LIN1]] : i1
// CHECK-NEXT: %[[E00:.*]] = tensor.extract %[[INPUT]][%[[N]], %[[C]], %[[LW0]], %[[LW1]]] : tensor<4x10x10x4xf32>
// CHECK-NEXT: %[[V00:.*]] = arith.select %[[M00]], %[[E00]], %[[ZERO]] : f32
// CHECK-NEXT: %[[M01:.*]] = arith.andi %[[LIN0]], %[[UIN1]] : i1
// CHECK-NEXT: %[[E01:.*]] = tensor.extract %[[INPUT]][%[[N]], %[[C]], %[[LW0]], %[[UP1]]] : tensor<4x10x10x4xf32>
// CHECK-NEXT: %[[V01:.*]] = arith.select %[[M01]], %[[E01]], %[[ZERO]] : f32
// CHECK-NEXT: %[[M10:.*]] = arith.andi %[[UIN0]], %[[LIN1]] : i1
// CHECK-NEXT: %[[E10:.*]] = tensor.extract %[[INPUT]][%[[N]], %[[C]], %[[UP0]], %[[LW1]]] : tensor<4x10x10x4xf32>
// CHECK-NEXT: %[[V10:.*]] = arith.select %[[M10]], %[[E10]], %[[ZERO]] : f32
// CHECK-NEXT: %[[M11:.*]] = arith.andi %[[UIN0]], %[[UIN1]] : i1
// CHECK-NEXT: %[[E11:.*]] = tensor.extract %[[INPUT]][%[[N]], %[[C]], %[[UP0]], %[[UP1]]] : tensor<4x10x10x4xf32>
// CHECK-NEXT: %[[V11:.*]] = arith.select %[[M11]], %[[E11]], %[[ZERO]] : f32
// CHECK-NEXT: arith.subf %[[COORD1]], %[[LOWERF1]] : f32
// CHECK: %[[RE1A:.*]] = math.roundeven %[[COORD1]] : f32
// CHECK-NEXT: %[[EQ1A:.*]] = arith.cmpf oeq, %[[RE1A]], %[[LOWERF1]] : f32
// CHECK-NEXT: %[[NEAR0:.*]] = arith.select %[[EQ1A]], %[[V00]], %[[V01]] : f32
// CHECK: %[[ROW0:.*]] = arith.select %{{.*}}, %{{.*}}, %[[NEAR0]] : f32
// CHECK-NEXT: arith.subf %[[COORD1]], %[[LOWERF1]] : f32
// CHECK: %[[RE1B:.*]] = math.roundeven %[[COORD1]] : f32
// CHECK-NEXT: %[[EQ1B:.*]] = arith.cmpf oeq, %[[RE1B]], %[[LOWERF1]] : f32
// CHECK-NEXT: %[[NEAR1:.*]] = arith.select %[[EQ1B]], %[[V10]], %[[V11]] : f32
// CHECK: %[[ROW1:.*]] = arith.select %{{.*}}, %{{.*}}, %[[NEAR1]] : f32
// CHECK-NEXT: arith.subf %[[COORD0]], %[[LOWERF0]] : f32
// CHECK: %[[RE0:.*]] = math.roundeven %[[COORD0]] : f32
// CHECK-NEXT: %[[EQ0:.*]] = arith.cmpf oeq, %[[RE0]], %[[LOWERF0]] : f32
// CHECK-NEXT: %[[NEAR:.*]] = arith.select %[[EQ0]], %[[ROW0]], %[[ROW1]] : f32
// CHECK: %[[RES:.*]] = arith.select %{{.*}}, %{{.*}}, %[[NEAR]] : f32
// CHECK-NEXT: linalg.yield %[[RES]] : f32
// CHECK: torch_c.from_builtin_tensor %{{.*}} : tensor<?x?x?x?xf32> -> !torch.vtensor<[?,?,?,?],f32>

func.func @grid_sampler(%arg0: !torch.vtensor<[4,10,10,4],f32>, %arg1: !torch.vtensor<[4,6,8,2],f32>) -> !torch.vtensor<[?,?,?,?],f32> {
  %true = torch.constant.bool 0
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 0
  %4 = torch.aten.grid_sampler %arg0, %arg1, %int0, %int1, %true : !torch.vtensor<[4,10,10,4],f32>, !torch.vtensor<[4,6,8,2],f32>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[?,?,?,?],f32>
  return %4 : !torch.vtensor<[?,?,?,?],f32>
}

// -----

// CHECK-LABEL: func @grid_sampler2
// CHECK: #map
// CHECK-DAG: %[[X70:.*]] = arith.addf %[[X68:.*]], %[[X69:.*]] : f32
// CHECK-DAG: %[[X29:.*]] = math.roundeven %{{.*}} : f32
// CHECK-DAG: %[[X71:.*]] = arith.cmpf oeq, %[[X58:.*]], %[[X29:.*]] : f32
// CHECK-DAG: %[[X72:.*]] = arith.select %[[X71:.*]], %[[X52:.*]], %[[X54:.*]] : f32
// CHECK-DAG: %[[X30:.*]] = arith.constant 0 : i64
// CHECK-DAG: %[[X73:.*]] = arith.cmpi eq, %[[X3:.*]], %[[X30:.*]] : i64
// CHECK-DAG: %[[X74:.*]] = arith.select %[[X73:.*]], %[[X70:.*]], %[[X72:.*]] : f32
// CHECK-DAG: %[[X75:.*]] = arith.subf %[[X1:.*]], %[[X57:.*]] : f32
// CHECK-DAG: %[[X76:.*]] = arith.mulf %[[X66:.*]], %[[X75:.*]] : f32
// CHECK-DAG: %[[X77:.*]] = arith.mulf %[[X74:.*]], %[[X57:.*]] : f32
// CHECK-DAG: %[[X78:.*]] = arith.addf %[[X76:.*]], %[[X77:.*]] : f32
// CHECK-DAG: %[[X31:.*]] = math.roundeven %{{.*}} : f32
// CHECK-DAG: %[[X79:.*]] = arith.cmpf oeq, %[[X57:.*]], %[[X31:.*]] : f32
// CHECK-DAG: %[[X80:.*]] = arith.select %[[X79:.*]], %[[X66:.*]], %[[X74:.*]] : f32
// CHECK-DAG: %[[X32:.*]] = arith.constant 0 : i64
// CHECK-DAG: %[[X81:.*]] = arith.cmpi eq, %[[X3:.*]], %[[X32:.*]] : i64
// CHECK-DAG: %[[X82:.*]] = arith.select %[[X81:.*]], %[[X78:.*]], %[[X80:.*]] : f32
// CHECK-DAG: linalg.yield %[[X50:.*]] : f32
// CHECK: return %[[X12:.*]] : !torch.vtensor<[?,?,?,?],f32>
func.func @grid_sampler2(%arg0: !torch.vtensor<[?,?,?,?],f32>, %arg1: !torch.vtensor<[?,?,?,?],f32>) -> !torch.vtensor<[?,?,?,?],f32> {
  %true = torch.constant.bool 0
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 0
  %4 = torch.aten.grid_sampler %arg0, %arg1, %int0, %int1, %true : !torch.vtensor<[?,?,?,?],f32>, !torch.vtensor<[?,?,?,?],f32>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[?,?,?,?],f32>
  return %4 : !torch.vtensor<[?,?,?,?],f32>
}

// -----

// CHECK-LABEL: func @grid_sampler3
// CHECK: #map
// CHECK-DAG:  %[[X15:.*]] = arith.mulf %[[X13:.*]], %[[X8:.*]] : f32
// CHECK-DAG:      %[[Y60:.*]] = arith.mulf %[[X48:.*]], %[[X59:.*]] : f32
// CHECK-DAG:      %[[Y61:.*]] = arith.mulf %[[X50:.*]], %[[X58:.*]] : f32
// CHECK-DAG:      %[[Y62:.*]] = arith.addf %[[X60:.*]], %[[X61:.*]] : f32
// CHECK-DAG:      %[[Y28:.*]] = math.roundeven %{{.*}} : f32
// CHECK-DAG:      %[[Y64:.*]] = arith.select %[[X63:.*]], %[[X48:.*]], %[[X50:.*]] : f32
// CHECK-DAG:      %[[Y29:.*]] = arith.constant 0 : i6
// CHECK-DAG:      %[[Y65:.*]] = arith.cmpi eq, %[[X3:.*]], %[[X28:.*]] : i64
// CHECK-DAG:      %[[Y66:.*]] = arith.select %[[X65:.*]], %[[X62:.*]], %[[X64:.*]] : f32
// CHECK-DAG:      %[[Y67:.*]] = arith.subf %[[X1:.*]], %[[X58:.*]] : f32
// CHECK-DAG:      %[[Y68:.*]] = arith.mulf %[[X52:.*]], %[[X67:.*]] : f32
// CHECK-DAG:      %[[Y69:.*]] = arith.mulf %[[X54:.*]], %[[X58:.*]] : f32
// CHECK-DAG:      %[[Y70:.*]] = arith.addf %[[X68:.*]], %[[X69:.*]] : f32
// CHECK-DAG:      %[[Y30:.*]] = math.roundeven %{{.*}} : f32
// CHECK-DAG:      %[[Y31:.*]] = arith.constant 0 : i64
// CHECK: return %[[X12:.*]] : !torch.vtensor<[?,?,?,?],f32>
func.func @grid_sampler3(%arg0: !torch.vtensor<[?,?,?,?],f32>, %arg1: !torch.vtensor<[?,?,?,?],f32>) -> !torch.vtensor<[?,?,?,?],f32> {
  %false = torch.constant.bool 1
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 0
  %4 = torch.aten.grid_sampler %arg0, %arg1, %int0, %int1, %false : !torch.vtensor<[?,?,?,?],f32>, !torch.vtensor<[?,?,?,?],f32>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[?,?,?,?],f32>
  return %4 : !torch.vtensor<[?,?,?,?],f32>
}

// -----

// CHECK-LABEL: func @grid_sampler4
func.func @grid_sampler4(%arg0: !torch.vtensor<[?,?,?,?],f32>, %arg1: !torch.vtensor<[?,?,?,?],f32>) -> !torch.vtensor<[?,?,?,?],f32> {
  %false = torch.constant.bool 1
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %4 = torch.aten.grid_sampler %arg0, %arg1, %int0, %int1, %false : !torch.vtensor<[?,?,?,?],f32>, !torch.vtensor<[?,?,?,?],f32>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[?,?,?,?],f32>
  return %4 : !torch.vtensor<[?,?,?,?],f32>
}
