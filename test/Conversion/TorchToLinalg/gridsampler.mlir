// RUN: torch-mlir-opt <%s -convert-torch-to-linalg -split-input-file -verify-diagnostics | FileCheck %s
// RUN: torch-mlir-opt <%s -convert-torch-to-linalg -canonicalize -split-input-file -verify-diagnostics | FileCheck %s --check-prefixes=COORD,LARGE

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
// CHECK: linalg.generic
// CHECK: %[[RE1A:.*]] = math.roundeven %[[COORD1:.*]] : f32
// CHECK-NEXT: %[[EQ1A:.*]] = arith.cmpf oeq, %[[RE1A]], %[[LOWERF1:.*]] : f32
// CHECK-NEXT: %[[NEAR0:.*]] = arith.select %[[EQ1A]], %{{.*}}, %{{.*}} : f32
// CHECK-NEXT: %[[BIL0:.*]] = arith.constant 0 : i64
// CHECK-NEXT: %[[ISBIL0:.*]] = arith.cmpi eq, %{{.*}}, %[[BIL0]] : i64
// CHECK-NEXT: %[[ROW0:.*]] = arith.select %[[ISBIL0]], %{{.*}}, %[[NEAR0]] : f32
// CHECK: %[[RE1B:.*]] = math.roundeven %[[COORD1]] : f32
// CHECK-NEXT: %[[EQ1B:.*]] = arith.cmpf oeq, %[[RE1B]], %[[LOWERF1]] : f32
// CHECK-NEXT: %[[NEAR1:.*]] = arith.select %[[EQ1B]], %{{.*}}, %{{.*}} : f32
// CHECK-NEXT: %[[BIL1:.*]] = arith.constant 0 : i64
// CHECK-NEXT: %[[ISBIL1:.*]] = arith.cmpi eq, %{{.*}}, %[[BIL1]] : i64
// CHECK-NEXT: %[[ROW1:.*]] = arith.select %[[ISBIL1]], %{{.*}}, %[[NEAR1]] : f32
// CHECK: %[[RE0:.*]] = math.roundeven %{{.*}} : f32
// CHECK-NEXT: %[[EQ0:.*]] = arith.cmpf oeq, %[[RE0]], %{{.*}} : f32
// CHECK-NEXT: %[[NEAR:.*]] = arith.select %[[EQ0]], %[[ROW0]], %[[ROW1]] : f32
// CHECK-NEXT: %[[BIL:.*]] = arith.constant 0 : i64
// CHECK-NEXT: %[[ISBIL:.*]] = arith.cmpi eq, %{{.*}}, %[[BIL]] : i64
// CHECK-NEXT: %[[RES:.*]] = arith.select %[[ISBIL]], %{{.*}}, %[[NEAR]] : f32
// CHECK-NEXT: linalg.yield %[[RES]] : f32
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
// CHECK: linalg.generic
// CHECK: %[[RE1A:.*]] = math.roundeven %[[COORD1:.*]] : f32
// CHECK-NEXT: %[[EQ1A:.*]] = arith.cmpf oeq, %[[RE1A]], %[[LOWERF1:.*]] : f32
// CHECK-NEXT: %[[NEAR0:.*]] = arith.select %[[EQ1A]], %{{.*}}, %{{.*}} : f32
// CHECK-NEXT: %[[BIL0:.*]] = arith.constant 0 : i64
// CHECK-NEXT: %[[ISBIL0:.*]] = arith.cmpi eq, %{{.*}}, %[[BIL0]] : i64
// CHECK-NEXT: %[[ROW0:.*]] = arith.select %[[ISBIL0]], %{{.*}}, %[[NEAR0]] : f32
// CHECK: %[[RE1B:.*]] = math.roundeven %[[COORD1]] : f32
// CHECK-NEXT: %[[EQ1B:.*]] = arith.cmpf oeq, %[[RE1B]], %[[LOWERF1]] : f32
// CHECK-NEXT: %[[NEAR1:.*]] = arith.select %[[EQ1B]], %{{.*}}, %{{.*}} : f32
// CHECK-NEXT: %[[BIL1:.*]] = arith.constant 0 : i64
// CHECK-NEXT: %[[ISBIL1:.*]] = arith.cmpi eq, %{{.*}}, %[[BIL1]] : i64
// CHECK-NEXT: %[[ROW1:.*]] = arith.select %[[ISBIL1]], %{{.*}}, %[[NEAR1]] : f32
// CHECK: %[[RE0:.*]] = math.roundeven %{{.*}} : f32
// CHECK-NEXT: %[[EQ0:.*]] = arith.cmpf oeq, %[[RE0]], %{{.*}} : f32
// CHECK-NEXT: %[[NEAR:.*]] = arith.select %[[EQ0]], %[[ROW0]], %[[ROW1]] : f32
// CHECK-NEXT: %[[BIL:.*]] = arith.constant 0 : i64
// CHECK-NEXT: %[[ISBIL:.*]] = arith.cmpi eq, %{{.*}}, %[[BIL]] : i64
// CHECK-NEXT: %[[RES:.*]] = arith.select %[[ISBIL]], %{{.*}}, %[[NEAR]] : f32
// CHECK-NEXT: linalg.yield %[[RES]] : f32
// CHECK: return %[[X12:.*]] : !torch.vtensor<[?,?,?,?],f32>
func.func @grid_sampler3(%arg0: !torch.vtensor<[?,?,?,?],f32>, %arg1: !torch.vtensor<[?,?,?,?],f32>) -> !torch.vtensor<[?,?,?,?],f32> {
  %false = torch.constant.bool 1
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 0
  %4 = torch.aten.grid_sampler %arg0, %arg1, %int0, %int1, %false : !torch.vtensor<[?,?,?,?],f32>, !torch.vtensor<[?,?,?,?],f32>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[?,?,?,?],f32>
  return %4 : !torch.vtensor<[?,?,?,?],f32>
}

// -----

func.func @grid_sampler_border_padding(%arg0: !torch.vtensor<[?,?,?,?],f32>, %arg1: !torch.vtensor<[?,?,?,?],f32>) -> !torch.vtensor<[?,?,?,?],f32> {
  %false = torch.constant.bool 1
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  // expected-error@+1 {{failed to legalize}}
  %4 = torch.aten.grid_sampler %arg0, %arg1, %int0, %int1, %false : !torch.vtensor<[?,?,?,?],f32>, !torch.vtensor<[?,?,?,?],f32>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[?,?,?,?],f32>
  return %4 : !torch.vtensor<[?,?,?,?],f32>
}

// -----

func.func @grid_sampler_bicubic(%arg0: !torch.vtensor<[1,1,4,4],f32>, %arg1: !torch.vtensor<[1,2,2,2],f32>) -> !torch.vtensor<[1,1,2,2],f32> {
  %false = torch.constant.bool 0
  %int2 = torch.constant.int 2
  %int0 = torch.constant.int 0
  // expected-error@+1 {{failed to legalize}}
  %0 = torch.aten.grid_sampler %arg0, %arg1, %int2, %int0, %false : !torch.vtensor<[1,1,4,4],f32>, !torch.vtensor<[1,2,2,2],f32>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[1,1,2,2],f32>
  return %0 : !torch.vtensor<[1,1,2,2],f32>
}

// -----

func.func @grid_sampler_f16(%arg0: !torch.vtensor<[1,1,4,4],f16>, %arg1: !torch.vtensor<[1,2,2,2],f16>) -> !torch.vtensor<[1,1,2,2],f16> {
  %false = torch.constant.bool 0
  %int0 = torch.constant.int 0
  // expected-error@+1 {{failed to legalize}}
  %0 = torch.aten.grid_sampler %arg0, %arg1, %int0, %int0, %false : !torch.vtensor<[1,1,4,4],f16>, !torch.vtensor<[1,2,2,2],f16>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[1,1,2,2],f16>
  return %0 : !torch.vtensor<[1,1,2,2],f16>
}

// -----

func.func @grid_sampler_5d(%arg0: !torch.vtensor<[1,1,4,4,4],f32>, %arg1: !torch.vtensor<[1,2,2,2,3],f32>) -> !torch.vtensor<[1,1,2,2,2],f32> {
  %false = torch.constant.bool 0
  %int0 = torch.constant.int 0
  // expected-error@+1 {{failed to legalize}}
  %0 = torch.aten.grid_sampler %arg0, %arg1, %int0, %int0, %false : !torch.vtensor<[1,1,4,4,4],f32>, !torch.vtensor<[1,2,2,2,3],f32>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[1,1,2,2,2],f32>
  return %0 : !torch.vtensor<[1,1,2,2,2],f32>
}

// -----

// Round before testing bounds, and guard both conversions and loads.
// COORD-LABEL: func.func @nearest_zeros(
// COORD-DAG: %[[SIZE:.*]] = arith.constant 4.000000e+00 : f32
// COORD-DAG: %[[TWO:.*]] = arith.constant 2.000000e+00 : f32
// COORD-DAG: %[[ONE:.*]] = arith.constant 1.000000e+00 : f32
// COORD: linalg.generic
// COORD: %[[PLUS_ONE:.*]] = arith.addf {{.*}}, %[[ONE]] : f32
// COORD-NEXT: %[[SCALED:.*]] = arith.mulf %[[PLUS_ONE]], %[[SIZE]] : f32
// COORD-NEXT: %[[SHIFTED:.*]] = arith.subf %[[SCALED]], %[[ONE]] : f32
// COORD-NEXT: %[[COORD:.*]] = arith.divf %[[SHIFTED]], %[[TWO]] : f32
// COORD-NEXT: math.roundeven %[[COORD]] : f32
// CHECK-LABEL: func.func @nearest_zeros
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: linalg.generic
// CHECK: %[[ROW:.*]] = math.roundeven {{.*}} : f32
// CHECK: %[[COL:.*]] = math.roundeven {{.*}} : f32
// CHECK: %[[LIMIT:.*]] = arith.constant 9.22337203E+18 : f32
// CHECK: %[[RL:.*]] = arith.cmpf oge, %[[ROW]], %[[ZERO]] : f32
// CHECK: %[[RU:.*]] = arith.cmpf olt, %[[ROW]], %[[LIMIT]] : f32
// CHECK: %[[CL:.*]] = arith.cmpf oge, %[[COL]], %[[ZERO]] : f32
// CHECK: %[[CU:.*]] = arith.cmpf olt, %[[COL]], %[[LIMIT]] : f32
// CHECK: %[[RV:.*]] = arith.andi %[[RL]], %[[RU]] : i1
// CHECK: %[[CV:.*]] = arith.andi %[[CL]], %[[CU]] : i1
// CHECK: %[[CONVERTIBLE:.*]] = arith.andi %[[RV]], %[[CV]] : i1
// CHECK: %[[N:.*]] = linalg.index 0 : index
// CHECK: %[[C:.*]] = linalg.index 1 : index
// CHECK: %[[SAMPLED:.*]] = scf.if %[[CONVERTIBLE]] -> (f32) {
// CHECK-NEXT: %[[RI:.*]] = arith.fptosi %[[ROW]] : f32 to i64
// CHECK-NEXT: %[[CI:.*]] = arith.fptosi %[[COL]] : f32 to i64
// CHECK-NEXT: %[[RB:.*]] = arith.cmpi sle, %[[RI]], {{.*}} : i64
// CHECK-NEXT: %[[CB:.*]] = arith.cmpi sle, %[[CI]], {{.*}} : i64
// CHECK-NEXT: %[[BOUNDS:.*]] = arith.andi %[[RB]], %[[CB]] : i1
// CHECK-NEXT: %[[PIXEL:.*]] = scf.if %[[BOUNDS]] -> (f32) {
// CHECK-NEXT: %[[R:.*]] = arith.index_cast %[[RI]] : i64 to index
// CHECK-NEXT: %[[K:.*]] = arith.index_cast %[[CI]] : i64 to index
// CHECK-NEXT: %[[VALUE:.*]] = tensor.extract {{.*}}[%[[N]], %[[C]], %[[R]], %[[K]]] : tensor<2x3x4x4xf32>
// CHECK-NEXT: scf.yield %[[VALUE]] : f32
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield %[[ZERO]] : f32
// CHECK-NEXT: }
// CHECK-NEXT: scf.yield %[[PIXEL]] : f32
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield %[[ZERO]] : f32
// CHECK-NEXT: }
// CHECK-NEXT: linalg.yield %[[SAMPLED]] : f32
func.func @nearest_zeros(%input: !torch.vtensor<[2,3,4,4],f32>, %grid: !torch.vtensor<[2,1,13,2],f32>) -> !torch.vtensor<[2,3,1,13],f32> {
  %nearest = torch.constant.int 1
  %zeros = torch.constant.int 0
  %align = torch.constant.bool false
  %result = torch.aten.grid_sampler %input, %grid, %nearest, %zeros, %align : !torch.vtensor<[2,3,4,4],f32>, !torch.vtensor<[2,1,13,2],f32>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[2,3,1,13],f32>
  return %result : !torch.vtensor<[2,3,1,13],f32>
}

// -----

// CHECK-LABEL: func.func @nearest_zeros_dynamic
// CHECK: %[[INPUT:.*]] = torch_c.to_builtin_tensor {{.*}} : !torch.vtensor<[?,?,?,?],f32> -> tensor<?x?x?x?xf32>
// CHECK: %[[ONE:.*]] = arith.constant 1 : index
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[HEIGHT_AXIS:.*]] = arith.constant 2 : index
// CHECK: %[[HEIGHT:.*]] = tensor.dim %[[INPUT]], %[[HEIGHT_AXIS]] : tensor<?x?x?x?xf32>
// CHECK: %[[WIDTH_AXIS:.*]] = arith.constant 3 : index
// CHECK: %[[WIDTH:.*]] = tensor.dim %[[INPUT]], %[[WIDTH_AXIS]] : tensor<?x?x?x?xf32>
// CHECK: %[[HEIGHT_LAST:.*]] = arith.subi %[[HEIGHT]], %[[ONE]] : index
// CHECK: %[[WIDTH_LAST:.*]] = arith.subi %[[WIDTH]], %[[ONE]] : index
// CHECK: %[[ROW_MAX:.*]] = arith.index_cast %[[HEIGHT_LAST]] : index to i64
// CHECK: %[[COL_MAX:.*]] = arith.index_cast %[[WIDTH_LAST]] : index to i64
// CHECK: tensor.empty({{.*}}) : tensor<?x?x?x?xf32>
// CHECK: linalg.generic
// CHECK: %[[ROW:.*]] = math.roundeven {{.*}} : f32
// CHECK: %[[COL:.*]] = math.roundeven {{.*}} : f32
// CHECK: %[[SAMPLED:.*]] = scf.if {{.*}} -> (f32) {
// CHECK: %[[RI:.*]] = arith.fptosi %[[ROW]] : f32 to i64
// CHECK: %[[CI:.*]] = arith.fptosi %[[COL]] : f32 to i64
// CHECK: %[[RB:.*]] = arith.cmpi sle, %[[RI]], %[[ROW_MAX]] : i64
// CHECK: %[[CB:.*]] = arith.cmpi sle, %[[CI]], %[[COL_MAX]] : i64
// CHECK: %[[BOUNDS:.*]] = arith.andi %[[RB]], %[[CB]] : i1
// CHECK: %[[PIXEL:.*]] = scf.if %[[BOUNDS]] -> (f32) {
// CHECK: %[[VALUE:.*]] = tensor.extract %[[INPUT]][{{.*}}] : tensor<?x?x?x?xf32>
// CHECK-NEXT: scf.yield %[[VALUE]] : f32
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield %[[ZERO]] : f32
// CHECK-NEXT: }
// CHECK-NEXT: scf.yield %[[PIXEL]] : f32
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield %[[ZERO]] : f32
// CHECK-NEXT: }
// CHECK-NEXT: linalg.yield %[[SAMPLED]] : f32
func.func @nearest_zeros_dynamic(%input: !torch.vtensor<[?,?,?,?],f32>, %grid: !torch.vtensor<[?,?,?,2],f32>, %align: !torch.bool) -> !torch.vtensor<[?,?,?,?],f32> {
  %nearest = torch.constant.int 1
  %zeros = torch.constant.int 0
  %result = torch.aten.grid_sampler %input, %grid, %nearest, %zeros, %align : !torch.vtensor<[?,?,?,?],f32>, !torch.vtensor<[?,?,?,2],f32>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[?,?,?,?],f32>
  return %result : !torch.vtensor<[?,?,?,?],f32>
}

// -----

// 16777219 rounds up to 16777220 in f32. Check the exact integer bound.
// LARGE-LABEL: func.func @nearest_zeros_large_width
// LARGE-DAG: %[[LAST:.*]] = arith.constant 16777219 : i64
// LARGE: scf.if
// LARGE: arith.fptosi
// LARGE: %[[COL:.*]] = arith.fptosi {{.*}} : f32 to i64
// LARGE: %[[COL_VALID:.*]] = arith.cmpi sle, %[[COL]], %[[LAST]] : i64
// LARGE: %[[VALID:.*]] = arith.andi {{.*}}, %[[COL_VALID]] : i1
// LARGE: scf.if %[[VALID]] -> (f32) {
// LARGE: tensor.extract {{.*}} : tensor<1x1x1x16777220xf32>
func.func @nearest_zeros_large_width(%input: !torch.vtensor<[1,1,1,16777220],f32>, %grid: !torch.vtensor<[1,1,1,2],f32>) -> !torch.vtensor<[1,1,1,1],f32> {
  %nearest = torch.constant.int 1
  %zeros = torch.constant.int 0
  %align = torch.constant.bool true
  %result = torch.aten.grid_sampler %input, %grid, %nearest, %zeros, %align : !torch.vtensor<[1,1,1,16777220],f32>, !torch.vtensor<[1,1,1,2],f32>, !torch.int, !torch.int, !torch.bool -> !torch.vtensor<[1,1,1,1],f32>
  return %result : !torch.vtensor<[1,1,1,1],f32>
}
