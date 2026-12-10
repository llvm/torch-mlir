// RUN: torch-mlir-opt <%s -convert-torch-to-linalg -split-input-file -verify-diagnostics | FileCheck %s

// CHECK: #[[$ATTR_0:.+]] = affine_map<(d0, d1, d2) -> (d1)>
// CHECK: #[[$ATTR_1:.+]] = affine_map<(d0, d1, d2) -> (d0)>
// CHECK: #[[$ATTR_2:.+]] = affine_map<(d0, d1, d2) -> (d0, d2)>
// CHECK-LABEL:   func.func @torchAtenEmbeddingBagPaddingIdx
// CHECK:         %[[VAL_0:.*]]: !torch.vtensor<[1000000,64],f32>
// CHECK:         %[[VAL_1:.*]]: !torch.vtensor<[204790],si64>
// CHECK:         %[[VAL_2:.*]]: !torch.vtensor<[2048],si64>
// CHECK:         %[[VAL_3:.*]] = torch_c.to_builtin_tensor %[[VAL_2]] : !torch.vtensor<[2048],si64> -> tensor<2048xi64>
// CHECK:         %[[VAL_4:.*]] = torch_c.to_builtin_tensor %[[VAL_1]] : !torch.vtensor<[204790],si64> -> tensor<204790xi64>
// CHECK:         %[[VAL_5:.*]] = torch_c.to_builtin_tensor %[[VAL_0]] : !torch.vtensor<[1000000,64],f32> -> tensor<1000000x64xf32>
// CHECK-DAG:     %[[VAL_6:.*]] = torch.constant.bool true
// CHECK-DAG:     %[[VAL_7:.*]] = torch.constant.int 0
// CHECK-DAG:     %[[VAL_8:.*]] = torch.constant.bool true
// CHECK:         %[[CHECK_LAST:.*]] = arith.cmpi eq, {{.*}}, {{.*}} : i64
// CHECK:         %[[ZERO_IDX:.*]] = arith.constant 0 : index
// CHECK:         %[[SAFE_IDX:.*]] = arith.select %[[CHECK_LAST]], %[[ZERO_IDX]], {{.*}} : index
// CHECK:         %[[NEXT_OFFSET_RAW:.*]] = tensor.extract %[[VAL_3]][%[[SAFE_IDX]]] : tensor<2048xi64>
// CHECK:         {{.*}} = arith.select %[[CHECK_LAST]], {{.*}}, %[[NEXT_OFFSET_RAW]] : i64
func.func @torchAtenEmbeddingBagPaddingIdx(%weight: !torch.vtensor<[1000000,64],f32>,
                                           %indices: !torch.vtensor<[204790],si64>,
                                           %offsets: !torch.vtensor<[2048],si64>) -> (!torch.vtensor<[2048,64],f32>,
                                                                                     !torch.vtensor<[0],si64>,
                                                                                     !torch.vtensor<[2048],si64>,
                                                                                     !torch.vtensor<[2048],si64>)
 {
    %scale_grad_by_freq = torch.constant.bool true
    %mode = torch.constant.int 0
    %sparse = torch.constant.bool true
    %per_sample_weights = torch.constant.none
    %include_last_offset = torch.constant.bool false
    %padding_idx = torch.constant.none
    %result0, %result1, %result2, %result3 = torch.aten.embedding_bag.padding_idx %weight,
                                                                                  %indices,
                                                                                  %offsets,
                                                                                  %scale_grad_by_freq,
                                                                                  %mode,
                                                                                  %sparse,
                                                                                  %per_sample_weights,
                                                                                  %include_last_offset,
                                                                                  %padding_idx :
                                                                                               !torch.vtensor<[1000000,64],f32>,
                                                                                               !torch.vtensor<[204790],si64>,
                                                                                               !torch.vtensor<[2048],si64>,
                                                                                               !torch.bool,
                                                                                               !torch.int,
                                                                                               !torch.bool,
                                                                                               !torch.none,
                                                                                               !torch.bool,
                                                                                               !torch.none -> !torch.vtensor<[2048,64],f32>,
                                                                                                              !torch.vtensor<[0],si64>,
                                                                                                              !torch.vtensor<[2048],si64>,
                                                                                                              !torch.vtensor<[2048],si64>

    return %result0, %result1, %result2, %result3 : !torch.vtensor<[2048,64],f32>, !torch.vtensor<[0],si64>, !torch.vtensor<[2048],si64>, !torch.vtensor<[2048],si64>
}

// -----

// CHECK: #[[$IDX_MAP:.+]] = affine_map<(d0, d1, d2) -> (d1)>
// CHECK: #[[$OFF_MAP:.+]] = affine_map<(d0, d1, d2) -> (d0)>
// CHECK: #[[$OUT_MAP:.+]] = affine_map<(d0, d1, d2) -> (d0, d2)>
// CHECK-LABEL:   func.func @torchAtenEmbeddingBagPerSampleWeights
// CHECK-DAG:     %[[INDICES:.*]] = torch_c.to_builtin_tensor %{{.*}} : !torch.vtensor<[7],si64> -> tensor<7xi64>
// CHECK-DAG:     %[[OFFSETS:.*]] = torch_c.to_builtin_tensor %{{.*}} : !torch.vtensor<[3],si64> -> tensor<3xi64>
// CHECK-DAG:     %[[PSW:.*]] = torch_c.to_builtin_tensor %{{.*}} : !torch.vtensor<[7],f32> -> tensor<7xf32>
// CHECK:         linalg.generic {indexing_maps = [#[[$IDX_MAP]], #[[$OFF_MAP]], #[[$IDX_MAP]], #[[$OUT_MAP]]]
// CHECK-SAME:      ins(%[[INDICES]], %[[OFFSETS]], %[[PSW]] : tensor<7xi64>, tensor<3xi64>, tensor<7xf32>)
// CHECK:         ^bb0(%{{.*}}: i64, %{{.*}}: i64, %[[SAMPLE_W:.*]]: f32, %[[ACC:.*]]: f32):
// CHECK:           %[[ROW_ELEM:.*]] = tensor.extract %{{.*}}[%{{.*}}, %{{.*}}] : tensor<10x4xf32>
// CHECK:           %[[SCALED:.*]] = arith.mulf %[[ROW_ELEM]], %[[SAMPLE_W]] : f32
// CHECK:           %[[SUM:.*]] = arith.addf %[[SCALED]], %[[ACC]] : f32
// CHECK:           arith.select %{{.*}}, %[[SUM]], %[[ACC]] : f32
func.func @torchAtenEmbeddingBagPerSampleWeights(%weight: !torch.vtensor<[10,4],f32>,
                                                 %indices: !torch.vtensor<[7],si64>,
                                                 %offsets: !torch.vtensor<[3],si64>,
                                                 %per_sample_weights: !torch.vtensor<[7],f32>) -> !torch.vtensor<[3,4],f32> {
  %false = torch.constant.bool false
  %int0 = torch.constant.int 0
  %none = torch.constant.none
  %result0, %result1, %result2, %result3 = torch.aten.embedding_bag.padding_idx %weight, %indices, %offsets, %false, %int0, %false, %per_sample_weights, %false, %none : !torch.vtensor<[10,4],f32>, !torch.vtensor<[7],si64>, !torch.vtensor<[3],si64>, !torch.bool, !torch.int, !torch.bool, !torch.vtensor<[7],f32>, !torch.bool, !torch.none -> !torch.vtensor<[3,4],f32>, !torch.vtensor<[0],si64>, !torch.vtensor<[3],si64>, !torch.vtensor<[3],si64>
  return %result0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL:   func.func @torchAtenEmbeddingBagPerSampleWeightsF16
// CHECK:         %[[INIT:.*]] = linalg.fill ins(%{{.*}} : f32) outs(%{{.*}} : tensor<3x4xf32>) -> tensor<3x4xf32>
// CHECK:         %[[BAGS:.*]] = linalg.generic
// CHECK-SAME:      outs(%[[INIT]] : tensor<3x4xf32>)
// CHECK:         ^bb0(%{{.*}}: i64, %{{.*}}: i64, %[[SAMPLE_W:.*]]: f16, %[[ACC:.*]]: f32):
// CHECK:           %[[ROW_ELEM:.*]] = tensor.extract %{{.*}}[%{{.*}}, %{{.*}}] : tensor<10x4xf16>
// CHECK:           %[[ROW_ELEM_F32:.*]] = arith.extf %[[ROW_ELEM]] : f16 to f32
// CHECK:           %[[SAMPLE_W_F32:.*]] = arith.extf %[[SAMPLE_W]] : f16 to f32
// CHECK:           %[[SCALED:.*]] = arith.mulf %[[ROW_ELEM_F32]], %[[SAMPLE_W_F32]] : f32
// CHECK:           %[[SUM:.*]] = arith.addf %[[SCALED]], %[[ACC]] : f32
// CHECK:         } -> tensor<3x4xf32>
// CHECK:         linalg.generic {{.*}} ins(%[[BAGS]] : tensor<3x4xf32>) outs(%{{.*}} : tensor<3x4xf16>)
// CHECK:           arith.truncf %{{.*}} : f32 to f16
func.func @torchAtenEmbeddingBagPerSampleWeightsF16(%weight: !torch.vtensor<[10,4],f16>,
                                                    %indices: !torch.vtensor<[7],si64>,
                                                    %offsets: !torch.vtensor<[3],si64>,
                                                    %per_sample_weights: !torch.vtensor<[7],f16>) -> !torch.vtensor<[3,4],f16> {
  %false = torch.constant.bool false
  %int0 = torch.constant.int 0
  %none = torch.constant.none
  %result0, %result1, %result2, %result3 = torch.aten.embedding_bag.padding_idx %weight, %indices, %offsets, %false, %int0, %false, %per_sample_weights, %false, %none : !torch.vtensor<[10,4],f16>, !torch.vtensor<[7],si64>, !torch.vtensor<[3],si64>, !torch.bool, !torch.int, !torch.bool, !torch.vtensor<[7],f16>, !torch.bool, !torch.none -> !torch.vtensor<[3,4],f16>, !torch.vtensor<[0],si64>, !torch.vtensor<[3],si64>, !torch.vtensor<[3],si64>
  return %result0 : !torch.vtensor<[3,4],f16>
}

// -----

// CHECK-LABEL:   func.func @torchAtenEmbeddingBagPerSampleWeightsBF16
// CHECK:         %[[INIT:.*]] = linalg.fill ins(%{{.*}} : f32) outs(%{{.*}} : tensor<3x4xf32>) -> tensor<3x4xf32>
// CHECK:         %[[BAGS:.*]] = linalg.generic
// CHECK-SAME:      outs(%[[INIT]] : tensor<3x4xf32>)
// CHECK:         ^bb0(%{{.*}}: i64, %{{.*}}: i64, %[[SAMPLE_W:.*]]: bf16, %[[ACC:.*]]: f32):
// CHECK:           %[[ROW_ELEM:.*]] = tensor.extract %{{.*}}[%{{.*}}, %{{.*}}] : tensor<10x4xbf16>
// CHECK:           %[[ROW_ELEM_F32:.*]] = arith.extf %[[ROW_ELEM]] : bf16 to f32
// CHECK:           %[[SAMPLE_W_F32:.*]] = arith.extf %[[SAMPLE_W]] : bf16 to f32
// CHECK:           %[[SCALED:.*]] = arith.mulf %[[ROW_ELEM_F32]], %[[SAMPLE_W_F32]] : f32
// CHECK:           %[[SUM:.*]] = arith.addf %[[SCALED]], %[[ACC]] : f32
// CHECK:         } -> tensor<3x4xf32>
// CHECK:         linalg.generic {{.*}} ins(%[[BAGS]] : tensor<3x4xf32>) outs(%{{.*}} : tensor<3x4xbf16>)
// CHECK:           arith.truncf %{{.*}} : f32 to bf16
func.func @torchAtenEmbeddingBagPerSampleWeightsBF16(%weight: !torch.vtensor<[10,4],bf16>,
                                                     %indices: !torch.vtensor<[7],si64>,
                                                     %offsets: !torch.vtensor<[3],si64>,
                                                     %per_sample_weights: !torch.vtensor<[7],bf16>) -> !torch.vtensor<[3,4],bf16> {
  %false = torch.constant.bool false
  %int0 = torch.constant.int 0
  %none = torch.constant.none
  %result0, %result1, %result2, %result3 = torch.aten.embedding_bag.padding_idx %weight, %indices, %offsets, %false, %int0, %false, %per_sample_weights, %false, %none : !torch.vtensor<[10,4],bf16>, !torch.vtensor<[7],si64>, !torch.vtensor<[3],si64>, !torch.bool, !torch.int, !torch.bool, !torch.vtensor<[7],bf16>, !torch.bool, !torch.none -> !torch.vtensor<[3,4],bf16>, !torch.vtensor<[0],si64>, !torch.vtensor<[3],si64>, !torch.vtensor<[3],si64>
  return %result0 : !torch.vtensor<[3,4],bf16>
}

// -----

// CHECK: #[[$K_MAP:.+]] = affine_map<(d0, d1) -> (d1)>
// CHECK: #[[$J_MAP:.+]] = affine_map<(d0, d1) -> (d0)>
// CHECK-LABEL:   func.func @torchAtenEmbeddingBagPaddingIdxSet
// CHECK-DAG:     %[[INDICES:.*]] = torch_c.to_builtin_tensor %{{.*}} : !torch.vtensor<[7],si64> -> tensor<7xi64>
// CHECK-DAG:     %[[OFFSETS:.*]] = torch_c.to_builtin_tensor %{{.*}} : !torch.vtensor<[3],si64> -> tensor<3xi64>
// CHECK-DAG:     %[[PAD_IN:.*]] = torch_c.to_i64 %{{.*}}
// CHECK:         %[[ZERO:.*]] = arith.constant 0 : i64
// CHECK:         %[[PAD_NEG:.*]] = arith.cmpi slt, %[[PAD_IN]], %[[ZERO]] : i64
// CHECK:         %[[NUM_ROWS:.*]] = arith.constant 10 : i64
// CHECK:         %[[PAD_WRAPPED:.*]] = arith.addi %[[PAD_IN]], %[[NUM_ROWS]] : i64
// CHECK:         %[[PAD:.*]] = arith.select %[[PAD_NEG]], %[[PAD_WRAPPED]], %[[PAD_IN]] : i64
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%[[INDICES]], %[[OFFSETS]] : tensor<7xi64>, tensor<3xi64>)
// CHECK:         ^bb0(%[[INDEX:.*]]: i64, %{{.*}}: i64, %[[ACC:.*]]: f32):
// CHECK:           %[[IN_RANGE:.*]] = arith.andi
// CHECK:           %[[NOT_PAD:.*]] = arith.cmpi ne, %[[INDEX]], %[[PAD]] : i64
// CHECK:           %[[IN_BAG:.*]] = arith.andi %[[IN_RANGE]], %[[NOT_PAD]] : i1
// CHECK:           %[[SUM:.*]] = arith.addf %{{.*}}, %[[ACC]] : f32
// CHECK:           arith.select %[[IN_BAG]], %[[SUM]], %[[ACC]] : f32
// CHECK:         %[[NO_BAG:.*]] = arith.constant -1 : i64
// CHECK:         %[[MINUS_ONE:.*]] = linalg.fill ins(%[[NO_BAG]] : i64) outs(%{{.*}} : tensor<7xi64>) -> tensor<7xi64>
// CHECK:         %[[OFFSET2BAG:.*]] = linalg.generic {indexing_maps = [#[[$K_MAP]], #[[$J_MAP]]], iterator_types = ["parallel", "reduction"]}
// CHECK-SAME:      ins(%[[OFFSETS]] : tensor<3xi64>) outs(%[[MINUS_ONE]] : tensor<7xi64>)
// CHECK:         ^bb0(%[[OFFSET:.*]]: i64, %[[BAG:.*]]: i64):
// CHECK:           %[[J:.*]] = linalg.index 0 : index
// CHECK:           %[[J_I64:.*]] = arith.index_cast %[[J]] : index to i64
// CHECK:           %[[STARTED:.*]] = arith.cmpi sle, %[[OFFSET]], %[[J_I64]] : i64
// CHECK:           %[[STEP:.*]] = arith.extui %[[STARTED]] : i1 to i64
// CHECK:           %[[NEXT:.*]] = arith.addi %[[BAG]], %[[STEP]] : i64
// CHECK:           linalg.yield %[[NEXT]] : i64
// CHECK:         } -> tensor<7xi64>
// CHECK:         %[[OFFSET2BAG_CAST:.*]] = tensor.cast %[[OFFSET2BAG]] : tensor<7xi64> to tensor<7xi64>
// CHECK:         torch_c.from_builtin_tensor %[[OFFSET2BAG_CAST]] : tensor<7xi64> -> !torch.vtensor<[7],si64>
func.func @torchAtenEmbeddingBagPaddingIdxSet(%weight: !torch.vtensor<[10,4],f32>,
                                              %indices: !torch.vtensor<[7],si64>,
                                              %offsets: !torch.vtensor<[3],si64>,
                                              %padding_idx: !torch.int) -> (!torch.vtensor<[3,4],f32>, !torch.vtensor<[7],si64>) {
  %false = torch.constant.bool false
  %int0 = torch.constant.int 0
  %none = torch.constant.none
  %result0, %result1, %result2, %result3 = torch.aten.embedding_bag.padding_idx %weight, %indices, %offsets, %false, %int0, %false, %none, %false, %padding_idx : !torch.vtensor<[10,4],f32>, !torch.vtensor<[7],si64>, !torch.vtensor<[3],si64>, !torch.bool, !torch.int, !torch.bool, !torch.none, !torch.bool, !torch.int -> !torch.vtensor<[3,4],f32>, !torch.vtensor<[7],si64>, !torch.vtensor<[3],si64>, !torch.vtensor<[3],si64>
  return %result0, %result1 : !torch.vtensor<[3,4],f32>, !torch.vtensor<[7],si64>
}

// -----

// CHECK-LABEL:   func.func @torchAtenEmbeddingBagPaddingIdxI32Indices
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%{{.*}}, %{{.*}} : tensor<7xi32>, tensor<3xi64>)
// CHECK:         ^bb0(%[[INDEX:.*]]: i32, %{{.*}}: i64, %{{.*}}: f32):
// CHECK:           %[[INDEX_I64:.*]] = arith.extsi %[[INDEX]] : i32 to i64
// CHECK:           arith.cmpi ne, %[[INDEX_I64]], %{{.*}} : i64
func.func @torchAtenEmbeddingBagPaddingIdxI32Indices(%weight: !torch.vtensor<[10,4],f32>,
                                                     %indices: !torch.vtensor<[7],si32>,
                                                     %offsets: !torch.vtensor<[3],si64>) -> !torch.vtensor<[3,4],f32> {
  %false = torch.constant.bool false
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %none = torch.constant.none
  %result0, %result1, %result2, %result3 = torch.aten.embedding_bag.padding_idx %weight, %indices, %offsets, %false, %int0, %false, %none, %false, %int1 : !torch.vtensor<[10,4],f32>, !torch.vtensor<[7],si32>, !torch.vtensor<[3],si64>, !torch.bool, !torch.int, !torch.bool, !torch.none, !torch.bool, !torch.int -> !torch.vtensor<[3,4],f32>, !torch.vtensor<[7],si64>, !torch.vtensor<[3],si64>, !torch.vtensor<[3],si64>
  return %result0 : !torch.vtensor<[3,4],f32>
}

// -----

// CHECK-LABEL:   func.func @torchAtenEmbeddingBagI32IndicesAndOffsets
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%{{.*}}, %{{.*}} : tensor<7xi32>, tensor<3xi32>)
// CHECK:         ^bb0(%{{.*}}: i32, %[[OFFSET:.*]]: i32, %{{.*}}: f32):
// CHECK:           %[[OFFSET_I64:.*]] = arith.extsi %[[OFFSET]] : i32 to i64
// CHECK:           %[[NEXT_OFFSET:.*]] = tensor.extract %{{.*}} : tensor<3xi32>
// CHECK:           %[[NEXT_OFFSET_I64:.*]] = arith.extsi %[[NEXT_OFFSET]] : i32 to i64
// CHECK:           arith.select %{{.*}}, %{{.*}}, %[[NEXT_OFFSET_I64]] : i64
// CHECK:           arith.cmpi slt, %[[OFFSET_I64]], %{{.*}} : i64
// CHECK:           arith.cmpi eq, %[[OFFSET_I64]], %{{.*}} : i64
// CHECK:         linalg.generic {{.*}} iterator_types = ["parallel", "reduction"]
// CHECK-SAME:      ins(%{{.*}} : tensor<3xi32>) outs(%{{.*}} : tensor<7xi32>)
// CHECK:         ^bb0(%[[BAG_OFFSET:.*]]: i32, %[[BAG:.*]]: i32):
// CHECK:           %[[INDEX:.*]] = arith.index_cast %{{.*}} : index to i64
// CHECK:           %[[BAG_OFFSET_I64:.*]] = arith.extsi %[[BAG_OFFSET]] : i32 to i64
// CHECK:           %[[STARTED:.*]] = arith.cmpi sle, %[[BAG_OFFSET_I64]], %[[INDEX]] : i64
// CHECK:           %[[STEP:.*]] = arith.extui %[[STARTED]] : i1 to i32
// CHECK:           arith.addi %[[BAG]], %[[STEP]] : i32
// CHECK:         torch_c.from_builtin_tensor %{{.*}} : tensor<7xi32> -> !torch.vtensor<[7],si32>
func.func @torchAtenEmbeddingBagI32IndicesAndOffsets(%weight: !torch.vtensor<[10,4],f32>,
                                                     %indices: !torch.vtensor<[7],si32>,
                                                     %offsets: !torch.vtensor<[3],si32>) -> (!torch.vtensor<[3,4],f32>, !torch.vtensor<[7],si32>) {
  %false = torch.constant.bool false
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %none = torch.constant.none
  %result0, %result1, %result2, %result3 = torch.aten.embedding_bag.padding_idx %weight, %indices, %offsets, %false, %int0, %false, %none, %false, %int1 : !torch.vtensor<[10,4],f32>, !torch.vtensor<[7],si32>, !torch.vtensor<[3],si32>, !torch.bool, !torch.int, !torch.bool, !torch.none, !torch.bool, !torch.int -> !torch.vtensor<[3,4],f32>, !torch.vtensor<[7],si32>, !torch.vtensor<[3],si32>, !torch.vtensor<[3],si32>
  return %result0, %result1 : !torch.vtensor<[3,4],f32>, !torch.vtensor<[7],si32>
}

// -----

// A static offset2bag result type with one entry per index selects the
// per-index form even without padding_idx.
// CHECK-LABEL:   func.func @torchAtenEmbeddingBagOffset2BagStatic
// CHECK:         %[[OFFSET2BAG:.*]] = linalg.generic {{.*}} iterator_types = ["parallel", "reduction"]
// CHECK-SAME:      outs(%{{.*}} : tensor<7xi64>)
// CHECK:         torch_c.from_builtin_tensor %{{.*}} : tensor<7xi64> -> !torch.vtensor<[7],si64>
func.func @torchAtenEmbeddingBagOffset2BagStatic(%weight: !torch.vtensor<[10,4],f32>,
                                                 %indices: !torch.vtensor<[7],si64>,
                                                 %offsets: !torch.vtensor<[3],si64>,
                                                 %per_sample_weights: !torch.vtensor<[7],f32>) -> !torch.vtensor<[7],si64> {
  %false = torch.constant.bool false
  %int0 = torch.constant.int 0
  %none = torch.constant.none
  %result0, %result1, %result2, %result3 = torch.aten.embedding_bag.padding_idx %weight, %indices, %offsets, %false, %int0, %false, %per_sample_weights, %false, %none : !torch.vtensor<[10,4],f32>, !torch.vtensor<[7],si64>, !torch.vtensor<[3],si64>, !torch.bool, !torch.int, !torch.bool, !torch.vtensor<[7],f32>, !torch.bool, !torch.none -> !torch.vtensor<[3,4],f32>, !torch.vtensor<[7],si64>, !torch.vtensor<[3],si64>, !torch.vtensor<[3],si64>
  return %result1 : !torch.vtensor<[7],si64>
}

// -----

// With a dynamic offset2bag result type, f64 weights take the per-index form.
// CHECK-LABEL:   func.func @torchAtenEmbeddingBagOffset2BagDynamicF64
// CHECK:         %[[OFFSET2BAG:.*]] = linalg.generic {{.*}} iterator_types = ["parallel", "reduction"]
// CHECK-SAME:      outs(%{{.*}} : tensor<?xi64>)
// CHECK:         torch_c.from_builtin_tensor %{{.*}} : tensor<?xi64> -> !torch.vtensor<[?],si64>
func.func @torchAtenEmbeddingBagOffset2BagDynamicF64(%weight: !torch.vtensor<[?,?],f64>,
                                                     %indices: !torch.vtensor<[?],si64>,
                                                     %offsets: !torch.vtensor<[?],si64>) -> !torch.vtensor<[?],si64> {
  %false = torch.constant.bool false
  %int0 = torch.constant.int 0
  %none = torch.constant.none
  %result0, %result1, %result2, %result3 = torch.aten.embedding_bag.padding_idx %weight, %indices, %offsets, %false, %int0, %false, %none, %false, %none : !torch.vtensor<[?,?],f64>, !torch.vtensor<[?],si64>, !torch.vtensor<[?],si64>, !torch.bool, !torch.int, !torch.bool, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[?,?],f64>, !torch.vtensor<[?],si64>, !torch.vtensor<[?],si64>, !torch.vtensor<[?],si64>
  return %result1 : !torch.vtensor<[?],si64>
}

// -----

// With a dynamic offset2bag result type, f32 weights without padding_idx take
// PyTorch's sum fast path, which leaves offset2bag empty.
// CHECK-LABEL:   func.func @torchAtenEmbeddingBagOffset2BagDynamicF32
// CHECK:         %[[EMPTY:.*]] = tensor.empty() : tensor<0xi64>
// CHECK:         tensor.cast %[[EMPTY]] : tensor<0xi64> to tensor<?xi64>
func.func @torchAtenEmbeddingBagOffset2BagDynamicF32(%weight: !torch.vtensor<[?,?],f32>,
                                                     %indices: !torch.vtensor<[?],si64>,
                                                     %offsets: !torch.vtensor<[?],si64>) -> !torch.vtensor<[?],si64> {
  %false = torch.constant.bool false
  %int0 = torch.constant.int 0
  %none = torch.constant.none
  %result0, %result1, %result2, %result3 = torch.aten.embedding_bag.padding_idx %weight, %indices, %offsets, %false, %int0, %false, %none, %false, %none : !torch.vtensor<[?,?],f32>, !torch.vtensor<[?],si64>, !torch.vtensor<[?],si64>, !torch.bool, !torch.int, !torch.bool, !torch.none, !torch.bool, !torch.none -> !torch.vtensor<[?,?],f32>, !torch.vtensor<[?],si64>, !torch.vtensor<[?],si64>, !torch.vtensor<[?],si64>
  return %result1 : !torch.vtensor<[?],si64>
}
