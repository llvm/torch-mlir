// RUN: torch-mlir-opt <%s -convert-torch-to-tosa --canonicalize -split-input-file -verify-diagnostics | FileCheck %s
// COM: --canonicalize is used to clean up the IR after conversion to make resulting IR easier to read


// CHECK-LABEL:   func.func @AtenMmQint8(
// CHECK-SAME:      %[[LHS:.*]]: !torch.vtensor<[3,4],si8>,
// CHECK-SAME:      %[[RHS:.*]]: !torch.vtensor<[4,3],si8>) -> !torch.vtensor<[3,3],f32> {
// CHECK-DAG:           %[[SHIFT:.*]] = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
// CHECK-DAG:           %[[OUT_SCALE:.*]] = tosa.const values(dense<3.784000e-04> : tensor<1x1xf32>) : () -> tensor<1x1xf32>
// CHECK-DAG:           %[[MUL_OUT_SHAPE:.*]] = tosa.const_shape values(dense<3> : tensor<2xindex>) : () -> !tosa.shape<2>
// CHECK-DAG:           %[[RHS_SHAPE:.*]] = tosa.const_shape values(dense<[1, 4, 3]> : tensor<3xindex>) : () -> !tosa.shape<3>
// CHECK-DAG:           %[[LHS_SHAPE:.*]] = tosa.const_shape values(dense<[1, 3, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
// CHECK-DAG:           %[[RHS_ZP:.*]] = tosa.const values(dense<18> : tensor<1xi8>) : () -> tensor<1xi8>
// CHECK-DAG:           %[[LHS_ZP:.*]] = tosa.const values(dense<-25> : tensor<1xi8>) : () -> tensor<1xi8>
// CHECK:           %[[RHS_TENSOR:.*]] = torch_c.to_builtin_tensor %[[RHS]] : !torch.vtensor<[4,3],si8> -> tensor<4x3xi8>
// CHECK:           %[[LHS_TENSOR:.*]] = torch_c.to_builtin_tensor %[[LHS]] : !torch.vtensor<[3,4],si8> -> tensor<3x4xi8>
// CHECK:           %[[LHS_RESHAPED:.*]] = tosa.reshape %[[LHS_TENSOR]], %[[LHS_SHAPE]] : (tensor<3x4xi8>, !tosa.shape<3>) -> tensor<1x3x4xi8>
// CHECK:           %[[RHS_RESHAPED:.*]] = tosa.reshape %[[RHS_TENSOR]], %[[RHS_SHAPE]] : (tensor<4x3xi8>, !tosa.shape<3>) -> tensor<1x4x3xi8>
// CHECK:           %[[MATMUL:.*]] = tosa.matmul %[[LHS_RESHAPED]], %[[RHS_RESHAPED]], %[[LHS_ZP]], %[[RHS_ZP]] : (tensor<1x3x4xi8>, tensor<1x4x3xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x3x3xi32>
// CHECK:           %[[MATMUL_RESHAPE:.*]] = tosa.reshape %[[MATMUL]], %[[MUL_OUT_SHAPE]] : (tensor<1x3x3xi32>, !tosa.shape<2>) -> tensor<3x3xi32>
// CHECK:           %[[MATMUL_FP32:.*]] = tosa.cast %[[MATMUL_RESHAPE]] input_unsigned(false) : (tensor<3x3xi32>) -> tensor<3x3xf32>
// CHECK:           %[[OUT_SCALED:.*]] = tosa.mul %[[MATMUL_FP32]], %[[OUT_SCALE]], %[[SHIFT]] : (tensor<3x3xf32>, tensor<1x1xf32>, tensor<1xi8>) -> tensor<3x3xf32>
// CHECK:           %[[RES:.*]] = torch_c.from_builtin_tensor %[[OUT_SCALED]] : tensor<3x3xf32> -> !torch.vtensor<[3,3],f32>
// CHECK:           return %[[RES]]
func.func @AtenMmQint8(%arg0: !torch.vtensor<[3,4],si8>, %arg1: !torch.vtensor<[4,3],si8>) -> !torch.vtensor<[3,3],f32>
{
  %float3.784000e-04 = torch.constant.float 3.784000e-04
  %int0 = torch.constant.int 0
  %int18 = torch.constant.int 18
  %float1.760000e-02 = torch.constant.float 1.760000e-02
  %float2.150000e-02 = torch.constant.float 2.150000e-02
  %int-25 = torch.constant.int -25
  %int-128 = torch.constant.int -128
  %int127 = torch.constant.int 127
  %0 = torch.aten.clamp %arg0, %int-128, %int127 : !torch.vtensor<[3,4],si8>, !torch.int, !torch.int -> !torch.vtensor<[3,4],si8>
  %1 = torch.aten.clamp %arg1, %int-128, %int127 : !torch.vtensor<[4,3],si8>, !torch.int, !torch.int -> !torch.vtensor<[4,3],si8>
  %2 = torch.aten._make_per_tensor_quantized_tensor %0, %float2.150000e-02, %int-25 : !torch.vtensor<[3,4],si8>, !torch.float, !torch.int -> !torch.vtensor<[3,4],!torch.qint8>
  %3 = torch.aten._make_per_tensor_quantized_tensor %1, %float1.760000e-02, %int18 : !torch.vtensor<[4,3],si8>, !torch.float, !torch.int -> !torch.vtensor<[4,3],!torch.qint8>
  %4 = torch.aten.mm %2, %3 : !torch.vtensor<[3,4],!torch.qint8>, !torch.vtensor<[4,3],!torch.qint8> -> !torch.vtensor<[3,3],!torch.qint32>
  %5 = torch.aten.int_repr %4 : !torch.vtensor<[3,3],!torch.qint32> -> !torch.vtensor<[3,3],si32>
  %6 = torch.aten._make_per_tensor_quantized_tensor %5, %float3.784000e-04, %int0 : !torch.vtensor<[3,3],si32>, !torch.float, !torch.int -> !torch.vtensor<[3,3],!torch.qint32>
  %7 = torch.aten.dequantize.tensor %6 : !torch.vtensor<[3,3],!torch.qint32> -> !torch.vtensor<[3,3],f32>
  return %7 : !torch.vtensor<[3,3],f32>
}

// -----
// CHECK-LABEL:   func.func @quantization_per_tensor(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[2,4,4],f32>) -> !torch.vtensor<[2,4,4],!torch.qint8> {
// CHECK:           %[[VAL_0:.*]] = tosa.const values(dense<3.000000e+00> : tensor<1x1x1xf32>) : () -> tensor<1x1x1xf32>
// CHECK:           %[[VAL_1:.*]] = tosa.const values(dense<2.000000e+00> : tensor<1x1x1xf32>) : () -> tensor<1x1x1xf32>
// CHECK:           %[[VAL_2:.*]] = tosa.const values(dense<5.000000e-01> : tensor<1x1x1xf32>) : () -> tensor<1x1x1xf32>
// CHECK:           %[[VAL_3:.*]] = tosa.const values(dense<1.000000e+01> : tensor<1x1x1xf32>) : () -> tensor<1x1x1xf32>
// CHECK:           %[[VAL_4:.*]] = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
// CHECK:           %[[TO_BUILTIN_TENSOR_0:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[2,4,4],f32> -> tensor<2x4x4xf32>
// CHECK:           %[[MUL_0:.*]] = tosa.mul %[[TO_BUILTIN_TENSOR_0]], %[[VAL_3]], %[[VAL_4]] : (tensor<2x4x4xf32>, tensor<1x1x1xf32>, tensor<1xi8>) -> tensor<2x4x4xf32>
// CHECK:           %[[FLOOR_0:.*]] = tosa.floor %[[MUL_0]] : (tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
// CHECK:           %[[SUB_0:.*]] = tosa.sub %[[MUL_0]], %[[FLOOR_0]] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
// CHECK:           %[[CEIL_0:.*]] = tosa.ceil %[[MUL_0]] : (tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
// CHECK:           %[[MUL_1:.*]] = tosa.mul %[[FLOOR_0]], %[[VAL_2]], %[[VAL_4]] : (tensor<2x4x4xf32>, tensor<1x1x1xf32>, tensor<1xi8>) -> tensor<2x4x4xf32>
// CHECK:           %[[FLOOR_1:.*]] = tosa.floor %[[MUL_1]] : (tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
// CHECK:           %[[MUL_2:.*]] = tosa.mul %[[FLOOR_1]], %[[VAL_1]], %[[VAL_4]] : (tensor<2x4x4xf32>, tensor<1x1x1xf32>, tensor<1xi8>) -> tensor<2x4x4xf32>
// CHECK:           %[[EQUAL_0:.*]] = tosa.equal %[[FLOOR_0]], %[[MUL_2]] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xi1>
// CHECK:           %[[EQUAL_1:.*]] = tosa.equal %[[SUB_0]], %[[VAL_2]] : (tensor<2x4x4xf32>, tensor<1x1x1xf32>) -> tensor<2x4x4xi1>
// CHECK:           %[[GREATER_0:.*]] = tosa.greater %[[VAL_2]], %[[SUB_0]] : (tensor<1x1x1xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xi1>
// CHECK:           %[[LOGICAL_AND_0:.*]] = tosa.logical_and %[[EQUAL_1]], %[[EQUAL_0]] : (tensor<2x4x4xi1>, tensor<2x4x4xi1>) -> tensor<2x4x4xi1>
// CHECK:           %[[LOGICAL_OR_0:.*]] = tosa.logical_or %[[GREATER_0]], %[[LOGICAL_AND_0]] : (tensor<2x4x4xi1>, tensor<2x4x4xi1>) -> tensor<2x4x4xi1>
// CHECK:           %[[SELECT_0:.*]] = tosa.select %[[LOGICAL_OR_0]], %[[FLOOR_0]], %[[CEIL_0]] : (tensor<2x4x4xi1>, tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
// CHECK:           %[[ADD_0:.*]] = tosa.add %[[SELECT_0]], %[[VAL_0]] : (tensor<2x4x4xf32>, tensor<1x1x1xf32>) -> tensor<2x4x4xf32>
// CHECK:           %[[CLAMP_0:.*]] = tosa.clamp %[[ADD_0]] min_val(-1.280000e+02 : f32) max_val(1.270000e+02 : f32) : (tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
// CHECK:           %[[CAST_0:.*]] = tosa.cast %[[CLAMP_0]] input_unsigned(false) : (tensor<2x4x4xf32>) -> tensor<2x4x4xi8>
// CHECK:           %[[FROM_BUILTIN_TENSOR_0:.*]] = torch_c.from_builtin_tensor %[[CAST_0]] : tensor<2x4x4xi8> -> !torch.vtensor<[2,4,4],!torch.qint8>
// CHECK:           return %[[FROM_BUILTIN_TENSOR_0]]
func.func @quantization_per_tensor(%arg0: !torch.vtensor<[2,4,4],f32>) -> !torch.vtensor<[2,4,4],!torch.qint8> {
  %dtype = torch.constant.int 12
  %scale = torch.constant.float 0.1
  %zp = torch.constant.int 3
  %0 = torch.aten.quantize_per_tensor %arg0, %scale, %zp, %dtype : !torch.vtensor<[2,4,4],f32>, !torch.float, !torch.int, !torch.int -> !torch.vtensor<[2,4,4],!torch.qint8>
  return %0 : !torch.vtensor<[2,4,4],!torch.qint8>
}

// -----
// A quint8 result is clamped to [0, 255] and cast to i8 through i32, because a
// float to i8 cast saturates at 127.
// CHECK-LABEL:   func.func @quantization_per_tensor_quint8(
// CHECK:           %[[CLAMP:.*]] = tosa.clamp %{{.*}} min_val(0.000000e+00 : f32) max_val(2.550000e+02 : f32) : (tensor<4x8xf32>) -> tensor<4x8xf32>
// CHECK:           %[[CAST_I32:.*]] = tosa.cast %[[CLAMP]] input_unsigned(false) : (tensor<4x8xf32>) -> tensor<4x8xi32>
// CHECK:           %[[CAST_I8:.*]] = tosa.cast %[[CAST_I32]] input_unsigned(false) : (tensor<4x8xi32>) -> tensor<4x8xi8>
// CHECK:           torch_c.from_builtin_tensor %[[CAST_I8]] : tensor<4x8xi8> -> !torch.vtensor<[4,8],!torch.quint8>
func.func @quantization_per_tensor_quint8(%arg0: !torch.vtensor<[4,8],f32>) -> !torch.vtensor<[4,8],!torch.quint8> {
  %dtype = torch.constant.int 13
  %scale = torch.constant.float 1.000000e-01
  %zp = torch.constant.int 0
  %0 = torch.aten.quantize_per_tensor %arg0, %scale, %zp, %dtype : !torch.vtensor<[4,8],f32>, !torch.float, !torch.int, !torch.int -> !torch.vtensor<[4,8],!torch.quint8>
  return %0 : !torch.vtensor<[4,8],!torch.quint8>
}


// -----
// CHECK-LABEL:   func.func @dequantize.self(
// CHECK-SAME:      %[[IN:.*]]: !torch.vtensor<[3,4,3,2],si8>,
// CHECK-SAME:      %[[SCALE:.*]]: !torch.vtensor<[3],f32>,
// CHECK-SAME:      %[[ZP:.*]]: !torch.vtensor<[3],si8>) -> !torch.vtensor<[3,4,3,2],f32> {
// CHECK:           %[[MUL_SHIFT:.*]] = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
// CHECK:           %[[QUANT_PARAM_SHAPE:.*]] = tosa.const_shape values(dense<[3, 1, 1, 1]> : tensor<4xindex>) : () -> !tosa.shape<4>
// CHECK:           %[[IN_TENSOR:.*]] = torch_c.to_builtin_tensor %[[IN]] : !torch.vtensor<[3,4,3,2],si8> -> tensor<3x4x3x2xi8>
// CHECK:           %[[IN_I32:.*]] = tosa.cast %[[IN_TENSOR]] input_unsigned(false) : (tensor<3x4x3x2xi8>) -> tensor<3x4x3x2xi32>
// CHECK:           %[[ZP_TENSOR:.*]] = torch_c.to_builtin_tensor %[[ZP]] : !torch.vtensor<[3],si8> -> tensor<3xi8>
// CHECK:           %[[ZP_I32:.*]] = tosa.cast %[[ZP_TENSOR]] input_unsigned(false) : (tensor<3xi8>) -> tensor<3xi32>
// CHECK:           %[[ZP_RESHAPED:.*]] = tosa.reshape %[[ZP_I32]], %[[QUANT_PARAM_SHAPE]] : (tensor<3xi32>, !tosa.shape<4>) -> tensor<3x1x1x1xi32>
// CHECK:           %[[SUB:.*]] = tosa.sub %[[IN_I32]], %[[ZP_RESHAPED]] : (tensor<3x4x3x2xi32>, tensor<3x1x1x1xi32>) -> tensor<3x4x3x2xi32>
// CHECK:           %[[SUB_CAST:.*]] = tosa.cast %[[SUB]] input_unsigned(false) : (tensor<3x4x3x2xi32>) -> tensor<3x4x3x2xf32>
// CHECK:           %[[SCALE_TENSOR:.*]] = torch_c.to_builtin_tensor %[[SCALE]] : !torch.vtensor<[3],f32> -> tensor<3xf32>
// CHECK:           %[[SCALE_RESHAPED:.*]] = tosa.reshape %[[SCALE_TENSOR]], %[[QUANT_PARAM_SHAPE]] : (tensor<3xf32>, !tosa.shape<4>) -> tensor<3x1x1x1xf32>
// CHECK:           %[[MUL:.*]] = tosa.mul %[[SUB_CAST]], %[[SCALE_RESHAPED]], %[[MUL_SHIFT]] : (tensor<3x4x3x2xf32>, tensor<3x1x1x1xf32>, tensor<1xi8>) -> tensor<3x4x3x2xf32>
// CHECK:           %[[RES:.*]] = torch_c.from_builtin_tensor %[[MUL]]
func.func @dequantize.self(%arg0: !torch.vtensor<[3,4,3,2],si8>, %arg1: !torch.vtensor<[3],f32>, %arg2: !torch.vtensor<[3],si8>) -> !torch.vtensor<[3,4,3,2],f32> {
    %int0 = torch.constant.int 0
    %0 = torch.aten._make_per_channel_quantized_tensor %arg0, %arg1, %arg2, %int0 : !torch.vtensor<[3,4,3,2],si8>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],si8>, !torch.int -> !torch.vtensor<[3,4,3,2],!torch.qint8>
    %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[3,4,3,2],!torch.qint8> -> !torch.vtensor<[3,4,3,2],f32>
    return %1 : !torch.vtensor<[3,4,3,2],f32>
}

// -----
// A quint8 input is zero-extended.
// CHECK-LABEL:   func.func @dequantize.self_quint8(
// CHECK-SAME:      %[[IN:.*]]: !torch.vtensor<[4,8],ui8>) -> !torch.vtensor<[4,8],f32> {
// CHECK-DAG:       %[[ZP:.*]] = tosa.const values(dense<128> : tensor<1x1xi32>) : () -> tensor<1x1xi32>
// CHECK:           %[[IN_TENSOR:.*]] = torch_c.to_builtin_tensor %[[IN]] : !torch.vtensor<[4,8],ui8> -> tensor<4x8xi8>
// CHECK:           %[[IN_I32:.*]] = tosa.cast %[[IN_TENSOR]] input_unsigned(true) : (tensor<4x8xi8>) -> tensor<4x8xi32>
// CHECK:           tosa.sub %[[IN_I32]], %[[ZP]] : (tensor<4x8xi32>, tensor<1x1xi32>) -> tensor<4x8xi32>
func.func @dequantize.self_quint8(%arg0: !torch.vtensor<[4,8],ui8>) -> !torch.vtensor<[4,8],f32> {
    %scale = torch.constant.float 3.000000e-02
    %zp = torch.constant.int 128
    %0 = torch.aten._make_per_tensor_quantized_tensor %arg0, %scale, %zp : !torch.vtensor<[4,8],ui8>, !torch.float, !torch.int -> !torch.vtensor<[4,8],!torch.quint8>
    %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[4,8],!torch.quint8> -> !torch.vtensor<[4,8],f32>
    return %1 : !torch.vtensor<[4,8],f32>
}

// -----
// Several dynamic dims lower, because the qparams broadcast.
// CHECK-LABEL:   func.func @dequantize.self_per_channel_dynamic_dims(
// CHECK-SAME:      %[[IN:.*]]: !torch.vtensor<[?,?,?],si8>, %[[SCALE:.*]]: !torch.vtensor<[?],f32>, %[[ZP:.*]]: !torch.vtensor<[?],si8>) -> !torch.vtensor<[?,?,?],f32> {
// CHECK-DAG:       %[[SHAPE:.*]] = tosa.const_shape values(dense<[1, -1, 1]> : tensor<3xindex>) : () -> !tosa.shape<3>
// CHECK:           %[[IN_TENSOR:.*]] = torch_c.to_builtin_tensor %[[IN]] : !torch.vtensor<[?,?,?],si8> -> tensor<?x?x?xi8>
// CHECK:           %[[IN_I32:.*]] = tosa.cast %[[IN_TENSOR]] input_unsigned(false) : (tensor<?x?x?xi8>) -> tensor<?x?x?xi32>
// CHECK:           %[[ZP_TENSOR:.*]] = torch_c.to_builtin_tensor %[[ZP]] : !torch.vtensor<[?],si8> -> tensor<?xi8>
// CHECK:           %[[ZP_I32:.*]] = tosa.cast %[[ZP_TENSOR]] input_unsigned(false) : (tensor<?xi8>) -> tensor<?xi32>
// CHECK:           %[[ZP_3D:.*]] = tosa.reshape %[[ZP_I32]], %[[SHAPE]] : (tensor<?xi32>, !tosa.shape<3>) -> tensor<1x?x1xi32>
// CHECK:           %[[SUB:.*]] = tosa.sub %[[IN_I32]], %[[ZP_3D]] : (tensor<?x?x?xi32>, tensor<1x?x1xi32>) -> tensor<?x?x?xi32>
// CHECK:           %[[SUB_F32:.*]] = tosa.cast %[[SUB]] input_unsigned(false) : (tensor<?x?x?xi32>) -> tensor<?x?x?xf32>
// CHECK:           %[[SCALE_TENSOR:.*]] = torch_c.to_builtin_tensor %[[SCALE]] : !torch.vtensor<[?],f32> -> tensor<?xf32>
// CHECK:           %[[SCALE_3D:.*]] = tosa.reshape %[[SCALE_TENSOR]], %[[SHAPE]] : (tensor<?xf32>, !tosa.shape<3>) -> tensor<1x?x1xf32>
// CHECK:           %[[MUL:.*]] = tosa.mul %[[SUB_F32]], %[[SCALE_3D]], %{{.*}} : (tensor<?x?x?xf32>, tensor<1x?x1xf32>, tensor<1xi8>) -> tensor<?x?x?xf32>
// CHECK:           torch_c.from_builtin_tensor %[[MUL]] : tensor<?x?x?xf32> -> !torch.vtensor<[?,?,?],f32>
func.func @dequantize.self_per_channel_dynamic_dims(%arg0: !torch.vtensor<[?,?,?],si8>, %arg1: !torch.vtensor<[?],f32>, %arg2: !torch.vtensor<[?],si8>) -> !torch.vtensor<[?,?,?],f32> {
    %int1 = torch.constant.int 1
    %0 = torch.aten._make_per_channel_quantized_tensor %arg0, %arg1, %arg2, %int1 : !torch.vtensor<[?,?,?],si8>, !torch.vtensor<[?],f32>, !torch.vtensor<[?],si8>, !torch.int -> !torch.vtensor<[?,?,?],!torch.qint8>
    %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[?,?,?],!torch.qint8> -> !torch.vtensor<[?,?,?],f32>
    return %1 : !torch.vtensor<[?,?,?],f32>
}

// -----
// A negative per-channel axis counts from the last dim.
// CHECK-LABEL:   func.func @dequantize.self_per_channel_negative_axis(
// CHECK:           %[[ZP:.*]] = tosa.cast %{{.*}} input_unsigned(false) : (tensor<4xi8>) -> tensor<4xi32>
// CHECK:           %[[ZP_2D:.*]] = tosa.reshape %[[ZP]], %{{.*}} : (tensor<4xi32>, !tosa.shape<2>) -> tensor<1x4xi32>
// CHECK:           tosa.sub %{{.*}}, %[[ZP_2D]] : (tensor<3x4xi32>, tensor<1x4xi32>) -> tensor<3x4xi32>
func.func @dequantize.self_per_channel_negative_axis(%arg0: !torch.vtensor<[3,4],si8>, %arg1: !torch.vtensor<[4],f32>, %arg2: !torch.vtensor<[4],si8>) -> !torch.vtensor<[3,4],f32> {
    %int-1 = torch.constant.int -1
    %0 = torch.aten._make_per_channel_quantized_tensor %arg0, %arg1, %arg2, %int-1 : !torch.vtensor<[3,4],si8>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>, !torch.int -> !torch.vtensor<[3,4],!torch.qint8>
    %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[3,4],!torch.qint8> -> !torch.vtensor<[3,4],f32>
    return %1 : !torch.vtensor<[3,4],f32>
}

// -----
// A per-channel scale of length 1 broadcasts, and zero points of dynamic
// length are accepted.
// CHECK-LABEL:   func.func @dequantize.self_per_channel_broadcast_qparams(
// CHECK:           %[[ZP_2D:.*]] = tosa.reshape %{{.*}}, %{{.*}} : (tensor<?xi32>, !tosa.shape<2>) -> tensor<1x?xi32>
// CHECK:           tosa.sub %{{.*}}, %[[ZP_2D]] : (tensor<3x4xi32>, tensor<1x?xi32>) -> tensor<3x4xi32>
// CHECK:           %[[SCALE_2D:.*]] = tosa.reshape %{{.*}}, %{{.*}} : (tensor<1xf32>, !tosa.shape<2>) -> tensor<1x1xf32>
// CHECK:           tosa.mul %{{.*}}, %[[SCALE_2D]], %{{.*}} : (tensor<3x4xf32>, tensor<1x1xf32>, tensor<1xi8>) -> tensor<3x4xf32>
func.func @dequantize.self_per_channel_broadcast_qparams(%arg0: !torch.vtensor<[3,4],si8>, %arg1: !torch.vtensor<[1],f32>, %arg2: !torch.vtensor<[?],si8>) -> !torch.vtensor<[3,4],f32> {
    %int1 = torch.constant.int 1
    %0 = torch.aten._make_per_channel_quantized_tensor %arg0, %arg1, %arg2, %int1 : !torch.vtensor<[3,4],si8>, !torch.vtensor<[1],f32>, !torch.vtensor<[?],si8>, !torch.int -> !torch.vtensor<[3,4],!torch.qint8>
    %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[3,4],!torch.qint8> -> !torch.vtensor<[3,4],f32>
    return %1 : !torch.vtensor<[3,4],f32>
}

// -----
// A dequantize to a non-float result fails to legalize.
func.func @dequantize.self_integer_result(%arg0: !torch.vtensor<[4,8],si8>) -> !torch.vtensor<[4,8],si32> {
    %scale = torch.constant.float 3.000000e-02
    %zp = torch.constant.int 0
    %0 = torch.aten._make_per_tensor_quantized_tensor %arg0, %scale, %zp : !torch.vtensor<[4,8],si8>, !torch.float, !torch.int -> !torch.vtensor<[4,8],!torch.qint8>
    // expected-error @+1 {{failed to legalize operation 'torch.aten.dequantize.self' that was explicitly marked illegal}}
    %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[4,8],!torch.qint8> -> !torch.vtensor<[4,8],si32>
    return %1 : !torch.vtensor<[4,8],si32>
}

// -----

// Positive test: aten per-channel dequantize with f64 scales, the dtype PyTorch
// stores them in. The scale is applied in the f32 result type.

// CHECK-LABEL:   func.func @dequantize.self_per_channel_f64_scales(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[3,4],si8>, %[[ARG1:.*]]: !torch.vtensor<[4],f64>, %[[ARG2:.*]]: !torch.vtensor<[4],si64>) -> !torch.vtensor<[3,4],f32> {
// CHECK:           %[[IN:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[3,4],si8> -> tensor<3x4xi8>
// CHECK:           %[[IN_I32:.*]] = tosa.cast %[[IN]] input_unsigned(false) : (tensor<3x4xi8>) -> tensor<3x4xi32>
// CHECK:           %[[ZP:.*]] = torch_c.to_builtin_tensor %[[ARG2]] : !torch.vtensor<[4],si64> -> tensor<4xi64>
// CHECK:           %[[ZP_I32:.*]] = tosa.cast %[[ZP]] input_unsigned(false) : (tensor<4xi64>) -> tensor<4xi32>
// CHECK:           %[[ZP_2D:.*]] = tosa.reshape %[[ZP_I32]], %{{.*}} : (tensor<4xi32>, !tosa.shape<2>) -> tensor<1x4xi32>
// CHECK:           %[[SUB:.*]] = tosa.sub %[[IN_I32]], %[[ZP_2D]] : (tensor<3x4xi32>, tensor<1x4xi32>) -> tensor<3x4xi32>
// CHECK:           %[[SUB_F32:.*]] = tosa.cast %[[SUB]] input_unsigned(false) : (tensor<3x4xi32>) -> tensor<3x4xf32>
// CHECK:           %[[SCALE_BT:.*]] = torch_c.to_builtin_tensor %[[ARG1]] : !torch.vtensor<[4],f64> -> tensor<4xf64>
// CHECK:           %[[SCALE_F32:.*]] = tosa.cast %[[SCALE_BT]] input_unsigned(false) : (tensor<4xf64>) -> tensor<4xf32>
// CHECK:           %[[SCALE:.*]] = tosa.reshape %[[SCALE_F32]], %{{.*}} : (tensor<4xf32>, !tosa.shape<2>) -> tensor<1x4xf32>
// CHECK:           %[[MUL:.*]] = tosa.mul %[[SUB_F32]], %[[SCALE]], %{{.*}} : (tensor<3x4xf32>, tensor<1x4xf32>, tensor<1xi8>) -> tensor<3x4xf32>
// CHECK:           torch_c.from_builtin_tensor %[[MUL]] : tensor<3x4xf32> -> !torch.vtensor<[3,4],f32>
func.func @dequantize.self_per_channel_f64_scales(%arg0: !torch.vtensor<[3,4],si8>, %arg1: !torch.vtensor<[4],f64>, %arg2: !torch.vtensor<[4],si64>) -> !torch.vtensor<[3,4],f32> {
  %int1 = torch.constant.int 1
  %0 = torch.aten._make_per_channel_quantized_tensor %arg0, %arg1, %arg2, %int1 : !torch.vtensor<[3,4],si8>, !torch.vtensor<[4],f64>, !torch.vtensor<[4],si64>, !torch.int -> !torch.vtensor<[3,4],!torch.qint8>
  %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[3,4],!torch.qint8> -> !torch.vtensor<[3,4],f32>
  return %1 : !torch.vtensor<[3,4],f32>
}

// -----
// Per-channel qparams must be 1-D.
func.func @dequantize.self_per_channel_rank0_scale(%arg0: !torch.vtensor<[3,4],si8>, %arg1: !torch.vtensor<[],f32>, %arg2: !torch.vtensor<[4],si8>) -> !torch.vtensor<[3,4],f32> {
    %int1 = torch.constant.int 1
    %0 = torch.aten._make_per_channel_quantized_tensor %arg0, %arg1, %arg2, %int1 : !torch.vtensor<[3,4],si8>, !torch.vtensor<[],f32>, !torch.vtensor<[4],si8>, !torch.int -> !torch.vtensor<[3,4],!torch.qint8>
    // expected-error @+1 {{failed to legalize operation 'torch.aten.dequantize.self' that was explicitly marked illegal}}
    %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[3,4],!torch.qint8> -> !torch.vtensor<[3,4],f32>
    return %1 : !torch.vtensor<[3,4],f32>
}

// -----
// Per-channel qparams must have one value per index of the axis.
func.func @dequantize.self_per_channel_length_mismatch(%arg0: !torch.vtensor<[3,4],si8>, %arg1: !torch.vtensor<[4],f32>, %arg2: !torch.vtensor<[4],si8>) -> !torch.vtensor<[3,4],f32> {
    %int0 = torch.constant.int 0
    %0 = torch.aten._make_per_channel_quantized_tensor %arg0, %arg1, %arg2, %int0 : !torch.vtensor<[3,4],si8>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>, !torch.int -> !torch.vtensor<[3,4],!torch.qint8>
    // expected-error @+1 {{failed to legalize operation 'torch.aten.dequantize.self' that was explicitly marked illegal}}
    %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[3,4],!torch.qint8> -> !torch.vtensor<[3,4],f32>
    return %1 : !torch.vtensor<[3,4],f32>
}

// -----
// On a dynamic axis, the scales and the zero points must still have the same
// length.
func.func @dequantize.self_per_channel_dynamic_axis_length_mismatch(%arg0: !torch.vtensor<[3,?],si8>, %arg1: !torch.vtensor<[4],f32>, %arg2: !torch.vtensor<[3],si8>) -> !torch.vtensor<[3,?],f32> {
    %int1 = torch.constant.int 1
    %0 = torch.aten._make_per_channel_quantized_tensor %arg0, %arg1, %arg2, %int1 : !torch.vtensor<[3,?],si8>, !torch.vtensor<[4],f32>, !torch.vtensor<[3],si8>, !torch.int -> !torch.vtensor<[3,?],!torch.qint8>
    // expected-error @+1 {{failed to legalize operation 'torch.aten.dequantize.self' that was explicitly marked illegal}}
    %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[3,?],!torch.qint8> -> !torch.vtensor<[3,?],f32>
    return %1 : !torch.vtensor<[3,?],f32>
}

// -----
// A per-channel axis outside the input rank fails to legalize.
func.func @dequantize.self_per_channel_axis_out_of_range(%arg0: !torch.vtensor<[3,4],si8>, %arg1: !torch.vtensor<[4],f32>, %arg2: !torch.vtensor<[4],si8>) -> !torch.vtensor<[3,4],f32> {
    %int2 = torch.constant.int 2
    %0 = torch.aten._make_per_channel_quantized_tensor %arg0, %arg1, %arg2, %int2 : !torch.vtensor<[3,4],si8>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>, !torch.int -> !torch.vtensor<[3,4],!torch.qint8>
    // expected-error @+1 {{failed to legalize operation 'torch.aten.dequantize.self' that was explicitly marked illegal}}
    %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[3,4],!torch.qint8> -> !torch.vtensor<[3,4],f32>
    return %1 : !torch.vtensor<[3,4],f32>
}

// -----
// A runtime (non-constant) per-tensor zero point fails to legalize, since TOSA
// has no runtime scalars.
func.func @dequantize.self_dynamic_zero_point(%arg0: !torch.vtensor<[4,8],si8>, %zp: !torch.int) -> !torch.vtensor<[4,8],f32> {
    %scale = torch.constant.float 3.000000e-02
    %0 = torch.aten._make_per_tensor_quantized_tensor %arg0, %scale, %zp : !torch.vtensor<[4,8],si8>, !torch.float, !torch.int -> !torch.vtensor<[4,8],!torch.qint8>
    // expected-error @+1 {{failed to legalize operation 'torch.aten.dequantize.self' that was explicitly marked illegal}}
    %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[4,8],!torch.qint8> -> !torch.vtensor<[4,8],f32>
    return %1 : !torch.vtensor<[4,8],f32>
}


// -----
// CHECK-LABEL:   func.func @quantized_conv(
// CHECK:           %[[WTS_ZP:.*]] = tosa.const values(dense<3> : tensor<1xi8>) : () -> tensor<1xi8>
// CHECK:           %[[IN_ZP:.*]] = tosa.const values(dense<7> : tensor<1xi8>) : () -> tensor<1xi8>
// CHECK:           %[[CONV:.*]] = tosa.conv2d
// CHECK-SAME:      %[[IN_ZP]], %[[WTS_ZP]] pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<?x7x8x4xi8>, tensor<3x3x2x4xi8>, tensor<?xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<?x5x7x3xi32>
// CHECK-NOT: torch.aten.quantize_per_tensor
// CHECK-NOT: torch.aten.dequantize.self
// CHECK-NOT: torch.aten._make_per_tensor_quantized_tensor
// CHECK-NOT: torch.aten.dequantize.tensor

func.func @quantized_conv(%arg0: !torch.vtensor<[?,4,7,8],si8>, %arg1: !torch.vtensor<[3,4,3,2],si8>, %arg2: !torch.vtensor<[?],f32>) -> !torch.vtensor<[?,3,5,7],f32> {
  %false = torch.constant.bool false
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %float1.000000e-04 = torch.constant.float 1.000000e-04
  %int3 = torch.constant.int 3
  %int7 = torch.constant.int 7
  %float1.000000e-02 = torch.constant.float 1.000000e-02
  %int14 = torch.constant.int 14
  %0 = torch.aten.quantize_per_tensor %arg2, %float1.000000e-04, %int0, %int14 : !torch.vtensor<[?],f32>, !torch.float, !torch.int, !torch.int -> !torch.vtensor<[?],!torch.qint32>
  %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[?],!torch.qint32> -> !torch.vtensor<[?],f32>
  %2 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %4 = torch.prim.ListConstruct  : () -> !torch.list<int>
  %5 = torch.aten._make_per_tensor_quantized_tensor %arg0, %float1.000000e-02, %int7 : !torch.vtensor<[?,4,7,8],si8>, !torch.float, !torch.int -> !torch.vtensor<[?,4,7,8],!torch.qint8>
  %6 = torch.aten._make_per_tensor_quantized_tensor %arg1, %float1.000000e-02, %int3 : !torch.vtensor<[3,4,3,2],si8>, !torch.float, !torch.int -> !torch.vtensor<[3,4,3,2],!torch.qint8>
  %7 = torch.aten.quantize_per_tensor %1, %float1.000000e-04, %int0, %int14 : !torch.vtensor<[?],f32>, !torch.float, !torch.int, !torch.int -> !torch.vtensor<[?],!torch.qint32>
  %8 = torch.aten.int_repr %7 : !torch.vtensor<[?],!torch.qint32> -> !torch.vtensor<[?],si32>
  %9 = torch.aten.convolution %5, %6, %8, %2, %3, %2, %false, %4, %int1 : !torch.vtensor<[?,4,7,8],!torch.qint8>, !torch.vtensor<[3,4,3,2],!torch.qint8>, !torch.vtensor<[?],si32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[?,3,5,7],si32>
  %10 = torch.aten._make_per_tensor_quantized_tensor %9, %float1.000000e-04, %int0 : !torch.vtensor<[?,3,5,7],si32>, !torch.float, !torch.int -> !torch.vtensor<[?,3,5,7],!torch.qint32>
  %11 = torch.aten.dequantize.tensor %10 : !torch.vtensor<[?,3,5,7],!torch.qint32> -> !torch.vtensor<[?,3,5,7],f32>
  return %11 : !torch.vtensor<[?,3,5,7],f32>
}

// -----

// CHECK-LABEL:   func.func @quantized_conv_i16(
// CHECK:           %[[CONV:.*]] = tosa.conv2d
// CHECK-SAME:      acc_type(i48)
func.func @quantized_conv_i16(%arg0: !torch.vtensor<[?,4,7,8],si16>, %arg1: !torch.vtensor<[3,4,3,2],si16>, %arg2: !torch.vtensor<[?],f32>) -> !torch.vtensor<[?,3,5,7],f32> {
  %false = torch.constant.bool false
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %float1.000000e-04 = torch.constant.float 1.000000e-04
  %int3 = torch.constant.int 3
  %int7 = torch.constant.int 7
  %float1.000000e-02 = torch.constant.float 1.000000e-02
  %int14 = torch.constant.int 14
  %0 = torch.aten.quantize_per_tensor %arg2, %float1.000000e-04, %int0, %int14 : !torch.vtensor<[?],f32>, !torch.float, !torch.int, !torch.int -> !torch.vtensor<[?],!torch.qint32>
  %1 = torch.aten.dequantize.self %0 : !torch.vtensor<[?],!torch.qint32> -> !torch.vtensor<[?],f32>
  %2 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %4 = torch.prim.ListConstruct  : () -> !torch.list<int>
  // TOSA spec requires zero-point = 0 for non-int8 integer convs.
  %5 = torch.aten._make_per_tensor_quantized_tensor %arg0, %float1.000000e-02, %int0 : !torch.vtensor<[?,4,7,8],si16>, !torch.float, !torch.int -> !torch.vtensor<[?,4,7,8],!torch.qint16>
  %6 = torch.aten._make_per_tensor_quantized_tensor %arg1, %float1.000000e-02, %int0 : !torch.vtensor<[3,4,3,2],si16>, !torch.float, !torch.int -> !torch.vtensor<[3,4,3,2],!torch.qint16>
  %7 = torch.aten.quantize_per_tensor %1, %float1.000000e-04, %int0, %int14 : !torch.vtensor<[?],f32>, !torch.float, !torch.int, !torch.int -> !torch.vtensor<[?],!torch.qint32>
  %8 = torch.aten.int_repr %7 : !torch.vtensor<[?],!torch.qint32> -> !torch.vtensor<[?],si32>
  %9 = torch.aten.convolution %5, %6, %8, %2, %3, %2, %false, %4, %int1 : !torch.vtensor<[?,4,7,8],!torch.qint16>, !torch.vtensor<[3,4,3,2],!torch.qint16>, !torch.vtensor<[?],si32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[?,3,5,7],si32>
  %10 = torch.aten._make_per_tensor_quantized_tensor %9, %float1.000000e-04, %int0 : !torch.vtensor<[?,3,5,7],si32>, !torch.float, !torch.int -> !torch.vtensor<[?,3,5,7],!torch.qint32>
  %11 = torch.aten.dequantize.tensor %10 : !torch.vtensor<[?,3,5,7],!torch.qint32> -> !torch.vtensor<[?,3,5,7],f32>
  return %11 : !torch.vtensor<[?,3,5,7],f32>
}

// -----

// Positive test: PT2E torch.quantized_decomposed.dequantize_per_tensor with
// static-shape i8 input and constant qparams.
// Checks: cast -> sub -> cast -> mul sequence emitted by the pattern.

// CHECK-LABEL:   func.func @dequantize_per_tensor_basic(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[4,8],si8>) -> !torch.vtensor<[4,8],f32> {
// CHECK-DAG:       %[[SCALE:.*]] = tosa.const values(dense<3.000000e-02> : tensor<1x1xf32>) : () -> tensor<1x1xf32>
// CHECK-DAG:       %[[ZP:.*]] = tosa.const values(dense<-10> : tensor<1x1xi32>) : () -> tensor<1x1xi32>
// CHECK:           %[[BUILTIN:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[4,8],si8> -> tensor<4x8xi8>
// CHECK:           %[[CAST_INT:.*]] = tosa.cast %[[BUILTIN]] input_unsigned(false) : (tensor<4x8xi8>) -> tensor<4x8xi32>
// CHECK:           %[[SUB:.*]] = tosa.sub %[[CAST_INT]], %[[ZP]] : (tensor<4x8xi32>, tensor<1x1xi32>) -> tensor<4x8xi32>
// CHECK:           %[[CAST_FP:.*]] = tosa.cast %[[SUB]] input_unsigned(false) : (tensor<4x8xi32>) -> tensor<4x8xf32>
// CHECK:           %[[MUL:.*]] = tosa.mul %[[CAST_FP]], %[[SCALE]]
// CHECK:           %[[RES:.*]] = torch_c.from_builtin_tensor %[[MUL]] : tensor<4x8xf32> -> !torch.vtensor<[4,8],f32>
// CHECK:           return %[[RES]]
// CHECK-NOT:       torch.quantized_decomposed.dequantize_per_tensor
func.func @dequantize_per_tensor_basic(%arg0: !torch.vtensor<[4,8],si8>) -> !torch.vtensor<[4,8],f32> {
  %scale = torch.constant.float 3.000000e-02
  %zp = torch.constant.int -10
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %0 = torch.quantized_decomposed.dequantize_per_tensor %arg0, %scale, %zp, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<[4,8],si8>, !torch.float, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[4,8],f32>
  return %0 : !torch.vtensor<[4,8],f32>
}

// -----

// Positive test: PT2E dequantize of a ui8 input, which is zero-extended.

// CHECK-LABEL:   func.func @dequantize_per_tensor_unsigned(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[4,8],ui8>) -> !torch.vtensor<[4,8],f32> {
// CHECK-DAG:       %[[ZP:.*]] = tosa.const values(dense<200> : tensor<1x1xi32>) : () -> tensor<1x1xi32>
// CHECK:           %[[BUILTIN:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[4,8],ui8> -> tensor<4x8xi8>
// CHECK:           %[[CAST_INT:.*]] = tosa.cast %[[BUILTIN]] input_unsigned(true) : (tensor<4x8xi8>) -> tensor<4x8xi32>
// CHECK:           %[[SUB:.*]] = tosa.sub %[[CAST_INT]], %[[ZP]] : (tensor<4x8xi32>, tensor<1x1xi32>) -> tensor<4x8xi32>
func.func @dequantize_per_tensor_unsigned(%arg0: !torch.vtensor<[4,8],ui8>) -> !torch.vtensor<[4,8],f32> {
  %scale = torch.constant.float 3.000000e-02
  %zp = torch.constant.int 200
  %qmin = torch.constant.int 0
  %qmax = torch.constant.int 255
  %dtype = torch.constant.int 0
  %none = torch.constant.none
  %0 = torch.quantized_decomposed.dequantize_per_tensor %arg0, %scale, %zp, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<[4,8],ui8>, !torch.float, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[4,8],f32>
  return %0 : !torch.vtensor<[4,8],f32>
}

// -----

// Positive test: PT2E dequantize of a ui16 input to f16. The input is
// zero-extended to i32, which also holds the zero point above the i16 range.
// The scalar scale is applied in the f16 result type.

// CHECK-LABEL:   func.func @dequantize_per_tensor_ui16_to_f16(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[4,8],ui16>) -> !torch.vtensor<[4,8],f16> {
// CHECK-DAG:       %[[SCALE:.*]] = tosa.const values(dense<2.999880e-02> : tensor<1x1xf16>) : () -> tensor<1x1xf16>
// CHECK-DAG:       %[[ZP:.*]] = tosa.const values(dense<40000> : tensor<1x1xi32>) : () -> tensor<1x1xi32>
// CHECK:           %[[BUILTIN:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[4,8],ui16> -> tensor<4x8xi16>
// CHECK:           %[[CAST_INT:.*]] = tosa.cast %[[BUILTIN]] input_unsigned(true) : (tensor<4x8xi16>) -> tensor<4x8xi32>
// CHECK:           %[[SUB:.*]] = tosa.sub %[[CAST_INT]], %[[ZP]] : (tensor<4x8xi32>, tensor<1x1xi32>) -> tensor<4x8xi32>
// CHECK:           %[[CAST_FP:.*]] = tosa.cast %[[SUB]] input_unsigned(false) : (tensor<4x8xi32>) -> tensor<4x8xf16>
// CHECK:           %[[MUL:.*]] = tosa.mul %[[CAST_FP]], %[[SCALE]], %{{.*}} : (tensor<4x8xf16>, tensor<1x1xf16>, tensor<1xi8>) -> tensor<4x8xf16>
// CHECK:           torch_c.from_builtin_tensor %[[MUL]] : tensor<4x8xf16> -> !torch.vtensor<[4,8],f16>
func.func @dequantize_per_tensor_ui16_to_f16(%arg0: !torch.vtensor<[4,8],ui16>) -> !torch.vtensor<[4,8],f16> {
  %scale = torch.constant.float 3.000000e-02
  %zp = torch.constant.int 40000
  %qmin = torch.constant.int 0
  %qmax = torch.constant.int 65535
  %dtype = torch.constant.int 27
  %f16 = torch.constant.int 5
  %0 = torch.quantized_decomposed.dequantize_per_tensor %arg0, %scale, %zp, %qmin, %qmax, %dtype, %f16
      : !torch.vtensor<[4,8],ui16>, !torch.float, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int
      -> !torch.vtensor<[4,8],f16>
  return %0 : !torch.vtensor<[4,8],f16>
}

// -----

// Positive test: PT2E dequantize with several dynamic dims. The scalar qparams
// are constants of the input rank, which broadcast.

// CHECK-LABEL:   func.func @dequantize_per_tensor_dynamic_dims(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[?,?,?],si8>) -> !torch.vtensor<[?,?,?],f32> {
// CHECK-DAG:       %[[SCALE:.*]] = tosa.const values(dense<3.000000e-02> : tensor<1x1x1xf32>) : () -> tensor<1x1x1xf32>
// CHECK-DAG:       %[[ZP:.*]] = tosa.const values(dense<-10> : tensor<1x1x1xi32>) : () -> tensor<1x1x1xi32>
// CHECK:           %[[BUILTIN:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[?,?,?],si8> -> tensor<?x?x?xi8>
// CHECK:           %[[CAST_INT:.*]] = tosa.cast %[[BUILTIN]] input_unsigned(false) : (tensor<?x?x?xi8>) -> tensor<?x?x?xi32>
// CHECK:           %[[SUB:.*]] = tosa.sub %[[CAST_INT]], %[[ZP]] : (tensor<?x?x?xi32>, tensor<1x1x1xi32>) -> tensor<?x?x?xi32>
// CHECK:           %[[CAST_FP:.*]] = tosa.cast %[[SUB]] input_unsigned(false) : (tensor<?x?x?xi32>) -> tensor<?x?x?xf32>
// CHECK:           %[[MUL:.*]] = tosa.mul %[[CAST_FP]], %[[SCALE]], %{{.*}} : (tensor<?x?x?xf32>, tensor<1x1x1xf32>, tensor<1xi8>) -> tensor<?x?x?xf32>
// CHECK:           torch_c.from_builtin_tensor %[[MUL]] : tensor<?x?x?xf32> -> !torch.vtensor<[?,?,?],f32>
func.func @dequantize_per_tensor_dynamic_dims(%arg0: !torch.vtensor<[?,?,?],si8>) -> !torch.vtensor<[?,?,?],f32> {
  %scale = torch.constant.float 3.000000e-02
  %zp = torch.constant.int -10
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %0 = torch.quantized_decomposed.dequantize_per_tensor %arg0, %scale, %zp, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<[?,?,?],si8>, !torch.float, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[?,?,?],f32>
  return %0 : !torch.vtensor<[?,?,?],f32>
}

// -----

// Negative test: SSA (non-constant) scale on PT2E dequantize -> pattern bails
// out; the conversion pass reports the op as illegally unconverted.

func.func @dequantize_per_tensor_dynamic_scale(%arg0: !torch.vtensor<[4,8],si8>, %scale: !torch.float) -> !torch.vtensor<[4,8],f32> {
  %zp = torch.constant.int -10
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.quantized_decomposed.dequantize_per_tensor' that was explicitly marked illegal}}
  %0 = torch.quantized_decomposed.dequantize_per_tensor %arg0, %scale, %zp, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<[4,8],si8>, !torch.float, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[4,8],f32>
  return %0 : !torch.vtensor<[4,8],f32>
}

// -----

// Positive test: PT2E dequantize_per_channel of a ui8 input with ui8 zero
// points, both zero-extended. The qparams are reshaped to broadcast along the
// axis.

// CHECK-LABEL:   func.func @dequantize_per_channel_unsigned(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[3,4],ui8>, %[[SCALES:.*]]: !torch.vtensor<[3],f32>, %[[ZPS:.*]]: !torch.vtensor<[3],ui8>) -> !torch.vtensor<[3,4],f32> {
// CHECK-DAG:       %[[SHIFT:.*]] = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
// CHECK-DAG:       %[[SHAPE:.*]] = tosa.const_shape values(dense<[3, 1]> : tensor<2xindex>) : () -> !tosa.shape<2>
// CHECK:           %[[IN:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[3,4],ui8> -> tensor<3x4xi8>
// CHECK:           %[[IN_I32:.*]] = tosa.cast %[[IN]] input_unsigned(true) : (tensor<3x4xi8>) -> tensor<3x4xi32>
// CHECK:           %[[ZP:.*]] = torch_c.to_builtin_tensor %[[ZPS]] : !torch.vtensor<[3],ui8> -> tensor<3xi8>
// CHECK:           %[[ZP_I32:.*]] = tosa.cast %[[ZP]] input_unsigned(true) : (tensor<3xi8>) -> tensor<3xi32>
// CHECK:           %[[ZP_2D:.*]] = tosa.reshape %[[ZP_I32]], %[[SHAPE]] : (tensor<3xi32>, !tosa.shape<2>) -> tensor<3x1xi32>
// CHECK:           %[[SUB:.*]] = tosa.sub %[[IN_I32]], %[[ZP_2D]] : (tensor<3x4xi32>, tensor<3x1xi32>) -> tensor<3x4xi32>
// CHECK:           %[[SUB_F32:.*]] = tosa.cast %[[SUB]] input_unsigned(false) : (tensor<3x4xi32>) -> tensor<3x4xf32>
// CHECK:           %[[SCALE:.*]] = torch_c.to_builtin_tensor %[[SCALES]] : !torch.vtensor<[3],f32> -> tensor<3xf32>
// CHECK:           %[[SCALE_2D:.*]] = tosa.reshape %[[SCALE]], %[[SHAPE]] : (tensor<3xf32>, !tosa.shape<2>) -> tensor<3x1xf32>
// CHECK:           %[[MUL:.*]] = tosa.mul %[[SUB_F32]], %[[SCALE_2D]], %[[SHIFT]] : (tensor<3x4xf32>, tensor<3x1xf32>, tensor<1xi8>) -> tensor<3x4xf32>
// CHECK:           %[[RES:.*]] = torch_c.from_builtin_tensor %[[MUL]] : tensor<3x4xf32> -> !torch.vtensor<[3,4],f32>
// CHECK:           return %[[RES]]
func.func @dequantize_per_channel_unsigned(%arg0: !torch.vtensor<[3,4],ui8>, %scales: !torch.vtensor<[3],f32>, %zps: !torch.vtensor<[3],ui8>) -> !torch.vtensor<[3,4],f32> {
  %axis = torch.constant.int 0
  %qmin = torch.constant.int 0
  %qmax = torch.constant.int 255
  %dtype = torch.constant.int 0
  %none = torch.constant.none
  %0 = torch.quantized_decomposed.dequantize_per_channel %arg0, %scales, %zps, %axis, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<[3,4],ui8>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],ui8>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// Positive test: PT2E dequantize_per_channel with None zero points (symmetric
// quantization) subtracts nothing. As in the PT2E reference, the product is
// computed in the f32 scale type and cast to the f64 result.

// CHECK-LABEL:   func.func @dequantize_per_channel_symmetric(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[3,4],si8>, %[[SCALES:.*]]: !torch.vtensor<[4],f32>) -> !torch.vtensor<[3,4],f64> {
// CHECK-DAG:       %[[SHAPE:.*]] = tosa.const_shape values(dense<[1, 4]> : tensor<2xindex>) : () -> !tosa.shape<2>
// CHECK:           %[[IN:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[3,4],si8> -> tensor<3x4xi8>
// CHECK:           %[[IN_F32:.*]] = tosa.cast %[[IN]] input_unsigned(false) : (tensor<3x4xi8>) -> tensor<3x4xf32>
// CHECK:           %[[SCALE:.*]] = torch_c.to_builtin_tensor %[[SCALES]] : !torch.vtensor<[4],f32> -> tensor<4xf32>
// CHECK:           %[[SCALE_2D:.*]] = tosa.reshape %[[SCALE]], %[[SHAPE]] : (tensor<4xf32>, !tosa.shape<2>) -> tensor<1x4xf32>
// CHECK:           %[[MUL:.*]] = tosa.mul %[[IN_F32]], %[[SCALE_2D]], %{{.*}} : (tensor<3x4xf32>, tensor<1x4xf32>, tensor<1xi8>) -> tensor<3x4xf32>
// CHECK:           %[[MUL_F64:.*]] = tosa.cast %[[MUL]] input_unsigned(false) : (tensor<3x4xf32>) -> tensor<3x4xf64>
// CHECK:           torch_c.from_builtin_tensor %[[MUL_F64]] : tensor<3x4xf64> -> !torch.vtensor<[3,4],f64>
func.func @dequantize_per_channel_symmetric(%arg0: !torch.vtensor<[3,4],si8>, %scales: !torch.vtensor<[4],f32>) -> !torch.vtensor<[3,4],f64> {
  %axis = torch.constant.int 1
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %f64 = torch.constant.int 7
  %0 = torch.quantized_decomposed.dequantize_per_channel %arg0, %scales, %none, %axis, %qmin, %qmax, %dtype, %f64
      : !torch.vtensor<[3,4],si8>, !torch.vtensor<[4],f32>, !torch.none, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int
      -> !torch.vtensor<[3,4],f64>
  return %0 : !torch.vtensor<[3,4],f64>
}

// -----

// Positive test: PT2E dequantize_per_channel with f64 scales and an f64 result.
// As in the PT2E reference, the product is computed in the f64 scale type, and
// the zero point is subtracted in i64.

// CHECK-LABEL:   func.func @dequantize_per_channel_f64_scales(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[3,4],si8>, %[[SCALES:.*]]: !torch.vtensor<[3],f64>, %[[ZPS:.*]]: !torch.vtensor<[3],si8>) -> !torch.vtensor<[3,4],f64> {
// CHECK-DAG:       %[[SHAPE:.*]] = tosa.const_shape values(dense<[3, 1]> : tensor<2xindex>) : () -> !tosa.shape<2>
// CHECK:           %[[IN:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[3,4],si8> -> tensor<3x4xi8>
// CHECK:           %[[IN_I64:.*]] = tosa.cast %[[IN]] input_unsigned(false) : (tensor<3x4xi8>) -> tensor<3x4xi64>
// CHECK:           %[[ZP:.*]] = torch_c.to_builtin_tensor %[[ZPS]] : !torch.vtensor<[3],si8> -> tensor<3xi8>
// CHECK:           %[[ZP_I64:.*]] = tosa.cast %[[ZP]] input_unsigned(false) : (tensor<3xi8>) -> tensor<3xi64>
// CHECK:           %[[ZP_2D:.*]] = tosa.reshape %[[ZP_I64]], %[[SHAPE]] : (tensor<3xi64>, !tosa.shape<2>) -> tensor<3x1xi64>
// CHECK:           %[[SUB:.*]] = tosa.sub %[[IN_I64]], %[[ZP_2D]] : (tensor<3x4xi64>, tensor<3x1xi64>) -> tensor<3x4xi64>
// CHECK:           %[[SUB_F64:.*]] = tosa.cast %[[SUB]] input_unsigned(false) : (tensor<3x4xi64>) -> tensor<3x4xf64>
// CHECK:           %[[SCALE:.*]] = torch_c.to_builtin_tensor %[[SCALES]] : !torch.vtensor<[3],f64> -> tensor<3xf64>
// CHECK:           %[[SCALE_2D:.*]] = tosa.reshape %[[SCALE]], %[[SHAPE]] : (tensor<3xf64>, !tosa.shape<2>) -> tensor<3x1xf64>
// CHECK:           %[[MUL:.*]] = tosa.mul %[[SUB_F64]], %[[SCALE_2D]], %{{.*}} : (tensor<3x4xf64>, tensor<3x1xf64>, tensor<1xi8>) -> tensor<3x4xf64>
// CHECK:           torch_c.from_builtin_tensor %[[MUL]] : tensor<3x4xf64> -> !torch.vtensor<[3,4],f64>
func.func @dequantize_per_channel_f64_scales(%arg0: !torch.vtensor<[3,4],si8>, %scales: !torch.vtensor<[3],f64>, %zps: !torch.vtensor<[3],si8>) -> !torch.vtensor<[3,4],f64> {
  %axis = torch.constant.int 0
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %f64 = torch.constant.int 7
  %0 = torch.quantized_decomposed.dequantize_per_channel %arg0, %scales, %zps, %axis, %qmin, %qmax, %dtype, %f64
      : !torch.vtensor<[3,4],si8>, !torch.vtensor<[3],f64>, !torch.vtensor<[3],si8>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int
      -> !torch.vtensor<[3,4],f64>
  return %0 : !torch.vtensor<[3,4],f64>
}

// -----

// Positive test: PT2E dequantize_per_channel with f16 scales and an f32 result.
// As in the PT2E reference, the product is computed in the f16 scale type and
// cast to f32.

// CHECK-LABEL:   func.func @dequantize_per_channel_f16_scales(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[3,4],si8>, %[[SCALES:.*]]: !torch.vtensor<[3],f16>, %[[ZPS:.*]]: !torch.vtensor<[3],si8>) -> !torch.vtensor<[3,4],f32> {
// CHECK-DAG:       %[[SHAPE:.*]] = tosa.const_shape values(dense<[3, 1]> : tensor<2xindex>) : () -> !tosa.shape<2>
// CHECK:           %[[IN:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[3,4],si8> -> tensor<3x4xi8>
// CHECK:           %[[IN_I32:.*]] = tosa.cast %[[IN]] input_unsigned(false) : (tensor<3x4xi8>) -> tensor<3x4xi32>
// CHECK:           %[[ZP:.*]] = torch_c.to_builtin_tensor %[[ZPS]] : !torch.vtensor<[3],si8> -> tensor<3xi8>
// CHECK:           %[[ZP_I32:.*]] = tosa.cast %[[ZP]] input_unsigned(false) : (tensor<3xi8>) -> tensor<3xi32>
// CHECK:           %[[ZP_2D:.*]] = tosa.reshape %[[ZP_I32]], %[[SHAPE]] : (tensor<3xi32>, !tosa.shape<2>) -> tensor<3x1xi32>
// CHECK:           %[[SUB:.*]] = tosa.sub %[[IN_I32]], %[[ZP_2D]] : (tensor<3x4xi32>, tensor<3x1xi32>) -> tensor<3x4xi32>
// CHECK:           %[[SUB_F16:.*]] = tosa.cast %[[SUB]] input_unsigned(false) : (tensor<3x4xi32>) -> tensor<3x4xf16>
// CHECK:           %[[SCALE:.*]] = torch_c.to_builtin_tensor %[[SCALES]] : !torch.vtensor<[3],f16> -> tensor<3xf16>
// CHECK:           %[[SCALE_2D:.*]] = tosa.reshape %[[SCALE]], %[[SHAPE]] : (tensor<3xf16>, !tosa.shape<2>) -> tensor<3x1xf16>
// CHECK:           %[[MUL:.*]] = tosa.mul %[[SUB_F16]], %[[SCALE_2D]], %{{.*}} : (tensor<3x4xf16>, tensor<3x1xf16>, tensor<1xi8>) -> tensor<3x4xf16>
// CHECK:           %[[MUL_F32:.*]] = tosa.cast %[[MUL]] input_unsigned(false) : (tensor<3x4xf16>) -> tensor<3x4xf32>
// CHECK:           torch_c.from_builtin_tensor %[[MUL_F32]] : tensor<3x4xf32> -> !torch.vtensor<[3,4],f32>
func.func @dequantize_per_channel_f16_scales(%arg0: !torch.vtensor<[3,4],si8>, %scales: !torch.vtensor<[3],f16>, %zps: !torch.vtensor<[3],si8>) -> !torch.vtensor<[3,4],f32> {
  %axis = torch.constant.int 0
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %0 = torch.quantized_decomposed.dequantize_per_channel %arg0, %scales, %zps, %axis, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<[3,4],si8>, !torch.vtensor<[3],f16>, !torch.vtensor<[3],si8>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// Positive test: PT2E dequantize_per_channel with f16 scales and a bf16 result.
// TOSA has no cast between f16 and bf16, so the product goes through f32.

// CHECK-LABEL:   func.func @dequantize_per_channel_f16_scales_bf16_result(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[3,4],si8>, %[[SCALES:.*]]: !torch.vtensor<[3],f16>, %[[ZPS:.*]]: !torch.vtensor<[3],si8>) -> !torch.vtensor<[3,4],bf16> {
// CHECK:           %[[IN:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[3,4],si8> -> tensor<3x4xi8>
// CHECK:           %[[IN_I32:.*]] = tosa.cast %[[IN]] input_unsigned(false) : (tensor<3x4xi8>) -> tensor<3x4xi32>
// CHECK:           %[[ZP:.*]] = torch_c.to_builtin_tensor %[[ZPS]] : !torch.vtensor<[3],si8> -> tensor<3xi8>
// CHECK:           %[[ZP_I32:.*]] = tosa.cast %[[ZP]] input_unsigned(false) : (tensor<3xi8>) -> tensor<3xi32>
// CHECK:           %[[ZP_2D:.*]] = tosa.reshape %[[ZP_I32]], %{{.*}} : (tensor<3xi32>, !tosa.shape<2>) -> tensor<3x1xi32>
// CHECK:           %[[SUB:.*]] = tosa.sub %[[IN_I32]], %[[ZP_2D]] : (tensor<3x4xi32>, tensor<3x1xi32>) -> tensor<3x4xi32>
// CHECK:           %[[SUB_F16:.*]] = tosa.cast %[[SUB]] input_unsigned(false) : (tensor<3x4xi32>) -> tensor<3x4xf16>
// CHECK:           %[[SCALE:.*]] = torch_c.to_builtin_tensor %[[SCALES]] : !torch.vtensor<[3],f16> -> tensor<3xf16>
// CHECK:           %[[SCALE_2D:.*]] = tosa.reshape %[[SCALE]], %{{.*}} : (tensor<3xf16>, !tosa.shape<2>) -> tensor<3x1xf16>
// CHECK:           %[[MUL:.*]] = tosa.mul %[[SUB_F16]], %[[SCALE_2D]], %{{.*}} : (tensor<3x4xf16>, tensor<3x1xf16>, tensor<1xi8>) -> tensor<3x4xf16>
// CHECK:           %[[MUL_F32:.*]] = tosa.cast %[[MUL]] input_unsigned(false) : (tensor<3x4xf16>) -> tensor<3x4xf32>
// CHECK:           %[[MUL_BF16:.*]] = tosa.cast %[[MUL_F32]] input_unsigned(false) : (tensor<3x4xf32>) -> tensor<3x4xbf16>
// CHECK:           torch_c.from_builtin_tensor %[[MUL_BF16]] : tensor<3x4xbf16> -> !torch.vtensor<[3,4],bf16>
func.func @dequantize_per_channel_f16_scales_bf16_result(%arg0: !torch.vtensor<[3,4],si8>, %scales: !torch.vtensor<[3],f16>, %zps: !torch.vtensor<[3],si8>) -> !torch.vtensor<[3,4],bf16> {
  %axis = torch.constant.int 0
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %bf16 = torch.constant.int 15
  %0 = torch.quantized_decomposed.dequantize_per_channel %arg0, %scales, %zps, %axis, %qmin, %qmax, %dtype, %bf16
      : !torch.vtensor<[3,4],si8>, !torch.vtensor<[3],f16>, !torch.vtensor<[3],si8>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int
      -> !torch.vtensor<[3,4],bf16>
  return %0 : !torch.vtensor<[3,4],bf16>
}

// -----

// Positive test: PT2E dequantize_per_channel of a conv weight, rank 4 along
// axis 0.

// CHECK-LABEL:   func.func @dequantize_per_channel_conv_weight(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[8,3,3,3],si8>, %[[SCALES:.*]]: !torch.vtensor<[8],f32>, %[[ZPS:.*]]: !torch.vtensor<[8],si8>) -> !torch.vtensor<[8,3,3,3],f32> {
// CHECK-DAG:       %[[SHAPE:.*]] = tosa.const_shape values(dense<[8, 1, 1, 1]> : tensor<4xindex>) : () -> !tosa.shape<4>
// CHECK:           %[[IN:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[8,3,3,3],si8> -> tensor<8x3x3x3xi8>
// CHECK:           %[[IN_I32:.*]] = tosa.cast %[[IN]] input_unsigned(false) : (tensor<8x3x3x3xi8>) -> tensor<8x3x3x3xi32>
// CHECK:           %[[ZP:.*]] = torch_c.to_builtin_tensor %[[ZPS]] : !torch.vtensor<[8],si8> -> tensor<8xi8>
// CHECK:           %[[ZP_I32:.*]] = tosa.cast %[[ZP]] input_unsigned(false) : (tensor<8xi8>) -> tensor<8xi32>
// CHECK:           %[[ZP_4D:.*]] = tosa.reshape %[[ZP_I32]], %[[SHAPE]] : (tensor<8xi32>, !tosa.shape<4>) -> tensor<8x1x1x1xi32>
// CHECK:           %[[SUB:.*]] = tosa.sub %[[IN_I32]], %[[ZP_4D]] : (tensor<8x3x3x3xi32>, tensor<8x1x1x1xi32>) -> tensor<8x3x3x3xi32>
// CHECK:           %[[SUB_F32:.*]] = tosa.cast %[[SUB]] input_unsigned(false) : (tensor<8x3x3x3xi32>) -> tensor<8x3x3x3xf32>
// CHECK:           %[[SCALE:.*]] = torch_c.to_builtin_tensor %[[SCALES]] : !torch.vtensor<[8],f32> -> tensor<8xf32>
// CHECK:           %[[SCALE_4D:.*]] = tosa.reshape %[[SCALE]], %[[SHAPE]] : (tensor<8xf32>, !tosa.shape<4>) -> tensor<8x1x1x1xf32>
// CHECK:           %[[MUL:.*]] = tosa.mul %[[SUB_F32]], %[[SCALE_4D]], %{{.*}} : (tensor<8x3x3x3xf32>, tensor<8x1x1x1xf32>, tensor<1xi8>) -> tensor<8x3x3x3xf32>
// CHECK:           torch_c.from_builtin_tensor %[[MUL]] : tensor<8x3x3x3xf32> -> !torch.vtensor<[8,3,3,3],f32>
func.func @dequantize_per_channel_conv_weight(%arg0: !torch.vtensor<[8,3,3,3],si8>, %scales: !torch.vtensor<[8],f32>, %zps: !torch.vtensor<[8],si8>) -> !torch.vtensor<[8,3,3,3],f32> {
  %axis = torch.constant.int 0
  %qmin = torch.constant.int -127
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %0 = torch.quantized_decomposed.dequantize_per_channel %arg0, %scales, %zps, %axis, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<[8,3,3,3],si8>, !torch.vtensor<[8],f32>, !torch.vtensor<[8],si8>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[8,3,3,3],f32>
  return %0 : !torch.vtensor<[8,3,3,3],f32>
}

// -----

// Positive test: PT2E dequantize_per_channel to f16. As in the PT2E reference,
// the product is computed in the f32 scale type and cast to f16 once.

// CHECK-LABEL:   func.func @dequantize_per_channel_f16_result(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[3,4],si8>, %[[SCALES:.*]]: !torch.vtensor<[3],f32>, %[[ZPS:.*]]: !torch.vtensor<[3],si8>) -> !torch.vtensor<[3,4],f16> {
// CHECK-DAG:       %[[SHAPE:.*]] = tosa.const_shape values(dense<[3, 1]> : tensor<2xindex>) : () -> !tosa.shape<2>
// CHECK:           %[[IN:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[3,4],si8> -> tensor<3x4xi8>
// CHECK:           %[[IN_I32:.*]] = tosa.cast %[[IN]] input_unsigned(false) : (tensor<3x4xi8>) -> tensor<3x4xi32>
// CHECK:           %[[ZP:.*]] = torch_c.to_builtin_tensor %[[ZPS]] : !torch.vtensor<[3],si8> -> tensor<3xi8>
// CHECK:           %[[ZP_I32:.*]] = tosa.cast %[[ZP]] input_unsigned(false) : (tensor<3xi8>) -> tensor<3xi32>
// CHECK:           %[[ZP_2D:.*]] = tosa.reshape %[[ZP_I32]], %[[SHAPE]] : (tensor<3xi32>, !tosa.shape<2>) -> tensor<3x1xi32>
// CHECK:           %[[SUB:.*]] = tosa.sub %[[IN_I32]], %[[ZP_2D]] : (tensor<3x4xi32>, tensor<3x1xi32>) -> tensor<3x4xi32>
// CHECK:           %[[SUB_F32:.*]] = tosa.cast %[[SUB]] input_unsigned(false) : (tensor<3x4xi32>) -> tensor<3x4xf32>
// CHECK:           %[[SCALE:.*]] = torch_c.to_builtin_tensor %[[SCALES]] : !torch.vtensor<[3],f32> -> tensor<3xf32>
// CHECK:           %[[SCALE_2D:.*]] = tosa.reshape %[[SCALE]], %[[SHAPE]] : (tensor<3xf32>, !tosa.shape<2>) -> tensor<3x1xf32>
// CHECK:           %[[MUL:.*]] = tosa.mul %[[SUB_F32]], %[[SCALE_2D]], %{{.*}} : (tensor<3x4xf32>, tensor<3x1xf32>, tensor<1xi8>) -> tensor<3x4xf32>
// CHECK:           %[[MUL_F16:.*]] = tosa.cast %[[MUL]] input_unsigned(false) : (tensor<3x4xf32>) -> tensor<3x4xf16>
// CHECK:           torch_c.from_builtin_tensor %[[MUL_F16]] : tensor<3x4xf16> -> !torch.vtensor<[3,4],f16>
func.func @dequantize_per_channel_f16_result(%arg0: !torch.vtensor<[3,4],si8>, %scales: !torch.vtensor<[3],f32>, %zps: !torch.vtensor<[3],si8>) -> !torch.vtensor<[3,4],f16> {
  %axis = torch.constant.int 0
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %f16 = torch.constant.int 5
  %0 = torch.quantized_decomposed.dequantize_per_channel %arg0, %scales, %zps, %axis, %qmin, %qmax, %dtype, %f16
      : !torch.vtensor<[3,4],si8>, !torch.vtensor<[3],f32>, !torch.vtensor<[3],si8>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int
      -> !torch.vtensor<[3,4],f16>
  return %0 : !torch.vtensor<[3,4],f16>
}

// -----

// Positive test: PT2E dequantize_per_channel with a dynamic channel dim and
// static qparams. The mul infers the static size, which is cast back to the
// result type.

// CHECK-LABEL:   func.func @dequantize_per_channel_dynamic_channels(
// CHECK:           %[[MUL:.*]] = tosa.mul %{{.*}}, %{{.*}}, %{{.*}} : (tensor<3x?xf32>, tensor<1x4xf32>, tensor<1xi8>) -> tensor<3x4xf32>
// CHECK:           %[[CAST:.*]] = tensor.cast %[[MUL]] : tensor<3x4xf32> to tensor<3x?xf32>
// CHECK:           torch_c.from_builtin_tensor %[[CAST]] : tensor<3x?xf32> -> !torch.vtensor<[3,?],f32>
func.func @dequantize_per_channel_dynamic_channels(%arg0: !torch.vtensor<[3,?],si8>, %scales: !torch.vtensor<[4],f32>, %zps: !torch.vtensor<[4],si8>) -> !torch.vtensor<[3,?],f32> {
  %axis = torch.constant.int 1
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %0 = torch.quantized_decomposed.dequantize_per_channel %arg0, %scales, %zps, %axis, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<[3,?],si8>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[3,?],f32>
  return %0 : !torch.vtensor<[3,?],f32>
}

// -----

// Negative test: PT2E dequantize_per_channel with float zero points -> pattern
// bails out, since the zero points are subtracted in the integer domain.

func.func @dequantize_per_channel_float_zero_points(%arg0: !torch.vtensor<[3,4],si8>, %scales: !torch.vtensor<[4],f32>, %zps: !torch.vtensor<[4],f32>) -> !torch.vtensor<[3,4],f32> {
  %axis = torch.constant.int 1
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.quantized_decomposed.dequantize_per_channel' that was explicitly marked illegal}}
  %0 = torch.quantized_decomposed.dequantize_per_channel %arg0, %scales, %zps, %axis, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<[3,4],si8>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// Negative test: PT2E dequantize_per_channel with a non-constant axis ->
// pattern bails out.

func.func @dequantize_per_channel_dynamic_axis(%arg0: !torch.vtensor<[3,4],si8>, %scales: !torch.vtensor<[4],f32>, %zps: !torch.vtensor<[4],si8>, %axis: !torch.int) -> !torch.vtensor<[3,4],f32> {
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.quantized_decomposed.dequantize_per_channel' that was explicitly marked illegal}}
  %0 = torch.quantized_decomposed.dequantize_per_channel %arg0, %scales, %zps, %axis, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<[3,4],si8>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// Negative test: PT2E dequantize_per_channel of an unranked input -> pattern
// bails out.

func.func @dequantize_per_channel_unranked_input(%arg0: !torch.vtensor<*,si8>, %scales: !torch.vtensor<[4],f32>, %zps: !torch.vtensor<[4],si8>) -> !torch.vtensor<[3,4],f32> {
  %axis = torch.constant.int 1
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.quantized_decomposed.dequantize_per_channel' that was explicitly marked illegal}}
  %0 = torch.quantized_decomposed.dequantize_per_channel %arg0, %scales, %zps, %axis, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<*,si8>, !torch.vtensor<[4],f32>, !torch.vtensor<[4],si8>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// Negative test: PT2E dequantize_per_channel with unranked scales -> pattern
// bails out, since the scales are reshaped to the input rank.

func.func @dequantize_per_channel_unranked_scales(%arg0: !torch.vtensor<[3,4],si8>, %scales: !torch.vtensor<*,f32>, %zps: !torch.vtensor<[4],si8>) -> !torch.vtensor<[3,4],f32> {
  %axis = torch.constant.int 1
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.quantized_decomposed.dequantize_per_channel' that was explicitly marked illegal}}
  %0 = torch.quantized_decomposed.dequantize_per_channel %arg0, %scales, %zps, %axis, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<[3,4],si8>, !torch.vtensor<*,f32>, !torch.vtensor<[4],si8>, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[3,4],f32>
  return %0 : !torch.vtensor<[3,4],f32>
}

// -----

// Negative test: PT2E dequantize of a float8 input -> pattern bails out, since
// the integer cast would round the input.

func.func @dequantize_per_tensor_float8_input(%arg0: !torch.vtensor<[4,8],f8E4M3FN>) -> !torch.vtensor<[4,8],f32> {
  %scale = torch.constant.float 3.000000e-02
  %zp = torch.constant.int 0
  %qmin = torch.constant.int -448
  %qmax = torch.constant.int 448
  %dtype = torch.constant.int 24
  %none = torch.constant.none
  // expected-error @+1 {{failed to legalize operation 'torch.quantized_decomposed.dequantize_per_tensor' that was explicitly marked illegal}}
  %0 = torch.quantized_decomposed.dequantize_per_tensor %arg0, %scale, %zp, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<[4,8],f8E4M3FN>, !torch.float, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[4,8],f32>
  return %0 : !torch.vtensor<[4,8],f32>
}

// -----

// Positive test: PT2E torch.quantized_decomposed.quantize_per_tensor with
// static-shape f32 input and constant qparams.
// Checks: mul -> clamp -> cast sequence.

// CHECK-LABEL:   func.func @quantize_per_tensor_basic(
// CHECK:           torch_c.to_builtin_tensor
// CHECK:           tosa.mul
// CHECK:           tosa.clamp
// CHECK:           tosa.cast
// CHECK:           torch_c.from_builtin_tensor {{.*}} : tensor<4x8xi8> -> !torch.vtensor<[4,8],si8>
// CHECK-NOT:       torch.quantized_decomposed.quantize_per_tensor
func.func @quantize_per_tensor_basic(%arg0: !torch.vtensor<[4,8],f32>) -> !torch.vtensor<[4,8],si8> {
  %scale = torch.constant.float 3.000000e-02
  %zp = torch.constant.int -10
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %0 = torch.quantized_decomposed.quantize_per_tensor %arg0, %scale, %zp, %qmin, %qmax, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.float, !torch.int, !torch.int, !torch.int, !torch.int
      -> !torch.vtensor<[4,8],si8>
  return %0 : !torch.vtensor<[4,8],si8>
}


// -----

// Positive test: PT2E quantize of a bf16 input to ui16. As in the PT2E
// reference, the input is computed in f32, where the clamp bound 65535 is
// exact. The result goes through i32, because a float to i16 cast saturates at
// 32767.

// CHECK-LABEL:   func.func @quantize_per_tensor_bf16_to_unsigned(
// CHECK-SAME:      %[[ARG0:.*]]: !torch.vtensor<[4,8],bf16>) -> !torch.vtensor<[4,8],ui16> {
// CHECK-DAG:       %[[ZP:.*]] = tosa.const values(dense<3.276800e+04> : tensor<1x1xf32>) : () -> tensor<1x1xf32>
// CHECK:           %[[IN:.*]] = torch_c.to_builtin_tensor %[[ARG0]] : !torch.vtensor<[4,8],bf16> -> tensor<4x8xbf16>
// CHECK:           %[[IN_F32:.*]] = tosa.cast %[[IN]] input_unsigned(false) : (tensor<4x8xbf16>) -> tensor<4x8xf32>
// CHECK:           tosa.mul %[[IN_F32]]
// CHECK:           %[[ROUNDED:.*]] = tosa.select
// CHECK:           %[[ADD:.*]] = tosa.add %[[ROUNDED]], %[[ZP]] : (tensor<4x8xf32>, tensor<1x1xf32>) -> tensor<4x8xf32>
// CHECK:           %[[CLAMP:.*]] = tosa.clamp %[[ADD]] min_val(0.000000e+00 : f32) max_val(6.553500e+04 : f32) : (tensor<4x8xf32>) -> tensor<4x8xf32>
// CHECK:           %[[CAST_I32:.*]] = tosa.cast %[[CLAMP]] input_unsigned(false) : (tensor<4x8xf32>) -> tensor<4x8xi32>
// CHECK:           %[[CAST_I16:.*]] = tosa.cast %[[CAST_I32]] input_unsigned(false) : (tensor<4x8xi32>) -> tensor<4x8xi16>
// CHECK:           torch_c.from_builtin_tensor %[[CAST_I16]] : tensor<4x8xi16> -> !torch.vtensor<[4,8],ui16>
func.func @quantize_per_tensor_bf16_to_unsigned(%arg0: !torch.vtensor<[4,8],bf16>) -> !torch.vtensor<[4,8],ui16> {
  %scale = torch.constant.float 3.000000e-02
  %zp = torch.constant.int 32768
  %qmin = torch.constant.int 0
  %qmax = torch.constant.int 65535
  %dtype = torch.constant.int 27
  %0 = torch.quantized_decomposed.quantize_per_tensor %arg0, %scale, %zp, %qmin, %qmax, %dtype
      : !torch.vtensor<[4,8],bf16>, !torch.float, !torch.int, !torch.int, !torch.int, !torch.int
      -> !torch.vtensor<[4,8],ui16>
  return %0 : !torch.vtensor<[4,8],ui16>
}

// -----

// A uint8 quantize clamps to [0, 255], then casts through i32 so values above
// 127 are not clipped by the saturating float to i8 tosa.cast.
// CHECK-LABEL:   func.func @quantize_per_tensor_uint8(
// CHECK:           tosa.clamp %{{.*}} min_val(0.000000e+00 : f32) max_val(2.550000e+02 : f32)
// CHECK:           %[[WIDE:.*]] = tosa.cast %{{.*}} input_unsigned(false) : (tensor<4xf32>) -> tensor<4xi32>
// CHECK:           tosa.cast %[[WIDE]] input_unsigned(false) : (tensor<4xi32>) -> tensor<4xi8>
func.func @quantize_per_tensor_uint8(%arg0: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],ui8> {
  %scale = torch.constant.float 1.000000e+00
  %zp = torch.constant.int 0
  %qmin = torch.constant.int 0
  %qmax = torch.constant.int 255
  %dtype = torch.constant.int 0
  %0 = torch.quantized_decomposed.quantize_per_tensor %arg0, %scale, %zp, %qmin, %qmax, %dtype
      : !torch.vtensor<[4],f32>, !torch.float, !torch.int, !torch.int, !torch.int, !torch.int
      -> !torch.vtensor<[4],ui8>
  return %0 : !torch.vtensor<[4],ui8>
}

// -----

// Negative test: SSA (non-constant) scale on PT2E quantize -> pattern bails
// out; the conversion pass reports the op as illegally unconverted.

func.func @quantize_per_tensor_dynamic_scale(%arg0: !torch.vtensor<[4,8],f32>, %scale: !torch.float) -> !torch.vtensor<[4,8],si8> {
  %zp = torch.constant.int -10
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  // expected-error @+1 {{failed to legalize operation 'torch.quantized_decomposed.quantize_per_tensor' that was explicitly marked illegal}}
  %0 = torch.quantized_decomposed.quantize_per_tensor %arg0, %scale, %zp, %qmin, %qmax, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.float, !torch.int, !torch.int, !torch.int, !torch.int
      -> !torch.vtensor<[4,8],si8>
  return %0 : !torch.vtensor<[4,8],si8>
}

// -----

// Negative test: zero scale on PT2E quantize -> pattern bails out (quantize
// divides by scale), so the op is reported as illegally unconverted.

func.func @quantize_per_tensor_zero_scale(%arg0: !torch.vtensor<[4,8],f32>) -> !torch.vtensor<[4,8],si8> {
  %scale = torch.constant.float 0.000000e+00
  %zp = torch.constant.int -10
  %qmin = torch.constant.int -128
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  // expected-error @+1 {{failed to legalize operation 'torch.quantized_decomposed.quantize_per_tensor' that was explicitly marked illegal}}
  %0 = torch.quantized_decomposed.quantize_per_tensor %arg0, %scale, %zp, %qmin, %qmax, %dtype
      : !torch.vtensor<[4,8],f32>, !torch.float, !torch.int, !torch.int, !torch.int, !torch.int
      -> !torch.vtensor<[4,8],si8>
  return %0 : !torch.vtensor<[4,8],si8>
}

// -----

// Positive test: PT2E dequantize with a dynamic (SSA) quant_min still
// legalizes -- quant_min / quant_max are metadata unused by the dequantize
// arithmetic, so they need not be constant.

// CHECK-LABEL:   func.func @dequantize_per_tensor_dynamic_quant_min(
// CHECK:           tosa.cast
// CHECK:           tosa.sub
// CHECK:           tosa.mul
// CHECK-NOT:       torch.quantized_decomposed.dequantize_per_tensor
func.func @dequantize_per_tensor_dynamic_quant_min(%arg0: !torch.vtensor<[4,8],si8>, %qmin: !torch.int) -> !torch.vtensor<[4,8],f32> {
  %scale = torch.constant.float 3.000000e-02
  %zp = torch.constant.int -10
  %qmax = torch.constant.int 127
  %dtype = torch.constant.int 1
  %none = torch.constant.none
  %0 = torch.quantized_decomposed.dequantize_per_tensor %arg0, %scale, %zp, %qmin, %qmax, %dtype, %none
      : !torch.vtensor<[4,8],si8>, !torch.float, !torch.int, !torch.int, !torch.int, !torch.int, !torch.none
      -> !torch.vtensor<[4,8],f32>
  return %0 : !torch.vtensor<[4,8],f32>
}
