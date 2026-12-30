// RUN: torch-mlir-opt %s -convert-torch-to-tosa -split-input-file \
// RUN:   --mlir-print-elementsattrs-with-hex-if-larger=-1 | FileCheck %s

// PyTorch CPU uses the optimized kernel for channels-last inputs with C > 3
// or output H + W <= 128. For width 2 to 4 at scale 2.25, its shortcut selects
// [0, 0, 1, 1]. The generic kernel honors the scale and selects [0, 0, 0, 1].

// Contiguous input and output H + W = 130 select the generic kernel.
// CHECK-LABEL: func.func @contiguous_generic(
// CHECK: tosa.const{{.*}}dense<{{\[\[\[}}0, 0, 0, 1,
// CHECK-SAME: tensor<1x8x504xi32>
// CHECK: tosa.gather
func.func @contiguous_generic(%input: !torch.vtensor<[1,8,63,2],f32>) -> !torch.vtensor<[1,8,126,4],f32> {
  %h = torch.constant.int 126
  %w = torch.constant.int 4
  %size = torch.prim.ListConstruct %h, %w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.float 2.0
  %scale_w = torch.constant.float 2.25
  %result = torch.aten.upsample_nearest2d %input, %size, %scale_h, %scale_w {torch.nearest2d_cpu_channels_last = false} : !torch.vtensor<[1,8,63,2],f32>, !torch.list<int>, !torch.float, !torch.float -> !torch.vtensor<[1,8,126,4],f32>
  return %result : !torch.vtensor<[1,8,126,4],f32>
}

// -----

// At H + W = 128, contiguous input still takes the optimized path.
// CHECK-LABEL: func.func @contiguous_at_threshold(
// CHECK: tosa.const{{.*}}dense<{{\[\[\[}}0, 0, 1, 1,
// CHECK-SAME: tensor<1x8x496xi32>
// CHECK: tosa.gather
func.func @contiguous_at_threshold(%input: !torch.vtensor<[1,8,62,2],f32>) -> !torch.vtensor<[1,8,124,4],f32> {
  %h = torch.constant.int 124
  %w = torch.constant.int 4
  %size = torch.prim.ListConstruct %h, %w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.float 2.0
  %scale_w = torch.constant.float 2.25
  %result = torch.aten.upsample_nearest2d %input, %size, %scale_h, %scale_w {torch.nearest2d_cpu_channels_last = false} : !torch.vtensor<[1,8,62,2],f32>, !torch.list<int>, !torch.float, !torch.float -> !torch.vtensor<[1,8,124,4],f32>
  return %result : !torch.vtensor<[1,8,124,4],f32>
}

// -----

// Channels-last selects the optimized path at the same size as the generic case.
// CHECK-LABEL: func.func @channels_last_above_threshold(
// CHECK: tosa.const{{.*}}dense<{{\[\[\[}}0, 0, 1, 1,
// CHECK-SAME: tensor<1x8x504xi32>
// CHECK: tosa.gather
func.func @channels_last_above_threshold(%input: !torch.vtensor<[1,8,63,2],f32>) -> !torch.vtensor<[1,8,126,4],f32> {
  %h = torch.constant.int 126
  %w = torch.constant.int 4
  %size = torch.prim.ListConstruct %h, %w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.float 2.0
  %scale_w = torch.constant.float 2.25
  %result = torch.aten.upsample_nearest2d %input, %size, %scale_h, %scale_w {torch.nearest2d_cpu_channels_last = true} : !torch.vtensor<[1,8,63,2],f32>, !torch.list<int>, !torch.float, !torch.float -> !torch.vtensor<[1,8,126,4],f32>
  return %result : !torch.vtensor<[1,8,126,4],f32>
}

// -----

// Without layout metadata, preserve the existing shortcut above the threshold.
// CHECK-LABEL: func.func @unknown_layout_above_threshold(
// CHECK: tosa.const{{.*}}dense<{{\[\[\[}}0, 0, 1, 1,
// CHECK-SAME: tensor<1x8x504xi32>
// CHECK: tosa.gather
func.func @unknown_layout_above_threshold(%input: !torch.vtensor<[1,8,63,2],f32>) -> !torch.vtensor<[1,8,126,4],f32> {
  %h = torch.constant.int 126
  %w = torch.constant.int 4
  %size = torch.prim.ListConstruct %h, %w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.float 2.0
  %scale_w = torch.constant.float 2.25
  %result = torch.aten.upsample_nearest2d %input, %size, %scale_h, %scale_w : !torch.vtensor<[1,8,63,2],f32>, !torch.list<int>, !torch.float, !torch.float -> !torch.vtensor<[1,8,126,4],f32>
  return %result : !torch.vtensor<[1,8,126,4],f32>
}

// -----

// The generic kernel honors the width scale even when the width is unchanged.
// The first two output rows both select source column 0 twice.
// CHECK-LABEL: func.func @contiguous_unchanged_width(
// CHECK: tosa.const{{.*}}dense<{{\[\[\[}}0, 0, 0, 0,
// CHECK-SAME: tensor<1x8x256xi32>
// CHECK: tosa.gather
func.func @contiguous_unchanged_width(%input: !torch.vtensor<[1,8,64,2],f32>) -> !torch.vtensor<[1,8,128,2],f32> {
  %h = torch.constant.int 128
  %w = torch.constant.int 2
  %size = torch.prim.ListConstruct %h, %w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.float 2.0
  %scale_w = torch.constant.float 1.25
  %result = torch.aten.upsample_nearest2d %input, %size, %scale_h, %scale_w {torch.nearest2d_cpu_channels_last = false} : !torch.vtensor<[1,8,64,2],f32>, !torch.list<int>, !torch.float, !torch.float -> !torch.vtensor<[1,8,128,2],f32>
  return %result : !torch.vtensor<[1,8,128,2],f32>
}

// -----

// With three channels, a channels-last input still uses the generic kernel.
// CHECK-LABEL: func.func @channels_last_three_channels(
// CHECK: tosa.const{{.*}}dense<{{\[\[\[}}0, 0, 0, 1,
// CHECK-SAME: tensor<1x3x504xi32>
// CHECK: tosa.gather
func.func @channels_last_three_channels(%input: !torch.vtensor<[1,3,63,2],f32>) -> !torch.vtensor<[1,3,126,4],f32> {
  %h = torch.constant.int 126
  %w = torch.constant.int 4
  %size = torch.prim.ListConstruct %h, %w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.float 2.0
  %scale_w = torch.constant.float 2.25
  %result = torch.aten.upsample_nearest2d %input, %size, %scale_h, %scale_w {torch.nearest2d_cpu_channels_last = true} : !torch.vtensor<[1,3,63,2],f32>, !torch.list<int>, !torch.float, !torch.float -> !torch.vtensor<[1,3,126,4],f32>
  return %result : !torch.vtensor<[1,3,126,4],f32>
}

// -----

// The generic uint8 kernel honors the explicit width scale.
// CHECK-LABEL: func.func @contiguous_uint8_generic(
// CHECK: tosa.const{{.*}}dense<{{\[\[\[}}0, 0, 0, 1,
// CHECK-SAME: tensor<1x8x504xi32>
// CHECK: tosa.gather {{.*}} -> tensor<1x4032x1xi8>
// CHECK: torch_c.from_builtin_tensor {{.*}} -> !torch.vtensor<[1,8,126,4],ui8>
func.func @contiguous_uint8_generic(%input: !torch.vtensor<[1,8,63,2],ui8>) -> !torch.vtensor<[1,8,126,4],ui8> {
  %h = torch.constant.int 126
  %w = torch.constant.int 4
  %size = torch.prim.ListConstruct %h, %w : (!torch.int, !torch.int) -> !torch.list<int>
  %scale_h = torch.constant.float 2.0
  %scale_w = torch.constant.float 2.25
  %result = torch.aten.upsample_nearest2d %input, %size, %scale_h, %scale_w {torch.nearest2d_cpu_channels_last = false} : !torch.vtensor<[1,8,63,2],ui8>, !torch.list<int>, !torch.float, !torch.float -> !torch.vtensor<[1,8,126,4],ui8>
  return %result : !torch.vtensor<[1,8,126,4],ui8>
}
