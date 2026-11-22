#include "torch-mlir/Conversion/TorchOnnxToTorch/Patterns.h"
#include "torch-mlir/Conversion/TorchOnnxToTorch/Utils.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;
using namespace mlir::torch::Torch;

namespace mlir::torch::onnx_c {

/**
 * @brief Splits the input tensor based on the provided direction.
 *
 * This function is used to split the LSTM parameters (W, R, B) into forward
 * and backward directions. The input tensor is expected to have the forward
 * and backward parameters concatenated along the 0th dimension. The function
 * returns a tensor that contains the parameters for the specified direction.
 *
 * @param direction The direction to split out. 0 for forward, 1 for backward.
 * @param input The input tensor to split.
 * @return The split tensor for the specified direction.
 */
Value getDirection(ImplicitLocOpBuilder b, int64_t direction, Value input) {
  auto inputType = cast<ValueTensorType>(input.getType());
  auto outputType = cast<ValueTensorType>(inputType.getWithSizesAndDtype(
      llvm::SmallVector<int64_t>{inputType.getSizes().drop_front()},
      inputType.getDtype()));
  auto intType = b.getType<IntType>();
  Value selectDim = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(0));
  Value cstDirection =
      ConstantIntOp::create(b, intType, b.getI64IntegerAttr(direction));
  return AtenSelectIntOp::create(b, outputType, input, selectDim, cstDirection);
}

// Returns `value` cast to `type` when its type differs. The two types must be
// compatible: equal in every dim where both are static. This holds for the
// initial states and results because the ONNX spec fixes their shapes from X
// and hidden_size.
static Value castToType(ImplicitLocOpBuilder &b, Value value, Type type) {
  if (value.getType() == type)
    return value;
  return TensorStaticInfoCastOp::create(b, type, value);
}

// Returns the input size of a recurrent X or W: dim 2 of X in both layouts
// ([seq, batch, input] and [batch, seq, input]) and the last dim of W. It is
// the only dim of X that W constrains.
static int64_t getInputSize(Value tensor) {
  return cast<ValueTensorType>(tensor.getType()).getSizes()[2];
}

// Fails the match when the input sizes of X and W are both static and differ.
static LogicalResult
verifyStaticInputSizesMatch(ConversionPatternRewriter &rewriter, Operation *op,
                            Value X, Value W) {
  int64_t xInputSize = getInputSize(X);
  int64_t wInputSize = getInputSize(W);
  if (xInputSize == Torch::kUnknownSize || wInputSize == Torch::kUnknownSize ||
      xInputSize == wInputSize)
    return success();
  return rewriter.notifyMatchFailure(
      op, "The input_size of W (" + std::to_string(wInputSize) +
              ") does not match the input_size of X (" +
              std::to_string(xInputSize) + ")");
}

// Checks at run time that the input sizes of X and W are equal when either is
// dynamic; a static one is folded to a constant. Two static sizes are checked
// by verifyStaticInputSizesMatch.
static void assertInputSizesMatch(ImplicitLocOpBuilder &b, Value X, Value W) {
  if (getInputSize(X) != Torch::kUnknownSize &&
      getInputSize(W) != Torch::kUnknownSize)
    return;
  Value eq = AtenEqIntOp::create(b, getTensorDimSize(b, X, 2),
                                 getTensorDimSize(b, W, 2));
  RuntimeAssertOp::create(b, eq,
                          b.getStringAttr("The input_size of W must equal X."));
}

// Casts a given initial state (initial_h or initial_c) whose last dim is
// dynamic to one whose last dim is `hiddenSize`, the hidden_size attribute.
// ONNX fixes that dim to hidden_size, and the layer functions read it from the
// state type to size their results. A state with a static last dim is returned
// unchanged.
static Value refineStateHiddenDim(ImplicitLocOpBuilder &b, Value state,
                                  int64_t hiddenSize) {
  auto stateTy = cast<ValueTensorType>(state.getType());
  if (!stateTy.hasSizes() || stateTy.getSizes().back() != Torch::kUnknownSize)
    return state;
  SmallVector<int64_t> refinedShape(stateTy.getSizes());
  refinedShape.back() = hiddenSize;
  auto refinedTy = b.getType<ValueTensorType>(refinedShape, stateTy.getDtype());
  return TensorStaticInfoCastOp::create(b, refinedTy, state);
}

// Y and the final states of a recurrent layer. H is the first state.
struct RecurrentLoopOutput {
  Value Y;
  SmallVector<Value> states;
};

// Builds a prim.Loop over the seq dim of a [seq, batch, input] X. Each step
// selects X_t and calls `cell(X_t, states)`, which returns the new states. The
// first state is the hidden state H, which the loop writes to Y[t]. Returns Y
// as [seq, batch, hidden] and the final states as [batch, hidden].
//
// The seq, batch and input sizes are read from X at run time. The states take
// their batch from X, not from the initial states: the cells give every op,
// including the projection of X_t, the state type, so that type must carry X's
// batch. Exporters often give the initial states a static batch 1 while X's
// batch is dynamic.
static RecurrentLoopOutput
runRecurrentLoop(ImplicitLocOpBuilder &b, Value X,
                 ArrayRef<Value> initialStates,
                 function_ref<SmallVector<Value>(Value, ValueRange)> cell) {
  Location loc = b.getLoc();

  auto hTy = cast<ValueTensorType>(initialStates.front().getType());
  Value seqLen = getTensorDimSize(b, X, 0);
  Value batchSize = getTensorDimSize(b, X, 1);
  Value inputSize = getTensorDimSize(b, X, 2);
  int64_t hiddenSize = hTy.getSizes()[1];

  auto intType = b.getType<IntType>();
  Value cstNone = ConstantNoneOp::create(b);
  Value cstZero = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(0));
  Value cstOne = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(1));
  Value cstHiddenSize =
      ConstantIntOp::create(b, intType, b.getI64IntegerAttr(hiddenSize));

  auto stateTy =
      getTensorTypeFromShapeValues({batchSize, cstHiddenSize}, hTy.getDtype());
  SmallVector<Value> loopInits = {Value()};
  for (Value state : initialStates)
    loopInits.push_back(castToType(b, state, stateTy));

  auto yTy = getTensorTypeFromShapeValues({seqLen, batchSize, cstHiddenSize},
                                          stateTy.getDtype());
  Value yShape = PrimListConstructOp::create(
      b, b.getType<ListType>(intType),
      ValueRange({seqLen, batchSize, cstHiddenSize}));
  Value cstDtype =
      ConstantIntOp::create(b, b.getI64IntegerAttr(static_cast<int64_t>(
                                   getScalarTypeForType(stateTy.getDtype()))));
  loopInits[0] =
      AtenZerosOp::create(b, yTy, yShape, cstDtype, cstNone, cstNone, cstNone);

  SmallVector<Type> loopTypes(loopInits.size(), stateTy);
  loopTypes[0] = yTy;
  Value cstTrue = ConstantBoolOp::create(b, true);
  auto loop = PrimLoopOp::create(b, loopTypes, seqLen, cstTrue, loopInits);
  {
    OpBuilder::InsertionGuard guard(b);
    SmallVector<Type> argTypes = {intType};
    argTypes.append(loopTypes);
    SmallVector<Location> argLocs(argTypes.size(), loc);
    Block *body = b.createBlock(&loop.getRegion(), loop.getRegion().begin(),
                                argTypes, argLocs);
    Value loopIndex = body->getArgument(0);
    Value yPrev = body->getArgument(1);

    auto xTy = cast<ValueTensorType>(X.getType());
    auto xtTy =
        getTensorTypeFromShapeValues({batchSize, inputSize}, xTy.getDtype());
    Value Xt = AtenSelectIntOp::create(b, xtTy, X, cstZero, loopIndex);

    SmallVector<Value> newStates = cell(Xt, body->getArguments().drop_front(2));

    Type hUnsqueezedTy = getTensorTypeFromShapeValues(
        {cstOne, batchSize, cstHiddenSize}, stateTy.getDtype());
    Value hUnsqueezed =
        AtenUnsqueezeOp::create(b, hUnsqueezedTy, newStates.front(), cstZero);
    Value nextIndex = AtenAddIntOp::create(b, intType, loopIndex, cstOne);
    Value yNew = AtenSliceScatterOp::create(b, yTy, yPrev, hUnsqueezed, cstZero,
                                            loopIndex, nextIndex, cstOne);

    SmallVector<Value> yielded = {yNew};
    yielded.append(newStates);
    PrimLoopConditionOp::create(b, cstTrue, yielded);
  }
  RecurrentLoopOutput output;
  output.Y = loop.getResult(0);
  llvm::append_range(output.states, loop.getResults().drop_front());
  return output;
}

enum class RecurrentDirection { Forward, Reverse, Bidirectional };

// Reads the direction attribute of a recurrent op. Fails when it is not a
// string or names an unsupported direction.
static FailureOr<RecurrentDirection>
parseRecurrentDirection(OpBinder binder, ConversionPatternRewriter &rewriter) {
  std::string direction;
  if (binder.customOpNameStringAttr(direction, "direction", "forward"))
    return rewriter.notifyMatchFailure(binder.op,
                                       "direction attribute must be a string");
  std::optional<RecurrentDirection> parsed =
      llvm::StringSwitch<std::optional<RecurrentDirection>>(direction)
          .Case("forward", RecurrentDirection::Forward)
          .Case("reverse", RecurrentDirection::Reverse)
          .Case("bidirectional", RecurrentDirection::Bidirectional)
          .Default(std::nullopt);
  if (!parsed)
    return rewriter.notifyMatchFailure(
        binder.op, "Unsupported direction attribute value. Only 'forward', "
                   "'reverse' and 'bidirectional' are supported but '" +
                       direction + "' is provided.");
  return *parsed;
}

// Runs a recurrent layer for each direction that the ONNX `direction`
// attribute names and returns Y as [seq, num_directions, batch, hidden] and
// each state as [num_directions, batch, hidden].
//
// `runLayer(d, X)` builds the layer on X with the parameters at index d of the
// num_directions dim. The forward direction runs it on X. The reverse direction
// runs it on X flipped along the seq dim and flips its Y back, so Y[t] is the
// output for time step t and the final states are those after step 0.
// Bidirectional runs forward with index 0 and reverse with index 1 and stacks
// them in that order.
static FailureOr<RecurrentLoopOutput> runRecurrentDirections(
    ConversionPatternRewriter &rewriter, Operation *op,
    RecurrentDirection direction, Value X,
    function_ref<RecurrentLoopOutput(int64_t, Value)> runLayer) {
  Location loc = op->getLoc();
  auto intType = rewriter.getType<IntType>();
  Value cstZero = ConstantIntOp::create(rewriter, loc, intType,
                                        rewriter.getI64IntegerAttr(0));
  Value cstOne = ConstantIntOp::create(rewriter, loc, intType,
                                       rewriter.getI64IntegerAttr(1));

  // One entry per pass, true for a reverse pass. An entry's position is its
  // index into the num_directions dim of the weights and initial states.
  SmallVector<bool> reversed;
  if (direction != RecurrentDirection::Reverse)
    reversed.push_back(false);
  if (direction != RecurrentDirection::Forward)
    reversed.push_back(true);

  Value seqDim;
  SmallVector<RecurrentLoopOutput> outputs;
  for (auto [d, isReverse] : llvm::enumerate(reversed)) {
    Value layerX = X;
    if (isReverse) {
      seqDim = PrimListConstructOp::create(rewriter, loc,
                                           rewriter.getType<ListType>(intType),
                                           SmallVector<Value>{cstZero});
      layerX = AtenFlipOp::create(rewriter, loc, X.getType(), X, seqDim);
    }
    RecurrentLoopOutput layer = runLayer(d, layerX);
    RecurrentLoopOutput output;
    for (Value state : layer.states) {
      FailureOr<Value> unsqueezed =
          Torch::unsqueezeTensor(rewriter, op, state, cstZero);
      if (failed(unsqueezed))
        return failure();
      output.states.push_back(*unsqueezed);
    }
    FailureOr<Value> Y = Torch::unsqueezeTensor(rewriter, op, layer.Y, cstOne);
    if (failed(Y))
      return failure();
    output.Y = *Y;
    if (isReverse)
      output.Y = AtenFlipOp::create(rewriter, loc, output.Y.getType(), output.Y,
                                    seqDim);
    outputs.push_back(output);
  }
  if (outputs.size() == 1)
    return outputs.front();

  auto stack = [&](Value forward, Value reverse, int64_t dim,
                   Value cstDim) -> Value {
    auto ty = cast<ValueTensorType>(forward.getType());
    SmallVector<int64_t> sizes(ty.getSizes());
    sizes[dim] = 2;
    Value list = PrimListConstructOp::create(
        rewriter, loc, rewriter.getType<ListType>(ty),
        SmallVector<Value>{forward, reverse});
    return AtenCatOp::create(rewriter, loc,
                             ty.getWithSizesAndDtype(sizes, ty.getDtype()),
                             list, cstDim);
  };
  RecurrentLoopOutput result;
  result.Y = stack(outputs[0].Y, outputs[1].Y, 1, cstOne);
  for (auto [forward, reverse] :
       llvm::zip_equal(outputs[0].states, outputs[1].states))
    result.states.push_back(stack(forward, reverse, 0, cstZero));
  return result;
}

// Returns the activation of every gate of every direction, forward direction
// first. `defaults` holds the ONNX default activations of one direction.
//
// If the `activations` attribute is absent or empty, every direction uses
// `defaults`. Otherwise it must list defaults.size() activations per direction.
//
// activation_alpha and activation_beta are single lists shared by all
// directions. Each activation that takes an alpha or beta uses the next unused
// value, in the order of the activations list.
static FailureOr<SmallVector<RecurrentActivation>> resolveDirectionActivations(
    OpBinder binder, ConversionPatternRewriter &rewriter, int64_t numDirections,
    ArrayRef<std::string> defaults) {
  SmallVector<std::string> names;
  if (binder.stringArrayAttr(names, "activations"))
    return rewriter.notifyMatchFailure(binder.op,
                                       "activations must be a list of strings");
  size_t expected = defaults.size() * numDirections;
  if (names.empty()) {
    for (int64_t d = 0; d < numDirections; ++d)
      names.append(defaults.begin(), defaults.end());
  } else if (names.size() != expected) {
    return rewriter.notifyMatchFailure(
        binder.op, "expected " + std::to_string(expected) + " activations (" +
                       std::to_string(defaults.size()) + " per direction for " +
                       std::to_string(numDirections) + " direction(s)), got " +
                       std::to_string(names.size()));
  }
  return resolveRecurrentActivations(binder, rewriter, names);
}

// Fails when a recurrent op is given sequence_lens. The lowering runs every
// batch item for the full sequence, which is wrong for a padded batch.
// TODO: support sequence_lens.
static LogicalResult checkNoSequenceLens(OpBinder binder,
                                         ConversionPatternRewriter &rewriter) {
  Value sequenceLens;
  if (!binder.tensorOperandAtIndex(sequenceLens, 4))
    return rewriter.notifyMatchFailure(binder.op,
                                       "sequence_lens is not supported");
  return success();
}

// Checks the static sizes of the per-direction operands against the op's
// attributes. Absent operands and dynamic dims are skipped.
//
// The num_directions dim of W, R, B, initial_h and initial_c must equal
// `numDirections`. It is dim 0, except for initial_h and initial_c with
// layout 1, where it is dim 1.
//
// Dim 1 of W and R must be numGates * hiddenSize. Dim 1 of B must be
// 2 * numGates * hiddenSize, since B holds the Wb and Rb biases of every gate.
static LogicalResult
checkPerDirectionShapes(OpBinder binder, ConversionPatternRewriter &rewriter,
                        int64_t numDirections, int64_t layout, int64_t numGates,
                        int64_t hiddenSize) {
  for (auto [idx, name] : {std::pair<int64_t, StringRef>{1, "W"},
                           {2, "R"},
                           {3, "B"},
                           {5, "initial_h"},
                           {6, "initial_c"}}) {
    Value operand;
    if (binder.tensorOperandAtIndex(operand, idx))
      continue;
    auto ty = cast<ValueTensorType>(operand.getType());
    int64_t dim = idx >= 5 && layout == 1 ? 1 : 0;
    if (!ty.hasSizes() || static_cast<int64_t>(ty.getSizes().size()) <= dim)
      continue;
    int64_t size = ty.getSizes()[dim];
    if (size != Torch::kUnknownSize && size != numDirections)
      return rewriter.notifyMatchFailure(
          binder.op, "num_directions from shape of " + name + " (" +
                         std::to_string(size) + ") does not match " +
                         "num_directions (" + std::to_string(numDirections) +
                         ") from the direction attribute");
  }
  for (auto [idx, name, rank, factor] :
       {std::tuple<int64_t, StringRef, size_t, int64_t>{1, "W", 3, 1},
        {2, "R", 3, 1},
        {3, "B", 2, 2}}) {
    Value operand;
    if (binder.tensorOperandAtIndex(operand, idx))
      continue;
    auto ty = cast<ValueTensorType>(operand.getType());
    int64_t expected = factor * numGates * hiddenSize;
    if (!ty.hasSizes() || ty.getSizes().size() != rank ||
        ty.getSizes()[1] == Torch::kUnknownSize || ty.getSizes()[1] == expected)
      continue;
    std::string factorText = factor == 1 ? "" : std::to_string(factor) + " * ";
    return rewriter.notifyMatchFailure(
        binder.op, "dim 1 of " + name + " (" +
                       std::to_string(ty.getSizes()[1]) + ") does not match " +
                       std::to_string(expected) + " (" + factorText +
                       std::to_string(numGates) + " gates * hidden_size)");
  }
  return success();
}

struct RnnWeights {
  Value Wi;
  Value Ri;
  Value Wbi;
  Value Rbi;
};

struct RnnActivations {
  RecurrentActivation f;
};

Value rnn_cell(ImplicitLocOpBuilder &b, Value Xt, Value H_prev,
               RnnWeights weights, RnnActivations activations) {
  auto hTy = cast<ValueTensorType>(H_prev.getType());

  auto intType = b.getType<IntType>();
  Value cstOne = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(1));

  Value i_x = AtenLinearOp::create(b, hTy, Xt, weights.Wi, weights.Wbi);
  Value i_h = AtenLinearOp::create(b, hTy, H_prev, weights.Ri, weights.Rbi);
  Value i = AtenAddTensorOp::create(b, hTy, i_x, i_h, cstOne);

  Value H_new = createRecurrentActivation(b, activations.f, i);
  return H_new;
}

struct RnnLayerOutput {
  Value Y;
  Value Y_h;
};

RnnLayerOutput rnn_layer(ImplicitLocOpBuilder &b, Value X, Value initial_h,
                         RnnWeights weights, RnnActivations activations) {
  RecurrentLoopOutput loop = runRecurrentLoop(
      b, X, {initial_h},
      [&](Value Xt, ValueRange states) -> SmallVector<Value> {
        return {rnn_cell(b, Xt, states[0], weights, activations)};
      });
  return {loop.Y, loop.states[0]};
}

static Value StaticTranspose(ImplicitLocOpBuilder b, Value value, int64_t dim0,
                             int64_t dim1) {
  auto valueTy = cast<ValueTensorType>(value.getType());

  SmallVector<int64_t> valueShape(valueTy.getSizes());
  std::swap(valueShape[dim0], valueShape[dim1]);
  valueTy = b.getType<ValueTensorType>(valueShape, valueTy.getDtype());

  auto intType = b.getType<IntType>();
  Value dim0v = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(dim0));
  Value dim1v = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(dim1));

  return AtenTransposeIntOp::create(b, valueTy, value, dim0v, dim1v);
}

LogicalResult OnnxRnnExpander(OpBinder binder,
                              ConversionPatternRewriter &rewriter) {
  Location loc = binder.getLoc();
  mlir::ImplicitLocOpBuilder b(loc, rewriter);

  auto intType = b.getType<IntType>();
  Value cstNone = ConstantNoneOp::create(b);
  Value cstZero = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(0));
  Value cstOne = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(1));

  int64_t num_directions = Torch::kUnknownSize;
  int64_t hidden_size = Torch::kUnknownSize;

  // Attributes
  llvm::SmallVector<std::string> activationsList;
  llvm::SmallVector<std::string> activationNames = {"Tanh"};
  if (!binder.stringArrayAttr(activationsList, "activations") &&
      activationsList.size() > 0) {
    if (activationsList.size() == 1) {
      activationNames = activationsList;
    } else if (activationsList.size() == 2) {
      return rewriter.notifyMatchFailure(
          binder.op, "Bi-directional RNN is not yet supported, yet two "
                     "activation function names are provided");
    } else {
      return rewriter.notifyMatchFailure(
          binder.op, "Unsupported number of activation functions: " +
                         std::to_string(activationsList.size()) +
                         " are provided.");
    }
  }
  FailureOr<SmallVector<RecurrentActivation>> resolvedActivations =
      resolveRecurrentActivations(binder, rewriter, activationNames);
  if (failed(resolvedActivations))
    return failure();
  RnnActivations activations{(*resolvedActivations)[0]};

  std::string direction;
  if (!binder.customOpNameStringAttr(direction, "direction", "forward") &&
      direction != "forward")
    return rewriter.notifyMatchFailure(binder.op,
                                       "Unsupported direction attribute value. "
                                       "Only 'forward' is supported but '" +
                                           direction + "' is provided.");
  num_directions = (direction == "bidirectional") ? 2 : 1;

  // hidden_size is required according to the docs,
  // but if we encounter a model that doesn't have it
  // that we really want to just push through, consider
  // deleting this check and making it infer the hidden size
  if (binder.s64IntegerAttr(hidden_size, "hidden_size"))
    return rewriter.notifyMatchFailure(
        binder.op, "Missing required attribute hidden_size");

  // Other attributes
  int64_t layout;
  if (binder.s64IntegerAttr(layout, "layout", 0))
    return rewriter.notifyMatchFailure(binder.op,
                                       "Unsupported layout attribute type.");

  if (layout < 0 || layout > 1)
    return rewriter.notifyMatchFailure(binder.op,
                                       "Unsupported layout attribute value.");

  // Result types
  ValueTensorType yTy, Y_hType;
  auto hasResult0 = binder.tensorResultTypeAtIndex(yTy, 0);
  auto hasResult1 = binder.tensorResultTypeAtIndex(Y_hType, 1);

  if (hasResult0 && hasResult1) {
    return rewriter.notifyMatchFailure(binder.op,
                                       "At least one output must be present");
  }

  // Inputs
  Value X, W, R, B, initial_h;
  if (binder.tensorOperandAtIndex(X, 0))
    return rewriter.notifyMatchFailure(binder.op,
                                       "Missing required input tensor X");
  if (binder.tensorOperandAtIndex(W, 1))
    return rewriter.notifyMatchFailure(binder.op,
                                       "Missing required input tensor W");
  if (binder.tensorOperandAtIndex(R, 2))
    return rewriter.notifyMatchFailure(binder.op,
                                       "Missing required input tensor R");
  if (binder.tensorOperandAtIndex(B, 3)) {
    // if no b found, set to null and create one later
    B = nullptr;
  }
  if (binder.tensorOperandAtIndex(initial_h, 5)) {
    // if no initial_h found, set to null and create one later
    initial_h = nullptr;
  }
  if (failed(verifyStaticInputSizesMatch(rewriter, binder.op, X, W)))
    return failure();

  if (layout == 1) {
    X = StaticTranspose(b, X, 0, 1);
    if (initial_h)
      initial_h = StaticTranspose(b, initial_h, 0, 1);
  }

  // validation
  auto xTy = cast<ValueTensorType>(X.getType());
  auto wTy = cast<ValueTensorType>(W.getType());
  auto rTy = cast<ValueTensorType>(R.getType());
  auto wShape = wTy.getSizes();
  auto xShape = xTy.getSizes();
  auto rShape = rTy.getSizes();
  assert(wShape.size() == 3);

  int64_t seq_len = xShape[0];
  int64_t batch_size = xShape[1];

  int64_t w_num_directions = wShape[0];
  int64_t w_hidden_size = wShape[1];

  int64_t r_num_directions = rShape[0];
  if (rShape[1] != rShape[2])
    return rewriter.notifyMatchFailure(
        binder.op,
        "R tensor must be square, but got shape: " + std::to_string(rShape[1]) +
            "x" + std::to_string(rShape[2]));
  int64_t r_hidden_size = rShape[1];

  // validate hidden size
  if (w_hidden_size != Torch::kUnknownSize && hidden_size != w_hidden_size) {
    return rewriter.notifyMatchFailure(
        binder.op, "hidden_size inferred from shape of W (" +
                       std::to_string(w_hidden_size) +
                       ") does not match the hidden_size attribute value (" +
                       std::to_string(hidden_size) + ")");
  }

  if (r_hidden_size != Torch::kUnknownSize && hidden_size != r_hidden_size) {
    return rewriter.notifyMatchFailure(
        binder.op, "hidden_size inferred from shape of R (" +
                       std::to_string(r_hidden_size) +
                       ") does not match the hidden_size attribute value (" +
                       std::to_string(hidden_size) + ")");
  }

  // validate num directions
  if (w_num_directions != Torch::kUnknownSize &&
      w_num_directions != num_directions) {
    return rewriter.notifyMatchFailure(
        binder.op, "num_directions from shape of W (" +
                       std::to_string(w_num_directions) +
                       ") does not match the direction attribute value (" +
                       direction + ")");
  }

  if (r_num_directions != Torch::kUnknownSize &&
      r_num_directions != num_directions) {
    return rewriter.notifyMatchFailure(
        binder.op, "num_directions from shape of R (" +
                       std::to_string(r_num_directions) +
                       ") does not match the direction attribute value (" +
                       direction + ")");
  }

  if (num_directions != 1) {
    return rewriter.notifyMatchFailure(
        binder.op,
        "Unsupported num_directions. Only 1 is currently supported but " +
            std::to_string(num_directions) + " is provided.");
  }

  assertInputSizesMatch(b, X, W);

  // Create B and initial_h if not provided,
  // using same dtype as X
  Value cstXDtype = getDtypeIntValueForType(rewriter, loc, xTy.getDtype());
  if (B == nullptr) {
    SmallVector<int64_t> BShape = {num_directions, 2 * hidden_size};
    SmallVector<Value> BShapeListContents = {
        ConstantIntOp::create(b, intType, b.getI64IntegerAttr(num_directions)),
        ConstantIntOp::create(b, intType,
                              b.getI64IntegerAttr(2 * hidden_size))};
    Value BShapeList = PrimListConstructOp::create(
        b, b.getType<ListType>(intType), BShapeListContents);
    auto BType = b.getType<ValueTensorType>(BShape, wTy.getDtype());
    B = Torch::AtenZerosOp::create(b, BType, BShapeList, cstXDtype, cstNone,
                                   cstNone, cstNone);
  }
  if (initial_h == nullptr) {
    Value batchSize = getTensorDimSize(rewriter, X, 1);
    SmallVector<Value> initial_h_shape_list_contents = {
        ConstantIntOp::create(b, intType, b.getI64IntegerAttr(num_directions)),
        batchSize,
        ConstantIntOp::create(b, intType, b.getI64IntegerAttr(hidden_size))};
    Value initial_h_shape_list = PrimListConstructOp::create(
        b, b.getType<ListType>(intType), initial_h_shape_list_contents);
    auto initial_h_type = getTensorTypeFromShapeValues(
        initial_h_shape_list_contents, wTy.getDtype());
    initial_h =
        Torch::AtenZerosOp::create(b, initial_h_type, initial_h_shape_list,
                                   cstXDtype, cstNone, cstNone, cstNone);
  } else {
    initial_h = refineStateHiddenDim(b, initial_h, hidden_size);
  }

  Value W_forward = getDirection(b, 0, W);
  Value R_forward = getDirection(b, 0, R);
  Value B_forward = getDirection(b, 0, B);
  Value initial_h_forward = getDirection(b, 0, initial_h);

  Value cstHiddenSize =
      ConstantIntOp::create(b, intType, b.getI64IntegerAttr(hidden_size));

  RnnWeights weights;
  weights.Wi = W_forward;
  weights.Ri = R_forward;
  weights.Wbi = AtenSliceTensorOp::create(
      b,
      b.getType<ValueTensorType>(llvm::SmallVector<int64_t>{hidden_size},
                                 wTy.getDtype()),
      B_forward, cstZero, cstZero, cstHiddenSize, cstOne);
  weights.Rbi = AtenSliceTensorOp::create(
      b,
      b.getType<ValueTensorType>(llvm::SmallVector<int64_t>{hidden_size},
                                 wTy.getDtype()),
      B_forward, cstZero, cstHiddenSize,
      AtenMulIntOp::create(
          b, cstHiddenSize,
          ConstantIntOp::create(b, intType, b.getI64IntegerAttr(2))),
      cstOne);

  RnnLayerOutput rnnLayerOutput =
      rnn_layer(b, X, initial_h_forward, weights, activations);

  auto Y_h_unsqueezed_type = b.getType<ValueTensorType>(
      llvm::SmallVector<int64_t>{num_directions, batch_size, hidden_size},
      cast<ValueTensorType>(rnnLayerOutput.Y_h.getType()).getDtype());
  Value Y_h_unsqueezed = AtenUnsqueezeOp::create(b, Y_h_unsqueezed_type,
                                                 rnnLayerOutput.Y_h, cstZero);

  auto Y_unsqueezed_type = b.getType<ValueTensorType>(
      llvm::SmallVector<int64_t>{seq_len, num_directions, batch_size,
                                 hidden_size},
      cast<ValueTensorType>(rnnLayerOutput.Y_h.getType()).getDtype());
  Value Y_unsqueezed =
      AtenUnsqueezeOp::create(b, Y_unsqueezed_type, rnnLayerOutput.Y, cstOne);

  if (layout == 1) {
    Y_h_unsqueezed = StaticTranspose(b, Y_h_unsqueezed, 0, 1);
    Y_unsqueezed = StaticTranspose(b, Y_unsqueezed, 1, 2);
    Y_unsqueezed = StaticTranspose(b, Y_unsqueezed, 0, 1);
  }

  // A declared result type can be more static than the computed one (a static
  // Y for a dynamic X); cast to it.
  Y_unsqueezed = yTy ? castToType(b, Y_unsqueezed, yTy) : cstNone;
  Y_h_unsqueezed = Y_hType ? castToType(b, Y_h_unsqueezed, Y_hType) : cstNone;

  rewriter.replaceOp(binder.op, {Y_unsqueezed, Y_h_unsqueezed});
  return success();
}

// @struct LstmWeights
// @brief A structure to hold LSTM weights.
//
// Each W_ weight matrix should have shape [hidden_size, input_size].
// Each R_ weight matrix should have shape [hidden_size, hidden_size].
// Each bias vector should have shape [4 * hidden_size].
struct LstmWeights {
  Value W_i, W_o, W_f, W_c;
  Value R_i, R_o, R_f, R_c;
  Value Wb_i, Wb_o, Wb_f, Wb_c;
  Value Rb_i, Rb_o, Rb_f, Rb_c;
};
struct LstmActivations {
  RecurrentActivation f;
  RecurrentActivation g;
  RecurrentActivation h;
};

struct LstmCellState {
  Value H;
  Value C;
};
// This function represents a Long Short-Term Memory (LSTM) cell operation.
//
// @param b A builder for constructing operations.
// @param Xt The input sequence. It has a shape of [batch_size, input_size].
// @param H_prev The previous hidden state. It has a shape of [batch_size,
// hidden_size].
// @param C_prev The previous cell state. It has a shape of [batch_size,
// hidden_size].
// @param weights The weights for the LSTM cell. See @ref LstmWeights for shapes
// @param activations The activation functions for the LSTM cell. Members f,g,h
// correspond to f,g,h in https://onnx.ai/onnx/operators/onnx__LSTM.html
// @return The state of the LSTM cell after the operation.
LstmCellState lstm_cell(ImplicitLocOpBuilder &b, Value Xt, Value H_prev,
                        Value C_prev, LstmWeights weights,
                        LstmActivations activations) {

  auto intType = b.getType<IntType>();
  auto hTy = cast<ValueTensorType>(H_prev.getType());

  Value cstOne = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(1));

  // Apply linear/matmul for each gate separately
  // names are consistent with ONNX LSTM documentation
  Value i_x = AtenLinearOp::create(b, hTy, Xt, weights.W_i, weights.Wb_i);
  Value i_h = AtenLinearOp::create(b, hTy, H_prev, weights.R_i, weights.Rb_i);
  Value i = AtenAddTensorOp::create(b, hTy, i_x, i_h, cstOne);
  Value i_act = createRecurrentActivation(b, activations.f, i);

  Value o_x = AtenLinearOp::create(b, hTy, Xt, weights.W_o, weights.Wb_o);
  Value o_h = AtenLinearOp::create(b, hTy, H_prev, weights.R_o, weights.Rb_o);
  Value o = AtenAddTensorOp::create(b, hTy, o_x, o_h, cstOne);
  Value o_act = createRecurrentActivation(b, activations.f, o);

  Value f_x = AtenLinearOp::create(b, hTy, Xt, weights.W_f, weights.Wb_f);
  Value f_h = AtenLinearOp::create(b, hTy, H_prev, weights.R_f, weights.Rb_f);
  Value f = AtenAddTensorOp::create(b, hTy, f_x, f_h, cstOne);
  Value f_act = createRecurrentActivation(b, activations.f, f);

  Value ct_x = AtenLinearOp::create(b, hTy, Xt, weights.W_c, weights.Wb_c);
  Value ct_h = AtenLinearOp::create(b, hTy, H_prev, weights.R_c, weights.Rb_c);
  Value ct = AtenAddTensorOp::create(b, hTy, ct_x, ct_h, cstOne);
  Value ct_act = createRecurrentActivation(b, activations.g, ct);

  Value C_forget = AtenMulTensorOp::create(b, hTy, f_act, C_prev);
  Value C_input = AtenMulTensorOp::create(b, hTy, i_act, ct_act);

  LstmCellState newCellState;
  newCellState.C = AtenAddTensorOp::create(b, hTy, C_forget, C_input, cstOne);
  Value C_new_act = createRecurrentActivation(b, activations.h, newCellState.C);
  newCellState.H = AtenMulTensorOp::create(b, hTy, o_act, C_new_act);
  return newCellState;
}

struct LstmLayerOutput {
  Value Y;
  Value Y_h;
  Value Y_c;
};

// @brief This function implements the LSTM (Long Short-Term Memory) layer
// operation.
//
// The core computation is performed in a loop that iterates over the sequence
// length. In each iteration, it selects the corresponding input, computes the
// new hidden state and cell state using the lstm_cell function, and updates the
// output tensor.
//
// @return A struct containing the hidden state history, final hidden state,
// and final cell state.
LstmLayerOutput lstm_layer(ConversionPatternRewriter &rewriter, Location &loc,
                           Value X, Value initial_h, Value initial_c,
                           LstmWeights weights, LstmActivations activations) {
  mlir::ImplicitLocOpBuilder b(loc, rewriter);
  RecurrentLoopOutput loop =
      runRecurrentLoop(b, X, {initial_h, initial_c},
                       [&](Value Xt, ValueRange states) -> SmallVector<Value> {
                         auto [H_new, C_new] = lstm_cell(
                             b, Xt, states[0], states[1], weights, activations);
                         return {H_new, C_new};
                       });
  return {loop.Y, loop.states[0], loop.states[1]};
}
// @brief Expands an ONNX LSTM operation into torch ops.
//
// This function primarily handles the binding of operands and slicing of the
// weight matrix. The majority of the lowering process is managed in the
// lstm_layer and lstm_cell. For the shapes and meanings of the inputs, refer to
// the ONNX LSTM documentation at:
// https://onnx.ai/onnx/operators/onnx__LSTM.html
// The variable names are also consistent with the aforementioned documentation.
//
// This is not e2e tested here but is verified to work numerically downstream in
// SHARK-TestSuite.
//
// TODO: include this test case when the test infrastructure stops initializing
// weights separately for the reference and tested layers.
// @code{.py}
// class LSTMModule(torch.nn.Module):
//     def __init__(self):
//         super().__init__()
//         self.lstm = torch.nn.LSTM(10, 20, 1)
//     @export
//     @annotate_args([
//         None,
//         ([5, 1, 10], torch.float32, True),
//         ([1, 1, 20], torch.float32, True),
//         ([1, 1, 20], torch.float32, True),
//     ])
//     def forward(self, input, h0, c0):
//         return self.lstm(input, (h0, c0))
//
// @register_test_case(module_factory=LSTMModule)
// def LSTMModule_basic(module, tu: TestUtils):
//     inputs = torch.zeros(5,1,10)
//     h0 = torch.zeros(1,1,20)
//     c0 = torch.zeros(1,1,20)
//
//     output, (hn, cn) = module.forward(inputs, h0, c0)
// @endcode
//
// @param binder The OpBinder object used for binding operands.
LogicalResult OnnxLstmExpander(OpBinder binder,
                               ConversionPatternRewriter &rewriter) {
  Location loc = binder.getLoc();
  mlir::ImplicitLocOpBuilder b(loc, rewriter);

  ValueTensorType yTy, Y_hType, Y_cType;
  if (binder.tensorResultTypeAtIndex(yTy, 0) &&
      binder.tensorResultTypeAtIndex(Y_hType, 1) &&
      binder.tensorResultTypeAtIndex(Y_cType, 2)) {
    return rewriter.notifyMatchFailure(binder.op,
                                       "At least one outputs must be present");
  }
  Value X;
  if (binder.tensorOperandAtIndex(X, 0))
    return rewriter.notifyMatchFailure(binder.op,
                                       "Missing required input tensor X");
  Value W;
  if (binder.tensorOperandAtIndex(W, 1))
    return rewriter.notifyMatchFailure(binder.op,
                                       "Missing required input tensor W");
  if (failed(verifyStaticInputSizesMatch(rewriter, binder.op, X, W)))
    return failure();
  Value R;
  if (binder.tensorOperandAtIndex(R, 2))
    return rewriter.notifyMatchFailure(binder.op,
                                       "Missing required input tensor R");
  int64_t hidden_size;
  if (binder.s64IntegerAttr(hidden_size, "hidden_size"))
    return rewriter.notifyMatchFailure(
        binder.op, "Missing required attribute hidden_size");

  auto xTy = cast<ValueTensorType>(X.getType());
  auto wTy = cast<ValueTensorType>(W.getType());

  FailureOr<RecurrentDirection> direction =
      parseRecurrentDirection(binder, rewriter);
  if (failed(direction))
    return failure();
  bool isBidirectional = *direction == RecurrentDirection::Bidirectional;
  int64_t num_directions = isBidirectional ? 2 : 1;
  if (failed(checkNoSequenceLens(binder, rewriter)))
    return failure();

  // Three activations (f, g, h) per direction.
  FailureOr<SmallVector<RecurrentActivation>> resolvedActivations =
      resolveDirectionActivations(binder, rewriter, num_directions,
                                  {"Sigmoid", "Tanh", "Tanh"});
  if (failed(resolvedActivations))
    return failure();
  // TODO: support P, clip and input_forget.

  float clip;
  if (!binder.f32FloatAttr(clip, "clip", 0.0) && clip != 0.0)
    return rewriter.notifyMatchFailure(binder.op,
                                       "clip attribute not supported");

  int64_t input_forget;
  if (!binder.s64IntegerAttr(input_forget, "input_forget", 0) &&
      input_forget != 0)
    return rewriter.notifyMatchFailure(
        binder.op, "only input_forget = 0 supported. Got input_forgt = " +
                       std::to_string(input_forget));

  int64_t layout;
  if (binder.s64IntegerAttr(layout, "layout", 0))
    return rewriter.notifyMatchFailure(binder.op,
                                       "Unsupported layout attribute type.");
  if (layout != 0 && layout != 1)
    return rewriter.notifyMatchFailure(
        binder.op, "invalid value of layout attribute, expecting 0 / 1 got " +
                       std::to_string(layout));
  if (failed(checkPerDirectionShapes(binder, rewriter, num_directions, layout,
                                     /*numGates=*/4, hidden_size)))
    return failure();

  // B is [num_directions, 8 * hidden_size]: each row is Wb followed by Rb, the
  // input and recurrence biases of the four gates (i, o, f, c). Each direction
  // slices its row into Wb and Rb below.
  Value B;
  // tensorOperandAtIndex fails when B is absent or none. ONNX then defaults B
  // to zeros.
  if (binder.tensorOperandAtIndex(B, 3)) {
    Value none = ConstantNoneOp::create(b);
    Value cstHiddenx8 = ConstantIntOp::create(
        b, b.getType<IntType>(), b.getI64IntegerAttr(8 * hidden_size));
    Value cstNumDir = ConstantIntOp::create(
        b, b.getType<IntType>(), b.getI64IntegerAttr(num_directions));
    auto BType = b.getType<ValueTensorType>(
        llvm::SmallVector<int64_t>{num_directions, 8 * hidden_size},
        cast<ValueTensorType>(W.getType()).getDtype());
    Value zerosShapeList = PrimListConstructOp::create(
        b, b.getType<ListType>(b.getType<IntType>()),
        SmallVector<Value>{cstNumDir, cstHiddenx8});
    B = AtenZerosOp::create(b, BType, zerosShapeList, none, none, none, none);
  }

  // X is not yet transposed: it is [seq, batch, input] for layout 0 and
  // [batch, seq, input] for layout 1.
  Value batchSize = getTensorDimSize(rewriter, X, layout == 0 ? 1 : 0);

  int64_t w_input_size = wTy.getSizes()[2];
  int64_t input_size = w_input_size;
  assertInputSizesMatch(b, X, W);

  auto intType = b.getType<IntType>();

  Value cstNumDirections =
      ConstantIntOp::create(b, intType, b.getI64IntegerAttr(num_directions));
  Value cstHiddenSize =
      ConstantIntOp::create(b, intType, b.getI64IntegerAttr(hidden_size));
  Value cstNone = ConstantNoneOp::create(b);
  Value cstZero = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(0));
  Value cstOne = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(1));

  auto hTy = getTensorTypeFromShapeValues(
      {cstNumDirections, batchSize, cstHiddenSize}, xTy.getDtype());
  Value hShape = PrimListConstructOp::create(
      b, b.getType<ListType>(intType),
      ValueRange({cstNumDirections, batchSize, cstHiddenSize}));

  Value cstDtype = getDtypeIntValueForType(rewriter, loc, xTy.getDtype());

  Value initial_h;
  if (binder.tensorOperandAtIndex(initial_h, 5)) {
    // default created for layout 0
    initial_h = AtenZerosOp::create(b, hTy, hShape, cstDtype, cstNone, cstNone,
                                    cstNone);
  } else {
    if (layout == 1)
      initial_h = StaticTranspose(b, initial_h, 0, 1);
    initial_h = refineStateHiddenDim(b, initial_h, hidden_size);
  }

  Value initial_c;
  if (binder.tensorOperandAtIndex(initial_c, 6)) {
    // default created for layout 0
    initial_c = AtenZerosOp::create(b, hTy, hShape, cstDtype, cstNone, cstNone,
                                    cstNone);
  } else {
    if (layout == 1)
      initial_c = StaticTranspose(b, initial_c, 0, 1);
    initial_c = refineStateHiddenDim(b, initial_c, hidden_size);
  }

  // convert X from layout 1 to layout 0
  if (layout == 1)
    X = StaticTranspose(b, X, 0, 1);

  // X, initial_h, initial_c are now in layout 0

  auto intConst = [&](int64_t val) {
    return ConstantIntOp::create(b, intType, b.getI64IntegerAttr(val));
  };

  // B is split into Wb and Rb, and Wb, Rb, W and R into the i, o, f and c
  // gates.
  Value inputWeightsEndIdx = intConst(4 * hidden_size);
  Value recurrentWeightsStartIdx = inputWeightsEndIdx;
  Value recurrentWeightsEndIdx = intConst(8 * hidden_size);
  auto biasType = b.getType<ValueTensorType>(
      llvm::SmallVector<int64_t>{hidden_size * 4}, wTy.getDtype());
  auto gateBiasType = b.getType<ValueTensorType>(
      llvm::SmallVector<int64_t>{hidden_size}, wTy.getDtype());
  auto gateWeightsTypeIH = b.getType<ValueTensorType>(
      llvm::SmallVector<int64_t>{hidden_size, input_size}, wTy.getDtype());
  auto gateWeightsTypeHH = b.getType<ValueTensorType>(
      llvm::SmallVector<int64_t>{hidden_size, hidden_size},
      cast<ValueTensorType>(R.getType()).getDtype());

  Value inputGateWeightsEndIdx = intConst(hidden_size);
  Value outputGateWeightsEndIdx = intConst(2 * hidden_size);
  Value forgetGateWeightsEndIdx = intConst(3 * hidden_size);
  Value cellGateWeightsEndIdx = intConst(4 * hidden_size);

  auto sliceIOFC = [&](std::function<Value(Value, Value, Value)> slicerFunction,
                       Value WoB) {
    // slice into 4 components and return tuple
    return std::make_tuple(
        slicerFunction(cstZero, inputGateWeightsEndIdx, WoB),
        slicerFunction(inputGateWeightsEndIdx, outputGateWeightsEndIdx, WoB),
        slicerFunction(outputGateWeightsEndIdx, forgetGateWeightsEndIdx, WoB),
        slicerFunction(forgetGateWeightsEndIdx, cellGateWeightsEndIdx, WoB));
  };
  auto sliceGateBias = [&](Value startIdx, Value endIdx, Value WoB) {
    return AtenSliceTensorOp::create(b, gateBiasType, WoB, cstZero, startIdx,
                                     endIdx, cstOne);
  };
  auto sliceGateWeightsIH = [&](Value startIdx, Value endIdx, Value WoB) {
    return AtenSliceTensorOp::create(b, gateWeightsTypeIH, WoB, cstZero,
                                     startIdx, endIdx, cstOne);
  };
  auto sliceGateWeightsHH = [&](Value startIdx, Value endIdx, Value WoB) {
    return AtenSliceTensorOp::create(b, gateWeightsTypeHH, WoB, cstZero,
                                     startIdx, endIdx, cstOne);
  };

  // The weights and initial states of each direction, with the direction dim
  // squeezed out.
  SmallVector<LstmWeights> weights;
  SmallVector<Value> initialHs, initialCs;
  for (int64_t d = 0; d < num_directions; ++d) {
    Value B_d = getDirection(b, d, B);
    Value Wb = AtenSliceTensorOp::create(b, biasType, B_d, cstZero, cstZero,
                                         inputWeightsEndIdx, cstOne);
    Value Rb = AtenSliceTensorOp::create(b, biasType, B_d, cstZero,
                                         recurrentWeightsStartIdx,
                                         recurrentWeightsEndIdx, cstOne);
    LstmWeights weights_d;
    std::tie(weights_d.Wb_i, weights_d.Wb_o, weights_d.Wb_f, weights_d.Wb_c) =
        sliceIOFC(sliceGateBias, Wb);
    std::tie(weights_d.Rb_i, weights_d.Rb_o, weights_d.Rb_f, weights_d.Rb_c) =
        sliceIOFC(sliceGateBias, Rb);
    std::tie(weights_d.W_i, weights_d.W_o, weights_d.W_f, weights_d.W_c) =
        sliceIOFC(sliceGateWeightsIH, getDirection(b, d, W));
    std::tie(weights_d.R_i, weights_d.R_o, weights_d.R_f, weights_d.R_c) =
        sliceIOFC(sliceGateWeightsHH, getDirection(b, d, R));
    weights.push_back(weights_d);
    initialHs.push_back(getDirection(b, d, initial_h));
    initialCs.push_back(getDirection(b, d, initial_c));
  }

  FailureOr<RecurrentLoopOutput> lstmOutput = runRecurrentDirections(
      rewriter, binder.op, *direction, X,
      [&](int64_t d, Value layerX) -> RecurrentLoopOutput {
        // Direction d's activations (f, g, h) start at index 3 * d.
        LstmActivations activations{(*resolvedActivations)[3 * d],
                                    (*resolvedActivations)[3 * d + 1],
                                    (*resolvedActivations)[3 * d + 2]};
        LstmLayerOutput layer =
            lstm_layer(rewriter, loc, layerX, initialHs[d], initialCs[d],
                       weights[d], activations);
        return {layer.Y, {layer.Y_h, layer.Y_c}};
      });
  if (failed(lstmOutput))
    return failure();
  Value Y_result = lstmOutput->Y;
  Value Y_h_result = lstmOutput->states[0];
  Value Y_c_result = lstmOutput->states[1];

  if (layout == 1) {
    // Update Y, Y_h, Y_c results to layout 1
    Y_result = StaticTranspose(b, Y_result, 1, 2);
    Y_result = StaticTranspose(b, Y_result, 0, 1);
    Y_h_result = StaticTranspose(b, Y_h_result, 0, 1);
    Y_c_result = StaticTranspose(b, Y_c_result, 0, 1);
  }

  // Only add outputs specified in onnx output node. A declared result type can
  // be more static than the computed one (a static Y for a dynamic X); cast to
  // it.
  SmallVector<Value> actualOutputs = {Y_result, Y_h_result, Y_c_result},
                     outputs;
  ValueTensorType resTy;
  for (int i = 0; i < binder.getNumResults(); ++i) {
    if (failed(binder.tensorResultTypeAtIndex(resTy, i))) {
      outputs.push_back(cstNone);
    } else {
      outputs.push_back(castToType(b, actualOutputs[i], resTy));
    }
  }

  rewriter.replaceOp(binder.op, outputs);
  return success();
}

// W[zrh] - W parameter weight matrix for update, reset, and hidden gates
// R[zrh] - R recurrence weight matrix for update, reset, and hidden gates
// Wb[zrh] - W bias vectors for update, reset, and hidden gates
// Rb[zrh] - R bias vectors for update, reset, and hidden gates
// backwards currently not supported

struct GruWeights {
  Value Wz;
  Value Wr;
  Value Wh;
  Value Rz;
  Value Rr;
  Value Rh;
  Value Wbz;
  Value Wbr;
  Value Wbh;
  Value Rbz;
  Value Rbr;
  Value Rbh;
};

struct GruLayerOutput {
  Value Y;
  Value Y_h;
};

struct GruActivations {
  RecurrentActivation f;
  RecurrentActivation g;
};

Value gru_cell(ImplicitLocOpBuilder &b, Value Xt, Value H_prev,
               GruWeights weights, GruActivations activations,
               bool linear_before_reset) {
  auto hTy = cast<ValueTensorType>(H_prev.getType());

  auto intType = b.getType<IntType>();
  Value cstOne = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(1));

  Value z_w = AtenLinearOp::create(b, hTy, Xt, weights.Wz, weights.Wbz);
  Value z_r = AtenLinearOp::create(b, hTy, H_prev, weights.Rz, weights.Rbz);
  Value z_pre = AtenAddTensorOp::create(b, hTy, z_w, z_r, cstOne);
  Value zt = createRecurrentActivation(b, activations.f, z_pre);

  Value r_w = AtenLinearOp::create(b, hTy, Xt, weights.Wr, weights.Wbr);
  Value r_r = AtenLinearOp::create(b, hTy, H_prev, weights.Rr, weights.Rbr);
  Value r_pre = AtenAddTensorOp::create(b, hTy, r_w, r_r, cstOne);
  Value rt = createRecurrentActivation(b, activations.f, r_pre);

  Value h_w = AtenLinearOp::create(b, hTy, Xt, weights.Wh, weights.Wbh);
  Value h_r;
  if (linear_before_reset) {
    // when linear_before_reset = 1, multiply r with H_prev to reset
    // before applying linear layer
    Value h_linear =
        AtenLinearOp::create(b, hTy, H_prev, weights.Rh, weights.Rbh);
    h_r = AtenMulTensorOp::create(b, hTy, h_linear, rt);
  } else {
    // otherwise, multiply first and then apply linear layer
    Value h_reset = AtenMulTensorOp::create(b, hTy, H_prev, rt);
    h_r = AtenLinearOp::create(b, hTy, h_reset, weights.Rh, weights.Rbh);
  }
  Value h_pre = AtenAddTensorOp::create(b, hTy, h_w, h_r, cstOne);
  Value ht = createRecurrentActivation(b, activations.g, h_pre);

  // Create a constant tensor filled with ones, matching the shape of zt
  Value cstNone = ConstantNoneOp::create(b);
  int64_t typeInt = (int64_t)getScalarTypeForType(hTy.getDtype());
  Value dtype = ConstantIntOp::create(b, b.getI64IntegerAttr(typeInt));
  Value ones = Torch::AtenOnesLikeOp::create(
      b, hTy, zt, dtype, /*layout=*/cstNone,
      /*device=*/cstNone, /*pin_memory=*/cstNone, /*memory_format=*/cstNone);

  Value one_minus_zt = AtenSubTensorOp::create(b, hTy, ones, zt, cstOne);
  Value ht_scaled = AtenMulTensorOp::create(b, hTy, one_minus_zt, ht);
  Value H_prev_zt = AtenMulTensorOp::create(b, hTy, H_prev, zt);
  Value H_new = AtenAddTensorOp::create(b, hTy, ht_scaled, H_prev_zt, cstOne);

  return H_new;
}

GruLayerOutput gru_layer(ImplicitLocOpBuilder &b, Value X, Value initial_h,
                         GruWeights weights, GruActivations activations,
                         bool linear_before_reset) {
  RecurrentLoopOutput loop =
      runRecurrentLoop(b, X, {initial_h},
                       [&](Value Xt, ValueRange states) -> SmallVector<Value> {
                         return {gru_cell(b, Xt, states[0], weights,
                                          activations, linear_before_reset)};
                       });
  return {loop.Y, loop.states[0]};
}

LogicalResult OnnxGruExpander(OpBinder binder,
                              ConversionPatternRewriter &rewriter) {
  Location loc = binder.getLoc();
  mlir::ImplicitLocOpBuilder b(loc, rewriter);

  auto intType = b.getType<IntType>();
  Value cstNone = ConstantNoneOp::create(b);
  Value cstZero = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(0));
  Value cstOne = ConstantIntOp::create(b, intType, b.getI64IntegerAttr(1));

  // Binding arguments
  ValueTensorType yTy, Y_hType;
  if (binder.tensorResultTypeAtIndex(yTy, 0) &&
      binder.tensorResultTypeAtIndex(Y_hType, 1)) {
    return rewriter.notifyMatchFailure(binder.op,
                                       "At least one output must be present");
  }

  Value X, W, R, B, initial_h, sequence_lens;
  if (binder.tensorOperandAtIndex(X, 0) || binder.tensorOperandAtIndex(W, 1) ||
      binder.tensorOperandAtIndex(R, 2))
    return rewriter.notifyMatchFailure(binder.op,
                                       "Missing required input tensor");
  if (failed(verifyStaticInputSizesMatch(rewriter, binder.op, X, W)))
    return failure();

  if (binder.tensorOperandAtIndex(B, 3)) {
    // if no b found, set to null and create one later
    B = nullptr;
  }

  int64_t hidden_size;
  if (binder.s64IntegerAttr(hidden_size, "hidden_size"))
    return rewriter.notifyMatchFailure(
        binder.op, "Missing required attribute hidden_size");

  auto xTy = cast<ValueTensorType>(X.getType());
  auto wTy = cast<ValueTensorType>(W.getType());

  // Setting up activations
  llvm::SmallVector<std::string> activationNames = {"Sigmoid", "Tanh"};
  llvm::SmallVector<std::string> activationsList;
  if (!binder.stringArrayAttr(activationsList, "activations") &&
      activationsList.size() == 2) {
    activationNames = activationsList;
  } else if (activationsList.size() > 0) {
    return rewriter.notifyMatchFailure(
        binder.op, "Unsupported number of activation functions");
  }
  FailureOr<SmallVector<RecurrentActivation>> resolvedActivations =
      resolveRecurrentActivations(binder, rewriter, activationNames);
  if (failed(resolvedActivations))
    return failure();
  GruActivations activations{(*resolvedActivations)[0],
                             (*resolvedActivations)[1]};

  // Other attributes
  int64_t layout;
  if (binder.s64IntegerAttr(layout, "layout", 0))
    return rewriter.notifyMatchFailure(binder.op,
                                       "Unsupported layout attribute type.");

  std::string direction;
  if (!binder.customOpNameStringAttr(direction, "direction", "forward") &&
      direction != "forward")
    return rewriter.notifyMatchFailure(binder.op,
                                       "Unsupported direction attribute value");

  int64_t num_directions = direction == "bidirectional" ? 2 : 1;
  // Validations
  auto XShape = xTy.getSizes();
  int64_t batch_size = (layout == 0) ? XShape[1] : XShape[0];
  int64_t seq_len = (layout == 0) ? XShape[0] : XShape[1];
  int64_t input_size = XShape[2];

  std::ostringstream oss;

  if (num_directions != 1) {
    oss << "Expected num_directions to be 1, but got " << num_directions
        << ". ";
  }

  if (hidden_size * 3 != wTy.getSizes()[1]) {
    oss << "Expected dim 1 of W to be the same as 3*hidden_size "
        << 3 * hidden_size << ", but got " << wTy.getSizes()[1] << ". ";
  }

  if (!oss.str().empty()) {
    return rewriter.notifyMatchFailure(binder.op, oss.str());
  }

  // Setting up initial_h
  if (binder.tensorOperandAtIndex(initial_h, 5)) {
    Value cstNumDirections =
        ConstantIntOp::create(b, intType, b.getI64IntegerAttr(num_directions));
    // X is not yet transposed: batch is dim 1 of [seq, batch, input] for
    // layout 0 and dim 0 of [batch, seq, input] for layout 1.
    Value batchSize = getTensorDimSize(rewriter, X, layout == 0 ? 1 : 0);
    Value cstHiddenSize =
        ConstantIntOp::create(b, intType, b.getI64IntegerAttr(hidden_size));
    auto hTy = getTensorTypeFromShapeValues(
        {cstNumDirections, batchSize, cstHiddenSize}, xTy.getDtype());
    Value hShape = PrimListConstructOp::create(
        b, b.getType<ListType>(intType),
        ValueRange({cstNumDirections, batchSize, cstHiddenSize}));
    Value cstDtype = getDtypeIntValueForType(rewriter, loc, xTy.getDtype());
    initial_h = AtenZerosOp::create(b, hTy, hShape, cstDtype, cstNone, cstNone,
                                    cstNone);
  } else {
    if (layout == 1) {
      initial_h = StaticTranspose(b, initial_h, 0, 1);
    }
    initial_h = refineStateHiddenDim(b, initial_h, hidden_size);
  }

  if (binder.tensorOperandAtIndex(sequence_lens, 4))
    sequence_lens = ConstantNoneOp::create(b);

  float clip;
  if (!binder.f32FloatAttr(clip, "clip") && clip != 0.0f)
    return rewriter.notifyMatchFailure(
        binder.op, "Clip not supported (specified with a value of " +
                       std::to_string(clip) + ")");

  int64_t linear_before_reset_int;
  if (binder.s64IntegerAttr(linear_before_reset_int, "linear_before_reset", 0))
    linear_before_reset_int = 0;
  bool linear_before_reset = linear_before_reset_int != 0;

  assertInputSizesMatch(b, X, W);

  // fill in B
  Value cstXDtype = getDtypeIntValueForType(rewriter, loc, xTy.getDtype());
  if (B == nullptr) {
    SmallVector<int64_t> BShape = {num_directions, 6 * hidden_size};
    SmallVector<Value> BShapeListContents = {
        ConstantIntOp::create(b, intType, b.getI64IntegerAttr(num_directions)),
        ConstantIntOp::create(b, intType,
                              b.getI64IntegerAttr(6 * hidden_size))};
    Value BShapeList = PrimListConstructOp::create(
        b, b.getType<ListType>(intType), BShapeListContents);
    auto BType = b.getType<ValueTensorType>(BShape, wTy.getDtype());
    B = Torch::AtenZerosOp::create(b, BType, BShapeList, cstXDtype, cstNone,
                                   cstNone, cstNone);
  }

  Value W_forward = getDirection(b, 0, W);
  Value R_forward = getDirection(b, 0, R);
  Value B_forward = getDirection(b, 0, B);
  Value initial_h_forward = getDirection(b, 0, initial_h);

  GruWeights weights;

  // Slice a tensor into numSlices slices of size sliceSize
  // This is used for slicing the weights & biases into the individual gates
  auto sliceTensor = [&](Value tensor, int64_t sliceSize, int64_t numSlices,
                         ValueTensorType sliceType) {
    SmallVector<Value> slices;
    for (int64_t i = 0; i < numSlices; ++i) {
      Value start =
          ConstantIntOp::create(b, intType, b.getI64IntegerAttr(i * sliceSize));
      Value end = ConstantIntOp::create(
          b, intType, b.getI64IntegerAttr((i + 1) * sliceSize));

      Value slice = AtenSliceTensorOp::create(b, sliceType, tensor,
                                              cstZero, // dim to slice on
                                              start, end,
                                              cstOne // step
      );

      slices.push_back(slice);
    }
    return slices;
  };

  // Slice W ([3 * hidden_size, input_size]) into the z, r and h gates. Take the
  // slices' input size from W itself; if it is dynamic, use X's, which ONNX
  // requires to be equal (and may be dynamic too).
  int64_t wInputSize =
      wTy.getSizes()[2] != Torch::kUnknownSize ? wTy.getSizes()[2] : input_size;
  auto wSliceType = b.getType<ValueTensorType>(
      llvm::SmallVector<int64_t>{hidden_size, wInputSize}, wTy.getDtype());
  auto W_slices = sliceTensor(W_forward, hidden_size, 3, wSliceType);
  std::tie(weights.Wz, weights.Wr, weights.Wh) =
      std::make_tuple(W_slices[0], W_slices[1], W_slices[2]);

  // Slice R
  auto rSliceType = b.getType<ValueTensorType>(
      llvm::SmallVector<int64_t>{hidden_size, hidden_size}, wTy.getDtype());
  auto R_slices = sliceTensor(R_forward, hidden_size, 3, rSliceType);
  std::tie(weights.Rz, weights.Rr, weights.Rh) =
      std::make_tuple(R_slices[0], R_slices[1], R_slices[2]);

  // Slice B
  auto bSliceType = b.getType<ValueTensorType>(
      llvm::SmallVector<int64_t>{hidden_size}, wTy.getDtype());
  auto B_slices = sliceTensor(B_forward, hidden_size, 6, bSliceType);
  std::tie(weights.Wbz, weights.Wbr, weights.Wbh, weights.Rbz, weights.Rbr,
           weights.Rbh) =
      std::make_tuple(B_slices[0], B_slices[1], B_slices[2], B_slices[3],
                      B_slices[4], B_slices[5]);

  // Process inputs based on layout
  if (layout == 1) {
    X = StaticTranspose(b, X, 0, 1);
  }

  // Weights and biases ready. Calling GRU layer to insert the actual ops.
  GruLayerOutput gruLayerOutput = gru_layer(b, X, initial_h_forward, weights,
                                            activations, linear_before_reset);

  // Process outputs based on layout. A declared result type can be more static
  // than the computed one (a static Y for a dynamic X); cast to it.
  Value Y_final;
  if (binder.tensorResultTypeAtIndex(yTy, 0)) {
    Y_final = cstNone;
  } else {
    Type yTy_original = b.getType<ValueTensorType>(
        llvm::SmallVector<int64_t>{seq_len, 1, batch_size, hidden_size},
        yTy.getDtype());
    Y_final =
        AtenUnsqueezeOp::create(b, yTy_original, gruLayerOutput.Y, cstOne);
    if (layout == 1) {
      Y_final = StaticTranspose(b, Y_final, 1, 2);
      Y_final = StaticTranspose(b, Y_final, 0, 1);
    }
    Y_final = castToType(b, Y_final, yTy);
  }

  Value Y_h_final;
  if (binder.tensorResultTypeAtIndex(Y_hType, 1)) {
    Y_h_final = cstNone;
  } else {
    Type y_hTy_original = b.getType<ValueTensorType>(
        llvm::SmallVector<int64_t>{1, batch_size, hidden_size},
        Y_hType.getDtype());
    Y_h_final =
        AtenUnsqueezeOp::create(b, y_hTy_original, gruLayerOutput.Y_h, cstZero);
    if (layout == 1)
      Y_h_final = StaticTranspose(b, Y_h_final, 0, 1);
    Y_h_final = castToType(b, Y_h_final, Y_hType);
  }

  rewriter.replaceOp(binder.op, mlir::ValueRange{Y_final, Y_h_final});
  return success();
}

} // namespace mlir::torch::onnx_c
