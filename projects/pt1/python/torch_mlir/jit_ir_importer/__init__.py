# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.

# This is a trampoline module which loads the _torch_mlir native module
# and binds names locally. It exists to allow for customization of behavior
# prior to loading shared objects.

import torch

# Our native extension is not self-contained. It references libraries which
# must come in via the above first.
from .._mlir_libs._jit_ir_importer import *

# Ensure that the torch dialect has been loaded as it registers passes
# and other things the jit_ir_importer needs.
from ..dialects import torch as _unused_torch_dialect

# PyTorch 2.16 removed the public TorchScript entry points, but still has their
# implementation. Restore the ones that we use to get JIT IR for the importer.
if not hasattr(torch.jit, "script"):
    torch.jit.script = torch.jit._script.script
    torch.jit.trace = torch.jit._trace.trace
    torch.jit.trace_module = torch.jit._trace.trace_module

__all__ = [
    "debug_trace_to_stderr",
    "ModuleBuilder",
    "ClassAnnotator",
]
