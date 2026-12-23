"""JIT-built CUDA kernels of the engine (kernels.cu). Built into the torch extension cache under a
name keyed by GPU architecture and source hash, so nodes with different GPUs and jobs running
different code versions from a shared home directory never clash."""
from __future__ import annotations

import hashlib
import os

import torch

_ext = {}

# counter slots of the propagation kernel (enum in kernels.cu)
C_F, C_NCAND, C_NWIN, C_WAVE, C_WAVES, C_PROPS, C_CONFL, C_PEND, C_PAR, C_DONE, C_T, C_NUM = range(12)
# analysis: counters and per-conflict rows
A_NW, A_NNEXT, A_NCUT, A_NEXP, A_NRES, A_NLIT, A_OVF, A_UNSAT, A_PAR, A_STOP, A_ABORT, A_NUM = range(12)
P_LC, P_CUR, P_OCNT, P_OSNAP, P_USTAR, P_LEN, P_OFF, P_BJ, P_FILL, P_NUM = range(10)
J_F, J_T, J_NC, J_NUM = range(4)      # backjump
D_KN, D_NL, D_RELAY, D_NUM = range(4)  # clause add


def ext():
    maj, mnr = torch.cuda.get_device_capability()
    key = f"{maj}{mnr}"
    if key not in _ext:
        from torch.utils.cpp_extension import load
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{mnr}"
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels.cu")
        h = hashlib.md5(open(src, "rb").read()).hexdigest()[:10]
        _ext[key] = load(name=f"nsat_cuda_sm{key}_{h}", sources=[src], extra_cuda_cflags=["-O3"],
                         verbose=bool(os.environ.get("NSAT_CUDA_VERBOSE")))
    return _ext[key]
