# RFdiffusion Blackwell dependency audit

Machine used for this audit:

- Host alias: `vast-pro6000-blackwell-2`
- GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition
- Compute capability: `sm_120`
- Driver: `580.159.03`
- System CUDA: `/usr/local/cuda-13.0`, `nvcc 13.0.88`

RFdiffusion checkout:

- Repo: `https://github.com/RosettaCommons/RFdiffusion`
- Base commit: `2d0c003`
- Working branch: `blackwell-benchmarking`

## Summary

RFdiffusion does not vendor prebuilt wheels, `.so` files, static libraries, or CUDA/C++ source in the main repo. The compiled-code risk comes from its environment pins, not from checked-in binary blobs.

For Blackwell, the important issue is that the original environment targets CUDA 11.1/11.6-era packages. Those packages predate `sm_120`, so old GPU wheels are not a fair or robust baseline on this machine. Use current wheels where they exist; rebuild from source where current GPU wheels are missing or incompatible.

## Source submodules added

These are tracked as submodules so we can rebuild or patch dependencies without relying only on package indexes:

- `third_party/nvidia-deeplearningexamples`: official NVIDIA DeepLearningExamples repo. Use this as the canonical SE3Transformer source:
  `https://github.com/NVIDIA/DeepLearningExamples/tree/master/DGLPyTorch/DrugDiscovery/SE3Transformer`
  Local path: `third_party/nvidia-deeplearningexamples/DGLPyTorch/DrugDiscovery/SE3Transformer`.
- `third_party/dgl`: DGL source. This is the highest-risk compiled dependency.
- `third_party/dllogger`: source for the git dependency in `env/SE3Transformer/requirements.txt`.
- `third_party/e3nn`: source for the pinned `e3nn==0.3.3` dependency.

## Dependency audit

| Dependency | Where it appears | Compiled/binary concern | Blackwell action |
| --- | --- | --- | --- |
| `torch` | Root `setup.py`; Docker pins `torch==1.12.1+cu116`; conda pins `pytorch=1.9` | Large compiled CUDA wheel. Old cu111/cu116 builds do not target `sm_120`. | Prefer a current PyTorch CUDA wheel compatible with the driver. Rebuilding PyTorch is a last resort. |
| `dgl` / `dgl-cuda11.1` | Docker pins `dgl==1.0.2+cu116`; conda pins `dgl-cuda11.1`; RFdiffusion imports `dgl` in `rfdiffusion/util_module.py` | CUDA/C++ extension wheel. This is the most likely package to need source rebuild or surgery. | Try a current DGL GPU wheel if one works with current PyTorch/CUDA; otherwise build DGL from `third_party/dgl`. |
| `se3-transformer` | Root `setup.py`; RFdiffusion imports `se3_transformer` in `rfdiffusion/SE3_network.py`; vendored copy under `env/SE3Transformer` | Mostly Python package, but it depends on DGL and e3nn. | Use NVIDIA's official source at `third_party/nvidia-deeplearningexamples/DGLPyTorch/DrugDiscovery/SE3Transformer` as the canonical source for patching/installation. Treat RFdiffusion's `env/SE3Transformer` as the historical vendored copy. |
| `e3nn==0.3.3` | `env/SE3Transformer/requirements.txt`; Dockerfile | Mostly Python/Torch ops in this era; not expected to require CUDA rebuild itself. | Pin initially for compatibility, but source is submoduled for inspection/patching. |
| `dllogger` | `git+https://github.com/NVIDIA/dllogger#egg=dllogger` | Python logging utility; no CUDA rebuild concern. | Submoduled because it is a git requirement. |
| `wandb==0.12.0` | `env/SE3Transformer/requirements.txt`; Dockerfile | Runtime package, no GPU kernel concern. | Install from package index or disable logging if needed. |
| `pynvml==11.0.0` | `env/SE3Transformer/requirements.txt`; Dockerfile | Python binding to NVML; no local CUDA kernel compile. | Use package index. |
| `decorator==5.1.0` | `env/SE3Transformer/requirements.txt`; Dockerfile | Pure Python. | Use package index. |
| `hydra-core` | `env/SE3nv.yml`; Docker pins `hydra-core==1.3.2` | Pure Python/config stack. | Use package index. |
| `pyrsistent` | `env/SE3nv.yml`; Docker pins `pyrsistent==0.19.3` | May ship optional native extension, but not GPU-specific. | Use package index unless build failure appears. |

## Requirements files inspected

- `setup.py`
- `env/SE3Transformer/setup.py`
- `env/SE3Transformer/requirements.txt`
- `env/SE3nv.yml`
- `docker/Dockerfile`
- `.github/workflows/main.yml`

## Next install strategy

1. Create a Blackwell-specific conda env with a modern Python and current PyTorch CUDA build.
2. Install the NVIDIA SE3Transformer source from `third_party/nvidia-deeplearningexamples/DGLPyTorch/DrugDiscovery/SE3Transformer` against that PyTorch.
3. Attempt current DGL first. If import/runtime fails or a compatible GPU wheel is unavailable, build DGL from `third_party/dgl`.
4. Run a minimal RFdiffusion import smoke test: `import torch`, `import dgl`, `from se3_transformer.model import SE3Transformer`, `import rfdiffusion`.
5. Only then patch RFdiffusion or SE3Transformer source.
