# SE3Transformer source for RFdiffusion benchmarking

Use the standalone `caseysm/se3-transformer` repository as the canonical
SE3Transformer source for Blackwell RFdiffusion benchmarking:

- Standalone URL: `https://github.com/caseysm/se3-transformer`
- Local path in this repo: `third_party/se3-transformer`
- Branch: `main`

This standalone repo was extracted from NVIDIA's official DeepLearningExamples
implementation and modernized for Python 3.14+, Torch 2.12/CUDA 13, and
`e3nn>=0.6.0`.

Provenance references:

- Upstream URL: `https://github.com/NVIDIA/DeepLearningExamples/tree/master/DGLPyTorch/DrugDiscovery/SE3Transformer`
- Local NVIDIA subtree path: `third_party/nvidia-deeplearningexamples/DGLPyTorch/DrugDiscovery/SE3Transformer`
- Original paper implementation: `https://github.com/FabianFuchsML/se3-transformer-public`

RFdiffusion also includes a historical vendored copy at `env/SE3Transformer`.
For Blackwell benchmarking, install from `third_party/se3-transformer`; compare
against NVIDIA's subtree or the historical vendored copy only when compatibility
differences matter.
