# SE3Transformer source for RFdiffusion benchmarking

Use NVIDIA's official DeepLearningExamples implementation as the canonical SE3Transformer source:

- Upstream URL: `https://github.com/NVIDIA/DeepLearningExamples/tree/master/DGLPyTorch/DrugDiscovery/SE3Transformer`
- Local path in this repo: `third_party/nvidia-deeplearningexamples/DGLPyTorch/DrugDiscovery/SE3Transformer`

RFdiffusion also includes a historical vendored copy at `env/SE3Transformer`. For Blackwell benchmarking, prefer the NVIDIA source path above when patching or installing SE3Transformer, then compare against the vendored copy only when compatibility differences matter.
