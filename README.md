# JAX ABC

JAX/Flax NNX implementation of ABC-DiT, with pretrained DINO vision and CLIP text conditioning.

## Torch parity changelog

### 2026-10-01

Reference: [amazon-far/abc at `6c467ceb`](https://github.com/amazon-far/abc/tree/6c467cebcecf16a4dce79e6fd87a7ca2281c3ef0), also checked locally at `~/abc`. This log tracks numerical and execution-semantic differences between the JAX and Torch implementations. Configuration defaults and feature coverage are outside its scope.

**Resolved**

- **GELU intermediate precision:** Torch's CUDA GELU internally promotes BF16/FP16 inputs to FP32 for arithmetic and casts the result back, independently of autocast. Our installed JAX GELU expresses its formula and constants in the input dtype; JIT fusion does not guarantee equivalent precision. Added shared [`GELU`](networks/activations.py) with explicit FP32 computation and cast-back, preserving exact/tanh variants. Forward and gradient tests passed against Torch for both variants in FP32/BF16/FP16. CLIP's FP32 QuickGELU path is unaffected.
- **Attention intermediate precision:** NNX attention materializes logits and softmax weights in BF16, unlike Torch's fused SDPA precision behavior. On identical first-block DINO Q/K/V inputs after RoPE, relative output error was 7.88% with NNX versus 0.017% with JAX cuDNN attention. Switched BF16 DINO to cuDNN; FP32 uses XLA. These are isolated-attention errors, not full-backbone errors.
- **Forward/backward kernel support differs:** cuDNN forward accepted DINO's 201 tokens, but the installed JAX cuDNN backward path rejected the odd sequence length. Pad to 202, supply true sequence lengths to mask padding, and trim the output. Verified forward/backward execution, nonzero finite DINO gradients, and two-GPU training/validation. Forward-only parity checks would miss this failure.

**Intentional differences**

- **Distributed masked loss:** JAX divides total squared error by the global count of valid action elements. Torch DDP averages locally normalized losses across ranks. We retain global normalization because it makes the objective independent of batch partitioning; the two differ when ranks have unequal valid-element counts.
- **Randomness and augmentation correlation:** equal seeds do not produce equal JAX/Torch random draws. Beyond different PRNGs, JAX shares DINO's random RoPE scaling across a global backbone call, whereas Torch samples per process. Camera batching can also change which images share an augmentation draw. Thus marginal distributions can match while cross-example correlations differ. Controlled numerical parity tests supply matched stochastic inputs.

**Open**

- **Dense/conv rounding and fusion:** identical BF16 inputs and weights still produce different outputs across frameworks. Diagnostic FP32 accumulation through bias addition reduced some dense-layer discrepancies, but did not eliminate them; those changes were not adopted. The earlier approximately 1% DINO feature error predates the attention/GELU fixes, and the approximately 0.69% diagnostic result included additional dense changes. A fresh full-backbone comparison of the current code remains to be recorded.
- **Zero gradients versus excluded parameters:** JAX produces zero gradient arrays for unused parameters included in differentiation; AdamW can still apply weight decay and allocate optimizer state. Torch optimizers skip parameters whose gradient is `None`. The concrete case here is unused `img_proj`, which Torch explicitly freezes but JAX still includes in the optimizer. It has no forward effect.

The reported numbers come from local diagnostic/smoke checks on specific inputs. Matched-weight numerical checks and short training runs do not establish identical optimization trajectories, convergence, or task success.
