# JAX ABC

JAX/Flax NNX implementation of ABC-DiT, with pretrained DINO vision and CLIP text conditioning.

## Torch parity changelog

### 2026-10-01

Reference: [amazon-far/abc at `6c467ceb`](https://github.com/amazon-far/abc/tree/6c467cebcecf16a4dce79e6fd87a7ca2281c3ef0), also checked locally at `~/abc`. This log tracks numerical and execution-semantic differences between the JAX and Torch implementations. Configuration defaults and feature coverage are outside its scope.

**Resolved**

- **GELU intermediate precision:** the shared [`GELU`](networks/activations.py) computes in at least FP32 and casts back to the input dtype, matching Torch CUDA's intermediate-precision policy. Exact and tanh variants retain their respective mathematical definitions. The implementation uses JAX's native formulas; the remaining backend approximation differences are documented below. CLIP's FP32 QuickGELU path is unaffected.
- **Attention intermediate precision:** NNX attention materializes logits and softmax weights in BF16, unlike Torch's fused SDPA precision behavior. On identical first-block DINO Q/K/V inputs after RoPE, relative output error was 7.88% with NNX versus 0.017% with JAX cuDNN attention. Switched BF16 DINO to cuDNN; FP32 uses XLA. These are isolated-attention errors, not full-backbone errors.
- **Forward/backward kernel support differs:** cuDNN forward accepted DINO's 201 tokens, but the installed JAX cuDNN backward path rejected the odd sequence length. Pad to 202, supply true sequence lengths to mask padding, and trim the output. Verified forward/backward execution, nonzero finite DINO gradients, and two-GPU training/validation. Forward-only parity checks would miss this failure.
- **FP32 tensor dtype does not specify matmul precision:** on `288abcb`, the reduced-model policy comparison under default JAX GPU matmul precision produced 0.0691% relative vision-token error and failed the previous tolerance. Setting `JAX_DEFAULT_MATMUL_PRECISION=highest` restored approximately `1e-6` relative gradient agreement and at most `2.38e-7` absolute flow-loss error with the same weights and stochastic inputs. `main_dit.py` now sets `jax_default_matmul_precision="highest"` before initialization/JIT compilation. This requests full FP32 precision for FP32 dot products/convolutions, including their backward computations; explicitly BF16 DINO layers and cuDNN attention retain their dtypes. GELU, softmax, normalization, and elementwise optimizer arithmetic are not controlled by this setting. Standalone scripts that bypass the runner must select the same precision themselves.

- **Zero gradients versus excluded parameters:** JAX produces zero gradient arrays for unused parameters included in differentiation; AdamW can still apply weight decay and allocate optimizer state. Torch optimizers skip parameters whose gradient is `None`. The runner now passes `DiTPolicy.configure_filters()` to the train state, excluding unused `img_proj` from differentiation and optimizer state to match Torch's explicit freeze. DINO remains trainable; `img_proj` remains in model checkpoints. Full training checkpoints created with the old filter require optimizer-state migration before resuming; model weights remain compatible.

**Intentional differences**

- **Distributed masked loss:** JAX divides total squared error by the global count of valid action elements. Torch DDP averages locally normalized losses across ranks. We retain global normalization because it makes the objective independent of batch partitioning; the two differ when ranks have unequal valid-element counts.
- **Randomness and augmentation correlation:** equal seeds do not produce equal JAX/Torch random draws. Beyond different PRNGs, JAX shares DINO's random RoPE scaling across a global backbone call, whereas Torch samples per process. Camera batching can also change which images share an augmentation draw. Thus marginal distributions can match while cross-example correlations differ. Controlled numerical parity tests supply matched stochastic inputs.

**Open**

- **Residual BF16 kernel differences:** the retained implementation measured 1.6755% relative DINO feature error on six normalized camera images and 4.8756% relative backbone-gradient error for a fixed feature-space MSE on two images. These are not policy-loss gradients. Experimental CUDA-style GELU and explicit dense/conv/LayerScale rounding boundaries reduced these errors to 0.9731% and 1.7756%, respectively, but were reverted: the project retains semantic agreement with pretrained DINO rather than reproducing every Torch floating-point operation. Torch dense layers add bias before rounding the accumulator to BF16; patch convolution rounds before bias addition. XLA fusion and reduction orders can differ. Diagnostic substitution runs started bit-identical with Torch kernels, then restored one JAX operation family: normalization alone yielded 0.8853% final feature error, dense layers 0.8766%, convolution 0.9153%, and attention 0.9357%. These are separate interventions, not additive error contributions. Small differences can cross subsequent BF16 rounding thresholds and compound through the backbone. A custom attention prototype also was not adopted. `highest` alone cannot impose Torch's BF16 kernel behavior.
- **Exact-GELU approximation differences:** JAX uses an `erfc` formula, while Torch CUDA uses `1 + erf`; their error-function approximations also differ. A diagnostic implementation of CUDA 12's approximation matched all 33,600 BF16 inputs in `(-20, 20)` on the tested GPU, but was reverted along with its custom derivative and optimization barriers. The retained helper still computes in FP32 before casting back.
- **Torch FP32 convolution may still use TF32:** Torch defaults to allowing TF32 in cuDNN convolutions even when its matmuls disallow TF32. In the experimental implementation on this hardware, leaving that enabled produced 0.1385% FP32 backbone error in one check; explicitly disabling it restored 0.000256% error (max absolute `2.86e-5`). The parity script disables both Torch TF32 settings and selects JAX `highest` for a strict FP32 comparison. This does not change ABC's defaults or force BF16 layers into FP32.
- **Tanh-GELU saturation tails:** the unchanged approximate GELU used outside DINO still has small CUDA backend differences: on an FP32 grid over `[-10, 10]`, JAX and Torch gradients differed by up to `3.78e-6` absolute near saturation. FP32 intermediate computation does not eliminate this separate tanh approximation difference.

The reported numbers come from local diagnostic/smoke checks on specific inputs. Matched-weight numerical checks and short training runs do not establish identical optimization trajectories, convergence, or task success.

Reassessment at `288abcb` also reconfirmed exact converted DINO weights, approximately `1e-6` relative FP32 DINO error on synthetic inputs and `3.55e-6` on the real images (highest JAX matmul precision). CLIP's token IDs remained identical and normalized embeddings differed by at most `1.97e-7`; its FP32 CPU path is unaffected by the BF16 changes. Encoder checks used eval mode; matched-weight policy checks used a reduced architecture and controlled stochastic inputs.

Upstream cross-check: loaded the same pretrained tensors into Meta's [DINOv3 ViT-B/16 at `6876159a`](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751) and ABC's Torch replica. CLS/patch outputs matched exactly on six real camera images in eval mode, both FP32 and BF16 autocast. The public upstream training/distillation configs use BF16 FSDP computation with FP32 gradient reduction, and the training entrypoint permits TF32 matmuls; full FP32 arithmetic is not a universal upstream requirement. The ViT-B/16 hub definition uses FP32 RoPE, exact GELU, and LayerNorm epsilon `1e-5` (the name `layernormbf16` selects epsilon, not a forced dtype). These public settings do not establish every setting used to produce the released checkpoint. One training-only upstream/ABC difference is RoPE rescaling: upstream regenerates it per block, while ABC and our implementation reuse it across blocks; the eval comparison does not exercise that augmentation.

Report numerical differences on an idle CUDA GPU (the scripts do not require bit-identical outputs):

```bash
CUDA_VISIBLE_DEVICES=3 XLA_PYTHON_CLIENT_PREALLOCATE=false python -m scripts.check_dino_precision
CUDA_VISIBLE_DEVICES=3 XLA_PYTHON_CLIENT_PREALLOCATE=false python -m scripts.check_dino_parity \
  --images cache/smoke/parity_288abcb/real_images.npy --gradients
```

The second command needs the downloaded HF/NNX DINO checkpoints and a normalized NHWC float32 image array; checkpoint paths are configurable with `--torch-ckpt` and `--jax-ckpt`. It verifies every converted tensor and reports feature and optional gradient errors. The six-image array above is a local diagnostic artifact, not a tracked dataset. Historical experimental results and reported backbone errors apply to the tested CUDA/JAX/Torch stack; kernel selection can change with hardware, shapes, and library versions.

Before reversion, validation of the experimental changes also passed the matched-weight reduced-policy forward/gradient checks, CLIP conversion/tokenization/embedding checks, and full-model training plus validation on two GPUs. At global batch size 2, the experimental local benchmark measured about 441 ms per training step versus 427 ms previously (about 3% slower), with validation approximately 182 ms in both; compilation and data/CLIP work are excluded.

## Gradient accumulation

`--batch_size` is the global batch per optimizer update. Set `--per_device_batch_size`
for the number of examples processed by each GPU in one microbatch; omitting it
preserves one microbatch per update. The runner requires exact divisibility:

```text
accumulation_steps = batch_size / (number_of_GPUs * per_device_batch_size)
```

For example, `--batch_size=1024 --per_device_batch_size=32` on four GPUs performs
8 forward/backward microbatches per optimizer update. The loader supplies those
microbatches individually; the runner stacks their inputs on a leading accumulation
axis and shards the next axis across GPUs. Validation uses the microbatch size.

`GradAccTrainState` consumes an optional scalar, nonnegative `info["grad_weight"]`
(default `1.0`). It accumulates weighted gradients in at least FP32, divides by
the total weight, and calls the agent's configured optimizer once. DiT supplies
the number of valid action coordinates, preserving the global masked-MSE objective
when prefix lengths differ. The weight is auxiliary metadata, not differentiated.
The reported loss uses the same weights; other loss metrics are averaged across
microbatches. The reserved `grad_weight` field is consumed rather than logged.

Parameters stay fixed during accumulation, while RNG and other mutable state
advance per microbatch. Gradient clipping, AdamW, LR scheduling, and the training
step counter advance once per optimizer update. Checkpoints contain completed
updates, and the runner converts that count into the loader's microbatch offset
when resuming. Accumulation keeps only one microbatch's activation graph live, but
stores the full update's input arrays and an accumulated gradient; remeasure the
per-device memory limit when enabling it.

Run the small deterministic equivalence checks with:

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 \
  python -m scripts.check_grad_acc
```
