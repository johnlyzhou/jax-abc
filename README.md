# JAX ABC

JAX/Flax NNX implementation of ABC-DiT, with pretrained DINO vision and CLIP text conditioning.

## Resuming training and logging

A full TrainState restore with `--restore_path` and `--restore_epoch` resumes its
W&B identity by default (`--resume_wandb=True`). The run's entity, project, ID,
group, and display name are saved atomically in `run_metadata.json` beside
`flags.json`. Metadata is found above nested checkpoint directories such as
`latest/`. Restarts reuse that experiment directory, append its CSV files, and
keep W&B SDK files under its `wandb/` directory. Original flags are preserved;
the latest restart's flags are recorded in `resume_flags.json`.

The W&B initialization uses `id=<saved ID>, resume="must"`, which fails if the
run cannot be resumed rather than silently creating a new dashboard. Older runs
without metadata are recovered by a unique project/group/display-name match,
then the identity is cached locally. Set `WANDB_ENTITY` when recovering a legacy
run whose team differs from the account's default entity. The currently active
sim and naboo real runs have already had their exact identities recorded, and
their launch scripts point to their current rolling checkpoints.

A checkpoint may trail uploaded history. Replayed updates still train, but W&B
logging waits until the optimizer step reaches the server's next accepted step;
CSV logging skips already recorded steps. Previously uploaded history is not
rewritten. Accumulated training time continues from the CSV log. W&B's
[rewind feature](https://docs.wandb.ai/models/runs/rewind) is in private preview,
so it is not used automatically.

Use `--noresume_wandb` to deliberately restore training state into a new W&B run
and experiment directory. Model-only fine-tuning with `--restore_model_path`
always starts a new run. Strict W&B resume requires online mode; use
`--noresume_wandb` when restarting into offline logging. Existing W&B fragments
are separate historical runs; this change keeps future restarts on the current
run's ID.

## Torch parity changelog

### 2026-10-01

Reference: [amazon-far/abc at `6c467ceb`](https://github.com/amazon-far/abc/tree/6c467cebcecf16a4dce79e6fd87a7ca2281c3ef0), also checked locally at `~/abc`. This log tracks numerical and execution-semantic differences between the JAX and Torch implementations. Configuration defaults and feature coverage are outside its scope.

**Resolved**

- **GELU intermediate precision:** the shared [`GELU`](networks/activations.py) computes in at least FP32 and casts back to the input dtype, matching Torch CUDA's intermediate-precision policy. Exact and tanh variants retain their respective mathematical definitions. The implementation uses JAX's native formulas; the remaining backend approximation differences are documented below. CLIP's FP32 QuickGELU path is unaffected.
- **Attention intermediate precision:** NNX attention materializes logits and softmax weights in BF16, unlike Torch's fused SDPA precision behavior. On identical first-block DINO Q/K/V inputs after RoPE, relative output error was 7.88% with NNX versus 0.017% with JAX cuDNN attention. Switched BF16 DINO to cuDNN; FP32 uses XLA. These are isolated-attention errors, not full-backbone errors.
- **Forward/backward kernel support differs:** cuDNN forward accepted DINO's 201 tokens, but the installed JAX cuDNN backward path rejected the odd sequence length. Pad to 202, supply true sequence lengths to mask padding, and trim the output. Verified forward/backward execution, nonzero finite DINO gradients, and two-GPU training/validation. Forward-only parity checks would miss this failure.
- **FP32 tensor dtype does not specify matmul precision:** on `288abcb`, the reduced-model policy comparison under default JAX GPU matmul precision produced 0.0691% relative vision-token error and failed the previous tolerance. Setting `JAX_DEFAULT_MATMUL_PRECISION=highest` restored approximately `1e-6` relative gradient agreement and at most `2.38e-7` absolute flow-loss error with the same weights and stochastic inputs. `main_dit.py` now sets `jax_default_matmul_precision="highest"` before initialization/JIT compilation. This requests full FP32 precision for FP32 dot products/convolutions, including their backward computations; explicitly BF16 DINO layers and cuDNN attention retain their dtypes. GELU, softmax, normalization, and elementwise optimizer arithmetic are not controlled by this setting. Standalone scripts that bypass the runner must select the same precision themselves.

- **Zero gradients versus excluded parameters:** JAX produces zero gradient arrays for unused parameters included in differentiation; AdamW can still apply weight decay and allocate optimizer state. Torch optimizers skip parameters whose gradient is `None`. ABC retains a frozen, unused `img_proj` for checkpoint compatibility; we removed that layer entirely. The Torch-to-Flax policy converter ignores its weights. DINO remains trainable.

**Intentional differences**

- **Distributed masked loss:** JAX divides total squared error by the global count of valid action elements. Torch DDP averages locally normalized losses across ranks. We retain global normalization because it makes the objective independent of batch partitioning; the two differ when ranks have unequal valid-element counts.
- **Randomness and augmentation correlation:** equal seeds do not produce equal JAX/Torch random draws. Training folds RNG keys with each device's index, so DINO's random RoPE scaling is shared within a device's backbone call, analogous to Torch's per-process draws. Camera batching can still change which images share an augmentation draw. Controlled numerical parity tests supply matched stochastic inputs.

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

`--batch_size` is the global batch per optimizer update. Set `--batch_size_per_device`
for the number of examples processed by each GPU in one microbatch (default 64).
The runner requires exact divisibility:

```text
accumulation_steps = batch_size / (number_of_GPUs * batch_size_per_device)
```

For example, `--batch_size=1024 --batch_size_per_device=32` on four GPUs performs
8 forward/backward microbatches per optimizer update. The loader supplies those
microbatches individually; the runner transfers each microbatch to the GPUs and
stacks them on device on a leading accumulation axis. This avoids copying the full
global batch on the host. The next axis is sharded across GPUs. Validation uses the microbatch size.

`GradAccTrainState` consumes an optional scalar, nonnegative `info["grad_weight"]`
(default `1.0`). It accumulates weighted gradients in at least FP32, divides by
the total weight, and calls the agent's configured optimizer once. DiT supplies
the number of valid action timesteps, preserving the global masked-MSE objective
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

The runner uses `shard_map` to accumulate device-local gradients and synchronizes
the gradient sums and valid counts after the accumulation loop. It then normalizes
globally before clipping and AdamW. `check_rep=False` keeps differentiation local;
the train state performs the required reductions explicitly. RNG keys are folded
with the device index, while saved base keys and advancing counters allow checkpoint
continuation. Other mutable state must remain replicated or synchronize itself.

DiT and DINO blocks default to `nothing_saveable`, recomputing intermediate activations
during backpropagation to reduce memory use. Their policies are configured separately
through `--agent.dit_remat_policy` and `--agent.dino_remat_policy`.
The frozen CPU CLIP text encoder has no backward pass and does not need rematerialization.
Set `JAX_COMPILATION_CACHE_DIR` to a persistent directory when benchmarking or restarting runs.

Run the small deterministic equivalence checks with:

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=2 \
  python -m scripts.check_grad_acc
```

On two available GPUs, `python -m scripts.check_grad_acc_dino` additionally compares
BF16 DINO/cuDNN/remat gradients against explicitly accumulated per-device gradients.

### Throughput measurements

On four RTX PRO 6000 Blackwell GPUs connected over PCIe (2026-10-02), with global
batch 4096, FP32 DiT at `highest` matmul precision, and BF16 DINO:

| Configuration | Batch/GPU | GPU seconds/update |
| --- | ---: | ---: |
| Original accumulation, no remat | 32 | 26.14 |
| DiT `nothing_saveable` | 64 | 18.93 |
| Add delayed gradient synchronization | 64 | 14.00 |
| Add DINO `nothing_saveable` | 64 | 11.83 |
| Delayed sync, DiT `dots_with_no_batch_dims_saveable`, DINO `nothing_saveable` | 128 | 9.93 |

These are medians of three timed updates after warmup, with inputs already on the
GPUs; loading, validation, and checkpoint writes are excluded. Both backbones with
`nothing_saveable` also fit 1024/GPU, taking 11.41 seconds/update. Larger batches were
not automatically faster. The selective DiT policy above is a measured run override;
`nothing_saveable` remains the default. The save-everything policy at 128/GPU hit an
XLA buffer-assignment assertion and was excluded.

Eight loader workers sustained approximately 786 examples/second with loader batch
4096, versus approximately 412 examples/second consumed by the fastest GPU configuration.
Pinned memory and the native prefetch factor of two were retained.

A full sim smoke run with the 128/GPU selective-DiT configuration, device-side input
stacking, and eight workers measured 10.4 seconds/update after startup, including
loading and CLIP. Training, validation, and full TrainState/model checkpoint writes
passed. This is approximately six days of training updates for 50k steps, before
periodic validation/checkpoint overhead.

## Importing a pretrained ABC DiT policy

The [published ABC DiT-XL parent](https://github.com/amazon-far/abc#abc-dit-finetuning) is
`abc_dit_xl_200k_model.pt` (200k steps, approximately 8.1 GB). The local download is
`checkpoints/abc/abc_dit_xl_200k_model.pt`, with its published metadata beside it.
Its SHA-256 was verified against that metadata:
`79754ece8d333789a930d1a964ee0d4548f5975e2ba175ddce41d018c9f51ba7`.

```bash
JAX_PLATFORMS=cpu python -m scripts.convert_dit_checkpoint \
    --input checkpoints/abc/abc_dit_xl_200k_model.pt \
    --output checkpoints/abc_dit_xl_200k_nnx.pkl
```

The converter transposes linear/convolution weights, splits packed cross-attention
QKV projections, and stacks the DINO and DiT blocks. It validates tensor coverage,
shapes, finiteness, and image normalization. Only unused `img_proj` weights are
ignored; the trained DINO backbone is imported from the policy checkpoint.
The separate frozen CLIP text encoder continues to use its existing checkpoint.
For other DINO-backed architectures, `--config path.json` supplies config overrides;
attention head counts and camera order default to the released architecture because
weights alone do not fully specify them. CLIP vision policies are not supported.

The output contains `state` (parameters and constants), `model_config`,
`sim_prompt_map`, source training configuration, license, and `source_step`.
Normalization statistics are extracted to `norm_stats.json` beside the output,
matching the regular JAX checkpoint directory layout. The converter refuses to
overwrite different statistics already in that directory. Load the weights into
a fresh policy; its JAX RNG streams remain freshly initialized:

```python
import pickle
from ml_collections import ConfigDict
from agents.dit import DiTPolicy
from utils.train_state import restore_model_state

with open("checkpoints/abc_dit_xl_200k_nnx.pkl", "rb") as f:
    checkpoint = pickle.load(f)
agent = DiTPolicy(0, ConfigDict(checkpoint["model_config"]))
restore_model_state(agent, checkpoint["state"])
```

Fine-tune from this converted file or a regular `save_model` output with:

```bash
python main_dit.py \
    --restore_model_path=checkpoints/abc_dit_xl_200k_nnx.pkl \
    --cache_root=cache/testing --mixture_preset=sim_task \
    --batch_size=256 --batch_size_per_device=32
```

`--restore_model_path` takes a checkpoint file and loads it before initializing a
fresh optimizer at step 0. It skips the separate DINO initialization checkpoint.
Normalization is loaded from the required `norm_stats.json` beside the model
file. Match the agent architecture
to the checkpoint; optimizer and flow settings remain configurable for fine-tuning.
For inference on released tasks, use the checkpoint's `sim_prompt_map` prompts.

`--restore_path` plus `--restore_epoch` continues to resume a full TrainState,
including optimizer state and step count. The two restore modes are mutually
exclusive. A model-parameter checkpoint does not resume a previous optimizer or
data-stream position.

Validation on this download: all 699 active Torch tensors round-tripped exactly.
With FP32 DINO and highest JAX matmul precision, the full policy's velocity had
`1.20e-6` relative error against Torch on six real camera images; the tested flow
loss matched exactly, and prefix-conditioned velocity had `6.62e-7` relative error.
The BF16 numerical differences described above still apply to default BF16 inference.
