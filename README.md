# JAX ABC

JAX/Flax NNX implementations of ABC-DiT with DINO/CLIP conditioning and ABC-VLA with Gemma 3 4B/SigLIP.
Both models share data preparation and training utilities. Simulation evaluation currently supports DiT.

- [Setup](#setup)
- [Training](#training): shared options, [ABC-DiT](#abc-dit), and [ABC-VLA](#abc-vla)
- [Simulation evaluation](#simulation-evaluation)
- [Changelog](#changelog)

## Setup

Use Python 3.11 on Linux with an NVIDIA GPU. Run commands from the repository root.
Install the package and clone the pinned [ABC reference](https://github.com/amazon-far/abc/tree/6c467cebcecf16a4dce79e6fd87a7ca2281c3ef0)
for its download and data-conversion utilities:

```bash
python -m pip install -e '.[real-data]' \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --extra-index-url https://download.pytorch.org/whl/cpu

git clone https://github.com/amazon-far/abc.git ../abc
git -C ../abc checkout 6c467cebcecf16a4dce79e6fd87a7ca2281c3ef0
export ABC_REFERENCE="$(cd ../abc && pwd)"
export PYTHONPATH="$ABC_REFERENCE${PYTHONPATH:+:$PYTHONPATH}"
```

### Shared assets

| Asset | Default or example path | Flag |
| --- | --- | --- |
| Policy normalization statistics | `norm_stats.json` beside each converted policy | Loaded automatically |
| Training dataset | `data/` | `--cache_root` |
| Training normalization statistics | `data/norm_stats.json` | Loaded from the dataset root for fresh training |
| Operator label map | `data/real_full/operator_label_map.json` | `--prompt.operator_label_map_path` |

Dataset paths are defaults, and the operator-map path is an example.

#### Data download and conversion

Download and extract the original bottles real/sim dataset, or a simulation task:

```bash
python "$ABC_REFERENCE/prepare.py" --full --cache data/bottles
mkdir -p data
curl -fL -o data/norm_stats.json https://abc-data.timehorizons.org/misc/norm_stats.json
python "$ABC_REFERENCE/prepare.py" --sim-data-list
python "$ABC_REFERENCE/prepare.py" --sim-data sim_put_the_plastic_bottles_in_the_bin --cache data
```

- Use `--cache data` with no dataset flags for the bottles preview.
- Pass multiple task names from `--sim-data-list` to download more simulation tasks.
- Prepared roots contain `train_real/` / `val_real/` or `train_sim/` / `val_sim/`, plus `norm_stats.json`.

For additional real tasks, accept access to [ABC-130k](https://huggingface.co/datasets/XDOF/ABC-130k),
run `hf auth login`, and make `ffmpeg` and `ffprobe` available on PATH:

```bash
python -m scripts.inventory_real_data --output cache/real_inventory.json
python -m scripts.prepare_real_subset \
    --inventory cache/real_inventory.json \
    --tasks put_the_plastic_bottles_in_the_bin throw_the_plastic_bottles_in_the_bin \
        load_the_plates_into_the_dish_rack turn_the_mug_right_side_up \
    --output data/real_full --scratch cache/real_subset_staging \
    --reference "$ABC_REFERENCE/scripts/export_mcap.py" \
    --norm-stats data/norm_stats.json
```

- Omit `--tasks` to prepare all tasks.
- Preparation resumes completed work and retries failures.
- Use `--prepare-only` to build manifests or `--reuse-from` to reuse a compatible converted pool.
- Keep generated manifests and conversion records, and preserve released splits.

Build the operator label map when using operator conditioning:

```bash
python "$ABC_REFERENCE/scripts/build_operator_label_map.py" \
    --roots data/real_full/train_real \
    --out data/real_full/operator_label_map.json
```

For simulation evaluation, install task assets into the reference checkout used by `PYTHONPATH`:

```bash
python "$ABC_REFERENCE/prepare.py" --sim-task put_plastic_bottles_in_bin
```

Full data mixture:

- The `full` preset combines `real_full/train_real` and `train_sim` under `data`, with all 24 released sim tasks.
- Sampling is uniform over usable training chunk starts, roughly 9:1 real-to-sim without task balancing.
- Validation uses each pool separately, with shared normalization from `data/norm_stats.json`.

### DiT

| Asset | Default or example path | Flag |
| --- | --- | --- |
| DINOv3 ViT-B/16 checkpoint | `checkpoints/dinov3_vitb16_nnx.pkl` | Training: `--dino_ckpt` |
| CLIP ViT-B/32 text checkpoint | `checkpoints/clip_vitb32_text_nnx.pkl` | Training: `--clip_ckpt`<br>Evaluation: `--clip_checkpoint` |
| CLIP BPE vocabulary | `cache/clip/bpe_simple_vocab_16e6.txt.gz` | Training: `--clip_bpe_path`<br>Evaluation: `--clip_bpe` |
| Released 200k pretrained policy | `checkpoints/pretrain_200k/model.pkl` | Training: `--restore_model_path`<br>Evaluation: `--checkpoint` |
| Released 75k bottles policy | `checkpoints/bottles_75k/model.pkl` | Training: `--restore_model_path`<br>Evaluation: `--checkpoint` |

- Encoder paths are defaults, and released-policy paths are examples.
- Released policies include their trained DINO backbone and require separate CLIP text weights and vocabulary.

Download [DINOv3 ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) after accepting
its access terms, then convert it:

```bash
hf auth login
hf download facebook/dinov3-vitb16-pretrain-lvd1689m model.safetensors --local-dir checkpoints/dino
JAX_PLATFORMS=cpu python -m scripts.convert_dino_checkpoint \
    --input checkpoints/dino/model.safetensors \
    --output checkpoints/dinov3_vitb16_nnx.pkl
```

Download the official [OpenAI CLIP weights](https://github.com/openai/CLIP/blob/main/clip/clip.py)
and vocabulary, then convert the text encoder:

```bash
mkdir -p checkpoints/clip cache/clip
curl -fL -o checkpoints/clip/ViT-B-32.pt \
    https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt
curl -fL -o cache/clip/bpe_simple_vocab_16e6.txt.gz \
    https://raw.githubusercontent.com/openai/CLIP/main/clip/bpe_simple_vocab_16e6.txt.gz
JAX_PLATFORMS=cpu python -m scripts.convert_clip_checkpoint \
    --input checkpoints/clip/ViT-B-32.pt \
    --output checkpoints/clip_vitb32_text_nnx.pkl
```

Download and convert the [released ABC policies](https://github.com/amazon-far/abc/blob/6c467cebcecf16a4dce79e6fd87a7ca2281c3ef0/prepare.py):

```bash
python "$ABC_REFERENCE/prepare.py" --pretrained --cache checkpoints/abc
python "$ABC_REFERENCE/prepare.py" --checkpoint --cache checkpoints/abc

JAX_PLATFORMS=cpu python -m scripts.convert_dit_checkpoint \
    --input checkpoints/abc/abc_dit_xl_200k_model.pt \
    --output checkpoints/pretrain_200k/model.pkl
cp checkpoints/abc/abc_dit_xl_200k_model.json checkpoints/pretrain_200k/model.json

JAX_PLATFORMS=cpu python -m scripts.convert_dit_checkpoint \
    --input checkpoints/abc/bottles_75k.pt \
    --output checkpoints/bottles_75k/model.pkl
```

- Each conversion writes `norm_stats.json` beside the policy, with separate directories for each policy's statistics.
- Keep the 200k checkpoint metadata as `model.json` for simulation prompt lookup.
- Pass `--config path.json` for other DINO-backed architectures. CLIP vision policies are unsupported.

### VLA

| Asset | Example path | Flag |
| --- | --- | --- |
| Converted Gemma 3 4B/SigLIP backbone | `checkpoints/gemma3_4b_pt_nnx.pkl` | `--gemma_ckpt` |
| ABC Gemma SentencePiece tokenizer | `checkpoints/gemma3_tokenizer.model` | `--tokenizer_path` |

- Supply `--gemma_ckpt` for fresh VLA training.
- `--tokenizer_path` overrides the reference tokenizer used by default.

Download the [Gemma 3 4B base weights](https://huggingface.co/google/gemma-3-4b-pt) with your Hugging Face access
and convert them with the ABC tokenizer:

```bash
hf download google/gemma-3-4b-pt --local-dir checkpoints/gemma3_4b_hf
cp "$ABC_REFERENCE"/abc_minimal/gemma/tokenizer/gemma3_cleaned_262144_v2.spiece.model checkpoints/gemma3_tokenizer.model
JAX_PLATFORMS=cpu python -m scripts.convert_gemma_checkpoint \
    checkpoints/gemma3_4b_hf checkpoints/gemma3_4b_pt_nnx.pkl \
    --tokenizer checkpoints/gemma3_tokenizer.model
```

- Use the ABC tokenizer to match the expected special tokens.
- Conversion resizes SigLIP position embeddings to 224×224.
- Add `--reference-output checkpoints/gemma3_4b_pt_reference.pt` for a PyTorch reference export.

## Training

### Shared options

| Option | Purpose |
| --- | --- |
| `--batch_size` | Global batch per optimizer update, divisible by `GPU count × microbatch size` |
| `--batch_size_per_device` | Microbatch per GPU |
| `JAX_COMPILATION_CACHE_DIR=cache/jax_compilation` | Reuse compilations across runs |

Both `main_dit.py` and `main_vla.py` weight loss and gradients by valid action counts across GPUs and microbatches.

#### Operator and subtask conditioning

The following DiT example enables operator and subtask labels with 20% conditioning probability.
The same prompt flags apply to `main_vla.py`:

```bash
python main_dit.py --cache_root=data/real_full --mixture_preset=real \
    --prompt.use_operator_id_as_prompt=True \
    --prompt.operator_label_map_path=data/real_full/operator_label_map.json \
    --prompt.operator_dropout_prob=0.8 \
    --prompt.use_subtask_as_prompt=True \
    --prompt.subtask_dropout_prob=0.8
```

- Conditioning is disabled by default.
- Dropout `0.8` applies available labels 20% of the time, compared with 80% for the reference default of `0.2`.
- Subtasks replace the task prompt by default. Use `--prompt.subtask_mode=append` to append them.
- Indexed operator labels are appended afterward. Use `--prompt.operator_prompting_mode=text_name` for name-based labels.
- Missing labels leave the task prompt unchanged.
- Validation applies available enabled labels without dropout.

#### Resuming and fine-tuning

Both entrypoints support full TrainState resumes and model-only fine-tuning. Use the matching model
entrypoint and architecture. The examples below use DiT.

Resume the optimizer, training step, and data-stream position with a full TrainState checkpoint:

```bash
python main_dit.py \
    --restore_path=exp/ABC-DiT/your-run --restore_epoch=5000 \
    --cache_root=data --mixture_preset=sim_task \
    --batch_size=1024 --batch_size_per_device=32
```

- Keep the original dataset and compatible model configuration.
- Restores reuse the W&B identity and experiment directory, append CSV logs, and wait for replay before logging to W&B.
- Keep `run_metadata.json` for the saved identity. Restart flags are saved in `resume_flags.json`.
- Use `--noresume_wandb` for a new run, including offline logging.
- Older runs without metadata require a unique project/group/display-name match. Set `WANDB_ENTITY` when needed.

Fine-tune a converted checkpoint or regular model export with a fresh optimizer at step 0:

```bash
python main_dit.py \
    --restore_model_path=checkpoints/pretrain_200k/model.pkl \
    --cache_root=cache/testing --mixture_preset=sim_task \
    --batch_size=256 --batch_size_per_device=32
```

- Match the agent architecture and keep the required `norm_stats.json` beside the model file.
- Model-only restore skips separate pretrained-backbone initialization and cannot be combined with full TrainState restore.
- For a rolling recovery checkpoint, pass `--restore_path=exp/.../latest --restore_epoch=0`.

### ABC-DiT

| Option | Purpose |
| --- | --- |
| `--agent.freeze_dino=True` | Freeze the pretrained vision encoder |
| `--agent.dit_remat_policy` | DiT recomputation, default `dots_with_no_batch_dims_saveable` |
| `--agent.dino_remat_policy` | DINO recomputation, default `nothing_saveable` |
| `--agent.log_dino_grad_norms=False` | Disable DINO gradient norms in W&B and `train.csv` |

Train on a prepared dataset:

```bash
python main_dit.py \
    --cache_root=data --mixture_preset=sim_task \
    --batch_size=1024 --batch_size_per_device=32
```

#### Reproduction recipes

Both recipes start a fresh policy with pretrained encoders and a per-device microbatch you can adjust to fit
GPU memory. See the [changelog](#changelog) for differences from the reference.

##### Bottles training

Train for 75k updates with batch 720 on the original bottles dataset (81.72% real / 18.28% sim).

```bash
python main_dit.py \
    --cache_root=data/bottles --mixture_preset=bottles \
    --run_group=Bottles75k --seed=123 \
    --train_steps=75000 --batch_size=720 --batch_size_per_device=180 \
    --agent.vision_backbone=dinov3 --agent.freeze_dino=False \
    --agent.dino_dtype=bf16 --agent.vision_lr_scale=1.0 \
    --agent.learning_rate=1e-4 --agent.lr_warmup_steps=1000 \
    --agent.adam_beta1=0.9 --agent.adam_beta2=0.95 --agent.adam_epsilon=1e-8 \
    --agent.weight_decay=0.01 '--agent.weight_decay_mask=(?!)' \
    --agent.max_grad_norm=10 --mask_state_ratio=0.1 \
    --agent.max_action_prefix=8 --agent.p_prefix_cond=1.0 --agent.prefix_noise_scale=0.05 \
    --prompt.use_operator_id_as_prompt=False --prompt.use_subtask_as_prompt=False \
    --num_workers=16 --log_interval=20 --validation_interval=2500 --val_batches=4 \
    --latest_checkpoint_interval=200 --checkpoint_interval=5000 --save_interval=75000
```

##### Full-scale pretraining

```bash
python main_dit.py \
    --cache_root=data --mixture_preset=full \
    --run_group=ABC130kFullPretrain200k --seed=0 \
    --train_steps=200000 --batch_size=4608 --batch_size_per_device=128 \
    --agent.vision_backbone=dinov3 --agent.freeze_dino=False \
    --agent.dino_dtype=bf16 --agent.vision_lr_scale=0.1 \
    --agent.learning_rate=1e-4 --agent.lr_warmup_steps=1000 \
    --agent.adam_beta1=0.9 --agent.adam_beta2=0.95 --agent.adam_epsilon=1e-8 \
    --agent.weight_decay=0.01 '--agent.weight_decay_mask=(?!)' \
    --agent.max_grad_norm=10 --mask_state_ratio=0.1 \
    --agent.max_action_prefix=8 --agent.p_prefix_cond=1.0 --agent.prefix_noise_scale=0.0 \
    --prompt.use_operator_id_as_prompt=True \
    --prompt.operator_label_map_path=data/real_full/operator_label_map.json \
    --prompt.operator_prompting_mode=text_indexed --prompt.operator_dropout_prob=0.8 \
    --prompt.use_subtask_as_prompt=True --prompt.subtask_mode=replace \
    --prompt.subtask_dropout_prob=0.8 \
    --num_workers=16 --log_interval=20 --validation_interval=2500 --val_batches=4 \
    --latest_checkpoint_interval=200 --checkpoint_interval=0 --save_interval=5000
```

- Batch 4608 follows paper Section 3.1 (Appendix B.3 reports 9216).
- Vision LR scale, warmup, clipping, and conditioning probabilities follow the paper.
- Adam settings, prefix noise, and prompt formatting follow the reference code.
- This recipe uses expanded public data, while the released checkpoint used a five-task, 2.70% sim mixture.

### ABC-VLA

| Setting | Default | Flag |
| --- | --- | --- |
| Global batch | 4608 | `--batch_size` |
| Microbatch per GPU | 16 | `--batch_size_per_device` |
| Loader workers | 36 | `--num_workers` |
| Backbone parameter dtype | FP32 | `--agent.backbone.dtype` |
| Backbone matrix compute | BF16 | `--agent.backbone.autocast_dtype` |
| Gemma recomputation | `dots_with_no_batch_dims_saveable` | `--agent.backbone.gemma_remat_policy` |
| SigLIP recomputation | `nothing_saveable` | `--agent.backbone.siglip_remat_policy` |
| Action-head recomputation | `dots_with_no_batch_dims_saveable` | `--agent.dit.remat_policy` |

Train Gemma/SigLIP with a new observation pool and action head:

```bash
python main_vla.py --cache_root=data --mixture_preset=full \
    --gemma_ckpt=checkpoints/gemma3_4b_pt_nnx.pkl \
    --tokenizer_path=checkpoints/gemma3_tokenizer.model
```

- Fresh training loads the backbone from `--gemma_ckpt` and keeps the token embedding frozen by default.
- BF16 matrix compute covers Gemma, SigLIP, and the state projection. Parameters and optimizer state remain FP32
  with the default configuration; embeddings, normalization, observation pooling, and the action head retain
  their existing compute dtypes. Set `--agent.backbone.autocast_dtype=float32` for FP32 compute.
- Adjust the microbatch to fit GPU memory while preserving global batch divisibility.
- Recomputation flags accept JAX checkpoint-policy names. Set `None` in a config file to disable recomputation.
- Use the shared [prompt options](#operator-and-subtask-conditioning) and [restore flags](#resuming-and-fine-tuning).

#### Smoke test

Run a short training and validation check on the prepared full data mixture, adjusting batch sizes for your device count:

```bash
python main_vla.py --test --cache_root=data --mixture_preset=full \
    --gemma_ckpt=checkpoints/gemma3_4b_pt_nnx.pkl \
    --tokenizer_path=checkpoints/gemma3_tokenizer.model \
    --batch_size=16 --batch_size_per_device=4 --num_workers=0 \
    --train_steps=4 --log_interval=1 --validation_interval=4 --val_batches=1
```

## Simulation evaluation

Run a 30-action smoke test with a model export or full TrainState checkpoint and an unused output directory:

```bash
MUJOCO_GL=egl \
  python eval_sim.py \
    --checkpoint checkpoints/pretrain_200k/model.pkl \
    --task put_plastic_bottles_in_bin \
    --num_eval_episodes 1 --max_steps 30 --save_video \
    --output_dir outputs/sim_smoke
```

- Compare checkpoints with at least 50 episodes, fixed seeds and protocol, and no `--max_steps` override for task budgets.
- `summary.json` records success, reward, progress, episode lengths, rollout settings, and the local repository revision.
- `--save_video` records videos at a default cadence of 15 actions per frame.

Key options:

- `--prompt`: overrides checkpoint `sim_prompt_map`, then the simulator default. Pass it for local training
  checkpoints, which do not save a prompt map.
- `--max_steps N` / `--timeout_seconds S`: mutually exclusive overrides for the task horizon.
  Defaults are 120 seconds for bottles, 180 for dish rack, and 3,540 actions for mugs and unlisted tasks.
- `--nortc`: synchronous evaluation. Default RTC uses a four-action committed prefix, 15-action predictions,
  and 10 flow steps. `--nortc --prefix_length 5` enables historical executed-action prefix conditioning.
- `--camera_backend mujoco`: use MuJoCo rendering instead of the default MJWarp renderer.
- `--clip_checkpoint` / `--clip_bpe`: override the CLIP assets.

### Parallel evaluation

Use `--parallel_worlds N` for MJWarp physics and batched inference:

- Episode count must be divisible by N.
- Rendering must use MJWarp.
- Pin object counts, variants, and scales so worlds share compatible geometry.

```bash
MUJOCO_GL=egl \
  python eval_sim.py \
    --checkpoint /path/to/checkpoint.pkl \
    --task put_plastic_bottles_in_bin \
    --prompt "sim put the plastic bottles in the bin" \
    --num_eval_episodes 4 --parallel_worlds 2 --max_steps 30 --save_video \
    --randomization '{"bottle_count": 6, "randomize_variants": false, "randomize_scales": false}' \
    --output_dir outputs/sim_parallel_smoke
```

- Sequential evaluation uses CPU MuJoCo physics and resets the robot home each trial.
- Parallel evaluation uses upstream batch resets and may retry unplaceable seeds.
- Summaries record the backend and scene seeds.
- Compare checkpoints within the same mode because MJWarp differs from CPU physics and is not strictly seed-reproducible.
- Task support and geometry constraints follow ABC's batched evaluator.

### Library API

- Use [DiTInferencePolicy and DiTActor](eval/abc_policy.py) with [make_env](eval/environments.py) and
  [evaluate / aggregate](eval/evaluation.py).
- The shared rollout loop supports batched observations, per-world JAX sampling keys, optional carry or RTC action prefixes,
  and [video recording](eval/video.py).
- See module docstrings for interfaces and [task_configs.py](eval/task_configs.py) for timeout sources.

## Changelog

Reference: [amazon-far/abc at `6c467ceb`](https://github.com/amazon-far/abc/tree/6c467cebcecf16a4dce79e6fd87a7ca2281c3ef0).

### Training differences

#### DiT

- **Optional DINO freezing (2026-10-06):** `--agent.freeze_dino=True` excludes
  pretrained DINO parameters from differentiation and optimizer state/updates.
  Attention pooling and the rest of the policy remain trainable. Freezing is disabled by default.
- **Global masked loss (2026-10-01):** normalize by valid action counts across
  all GPUs and accumulation microbatches. Torch DDP averages locally normalized
  losses, so results differ when ranks have unequal valid counts.
- **Randomness (2026-10-01):** use device-folded JAX RNG keys. Equal seeds do not
  reproduce Torch draws, and camera batching can change which images share a
  RoPE augmentation draw. Controlled parity checks use matched stochastic inputs.
- **Unused parameters (2026-10-01):** remove the frozen, unused `img_proj` layer
  and ignore its weights during conversion. This avoids optimizer state or
  weight decay for unused parameters with zero JAX gradients. DINO stays trainable
  by default.
- **Pretrained/scratch learning rates (2026-10-06):** apply `vision_lr_scale`
  only to pretrained DINO components. Attention pooling and the rest of the policy
  use the full `learning_rate`.
- **Weight-decay exclusions (2026-10-06):** the reference applies one AdamW
  weight-decay setting without parameter-type exclusions. Here, an Optax mask
  uses the configurable `weight_decay_mask` regex, which defaults to
  `.*/(bias|scale|gamma)`, excluding biases, NNX normalization scales,
  and LayerScale gamma. Other trainable parameters,
  including kernels, CLS/storage/mask tokens, pooling queries, and camera embeddings,
  receive decay. An empty regex restores decay on all trainable parameters. This replaces the earlier
  `decay_kernel_only` option and changes the default optimization recipe for
  DINO.

### Evaluation differences

- **Evaluation noise streams (2026-10-06):** sequential and parallel trials use
  separate streams keyed by policy seed and world index. Unlike the reference
  sequential loop, early completion cannot change later trials' policy noise.
- **Task timeouts (2026-10-06):** use the paper's 120-second bottles and
  180-second dish-rack budgets by default. Mugs and unlisted tasks retain the
  reference's default budget of 3,540 control actions. Explicit step or seconds overrides take
  precedence, and seconds budgets can truncate the final action chunk.
- **Simulation resets (2026-10-06):** reset the robot to its home pose for each
  trial, removing upstream evaluation's carried-pose dependency between trials.

### Shared numerical differences

#### DiT

These precision fixes and backend differences affect model computations in both training and inference.

- **GELU:** compute intermediates in at least FP32 before casting back, matching
  Torch CUDA's precision policy. JAX's exact GELU uses `erfc` while Torch uses
  `1 + erf`, with remaining differences in approximation and tanh saturation.
- **Attention:** use cuDNN for BF16 DINO attention and XLA for FP32. Pad the
  201-token sequence to 202 with true-length masking for cuDNN backward support,
  then trim the output.
- **FP32 matmuls:** the training runner selects JAX `highest` precision.
  Standalone comparisons must also select it and disable Torch TF32 for both
  matmuls and convolutions. This does not change explicitly BF16 layers.
- **BF16 rounding:** bias placement, fusion, and reduction order can differ
  between JAX and Torch and compound through DINO. Native JAX formulas are
  retained, and experimental Torch-specific rounding emulation was reverted.

#### VLA

- **Backbone precision:** BF16 matrix compute is enabled by default in Gemma, SigLIP, and the state projection,
  following the scope of ABC's default PyTorch backbone autocast. Native JAX GELU and attention implementations
  are retained; exact numerical and training parity with the PyTorch reference remain unresolved.
- **Numerical targets:** PyTorch and the official Gemma Linen implementation use different precision policies.
  Full decoder and training-gradient comparisons against Linen remain outstanding.
