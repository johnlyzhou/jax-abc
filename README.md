# JAX ABC

JAX/Flax NNX implementation of ABC-DiT, with pretrained DINO vision and CLIP text conditioning.

## Training

Provide the converted DINO and CLIP checkpoints and CLIP BPE vocabulary through
`--dino_ckpt`, `--clip_ckpt`, and `--clip_bpe_path`. Their defaults are
`checkpoints/dinov3_vitb16_nnx.pkl`, `checkpoints/clip_vitb32_text_nnx.pkl`, and
`cache/clip/bpe_simple_vocab_16e6.txt.gz`.

Train on a prepared native ABC dataset:

```bash
python main_dit.py \
    --cache_root=data --mixture_preset=sim_task \
    --batch_size=1024 --batch_size_per_device=32
```

`--batch_size` is the global batch per optimizer update; `--batch_size_per_device`
is the microbatch per GPU (default 128). Exact divisibility is required:

```text
accumulation_steps = batch_size / (number_of_GPUs * batch_size_per_device)
```

The example uses eight accumulation microbatches on four GPUs. Validation uses
the microbatch size. Gradients and reported loss are weighted by valid action
counts across microbatches and GPUs. Clipping, AdamW, learning-rate scheduling,
and the step counter advance once per optimizer update.

Configure activation recomputation with `--agent.dit_remat_policy` (default
`dots_with_no_batch_dims_saveable`) and `--agent.dino_remat_policy` (default
`nothing_saveable`). Set `JAX_COMPILATION_CACHE_DIR` to a persistent directory
to reuse compilations across runs.

### Real data

Install the preparation dependencies with `pip install -e '.[real-data]'` and
make `ffmpeg` and `ffprobe` available on PATH. Authenticate with Hugging Face
and accept the dataset terms before downloading episodes.

Inspect source sizes before downloading:

```bash
python -m scripts.inventory_real_data --output cache/real_inventory.json
```

Prepare a bounded, resumable subset using the reference MCAP exporter and
normalization statistics. `--reference` points to the ABC `export_mcap.py` file;
its hash is recorded to prevent mixing converter versions:

```bash
python -m scripts.prepare_real_subset \
    --inventory cache/real_inventory.json \
    --tasks put_the_plastic_bottles_in_the_bin throw_the_plastic_bottles_in_the_bin \
        load_the_plates_into_the_dish_rack turn_the_mug_right_side_up \
    --output data/real_sim_comparable --scratch cache/real_subset_staging \
    --reference /path/to/reference_export_mcap.py \
    --norm-stats data/norm_stats.json \
    --download-workers 8 --conversion-workers 16 --raw-budget-gb 50
```

Preparation runs on one machine with parallel download and conversion workers.
Omit `--tasks` to prepare all inventory tasks. `--prepare-only` builds manifests
without downloading episodes; `--reuse-from` reuses a compatible converted pool.
Rerunning resumes completed work and retries failures. Outputs are validated
before publication, and successfully converted raw inputs are removed. Failed
inputs stay in staging for retry and continue to count against the staging budget.
Keep `source_manifest.json`, `preparation_config.json`, `episodes.jsonl`, and each
episode’s `conversion_record.json` to support reuse and recovery.

Train with `--cache_root=data/real_sim_comparable --mixture_preset=real`.
The root must contain `train_real/`, `val_real/`, and `norm_stats.json`.
The real preset uses episode metadata prompts and samples uniformly over usable
frames across the pool; it does not balance tasks. Preserve released splits.
Use a model-only restore when switching data pools to start a fresh optimizer.

## Resuming training and logging

Resume the optimizer, step count, and data-stream position with:

```bash
python main_dit.py \
    --restore_path=exp/ABC-DiT/your-run --restore_epoch=5000 \
    --cache_root=data --mixture_preset=sim_task \
    --batch_size=1024 --batch_size_per_device=32
```

Full TrainState restores reuse the saved W&B identity and experiment directory
by default (`--resume_wandb=True`). Identity is saved in `run_metadata.json`;
restart flags go to `resume_flags.json`. CSV logs append, skipping steps already
recorded, and W&B logging waits until replayed training catches up with uploaded
history. Keep the original dataset and compatible model configuration.

Strict W&B resume requires online mode. Use `--noresume_wandb` to restore into a
new W&B run and experiment directory, including when logging offline. For older
runs without metadata, set `WANDB_ENTITY` if the team differs from the account's
default; recovery requires a unique project/group/display-name match.

## Importing a pretrained ABC DiT policy

Convert the published `abc_dit_xl_200k_model.pt` checkpoint:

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

DINO fine-tuning logs `training/dino_grad_norm/block_00` through
`training/dino_grad_norm/block_11` for the default 12-block encoder, plus
`training/dino_grad_norm/total`, to W&B and `train.csv` at `--log_interval`.
Block indices are zero-based, from input to output. These are L2 norms of
policy-loss parameter gradients after weighted microbatch/device averaging and
before clipping, learning-rate scaling, or weight decay. The total includes
non-block encoder parameters as well. Both standard and conditional DINO are
supported. Disable these metrics with `--agent.log_dino_grad_norms=False`.

## Simulation evaluation

`eval_sim.py` evaluates JAX model exports (`params_*.pkl`, converted checkpoints)
or full TrainState checkpoints (`checkpoint_*.pkl`) using the installed ABC
simulator. It restores model state without constructing an optimizer, uses the
local CLIP text encoder, and reuses ABC's image preprocessing, normalization,
scene randomization, and task evaluators. Standard and conditional DINO use the
same `eval.abc_policy.DiTInferencePolicy` wrapper. Full TrainState files still
need to be deserialized on the host; model-only exports use less host memory.

The library is organized around one shared rollout loop, following the separation
of environment stepping and actor calls in `~/jaxrl/utils/evaluation.py`:

- `eval/task_configs.py`: task timeout settings and their sources.
- `eval/environments.py`: upstream CPU/MJWarp adapters, task termination and time-limit resolution.
- `eval/abc_policy.py`: DiT checkpoint loading, inference, action slicing, and prefix carry.
- `eval/evaluation.py`: cohort selection, sampling keys, reusable `rollout`/`evaluate`, and metric aggregation.
- `eval/video.py`: streaming per-world videos and writer cleanup.
- `eval_sim.py`: CLI validation, component construction, and JSON output.

`SimulationEnv` uses Gym-style `reset(seed=[...], options=...) -> (obs, infos)`
and `step(actions) -> (obs, rewards, terminated, truncated, infos)`. It is a
chunked vector interface, not a drop-in Gymnasium `Env`: observations always
have a leading world dimension (including CPU width 1), actions have shape
`(num_envs, T, action_dim)` with `T >= 1`, and infos are a list of per-world
dictionaries. `info["episode"]` contains cumulative progress and final task metrics;
returned rewards are current task scores, not sums across the chunk. Completion
is checked after every control action, while policy observations are rendered
at step boundaries, including the RTC inference lead. Finished observations are zeroed; final scores stay in info.
No slot automatically resets. The evaluator resets the entire cohort when all
slots have terminated or timed out.

Library use, with an already loaded `DiTInferencePolicy`:

```python
from eval.abc_policy import DiTActor
from eval.environments import make_env
from eval.evaluation import EvaluationConfig, aggregate, evaluate

actor_fn = DiTActor(policy, execute_length=15, prefix_length=0)
env = make_env(
    task="put_plastic_bottles_in_bin",
    prompt="sim put the plastic bottles in the bin",
    camera_keys=policy.model_config.camera_keys,
    parallel_worlds=2,
)
config = EvaluationConfig(
    num_episodes=4,
    randomization={"bottle_count": 6, "randomize_variants": False, "randomize_scales": False},
)
try:
    episodes = evaluate(actor_fn, env, config, actor_seed=0)
    metrics = aggregate(episodes)
finally:
    env.close()
```

Pass `video_dir` and `cameras` to `evaluate` to record videos. The evaluator
accepts any `actor_fn(observations=obs, rng=keys)` returning actions of
shape `(num_envs, config.execute_length, action_dim)`. Set `EvaluationConfig.execute_length`
to match the actor (15 by default); the environment does not limit sequence length. `rng` contains one JAX key per
world. Actors need no `.reset()` method, `.seed` attribute, or model metadata.

For stateful actors, pass `carry_init_fn(observations=obs)` to initialize carry
at each cohort reset. The call becomes
`actions, carry = actor_fn(observations=obs, rng=keys, carry=carry)`. Carry is a
pytree of arrays with leading world axes; the evaluator zeros finished slots
before subsequent calls. To use DiT prefix conditioning, construct
`DiTActor(policy, prefix_length=5)` and pass
`carry_init_fn=actor_fn.initialize_carry` to `evaluate`. Other models can supply
their own callable and carry initializer without changing the evaluator.

The CLI options, task budgets, reset protocols, and video cadence are retained.
Sequential records expose requested seeds and a `diverged=False` field; CPU
simulator errors propagate. Chunk `steps_s` includes obtaining the next policy
observation as part of the environment step.

Install the task's simulator assets first using the reference repository:

```bash
python ~/abc/prepare.py --sim-task put_plastic_bottles_in_bin
```

Assets must be visible under the **imported** `abc_sim/models/assets` directory.
Link that directory to the reference checkout's assets, or run with
`PYTHONPATH="$HOME/abc${PYTHONPATH:+:$PYTHONPATH}"` to use
the reference checkout directly. Keep the reference revision pinned; the output
records the local repository commit ID and whether the checkout has uncommitted changes.

Run a 30-action smoke test on an available GPU, supplying an unused output
folder:

```bash
CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl \
  python eval_sim.py \
    --checkpoint checkpoints/abc_dit_xl_200k_nnx.pkl \
    --task put_plastic_bottles_in_bin \
    --num_eval_episodes 1 --max_steps 30 --save_video \
    --output_dir outputs/sim_smoke
```

Prompt resolution is explicit `--prompt`, then checkpoint `sim_prompt_map`
(in the pickle or neighboring JSON), then the simulator catalogue default.
Regular local training checkpoints do not currently save a prompt map, so pass
`--prompt` for them. Task-generated prompts can still change during an episode,
as in upstream evaluation.

By default physics is sequential CPU MuJoCo. Rendering defaults to MJWarp; use
`--camera_backend mujoco` for the MuJoCo renderer. Select GPUs through
`CUDA_VISIBLE_DEVICES`; the runner uses visible device 0. Set `--parallel_worlds N`
to step N worlds together with MJWarp physics and one batched JAX inference call.
The total `--num_eval_episodes` must be divisible by N and rendering must use MJWarp.
Both CPU and parallel evaluation default to RTC, matching the reference's
four-action prefix and four-action inference lead. With `--rtc_prefix_length 4`,
the evaluator executes 11 of each 15-action chunk, observes, and starts the next
inference in a worker thread conditioned on the four remaining committed actions.
Those four actions execute while inference runs. The next prediction's prefix is
removed before execution; slow inference is awaited at the chunk boundary without
advancing simulated time. The first prediction is unprefixed. Inference uses 10
flow steps by default. Summaries record `protocol="rtc"` and the RTC prefix length.

Use `--nortc` to reproduce earlier synchronous evaluations with prefix length zero.
An explicit `--nortc --prefix_length 5` uses the historical executed-action prefix:
initialize it from robot state, then condition on the last five executed actions.
Historical carry and RTC cannot be combined.

For library RTC use, set `EvaluationConfig(rtc_prefix_length=4)` and use a
stateless actor accepting optional `action_prefix` of shape `(num_envs, P, action_dim)`.
It must return the next `execute_length` actions after the committed prefix.
`DiTActor(policy, prefix_length=0)` supports this interface. Library evaluation
remains synchronous by default; per-action scoring, timeouts, and video cadence
are shared between both protocols.

Task-specific time budgets live in `eval/task_configs.py`. With neither horizon
flag supplied, bottles use 120 simulated seconds and dish rack uses 180 seconds,
following the paper's Appendix G, Table 3. The bottles budget is also mapped to
the put-bottles scene. Mugs and unlisted tasks use a 3,540-action fallback
(the reference's 236 × 15 actions, or 120.36 seconds at 0.034 seconds/action); their
paper timeout is explicitly marked unspecified. This imports time budgets,
not a complete paper simulation protocol.

`--max_steps N` overrides the task budget with N control actions, independently of `execute_length`.
Alternatively, `--timeout_seconds S` sets a simulated-time budget; the two flags
are mutually exclusive. Seconds are converted using the live environment's
control timestep after reset, excluding reset settling and inference time.
The runner stops within the final chunk, rounding up to the next action
boundary (less than one action of overshoot). Each world records its resolved
horizon, source, and actual simulated duration; the summary also records the
resolved horizon.

For task evaluation, use at least `--num_eval_episodes 50`, with fixed seeds and
protocol across checkpoints. Short smoke
runs only check integration. `summary.json` includes strict `success_rate`,
final `mean_reward`, `mean_max_progress`, per-world task metadata and timings,
resolved physics, key rollout settings, and the local repository commit ID.
The compact `jax_abc_sim_eval/v2` output omits package/source hashes, full model
configuration, scene-state dumps, per-chunk timings, and repeated per-world horizons.
The library evaluator still returns the detailed episode records. Git revision
is captured when evaluation starts; `repo_dirty` includes staged and unstaged changes to tracked files,
excluding untracked files. Both revision fields are null if the checkout has no accessible Git metadata.
Videos are subsampled with `--video_every_n_actions` (default 15); playback is
approximately real time. Output folders with existing results are rejected.
Sequential trials reset the robot to its home pose, avoiding upstream's carried-pose
dependency between trials; summaries record `arm_reset=home_each_trial`.
Sequential randomization failures propagate. The batched environment follows
upstream's retry behavior: an unplaceable seed can be retried at seed + 100,000.
Batched records include both requested and actual scene seeds.

Parallel worlds share one compiled scene model. Pin counts, object variants,
and scales with `--randomization`; poses and colors may still vary. For example:

```bash
CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl \
  python eval_sim.py \
    --checkpoint /path/to/checkpoint.pkl \
    --task put_plastic_bottles_in_bin \
    --prompt "sim put the plastic bottles in the bin" \
    --num_eval_episodes 4 --parallel_worlds 2 --max_steps 30 --save_video \
    --randomization '{"bottle_count": 6, "randomize_variants": false, "randomize_scales": false}' \
    --output_dir outputs/sim_parallel_smoke
```

The upstream environment rejects batches with incompatible geometry, per-step
task runtimes (including conveyor, ball tray, and multi-drawer search), or
unsupported evaluators. Pinning settings is task-specific; see ABC's batched
evaluation documentation. Do not mix sequential and batched success rates:
MJWarp physics differs from CPU MuJoCo and is not strictly seed-reproducible.
Summaries identify the physics backend and batch width. Batched initialization
uses upstream reset behavior and records `arm_reset=upstream_batch_reset`.

Task timeouts, optional action prefixes, per-world videos, and progress metrics
work in both modes. Once a world finishes, its result and video stop updating;
it continues stepping internally until the rest of its batch finishes. Diverged
worlds are marked failed and their observations are masked before later policy
calls. Chunk timings in batched records describe the entire batch. Camera pixels
currently pass through CPU preprocessing before JAX inference; this favors
matching the existing preprocessing over eliminating host transfers.

The evaluator derives per-world JAX sampling keys from the policy seed, global
episode index, and chunk index. Sampling for one episode is independent of batch
width and earlier episodes' lengths. DiT converts these keys into diffusion noise.

## Changelog

Reference: [amazon-far/abc at `6c467ceb`](https://github.com/amazon-far/abc/tree/6c467cebcecf16a4dce79e6fd87a7ca2281c3ef0).

### New features

<a id="conditional-dino-readouts"></a>

- **Conditional DINO readouts (2026-10-06):** opt in with
  `--agent.vision_backbone=conditional_dinov3`. Set `--agent.dino_language_conditioning=False`
  to omit the DINO language token and its projection while retaining readouts and
  downstream DiT language conditioning. Language conditioning in DINO defaults to enabled.
  Projected CLIP conditioning and learned readouts evolve at every DINO layer
  and attend to all tokens; original
  DINO tokens cannot attend to them. The policy uses only readouts, bypassing the
  reference's final-layer CLS/patch attention pooling while retaining the visual
  projection and camera embeddings. `--agent.dino_num_readout_tokens=12` matches
  the reference's default 12 pooled tokens per camera. Plain `dinov3` remains the
  default architecture.
- **Optional DINO freezing (2026-10-06):** `--agent.freeze_dino=True` excludes
  pretrained DINO parameters from differentiation and optimizer state/updates.
  Conditional readouts and `cond_proj` remain trainable, with gradients flowing
  through the frozen blocks. Freezing is disabled by default.

### Intentional changes from the reference

- **Evaluation noise streams (2026-10-06):** sequential and parallel trials use
  separate streams keyed by policy seed and world index. Unlike the reference
  sequential loop, early completion cannot change later trials' policy noise.

- **Task timeouts (2026-10-06):** use the paper's 120-second bottles and
  180-second dish-rack budgets by default. Mugs and unlisted tasks retain the
  reference's default budget of 3,540 control actions. Explicit step or seconds overrides take
  precedence; seconds budgets can truncate the final action chunk.

- **Global masked loss (2026-10-01):** normalize by valid action counts across
  all GPUs and accumulation microbatches. Torch DDP averages locally normalized
  losses; results differ when ranks have unequal valid counts.
- **Randomness (2026-10-01):** use device-folded JAX RNG keys. Equal seeds do not
  reproduce Torch draws, and camera batching can change which images share a
  RoPE augmentation draw. Controlled parity checks use matched stochastic inputs.
- **Unused parameters (2026-10-01):** remove the frozen, unused `img_proj` layer
  and ignore its weights during conversion. This avoids optimizer state or
  weight decay for unused parameters with zero JAX gradients. DINO stays trainable
  by default.
- **Simulation resets (2026-10-06):** reset the robot to its home pose for each
  trial, removing upstream evaluation's carried-pose dependency between trials.
- **Pretrained/scratch learning rates (2026-10-06):** apply `vision_lr_scale`
  only to pretrained DINO components. New readout tokens and `cond_proj` use the
  full `learning_rate`, along with the rest of the policy. The reference groups
  the entire image backbone together for learning-rate scaling.
- **Weight-decay exclusions (2026-10-06):** the reference applies one AdamW
  weight-decay setting without parameter-type exclusions. Here, an Optax mask
  uses the configurable `weight_decay_mask` regex, which defaults to
  `.*/(bias|scale|gamma)`, excluding biases, NNX normalization scales,
  and LayerScale gamma. Other trainable parameters,
  including kernels, CLS/storage/mask tokens, pooling queries, camera embeddings,
  and [readout tokens](#conditional-dino-readouts), receive decay. An empty regex
  restores decay on all trainable parameters. This replaces the earlier
  `decay_kernel_only` option and changes the default optimization recipe for
  plain DINO as well as conditional DINO.

### Numerical parity and rounding differences

This documents precision fixes and remaining backend differences between JAX and PyTorch.

- **GELU:** compute intermediates in at least FP32 before casting back, matching
  Torch CUDA's precision policy. JAX's exact GELU uses `erfc` while Torch uses
  `1 + erf`; approximation and tanh saturation differences remain.
- **Attention:** use cuDNN for BF16 DINO attention and XLA for FP32. Pad the
  201-token sequence to 202 with true-length masking for cuDNN backward support,
  then trim the output.
- **FP32 matmuls:** the training runner selects JAX `highest` precision.
  Standalone comparisons must also select it and disable Torch TF32 for both
  matmuls and convolutions. This does not change explicitly BF16 layers.
- **BF16 rounding:** bias placement, fusion, and reduction order can differ
  between JAX and Torch and compound through DINO. Native JAX formulas are
  retained; experimental Torch-specific rounding emulation was reverted.
