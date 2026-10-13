# Repository Overview

This repository implements ABC-DiT training and inference in JAX with Flax NNX.

- agents/ contains policies, including DiTPolicy in agents/dit.py.
- networks/ contains the DiT, vision backbones, embeddings, and CLIP text encoder.
- datasets/ contains training data utilities.
- eval/ contains inference adapters, simulation wrappers, rollout evaluation, and video recording.
- utils/ contains shared model-state, NNX, logging, and math utilities.
- main_dit.py and eval_sim.py are the training and simulation evaluation entry points.
- scripts/ contains reusable checkpoint conversion utilities.

# Code Style

## Naming and Structure

- Use informative, descriptive names. Prefer concrete terms over jargon or vague labels.
- Describe a checkpoint's .json file as checkpoint metadata, rather than a sidecar.
- Name the specific information being tracked, such as training step or source, rather than calling it provenance.
- Keep inference wrappers and evaluation adapters small, with clear responsibilities.
- Use shared code paths for single and batched inputs where practical, adding and removing a batch axis as needed.
- When renaming an attribute or method, update callers, test fixtures, and documentation; search for stale references.
- For network definitions, declare components in local variables named *_def before collecting them in self.networks.
- Prefer einops when it makes array transformations clearer; simple indexing is fine for adding a batch axis.

## Comments and Terminology

- Add informative yet sparse comments that explain the purpose of each logical segment or a non-obvious operation.
- Avoid narrating individual statements or adding redundant explanations.
- Capitalize comments and end them with a period.
- Explain mappings and protocols concretely, including what their keys and values mean.
  For example, sim_prompt_map maps simulation task names to text prompts.
- Use actions in ordinary descriptions and unnormalized actions when explaining normalization boundaries.
  Avoid physical-unit actions and physical units terminology.
- In configuration comments, explain what a hyperparameter controls rather than justifying its current value.
- Write identifiers as plain text in source comments and docstrings, without backticks or inline-code markup.

## Type Hints and Docstrings

- Only add parameter type hints when a function accepts heterogeneous input types. Omit them when all inputs share
  one type, such as jax.Array.
- Omit return type hints for outputs of a single type, such as jax.Array. Use return annotations only for heterogeneous
  outputs when they clarify the structure.
- Omit return type annotations on constructors (__init__); do not add -> None.
- Use a TypedDict when it helps describe the structure of an observation dictionary.
- Keep imports needed only for typing under TYPE_CHECKING when practical.
- Use Google-style docstrings. Keep the summary short; use Args and Returns when explaining parameters and results.
- Document array shapes, defaults, and optional prefix/carry behavior where relevant.
- Write of shape rather than shaped.
- Distinguish generic evaluator carry from an actor's specific carry type. The evaluator accepts JAX-compatible pytrees
  with array leaves and a leading world axis; DiTActor uses action-prefix arrays.
- Follow pyproject.toml's Ruff configuration, including the 120-character line length.
- Apply that line length to docstrings, including Args and Returns sections; avoid unnecessarily short prose wrapping.
- Reflow comments and docstrings manually where needed; Ruff does not reflow prose automatically.

## Validation

- Do not add defensive checks for invalid inputs that downstream operations already reject loudly.
- Keep focused checks that prevent silent incorrect behavior, such as conditioning outside the model's training range.
- Avoid duplicating validation across layers. Keep inference wrappers free of unnecessary shape and finiteness checks.
- Preserve documented inclusive or exclusive bounds when refactoring checks.

# README Style

- Keep the README focused on commands, brief explanations, and the changelog.
- Organize top-level sections as shared setup and assets, ABC-DiT, ABC-VLA, and the changelog.
- Keep installation, data preparation, and shared training options together in the shared section.
- Group each model's assets, download/conversion commands, training instructions, and supported evaluation instructions
  in its own section. Avoid separate setup and training sections that split the same model's instructions.
- Start asset subsections with a table listing assets, default or example paths, and corresponding flags.
  Give DiT and VLA separate asset tables, and distinguish defaults from example paths.
- Use concise tables for training options and defaults when they make the commands easier to use.
- Use bullet lists for independent options, requirements, or behavior notes instead of paragraphs of short sentences.
- Avoid semicolons in README prose and tables.
- Omit machine-specific paths, GPU-count commentary, local run history, training timings, and extensive benchmark
  or experimental details. Keep only the constraints needed to run the commands correctly.
- Separate changelog entries into training and evaluation differences, with shared numerical differences grouped
  separately and model-specific entries identified where useful.
- Update commands, tables, and changelog entries when options are changed or removed, and check for stale references.

# Verification

- Run Ruff lint and formatting checks on changed Python files, plus git diff --check.
- Do not commit tests, checks, or one-off inspection scripts unless the user explicitly requests it.
- Put check and inspection scripts in tests/; scripts/ is for reusable project utilities.
- Do not add ignore rules for validation scripts unless the user requests it.
- Keep tests created for validation uncommitted. Use relevant local checks when available, or temporary smoke checks.
- Avoid adding tests that merely repeat the implementation.
- Report pre-existing failures separately from regressions introduced by the change.
