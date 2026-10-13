import copy
import math
from functools import partial

import einops
import jax
import jax.numpy as jnp
from flax import nnx
from flax.nnx import initializers as init

from networks.common import GELU, AdaLN, gate_residual
from networks.embeddings import TimestepEmbedder, get_1d_sincos_pos_embed
from networks.gemma.config import AttentionType, GemmaConfig, get_config_for_4b
from networks.gemma.gemma import Gemma3ForMultimodalLM
from utils.nnx_utils import Constant

STATE_TOKEN_TAG = "<state>"
ACTION_START_TAG = "<action_start>"

LayerNorm = partial(nnx.LayerNorm, epsilon=1e-5)


class DiTBlock(nnx.Module):
    """DiT block with AdaLN-Zero (6-way modulation)."""

    def __init__(self, hidden_size: int, num_heads: int, rngs: nnx.Rngs, mlp_ratio: float = 4.0):
        self.ln_1 = AdaLN(hidden_size, rngs=rngs)
        # Match Xavier initialization over the reference's packed QKV matrix.
        self.attn = nnx.MultiHeadAttention(
            num_heads,
            hidden_size,
            rngs=rngs,
            kernel_init=init.variance_scaling(0.5, "fan_in", "uniform"),
            out_kernel_init=init.xavier_uniform(),
            decode=False,
        )
        self.ln_2 = AdaLN(hidden_size, rngs=rngs)
        mlp_hidden_dim = int(mlp_ratio * hidden_size)
        self.mlp = nnx.Sequential(
            nnx.Linear(hidden_size, mlp_hidden_dim, rngs=rngs, kernel_init=init.xavier_uniform()),
            GELU(approximate=True),
            nnx.Linear(mlp_hidden_dim, hidden_size, rngs=rngs, kernel_init=init.xavier_uniform()),
        )
        self.adaln_modulation = nnx.Sequential(
            nnx.silu,
            nnx.Linear(hidden_size, 6 * hidden_size, rngs=rngs, kernel_init=init.zeros_init()),
        )

    def __call__(self, x, c):
        (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = jnp.split(
            self.adaln_modulation(c), 6, axis=-1
        )
        x = x + gate_residual(gate_msa, self.attn(self.ln_1(x, shift_msa, scale_msa)))
        x = x + gate_residual(gate_mlp, self.mlp(self.ln_2(x, shift_mlp, scale_mlp)))
        return x


class FinalLayer(nnx.Module):
    """Action chunk velocity output head."""

    def __init__(self, hidden_size: int, action_dim: int, rngs: nnx.Rngs):
        self.ln_final = AdaLN(hidden_size, rngs=rngs)
        self.linear = nnx.Linear(hidden_size, action_dim, rngs=rngs, kernel_init=init.zeros_init())
        self.adaln_modulation = nnx.Sequential(
            nnx.silu,
            nnx.Linear(hidden_size, 2 * hidden_size, rngs=rngs, kernel_init=init.zeros_init()),
        )

    def __call__(self, x, c):
        shift, scale = jnp.split(self.adaln_modulation(c), 2, axis=-1)
        return self.linear(self.ln_final(x, shift, scale))


class DiffusionActionHead(nnx.Module):
    """AdaLN-Zero DiT action head with optional direct state conditioning."""

    def __init__(
        self,
        action_dim: int,
        chunk_length: int,
        vla_cond_dim: int,
        rngs: nnx.Rngs,
        hidden_size: int = 512,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        state_dim: int = 0,
        remat_policy: str | None = "nothing_saveable",
        scan_unroll: bool = True,
    ):
        self.use_vla_cond = vla_cond_dim > 0
        self.depth = depth
        self.remat_policy = remat_policy
        self.scan_unroll = scan_unroll

        # Embeddings for diffusion timestep and proprioceptive state.
        self.time_embedder = TimestepEmbedder(hidden_size, rngs=rngs, kernel_init=init.normal(stddev=0.02))
        cond_input_dim = hidden_size + vla_cond_dim
        if state_dim > 0:
            self.state_embedder = nnx.Linear(state_dim, hidden_size, rngs=rngs, kernel_init=init.xavier_uniform())
            cond_input_dim += hidden_size
        else:
            self.state_embedder = None

        self.cond_proj = nnx.Sequential(
            nnx.Linear(
                cond_input_dim,
                hidden_size,
                rngs=rngs,
                kernel_init=init.normal(stddev=1 / math.sqrt(cond_input_dim)),
            ),
            nnx.silu,
            nnx.Linear(
                hidden_size,
                hidden_size,
                rngs=rngs,
                kernel_init=init.normal(stddev=1 / math.sqrt(hidden_size)),
            ),
            LayerNorm(hidden_size, rngs=rngs),
        )

        # Action embedding and fixed additive positional embeddings per chunk position.
        self.action_embedder = nnx.Linear(action_dim, hidden_size, rngs=rngs, kernel_init=init.xavier_uniform())
        self.pos_embed = Constant(
            jnp.asarray(get_1d_sincos_pos_embed(hidden_size, chunk_length), dtype=jnp.float32)[None]
        )

        # Diffusion Transformer blocks.
        @nnx.split_rngs(splits=depth)
        @nnx.vmap(in_axes=(0,), out_axes=0)
        def create_stacked_blocks(init_rngs: nnx.Rngs):
            return DiTBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                rngs=init_rngs,
                mlp_ratio=mlp_ratio,
            )

        self.blocks = create_stacked_blocks(rngs)
        self.final_layer = FinalLayer(hidden_size, action_dim, rngs=rngs)

    def build_condition(self, vla_cond, timestep, state):
        """Combine VLM inputs, robot state, and embedded time into global or per-position conditioning."""
        cond_list = [vla_cond] if self.use_vla_cond else []
        if self.state_embedder is not None and state is not None:
            cond_list.append(self.state_embedder(state))

        if timestep.ndim == 3:
            cond_list = [
                einops.repeat(cond, "b h -> b t h", t=timestep.shape[1]) if cond.ndim == 2 else cond
                for cond in cond_list
            ]
        return self.cond_proj(jnp.concatenate([*cond_list, timestep], axis=-1))

    def __call__(self, x_t, t, vla_cond, state=None):
        """Predict action velocities from noisy actions and VLM conditioning, where T is the action chunk length.

        Args:
            x_t: Noisy actions of shape (B, T, action_dim), with T <= chunk_length.
            t: Diffusion timesteps of shape (B,) or (B, T) for per-position conditioning.
            vla_cond: Flattened pooled VLM features of shape (B, vla_cond_dim).
            state: Robot state of shape (B, state_dim), required when direct state conditioning is enabled.

        Returns:
            Predicted action velocities of shape (B, T, action_dim).
        """
        time_embed = self.time_embedder(t)
        c = self.build_condition(vla_cond, time_embed, state)
        z_t = self.action_embedder(x_t) + self.pos_embed.value[:, : x_t.shape[1]]

        graphdef, state = nnx.split(self.blocks)

        def scan_fn(x, block_state):
            block = nnx.merge(graphdef, block_state)
            return block(x, c), None

        if self.remat_policy is not None:
            policy = getattr(jax.checkpoint_policies, self.remat_policy)
            scan_fn = jax.checkpoint(scan_fn, policy=policy, prevent_cse=False)

        x_out, _ = jax.lax.scan(scan_fn, z_t, state, length=self.depth, unroll=self.scan_unroll)
        return self.final_layer(x_out, c)


class ObsAttentionPool(nnx.Module):
    """Pool a VLM token sequence into a fixed-size AdaLN conditioning vector for the diffusion action head."""

    def __init__(
        self,
        vla_hidden_size: int,
        diffusion_hidden_size: int,
        num_pool_tokens: int,
        num_heads: int,
        rngs: nnx.Rngs,
        qk_norm: bool = True,
    ):
        self.qk_norm = qk_norm
        self.num_heads = num_heads

        self.obs_input_norm = LayerNorm(vla_hidden_size, rngs=rngs)
        self.obs_proj = nnx.Linear(vla_hidden_size, diffusion_hidden_size, rngs=rngs, kernel_init=init.xavier_uniform())
        self.pool_query = nnx.Param(
            0.02 * jax.random.normal(rngs.params(), (1, num_pool_tokens, diffusion_hidden_size))
        )
        # Match Xavier initialization over PyTorch's packed (3H, H) QKV matrix.
        self.pool_attn = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=diffusion_hidden_size,
            rngs=rngs,
            kernel_init=init.variance_scaling(0.5, "fan_in", "uniform"),
            out_kernel_init=init.variance_scaling(1 / 3, "fan_in", "uniform"),
            bias_init=init.zeros_init(),
        )
        self.pool_norm = LayerNorm(diffusion_hidden_size, rngs=rngs)

        if qk_norm:
            head_dim = diffusion_hidden_size // num_heads
            self.q_norm = LayerNorm(head_dim, rngs=rngs, use_bias=False, use_scale=False)
            self.k_norm = LayerNorm(head_dim, rngs=rngs, use_bias=False, use_scale=False)

    def __call__(self, obs_seq, key_padding_mask=None):
        """Pool tokens of shape (B, T, D) to (B, num_pool_tokens * H)."""
        B = obs_seq.shape[0]
        obs_proj = self.obs_proj(self.obs_input_norm(obs_seq))
        query = einops.repeat(self.pool_query.value, "1 np h -> b np h", b=B)
        mask = None if key_padding_mask is None else ~key_padding_mask[:, None, None, :]

        if self.qk_norm:
            # NNX MHA projections already return with the head dimensions, no need for extra reshaping.
            q = self.q_norm(self.pool_attn.query(query))
            k = self.k_norm(self.pool_attn.key(obs_proj))
            v = self.pool_attn.value(obs_proj)

            pooled = nnx.dot_product_attention(q, k, v, mask=mask)
            pooled = self.pool_attn.out(pooled)
        else:
            pooled = self.pool_attn(query, obs_proj, mask=mask, decode=False)

        return einops.rearrange(self.pool_norm(pooled), "b np h -> b (np h)")


class GemmaVLABackbone(nnx.Module):
    """Assembles the Gemma + SigLIP image and language embeddings with additional robot state injection."""

    def __init__(
        self,
        config,
        *,
        state_dim: int,
        num_images: int,
        rngs: nnx.Rngs,
        model_config: GemmaConfig | None = None,
        parameter_dtype: jnp.dtype = jnp.float32,
    ):
        """Initialize the multimodal backbone and robot-specific token projections."""
        self.config = config
        self.model_config = copy.deepcopy(model_config or get_config_for_4b())
        self.model_config.dtype = str(jnp.dtype(parameter_dtype))
        self.model_config.vision_config.image_size = config.image_size
        self.model_config.vision_config.encoding_sequence_length = 64
        self.fixed_seq_len = config.fixed_seq_len
        self.num_images = num_images

        # Initialize backbone components.
        self.gemma_model = Gemma3ForMultimodalLM(
            self.model_config,
            rngs=rngs,
            gemma_remat_policy=config.get("gemma_remat_policy"),
            siglip_remat_policy=config.get("siglip_remat_policy", "nothing_saveable"),
        )
        self.tokenizer = self.gemma_model.tokenizer
        # Match Torch Linear's uniform initialization for the newly trained state projection.
        state_kernel_init = init.variance_scaling(1 / 3, "fan_in", "uniform")
        self.state_proj_mlp = nnx.Sequential(
            nnx.Linear(
                state_dim,
                256,
                dtype=parameter_dtype,
                kernel_init=state_kernel_init,
                bias_init=partial(jax.random.uniform, minval=-(state_dim**-0.5), maxval=state_dim**-0.5),
                rngs=rngs,
            ),
            nnx.silu,
            nnx.Linear(
                256,
                self.model_config.hidden_size,
                dtype=parameter_dtype,
                kernel_init=state_kernel_init,
                bias_init=partial(jax.random.uniform, minval=-(256**-0.5), maxval=256**-0.5),
                rngs=rngs,
            ),
        )

        # Register robot-specific state and action tokens.
        self.state_proj_id = self.tokenizer.get_unused_id()
        self.tokenizer.register_state_token(self.state_proj_id, tag=STATE_TOKEN_TAG)
        self.action_start_token_id = self.tokenizer.get_unused_id()
        self.tokenizer.register_special_token(self.action_start_token_id, ACTION_START_TAG)
        delimiter = self.tokenizer.encode("\n\n", bos=False, eos=False)
        placeholders = [
            self.tokenizer.image_token_placeholder_id
        ] * self.model_config.vision_config.encoding_sequence_length
        self.image_token_ids = tuple(
            delimiter + [self.tokenizer.boi_id] + placeholders + [self.tokenizer.eoi_id] + delimiter
        )
        self.prompt_capacity = self.fixed_seq_len - (
            1 + self.num_images * len(self.image_token_ids) + int(config.proprio_token) + 1
        )
        self.set_feature_layer(config.feature_layer)

    def assemble_inputs(self, prompt_token_ids, prompt_lengths):
        """Assemble fixed-length multimodal token IDs and unpadded lengths using JAX arrays."""
        image_tokens = einops.repeat(
            jnp.asarray(self.image_token_ids, dtype=jnp.int32), "i -> (n i)", n=self.num_images
        )
        prefix = jnp.concatenate(
            [jnp.asarray([self.tokenizer.bos_id], dtype=jnp.int32), image_tokens]
            + ([jnp.asarray([self.state_proj_id], dtype=jnp.int32)] if self.config.proprio_token else [])
        )
        input_ids = jnp.full((prompt_token_ids.shape[0], self.fixed_seq_len), self.tokenizer.pad_id, dtype=jnp.int32)
        input_ids = input_ids.at[:, : prefix.size].set(prefix)
        input_ids = input_ids.at[:, prefix.size : prefix.size + prompt_token_ids.shape[1]].set(prompt_token_ids)
        action_positions = prefix.size + jnp.asarray(prompt_lengths)
        input_ids = input_ids.at[jnp.arange(input_ids.shape[0]), action_positions].set(self.action_start_token_id)
        return input_ids, action_positions + 1

    def set_feature_layer(self, layer_index: int):
        """Select the inclusive feature layer, allowing negative indices from the end."""
        num_layers = len(self.gemma_model.model.layers)
        feature_layer = layer_index if layer_index >= 0 else num_layers + layer_index
        if not 0 <= feature_layer < num_layers:
            raise ValueError(f"feature_layer={layer_index} is invalid for {num_layers} layers")
        self.feature_layer = feature_layer

    def normalize_images(self, images):
        """Resize images of shape (B, N, H, W, C) and normalize floating values from [0, 1] to [-1, 1]."""
        images = jnp.asarray(images)
        target = self.model_config.vision_config.image_size
        if images.shape[2:4] != (target, target):
            images = jax.image.resize(
                images,
                (images.shape[0], images.shape[1], target, target, images.shape[-1]),
                method="linear",
                antialias=False,
            )
        midpoint = jnp.asarray(0.5, dtype=jnp.float32)
        return (images - midpoint) / midpoint

    def embed_text(self, input_ids):
        """Return text embeddings scaled by the square root of the hidden size."""
        embeddings = self.gemma_model.text_token_embedder(input_ids)
        return embeddings * jnp.asarray(self.model_config.hidden_size**0.5, dtype=embeddings.dtype)

    def inject_state(self, hidden_states, input_ids, state):
        """Replace the state placeholder with projected state when proprio_token is enabled."""
        if not self.config.proprio_token:
            return hidden_states
        state_embedding = self.state_proj_mlp(state)
        placeholders = input_ids == self.state_proj_id
        return jnp.where(placeholders[..., None], state_embedding[:, None, :], hidden_states)

    def encode_images(self, hidden_states, images, input_ids):
        """Encode images of shape (B, N, H, W, C) and replace the corresponding placeholders."""
        flattened_images = einops.rearrange(images, "b n h w c -> (b n) h w c")
        encoded = self.gemma_model.encode_images(flattened_images)
        return self.gemma_model.populate_image_embeddings(hidden_states, encoded, input_ids)

    def get_freqs(self, positions):
        """Select local/global cosine and sine arrays at the supplied token positions."""
        return {
            AttentionType.LOCAL_SLIDING: tuple(table[positions] for table in self.gemma_model.local_freqs.value),
            AttentionType.GLOBAL: tuple(table[positions] for table in self.gemma_model.global_freqs.value),
        }

    def __call__(self, batch):
        """Return selected Gemma hidden states and a padding mask.

        Args:
            batch: Pretokenized observation dictionary with the following keys:
                images: Stacked images of shape (B, N, H, W, C) normalized between [0, 1].
                state: State array of shape (B, state_dim), projected into the state token when enabled.
                prompt_token_ids: Padded text-only token IDs of shape (B, L), with L within prompt_capacity.
                prompt_lengths: Unpadded text-token counts of shape (B,).

        Returns:
            Hidden states of shape (B, fixed_seq_len, hidden_size) from the selected feature layer, and a
            boolean padding mask of shape (B, fixed_seq_len), with True marking padding.
        """
        images = batch["images"]
        if images.shape[1] != self.num_images:
            raise ValueError(f"Expected {self.num_images} images per example, got {images.shape[1]}.")
        if batch["prompt_token_ids"].shape[0] != images.shape[0]:
            raise ValueError("Provide one tokenized prompt per image batch example.")
        normalized_images = self.normalize_images(batch["images"])
        input_ids, context_lengths = self.assemble_inputs(batch["prompt_token_ids"], batch["prompt_lengths"])

        # Assemble context containing text, state, and image information.
        input_embeds = self.embed_text(input_ids)
        input_embeds = self.inject_state(input_embeds, input_ids, batch["state"])
        input_embeds = self.encode_images(input_embeds, normalized_images, input_ids)

        # Zero padded positions before passing embeddings into the decoder.
        positions = jnp.arange(self.fixed_seq_len)
        lengths = jnp.asarray(context_lengths)
        valids = positions[None, :] < lengths[:, None]
        input_embeds = jnp.where(valids[..., None], input_embeds, 0.0)

        # Causal attention with bidirectional attention within an image, limited to a sliding window in local layers.
        attn_mask, local_attn_mask = self.gemma_model.create_attention_mask(input_ids)

        hidden = self.gemma_model.model(
            hidden_states=input_embeds,
            freqs_cis=self.get_freqs(positions),
            mask=attn_mask,
            local_mask=local_attn_mask,
            stop_layer_index=self.feature_layer,
            apply_final_norm=False,
        )
        return hidden, ~valids
