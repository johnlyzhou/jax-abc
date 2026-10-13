from functools import partial

import einops
import jax
import jax.numpy as jnp
from abc_minimal.gemma.tokenizer import Tokenizer
from flax import nnx

from networks.gemma.config import AttentionType, GemmaConfig
from networks.gemma.siglip import SigLIPVisionModel
from utils.nnx_utils import Constant

RotaryFrequencies = tuple[jax.Array, jax.Array]
Linear = partial(nnx.Linear, use_bias=False)


def precompute_rotary_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10_000.0,
    rope_scaling_factor: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Return float32 cosine/sine tables of shape (max_seq_len, head_dim // 2).

    theta controls the frequency base; rope_scaling_factor divides the frequencies for longer contexts.
    """
    exponents = jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim
    frequencies = 1.0 / (theta**exponents) / rope_scaling_factor
    angles = jnp.arange(max_seq_len, dtype=jnp.float32)[:, None] * frequencies[None, :]
    return jnp.cos(angles), jnp.sin(angles)


def rope_rotate_half(x):
    """Rotate paired features from the two halves of the last axis."""
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([-x2, x1], axis=-1)


def apply_rotary_emb(x: jax.Array, freqs_cis: tuple[jax.Array, jax.Array]):
    """Apply RoPE to x of shape (B, T, heads, head_dim), preserving its dtype.

    freqs_cis contains float32 cosine/sine arrays selected at the token positions, each of shape
    (T, head_dim // 2) or (B, T, head_dim // 2). Rotation is computed in float32.
    """
    input_dtype = x.dtype
    cos_half, sin_half = freqs_cis
    cos = jnp.concatenate((cos_half, cos_half), axis=-1)[..., None, :]
    sin = jnp.concatenate((sin_half, sin_half), axis=-1)[..., None, :]

    x_fp32 = x.astype(jnp.float32)
    x_out = (x_fp32 * cos) + (rope_rotate_half(x_fp32) * sin)
    return x_out.astype(input_dtype)


class RMSNorm(nnx.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        self.eps = eps
        self.weight = nnx.Param(jnp.zeros(dim))

    def __call__(self, x):
        in_dtype = x.dtype
        x = x.astype(jnp.float32)
        norm = x * jax.lax.rsqrt(jnp.square(x).mean(axis=-1, keepdims=True) + self.eps)
        out = norm * (1 + self.weight.value.astype(jnp.float32))
        return out.astype(in_dtype)


class GemmaMLP(nnx.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, rngs: nnx.Rngs, dtype: jnp.dtype | None = None):
        self.gate_proj = Linear(hidden_size, intermediate_size, rngs=rngs, dtype=dtype)
        self.up_proj = Linear(hidden_size, intermediate_size, rngs=rngs, dtype=dtype)
        self.down_proj = Linear(intermediate_size, hidden_size, rngs=rngs, dtype=dtype)

    def __call__(self, x):
        gate = self.gate_proj(x)
        gate = nnx.gelu(gate, approximate=True)
        up = self.up_proj(x)
        fuse = gate * up
        return self.down_proj(fuse)


class GemmaAttention(nnx.Module):
    """Grouped-query attention with RoPE."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rngs: nnx.Rngs,
        rms_norm_eps: float = 1e-6,
        use_qk_norm: bool = True,
        dtype: jnp.dtype | None = None,
    ):
        assert num_heads % num_kv_heads == 0
        self.head_dim = head_dim
        self.num_queries_per_kv = num_heads // num_kv_heads
        self.q_size = num_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        self.scaling = head_dim**-0.5

        self.qkv_proj = Linear(hidden_size, (num_heads + 2 * num_kv_heads) * head_dim, rngs=rngs, dtype=dtype)
        self.o_proj = Linear(num_heads * head_dim, hidden_size, rngs=rngs, dtype=dtype)
        self.query_norm = RMSNorm(head_dim, eps=rms_norm_eps) if use_qk_norm else None
        self.key_norm = RMSNorm(head_dim, eps=rms_norm_eps) if use_qk_norm else None

    def __call__(self, x, freqs_cis, mask):
        q, k, v = jnp.split(
            self.qkv_proj(x),
            [self.q_size, self.q_size + self.kv_size],
            axis=-1,
        )
        q = einops.rearrange(q, "b t (q h) -> b t q h", h=self.head_dim)
        k = einops.rearrange(k, "b t (kv h) -> b t kv h", h=self.head_dim)
        v = einops.rearrange(v, "b t (kv h) -> b t kv h", h=self.head_dim)

        if self.query_norm is not None:
            q = self.query_norm(q)
            k = self.key_norm(k)

        q = apply_rotary_emb(q, freqs_cis)
        k = apply_rotary_emb(k, freqs_cis)

        # JAX dot product attention automatically does grouped-query attention when q is a multiple of kv.
        out = jax.nn.dot_product_attention(q, k, v, mask=mask)
        return self.o_proj(einops.rearrange(out, "b t n h -> b t (n h)"))


class Gemma3DecoderLayer(nnx.Module):
    def __init__(self, config: GemmaConfig, attn_type: AttentionType, rngs: nnx.Rngs):
        self.attn_type = attn_type
        self.sliding_window_size = config.sliding_window_size
        dtype = config.get_dtype()

        self.self_attn = GemmaAttention(
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            rngs=rngs,
            rms_norm_eps=config.rms_norm_eps,
            use_qk_norm=config.use_qk_norm,
            dtype=dtype,
        )
        self.mlp = GemmaMLP(config.hidden_size, config.intermediate_size, rngs=rngs, dtype=dtype)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(self, hidden_states, freqs_cis, mask, local_mask: jax.Array | None = None):
        if (
            self.attn_type == AttentionType.LOCAL_SLIDING
            and self.sliding_window_size is not None
            and local_mask is not None
        ):
            mask = local_mask

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, freqs_cis, mask=mask)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        return residual + hidden_states


class GemmaModel(nnx.Module):
    """Gemma model with a stack of alternating N local and 1 global attention decoder layers."""

    def __init__(self, config: GemmaConfig, rngs: nnx.Rngs, remat_policy: str | None = None):
        self.config = config
        self.vocab_size = config.vocab_size
        self.remat_policy = remat_policy

        self.layers = [
            Gemma3DecoderLayer(
                config,
                attn_type=config.attn_types[i % len(config.attn_types)]
                if config.attn_types is not None
                else AttentionType.GLOBAL,
                rngs=rngs,
            )
            for i in range(config.num_hidden_layers)
        ]
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self,
        hidden_states,
        freqs_cis,
        mask,
        local_mask,
        stop_layer_index: int | None = None,
        apply_final_norm: bool = True,
    ):
        layer_fn = Gemma3DecoderLayer.__call__
        if self.remat_policy is not None:
            policy = getattr(jax.checkpoint_policies, self.remat_policy)
            # Prevent compiler elimination of checkpoints in the unrolled decoder.
            layer_fn = nnx.remat(layer_fn, policy=policy)
        for i, layer in enumerate(self.layers):
            hidden_states = layer_fn(layer, hidden_states, freqs_cis[layer.attn_type], mask, local_mask)
            if stop_layer_index is not None and i >= stop_layer_index:
                break

        if apply_final_norm:
            hidden_states = self.norm(hidden_states)
        return hidden_states


class Gemma3ForMultimodalLM(nnx.Module):
    """Multimodal wrapper following ABC's Gemma3 implementation."""

    def __init__(
        self,
        config: GemmaConfig,
        rngs: nnx.Rngs,
        gemma_remat_policy: str | None = None,
        siglip_remat_policy: str | None = "nothing_saveable",
    ):
        """Initialize the text and vision stacks and non-trainable RoPE tables."""
        self.config = config
        self.dtype = config.get_dtype()

        self.tokenizer = Tokenizer(config.tokenizer)
        self.text_token_embedder = nnx.Embed(config.vocab_size, config.hidden_size, dtype=self.dtype, rngs=rngs)
        self.model = GemmaModel(config, rngs=rngs, remat_policy=gemma_remat_policy)
        self.siglip_vision_model = SigLIPVisionModel(
            config.vision_config, rngs=rngs, dtype_mm=str(self.dtype), remat_policy=siglip_remat_policy
        )
        self.mm_soft_embedding_norm = RMSNorm(config.vision_config.embedding_dim, eps=config.rms_norm_eps)
        self.mm_input_projection = Linear(
            config.vision_config.embedding_dim, config.hidden_size, dtype=self.dtype, rngs=rngs
        )
        self.local_freqs = Constant(
            precompute_rotary_freqs(
                config.head_dim,
                config.max_position_embeddings * 2,
                theta=config.rope_wave_length.get(AttentionType.LOCAL_SLIDING, 10_000),
            )
        )
        self.global_freqs = Constant(
            precompute_rotary_freqs(
                config.head_dim,
                config.max_position_embeddings * 2,
                theta=config.rope_wave_length.get(AttentionType.GLOBAL, 10_000),
                rope_scaling_factor=config.rope_scaling_factor,
            )
        )

    def encode_images(self, images):
        """Encode images of shape (B, H, W, C) as visual embeddings of shape (B, image_tokens, hidden_size)."""
        encoded = self.siglip_vision_model(images)
        return self.mm_input_projection(self.mm_soft_embedding_norm(encoded))

    def populate_image_embeddings(self, hidden_states, image_embeddings, input_token_ids):
        """Replace image placeholders with visual tokens in order within each example.

        hidden_states has shape (B, T, hidden_size), input_token_ids has shape (B, T), and image_embeddings has
        shape (B * num_images, image_tokens, hidden_size). Each example must contain num_images * image_tokens
        placeholders, ordered by image and then patch.
        """
        image_tokens = einops.rearrange(image_embeddings, "(b n) t d -> b (n t) d", b=input_token_ids.shape[0])
        image_tokens = image_tokens.astype(hidden_states.dtype)
        placeholders = input_token_ids == self.tokenizer.image_token_placeholder_id
        indices = jnp.maximum(jnp.cumsum(placeholders, axis=-1) - 1, 0)
        replacements = jnp.take_along_axis(image_tokens, indices[..., None], axis=1)
        return jnp.where(placeholders[..., None], replacements, hidden_states)

    def create_attention_mask(self, input_ids) -> tuple[jax.Array, jax.Array]:
        """Return global/local boolean masks of shape (B, 1, T, T).

        Attention is causal except within each contiguous image-placeholder block. Local attention also
        restricts how far back a token can attend, using the configured sliding window.
        """
        positions = jnp.arange(input_ids.shape[1])
        query_positions = positions[:, None]
        key_positions = positions[None, :]
        causal_mask = key_positions <= query_positions
        image_tokens = input_ids == self.tokenizer.image_token_placeholder_id
        previous = jnp.pad(image_tokens[:, :-1], ((0, 0), (1, 0)))
        boundaries = image_tokens & ~previous
        block_indices = jnp.cumsum(boundaries, axis=-1) * image_tokens
        image_mask = (block_indices[:, :, None] == block_indices[:, None, :]) & (block_indices[:, :, None] > 0)
        attention_mask = (causal_mask | image_mask)[:, None, :, :]
        local_window = key_positions > query_positions - self.config.sliding_window_size
        return attention_mask, attention_mask & local_window

    def __call__(
        self,
        input_token_ids: jax.Array,
        images: jax.Array | None = None,
        positions: jax.Array | None = None,
        padding_mask: jax.Array | None = None,
        stop_layer_index: int | None = None,
        apply_final_norm: bool = True,
    ):
        """Return multimodal hidden states of shape (B, T, hidden_size).

        Args:
            input_token_ids: Token IDs of shape (B, T), including image placeholders.
            images: Normalized images of shape (B, num_images, H, W, C), or None for text-only inputs.
            positions: Token positions of shape (T,) or (B, T). Defaults to consecutive positions starting at zero.
            padding_mask: Boolean array of shape (B, T), with True marking embeddings to zero before the text stack.
            stop_layer_index: Last decoder layer to run, inclusive. None runs every layer.
            apply_final_norm: Whether to apply the model's final RMSNorm.

        Returns:
            Hidden states for all input tokens, including padding positions.
        """
        hidden_states = self.text_token_embedder(input_token_ids)
        hidden_states *= jnp.asarray(self.config.hidden_size**0.5, dtype=hidden_states.dtype)
        if images is not None:
            flattened_images = einops.rearrange(images, "b n h w c -> (b n) h w c")
            image_embeddings = self.encode_images(flattened_images)
            hidden_states = self.populate_image_embeddings(hidden_states, image_embeddings, input_token_ids)
        if padding_mask is not None:
            hidden_states = jnp.where(padding_mask[..., None], 0.0, hidden_states)
        if positions is None:
            positions = jnp.arange(input_token_ids.shape[1])
        freqs_cis = {
            AttentionType.LOCAL_SLIDING: tuple(table[positions] for table in self.local_freqs.value),
            AttentionType.GLOBAL: tuple(table[positions] for table in self.global_freqs.value),
        }
        mask, local_mask = self.create_attention_mask(input_token_ids)
        return self.model(hidden_states, freqs_cis, mask, local_mask, stop_layer_index, apply_final_norm)
