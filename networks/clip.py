import gzip
import html
import pickle
from functools import lru_cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from utils.nnx_utils import module_jit
from utils.train_state import Constant, restore_model_state

SOT_TOKEN = "<|startoftext|>"
EOT_TOKEN = "<|endoftext|>"

# Common defaults for CLIP.
LayerNorm = partial(nnx.LayerNorm, epsilon=1e-5)


def _load_clip_text_deps():
    try:
        import ftfy
        import regex
    except ImportError as exc:
        raise RuntimeError(
            "CLIP text embedding requires the 'ftfy' and 'regex' packages. "
            "Run `uv sync` after pulling this version, or install them manually."
        ) from exc
    return ftfy, regex


@lru_cache()
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _get_pairs(word):
    return set(zip(word, word[1:]))


class CLIPBPETokenizer:
    """Small copy of OpenAI CLIP's BPE tokenizer, scoped to text encoding."""

    def __init__(self, bpe_path):
        _ftfy, regex = _load_clip_text_deps()
        self.ftfy = _ftfy
        self.regex = regex

        # Load ordered merge rules and build the vocabulary in pretrained token-ID order.
        with gzip.open(bpe_path, "rt", encoding="utf-8") as f:
            merges = [tuple(line.split()) for line in f.read().split("\n")[1 : 49152 - 256 - 2 + 1]]
        self.byte_encoder = _bytes_to_unicode()
        vocab = list(self.byte_encoder.values())
        vocab = vocab + [v + "</w>" for v in vocab]
        for merge in merges:
            vocab.append("".join(merge))
        vocab.extend([SOT_TOKEN, EOT_TOKEN])
        self.encoder = {v: i for i, v in enumerate(vocab)}

        # Prioritize lower-ranked merges and cache results, preserving special tokens.
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.cache = {SOT_TOKEN: SOT_TOKEN, EOT_TOKEN: EOT_TOKEN}

        # Split text into special tokens, contractions, letter runs, single digits, and punctuation runs.
        self.pat = regex.compile(
            r"<\|startoftext\|>|<\|endoftext\|>|\'s|\'t|\'re|\'ve|\'m|\'ll|\'d|"
            r"[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
            regex.IGNORECASE,
        )

    def _basic_clean(self, text):
        return html.unescape(html.unescape(self.ftfy.fix_text(text))).strip()

    def _whitespace_clean(self, text):
        return self.regex.sub(r"\s+", " ", text).strip()

    def bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = _get_pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                if word[j] == first and j < len(word) - 1 and word[j + 1] == second:
                    new_word.append(first + second)
                    i = j + 2
                else:
                    new_word.append(word[j])
                    i = j + 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        out = " ".join(word)
        self.cache[token] = out
        return out

    def encode(self, text):
        text = self._whitespace_clean(self._basic_clean(text)).lower()
        tokens = []
        for token in self.regex.findall(self.pat, text):
            token = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            tokens.extend(self.encoder[piece] for piece in self.bpe(token).split(" "))
        return tokens


class CLIPQuickGeLU(nnx.Module):
    def __call__(self, x):
        return x * jax.nn.sigmoid(1.702 * x)


class CLIPTextBlock(nnx.Module):
    def __init__(self, width: int, heads: int, mask: jax.Array, rngs: nnx.Rngs):
        self.attn = nnx.MultiHeadAttention(num_heads=heads, in_features=width, rngs=rngs)
        self.ln_1 = LayerNorm(width, rngs=rngs)
        self.mlp = nnx.Sequential(
            nnx.Linear(width, width * 4, rngs=rngs),
            CLIPQuickGeLU(),
            nnx.Linear(width * 4, width, rngs=rngs),
        )
        self.ln_2 = LayerNorm(width, rngs=rngs)
        self.mask = Constant(mask)

    def __call__(self, x):
        x_ln = self.ln_1(x)
        x = x + self.attn(x_ln, mask=self.mask.value, decode=False)
        x = x + self.mlp(self.ln_2(x))
        return x


class CLIPTextTower(nnx.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        width: int,
        layers: int,
        heads: int,
        embed_dim: int,
        rngs: nnx.Rngs,
    ):
        self.layers = layers
        self.context_length = context_length
        self.token_embedding = nnx.Embed(vocab_size, width, rngs=rngs)
        self.positional_embedding = nnx.Param(jnp.empty((context_length, width)))
        mask = jnp.tril(jnp.ones((context_length, context_length), dtype=bool))

        # Initialize stacked CLIP blocks.
        @nnx.split_rngs(splits=layers)
        @nnx.vmap(in_axes=(0,), out_axes=0)
        def create_stacked_blocks(init_rngs: nnx.Rngs):
            return CLIPTextBlock(width, heads, mask, rngs=init_rngs)

        self.blocks = create_stacked_blocks(rngs)
        self.ln_final = LayerNorm(width, rngs=rngs)
        self.text_projection = nnx.Param(jnp.empty((width, embed_dim)))

    def __call__(self, text):
        x = self.token_embedding(text) + self.positional_embedding

        # Scan over stacked Transformer blocks.
        graphdef, state = nnx.split(self.blocks)

        def scan_fn(x, block_state):
            block = nnx.merge(graphdef, block_state)
            return block(x), None

        x, _ = jax.lax.scan(scan_fn, x, state, length=self.layers)
        x = self.ln_final(x)
        return x[jnp.arange(x.shape[0]), text.argmax(axis=-1)] @ self.text_projection


class CLIPTextEmbedder(nnx.Module):
    """Load and wrap the CLIP tokenizer and text tower."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        bpe_path: str | Path,
        device: jax.Device | None = None,
    ):
        """Load a converted NNX checkpoint and BPE vocabulary on the chosen device."""
        self.device = jax.devices("cpu")[0] if device is None else device
        self.tokenizer = CLIPBPETokenizer(Path(bpe_path).expanduser())
        with Path(checkpoint_path).expanduser().open("rb") as checkpoint_file:
            checkpoint = pickle.load(checkpoint_file)
        self.config = checkpoint["model_config"]
        with jax.default_device(self.device):
            self.model = nnx.eval_shape(lambda: CLIPTextTower(**self.config, rngs=nnx.Rngs(0)))
            restore_model_state(self.model, checkpoint["state"])
            nnx.update(self.model, jax.device_put(nnx.state(self.model), self.device))
        self.model.eval()
        self._encode = module_jit(self.model.__call__)
        self._cache = {}

    def encode(self, texts):
        """Return cached, normalized float32 NumPy embeddings in prompt order."""
        if isinstance(texts, str):
            texts = [texts]
        else:
            texts = list(texts)
        if not texts:
            return np.empty((0, self.config["embed_dim"]), dtype=np.float32)
        fresh = [text for text in dict.fromkeys(texts) if text not in self._cache]
        if fresh:
            context = np.zeros((len(fresh), self.model.context_length), dtype=np.int32)
            for index, text in enumerate(fresh):
                token_ids = [
                    self.tokenizer.encoder[SOT_TOKEN],
                    *self.tokenizer.encode(text),
                    self.tokenizer.encoder[EOT_TOKEN],
                ]
                if len(token_ids) > self.model.context_length:
                    raise RuntimeError(
                        f"Input {text!r} is too long for CLIP context length {self.model.context_length}"
                    )
                context[index, : len(token_ids)] = token_ids
            features = np.asarray(jax.device_get(self._encode(jax.device_put(context, self.device))))
            features = features / np.linalg.norm(features, axis=-1, keepdims=True)
            for text, feature in zip(fresh, features):
                self._cache[text] = feature
        return np.stack([self._cache[text] for text in texts])


# CLIP ViT-B/16 vision encoder.
CLIP_VISION_OUTPUT_DIM = 512


class CLIPResidualAttentionBlock(nnx.Module):
    def __init__(self, width: int, heads: int, rngs: nnx.Rngs):
        self.attn = nnx.MultiHeadAttention(num_heads=heads, in_features=width, rngs=rngs)
        self.ln_1 = LayerNorm(width, rngs=rngs)
        self.mlp = nnx.Sequential(
            nnx.Linear(width, width * 4, rngs=rngs),
            CLIPQuickGeLU(),
            nnx.Linear(width * 4, width, rngs=rngs),
        )
        self.ln_2 = LayerNorm(width, rngs=rngs)

    def __call__(self, x):
        x = x + self.attn(self.ln_1(x), decode=False)
        x = x + self.mlp(self.ln_2(x))
        return x


class CLIPVisualTower(nnx.Module):
    pass


class CLIPVisionBackbone(nnx.Module):
    pass
