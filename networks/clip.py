import jax
from flax import nnx

CLIP_VISION_OUTPUT_DIM = 512


class CLIPBPETokenizer:
    pass


class CLIPQuickGeLU(nnx.Module):
    def __call__(self, x):
        return x * jax.nn.sigmoid(1.702 * x)


class CLIPTextBlock(nnx.Module):
    pass


class CLIPTextTower(nnx.Module):
    pass


class CLIPTextEmbedder(nnx.Module):
    pass


class CLIPResidualAttentionBlock(nnx.Module):
    pass


class CLIPVisualTower(nnx.Module):
    pass


class CLIPVisionBackbone(nnx.Module):
    pass
