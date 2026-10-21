"""Shared networks: pixel encoder/decoder, MLP, and DrQ-style random-shift augmentation.

`ConvEncoder` and `ConvDecoder` follow the Dreamer 64x64 architecture. `depth` is the base
channel width: the encoder uses depth * (1, 2, 4, 8) channels and the decoder mirrors it.
Both accept arbitrary leading batch dimensions.
"""
import flax.linen as nn
import jax
import jax.numpy as jnp

IMG = 64  # image side; the conv stacks below are sized for 64x64


def _norm_act(x):
    return nn.silu(nn.LayerNorm()(x))


class ConvEncoder(nn.Module):
    """[..., 64, 64, 3] pixels in [0, 255] (uint8 or float) -> f32 [..., E], E = 32 * depth.

    Normalizes with x / 255 - 0.5, then four 4x4 stride-2 VALID convs (64 -> 31 -> 14 -> 6 -> 2),
    each followed by LayerNorm + SiLU, and flattens the final 2x2x(8*depth) map.
    """
    depth: int = 32

    @nn.compact
    def __call__(self, x):
        lead = x.shape[:-3]
        h = x.reshape((-1,) + x.shape[-3:]).astype(jnp.float32) / 255.0 - 0.5
        for mult in (1, 2, 4, 8):
            h = _norm_act(nn.Conv(self.depth * mult, (4, 4), strides=(2, 2), padding="VALID")(h))
        return h.reshape(lead + (-1,))


class ConvDecoder(nn.Module):
    """f32 [..., D] -> f32 [..., 64, 64, 3] (mean of the image in x / 255 - 0.5 space, linear output).

    Dense to a 1x1x(32*depth) map, then four transposed convs with kernels (5, 5, 6, 6) and
    stride 2 (1 -> 5 -> 13 -> 30 -> 64).
    """
    depth: int = 32

    @nn.compact
    def __call__(self, z):
        lead = z.shape[:-1]
        h = nn.Dense(32 * self.depth)(z.reshape((-1, z.shape[-1])))[:, None, None, :]
        for mult, k in ((4, 5), (2, 5), (1, 6)):
            h = _norm_act(nn.ConvTranspose(self.depth * mult, (k, k), strides=(2, 2), padding="VALID")(h))
        h = nn.ConvTranspose(3, (6, 6), strides=(2, 2), padding="VALID")(h)
        return h.reshape(lead + (IMG, IMG, 3))


class MLP(nn.Module):
    """`layers` hidden Dense(hidden) + LayerNorm + SiLU blocks, then a linear Dense(out)."""
    hidden: int
    layers: int
    out: int

    @nn.compact
    def __call__(self, x):
        for _ in range(self.layers):
            x = _norm_act(nn.Dense(self.hidden)(x))
        return nn.Dense(self.out)(x)


def random_shift(key, images, pad: int):
    """DrQ augmentation: replicate-pad by `pad` pixels, then crop back to the original size at an
    independent uniform random offset per image. images: [B, H, W, C] (any dtype)."""
    if pad == 0:
        return images
    b, h, w, c = images.shape
    padded = jnp.pad(images, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="edge")
    offsets = jax.random.randint(key, (b, 2), 0, 2 * pad + 1)

    def crop(img, off):
        return jax.lax.dynamic_slice(img, (off[0], off[1], 0), (h, w, c))

    return jax.vmap(crop)(padded, offsets)
