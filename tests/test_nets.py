import jax
import jax.numpy as jnp
import numpy as np

from bcwm.nets import MLP, ConvDecoder, ConvEncoder, random_shift


def test_encoder_decoder_shapes():
    key = jax.random.PRNGKey(0)
    x = jnp.asarray(np.random.default_rng(0).integers(0, 256, (2, 3, 64, 64, 3), dtype=np.uint8))
    enc = ConvEncoder(depth=4)
    params = enc.init(key, x)
    z = enc.apply(params, x)
    assert z.dtype == jnp.float32
    assert z.shape[:2] == (2, 3) and z.ndim == 3
    dec = ConvDecoder(depth=4)
    dparams = dec.init(key, z)
    y = dec.apply(dparams, z)
    assert y.shape == (2, 3, 64, 64, 3) and y.dtype == jnp.float32


def test_encoder_handles_any_leading_dims_consistently():
    key = jax.random.PRNGKey(1)
    x = jnp.asarray(np.random.default_rng(1).integers(0, 256, (6, 64, 64, 3), dtype=np.uint8))
    enc = ConvEncoder(depth=4)
    params = enc.init(key, x)
    flat = enc.apply(params, x)
    nested = enc.apply(params, x.reshape(2, 3, 64, 64, 3))
    single = enc.apply(params, x[0])
    assert flat.ndim == 2 and single.shape == flat.shape[1:]
    np.testing.assert_allclose(nested.reshape(flat.shape), flat, atol=1e-5)
    np.testing.assert_allclose(single, flat[0], atol=1e-5)


def test_encoder_depth_controls_width():
    x = jnp.zeros((1, 64, 64, 3), jnp.uint8)
    sizes = []
    for depth in (2, 4):
        enc = ConvEncoder(depth=depth)
        sizes.append(enc.apply(enc.init(jax.random.PRNGKey(0), x), x).shape[-1])
    assert sizes[1] == 2 * sizes[0]


def test_encoder_normalizes_pixels():
    x = jnp.zeros((1, 64, 64, 3), jnp.uint8)
    enc = ConvEncoder(depth=2)
    params = enc.init(jax.random.PRNGKey(0), x)
    # uint8 and the equivalent float input in [0, 255] give the same features
    np.testing.assert_allclose(enc.apply(params, x), enc.apply(params, x.astype(jnp.float32)), atol=1e-6)


def test_mlp_shape():
    mlp = MLP(hidden=8, layers=2, out=3)
    x = jnp.ones((5, 7))
    assert mlp.apply(mlp.init(jax.random.PRNGKey(0), x), x).shape == (5, 3)


def test_random_shift_preserves_shape_and_changes_pixels():
    imgs = jnp.asarray(np.random.default_rng(2).integers(0, 256, (8, 64, 64, 3), dtype=np.uint8))
    out = random_shift(jax.random.PRNGKey(0), imgs, pad=4)
    assert out.shape == imgs.shape and out.dtype == imgs.dtype
    assert not np.array_equal(np.asarray(out), np.asarray(imgs))
    # every output is a pure translation of its input, by at most pad pixels
    ref = np.pad(np.asarray(imgs), ((0, 0), (4, 4), (4, 4), (0, 0)), mode="edge")
    for i in range(8):
        assert any(
            np.array_equal(np.asarray(out[i]), ref[i, dy:dy + 64, dx:dx + 64])
            for dy in range(9) for dx in range(9)
        )


def test_random_shift_zero_pad_is_identity_and_float_ok():
    imgs = jnp.asarray(np.random.default_rng(3).random((2, 64, 64, 3)), jnp.float32)
    np.testing.assert_array_equal(random_shift(jax.random.PRNGKey(0), imgs, pad=0), imgs)
    assert random_shift(jax.random.PRNGKey(0), imgs, pad=4).dtype == jnp.float32
