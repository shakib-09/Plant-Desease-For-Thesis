"""Single forward/backward pass that returns class probabilities AND a Grad-CAM heatmap.

The heatmap averages Grad-CAM from the three backbones (computed on the fused logits),
so it shows which leaf regions drove the *ensemble's* decision. Logits are used instead of
softmax probabilities so the map does not vanish when the model is ~100% confident.
"""
import numpy as np
import tensorflow as tf
from matplotlib import colormaps
from model_def import PREP, IMG_SIZE


def explain(ens, x):
    """x: float32 array/tensor (1, 224, 224, 3), pixel range 0-255."""
    x = tf.convert_to_tensor(x, dtype=tf.float32)
    with tf.GradientTape() as tape:
        fmaps, pooled = [], []
        for n in ens.names:
            fm = ens.bases[n](PREP[n](x), training=False)
            tape.watch(fm)
            fmaps.append(fm)
            pooled.append(tf.reduce_mean(fm, axis=[1, 2]))
        h = tf.concat(pooled, axis=-1)
        for layer in ens.head_hidden:
            h = layer(h)                                  # inference mode (no dropout, BN moving stats)
        logits = tf.matmul(h, ens.head_out.kernel) + ens.head_out.bias
        idx = int(tf.argmax(logits[0]))
        score = logits[0, idx]
    grads = tape.gradient(score, fmaps)

    cams = []
    for fm, g in zip(fmaps, grads):
        w = tf.reduce_mean(g, axis=[1, 2], keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(w * fm, axis=-1))[0]
        cam = cam / (tf.reduce_max(cam) + 1e-8)
        cam = tf.image.resize(cam[..., None], (IMG_SIZE, IMG_SIZE))[..., 0]
        cams.append(cam.numpy())
    cam = np.mean(cams, axis=0)
    cam = cam / (cam.max() + 1e-8)
    probs = tf.nn.softmax(logits)[0].numpy()
    return probs, cam


def overlay(img_uint8, cam, alpha=0.45):
    heat = (colormaps["jet"](cam)[..., :3] * 255).astype("uint8")
    return (img_uint8 * (1 - alpha) + heat * alpha).astype("uint8")
