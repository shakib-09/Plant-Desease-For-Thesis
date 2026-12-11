"""Rebuilds the trained ensemble architecture (no internet needed) and loads the saved weights.

The architecture here MUST stay identical to section 11 of the Kaggle notebook,
otherwise ensemble.weights.h5 will not load correctly.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
import keras
from keras import layers
from keras.applications import resnet50, efficientnet, mobilenet_v2

IMG_SIZE = 224
MODEL_NAMES = ["ResNet50", "EfficientNetB4", "MobileNetV2"]


def prep_resnet(x):    return resnet50.preprocess_input(x)
def prep_effnet(x):    return x                      # EfficientNet rescales internally (expects 0-255)
def prep_mobilenet(x): return mobilenet_v2.preprocess_input(x)

PREP = {"ResNet50": prep_resnet, "EfficientNetB4": prep_effnet, "MobileNetV2": prep_mobilenet}


def _backbone(name):
    kw = dict(include_top=False, weights=None, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    return {"ResNet50": resnet50.ResNet50,
            "EfficientNetB4": efficientnet.EfficientNetB4,
            "MobileNetV2": mobilenet_v2.MobileNetV2}[name](**kw)


class Ensemble:
    def __init__(self, full, bases, head):
        self.full, self.bases, self.head = full, bases, head
        self.names = MODEL_NAMES
        # head layers without the InputLayer, and the final softmax Dense (used for Grad-CAM on logits)
        hl = [l for l in head.layers if not isinstance(l, layers.InputLayer)]
        self.head_hidden, self.head_out = hl[:-1], hl[-1]


def build_ensemble(n_classes):
    bases = {n: _backbone(n) for n in MODEL_NAMES}
    head = keras.Sequential([
        layers.Input((2048 + 1792 + 1280,)),
        layers.Dense(512, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(n_classes, activation="softmax"),
    ], name="fusion_head")
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image_0_255")
    feats = []
    for n in MODEL_NAMES:
        x = layers.Lambda(PREP[n])(inp)
        feats.append(layers.GlobalAveragePooling2D()(bases[n](x, training=False)))
    full = keras.Model(inp, head(layers.Concatenate()(feats)), name="plant_ensemble")
    return Ensemble(full, bases, head)


def load_ensemble(n_classes, weights_path):
    ens = build_ensemble(n_classes)
    ens.full.load_weights(weights_path)
    return ens
