"""Model A: the notebook's small Keras Transformer, and seeding for every framework."""

from __future__ import annotations

import os
import random

import numpy as np

from .text import MAXLEN


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, TensorFlow/Keras and PyTorch (GPU kernels stay nondeterministic)."""
    random.seed(seed)
    np.random.seed(seed)
    import keras

    keras.utils.set_random_seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def build_transformer(
    vocab_size: int,
    maxlen: int = MAXLEN,
    embed_dim: int = 64,
    intermediate_dim: int = 256,
    num_heads: int = 2,
    dropout: float = 0.1,
    learning_rate: float = 1e-4,
):
    """The notebook's ``build_transformer()``: token + position embedding, one Transformer
    encoder block, mean pooling, dropout, softmax over the three classes."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import keras
    import keras_hub

    inputs = keras.Input(shape=(maxlen,), dtype="int32")
    x = keras_hub.layers.TokenAndPositionEmbedding(
        vocabulary_size=vocab_size, sequence_length=maxlen, embedding_dim=embed_dim
    )(inputs)
    x = keras_hub.layers.TransformerEncoder(
        intermediate_dim=intermediate_dim, num_heads=num_heads, dropout=dropout
    )(x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(3, activation="softmax")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="model_a")
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        metrics=["accuracy"],
    )
    return model
