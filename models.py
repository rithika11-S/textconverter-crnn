import tensorflow as tf
from tensorflow.keras import layers, models

def build_crnn(num_chars):
    """
    CRNN Model for Handwritten Text Recognition
    Input  : (32, 128, 1) grayscale image
    Output : sequence of character probabilities
    """

    # Input layer
    inputs = layers.Input(shape=(32, 128, 1), name="image")

    # ---------------- CNN PART ----------------
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)   # (16, 64)

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)   # (8, 32)

    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 1))(x)   # (4, 32)

    # ---------------- RNN PART ----------------
    # Convert CNN feature maps to sequences
    x = layers.Reshape(target_shape=(32, -1))(x)

    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True)
    )(x)

    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True)
    )(x)

    # ---------------- OUTPUT ----------------
    outputs = layers.Dense(
        num_chars + 1, activation="softmax", name="char_probabilities"
    )(x)

    model = models.Model(inputs, outputs)
    return model


# ---------------- TEST MODEL ----------------
if __name__ == "__main__":
    NUM_CHARS = 54  # from vocab.py
    model = build_crnn(NUM_CHARS)
    model.summary()
