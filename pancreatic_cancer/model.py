"""Build the 3D convolutional classifier."""

from .data import CLASS_NAMES, INPUT_SHAPE


def build_model():
    from tensorflow import keras

    layers = keras.layers
    model = keras.Sequential([
        keras.Input(shape=INPUT_SHAPE),
        layers.Conv3D(16, kernel_size=3, activation="relu"),
        layers.MaxPooling3D(pool_size=2),
        layers.Conv3D(16, kernel_size=3, activation="relu"),
        layers.MaxPooling3D(pool_size=2),
        layers.Flatten(),
        layers.Dense(24, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(len(CLASS_NAMES), activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
