"""
Facial-expression CNN used in the MSc thesis
"Development of a system for evaluating the effectiveness of lecture sessions"
(MIREA – Russian Technological University, 2023).

Rebuilt from the layer table and hyperparameter sheet in the thesis
(8 convolutional layers, 5,905,863 parameters in total).

Input : 48x48 grayscale face crop
Output: probabilities for 7 emotions
"""

from tensorflow import keras
from tensorflow.keras import layers, regularizers

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# Hyperparameters from the thesis
L2 = 0.01
DROPOUT = 0.2
INIT = "he_normal"
LEARNING_RATE = 0.001


def _conv(filters, padding="same", **kwargs):
    return layers.Conv2D(
        filters, (3, 3),
        padding=padding,
        activation="relu",
        kernel_initializer=INIT,
        kernel_regularizer=regularizers.l2(L2),
        **kwargs,
    )


def build_model(num_classes: int = 7) -> keras.Model:
    model = keras.Sequential(name="thesis_emotion_cnn")
    model.add(keras.Input(shape=(48, 48, 1)))

    # Block 1: 48x48 -> 46x46 (first conv uses 'valid' padding) -> 23x23
    model.add(_conv(64, padding="valid"))
    model.add(_conv(64))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(DROPOUT))

    # Block 2: 23x23 -> 11x11
    model.add(_conv(128))
    model.add(layers.BatchNormalization())
    model.add(_conv(128))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(DROPOUT))

    # Block 3: 11x11 -> 5x5
    model.add(_conv(256))
    model.add(layers.BatchNormalization())
    model.add(_conv(256))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(DROPOUT))

    # Block 4: 5x5 -> 2x2
    model.add(_conv(512))
    model.add(layers.BatchNormalization())
    model.add(_conv(512))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(DROPOUT))

    # Classifier head: 2x2x512 = 2048 features
    model.add(layers.Flatten())
    model.add(layers.Dense(512, activation="relu", kernel_initializer=INIT))
    model.add(layers.Dropout(DROPOUT))
    model.add(layers.Dense(256, activation="relu", kernel_initializer=INIT))
    model.add(layers.Dropout(DROPOUT))
    model.add(layers.Dense(128, activation="relu", kernel_initializer=INIT))
    model.add(layers.Dropout(DROPOUT))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    m = build_model()
    m.summary()  # Total params should be 5,905,863
