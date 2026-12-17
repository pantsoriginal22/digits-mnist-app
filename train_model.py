from pathlib import Path

from tensorflow import keras
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

MODEL_PATH = Path(__file__).resolve().parent / "modelMNIST.h5"


def train_and_save() -> None:
    """Entrena la ANN sobre MNIST según cuaderno2_ANN_MNIST.ipynb y guarda modelMNIST.h5."""
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train = (x_train.astype("float32") / 255.0) - 0.5
    x_test = (x_test.astype("float32") / 255.0) - 0.5

    x_train = x_train.reshape(60000, 784)
    x_test = x_test.reshape(10000, 784)

    num_classes = 10
    y_train_cat = to_categorical(y_train, num_classes)
    y_test_cat = to_categorical(y_test, num_classes)

    model = Sequential(
        [
            Input(shape=(784,)),
            Dense(512, activation="relu"),
            Dense(256, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )

    model.fit(
        x_train,
        y_train_cat,
        batch_size=30,
        epochs=50,
        validation_data=(x_test, y_test_cat),
        verbose=1,
    )

    loss, accuracy = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"Pérdida en Test: {loss:.4f}")
    print(f"Precisión (Accuracy) en Test: {accuracy:.4f}")

    model.save(MODEL_PATH)
    print(f"Modelo guardado en: {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save()
