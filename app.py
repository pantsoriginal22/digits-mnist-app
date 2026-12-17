from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path(__file__).resolve().parent / "modelMNIST.h5"

COLOR_MODES = (
    "Automático (detectar fondo)",
    "Estilo MNIST (fondo negro)",
    "Fondo claro (invertir)",
)


@st.cache_resource
def load_mnist_model(model_path: str) -> tf.keras.Model:
    """Carga el modelo Keras MNIST desde un archivo .h5."""
    return tf.keras.models.load_model(model_path, compile=False)


def preprocess_image(
    image: Image.Image, color_mode: str
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Preprocesa una imagen al formato esperado por el modelo MNIST.

    Convierte a escala de grises 28x28, invierte si corresponde para mantener
    dígito claro sobre fondo negro y escala los píxeles al rango [-0.5, 0.5]
    en un vector de 784 características (como en cuaderno2_ANN_MNIST.ipynb).
    """
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba)

    gray = image.convert("L")
    resample_filter = getattr(Image, "Resampling", Image).LANCZOS
    resized = gray.resize((28, 28), resample_filter)
    img_array = np.asarray(resized, dtype="float32")

    if color_mode == "Automático (detectar fondo)":
        border_pixels = np.concatenate(
            [
                img_array[0, :],
                img_array[-1, :],
                img_array[1:-1, 0],
                img_array[1:-1, -1],
            ]
        )
        inverted = float(np.mean(border_pixels)) > 127.0
    elif color_mode == "Fondo claro (invertir)":
        inverted = True
    else:
        inverted = False

    if inverted:
        img_array = 255.0 - img_array

    normalized = (img_array / 255.0) - 0.5
    model_input = normalized.reshape(1, 784)
    return model_input, img_array, inverted


def build_confidence_chart(
    confidences: np.ndarray, predicted_digit: int
) -> plt.Figure:
    """Genera una gráfica de barras con las confianzas por cada dígito (0-9)."""
    digits = np.arange(10)
    percentages = confidences * 100.0
    colors = [
        "#2563EB" if d == predicted_digit else "#94A3B8" for d in digits
    ]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(digits, percentages, color=colors, edgecolor="none", width=0.65)

    for bar, pct in zip(bars, percentages):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold" if pct == percentages[predicted_digit] else "normal",
        )

    ax.set_xticks(digits)
    ax.set_xticklabels([str(d) for d in digits])
    ax.set_ylim(0, 112)
    ax.set_xlabel("Dígito")
    ax.set_ylabel("Confianza (%)")
    ax.set_title("Confianza de predicción por dígito")
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Clasificador de Dígitos MNIST",
        page_icon="🔢",
        layout="centered",
    )

    st.title("🔢 Clasificador de Dígitos MNIST")
    st.write(
        "Sube la imagen de un dígito manuscrito (0 al 9) para predecirlo con "
        "la red neuronal entrenada (`modelMNIST.h5`) y visualizar las confianzas."
    )

    if not MODEL_PATH.exists():
        st.error(
            "No se encontró el archivo `modelMNIST.h5` en la raíz del proyecto. "
            "Exporta el modelo desde `cuaderno2_ANN_MNIST.ipynb` con "
            "`model.save('modelMNIST.h5')` o ejecuta `python train_model.py`."
        )
        st.stop()

    model = load_mnist_model(str(MODEL_PATH))

    uploaded_file = st.file_uploader(
        "Sube una imagen del dígito",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        help="Formatos soportados: PNG, JPG, JPEG, BMP, WEBP.",
    )

    color_mode = st.radio(
        "Modo de color de la imagen",
        options=COLOR_MODES,
        horizontal=True,
        help="MNIST usa dígito blanco sobre fondo negro. El modo automático invierte la imagen si detecta fondo claro.",
    )

    if uploaded_file is None:
        st.info("Selecciona o arrastra una imagen para comenzar la predicción.")
        return

    image = Image.open(uploaded_file)
    model_input, preview_28x28, was_inverted = preprocess_image(image, color_mode)

    predictions = model.predict(model_input, verbose=0)[0]
    predicted_digit = int(np.argmax(predictions))
    confidence_pct = float(predictions[predicted_digit]) * 100.0

    col_img, col_res = st.columns([1, 2], gap="large")

    with col_img:
        st.subheader("Imagen")
        st.image(image, caption="Imagen subida", use_container_width=True)
        st.image(
            preview_28x28.astype("uint8"),
            caption=(
                "Entrada 28×28 (invertida)"
                if was_inverted
                else "Entrada 28×28 (original)"
            ),
            use_container_width=True,
        )

    with col_res:
        st.subheader("Resultado")
        metric_col1, metric_col2 = st.columns(2)
        metric_col1.metric("Dígito predicho", str(predicted_digit))
        metric_col2.metric("Confianza", f"{confidence_pct:.2f}%")

        fig = build_confidence_chart(predictions, predicted_digit)
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Ver tabla de confianzas por dígito"):
        rows = [
            {"Dígito": d, "Confianza (%)": round(float(predictions[d]) * 100.0, 2)}
            for d in range(10)
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
