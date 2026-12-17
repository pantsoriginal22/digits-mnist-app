# digits-mnist-app

Aplicación web con **Streamlit** para clasificar dígitos manuscritos (`0`–`9`) usando la red neuronal entrenada sobre MNIST (`modelMNIST.h5`) del cuaderno `cuaderno2_ANN_MNIST.ipynb`.

## Estructura del proyecto

- `app.py`: aplicación Streamlit con selector para subir la imagen del dígito, preprocesamiento compatible con el entrenamiento (`28×28`, escala de grises, normalización `[-0.5, 0.5]`, vector de `784`) y gráfica de barras con las confianzas por clase.
- `requirements.txt`: dependencias necesarias (`streamlit`, `tensorflow`, `numpy`, `pillow`, `matplotlib`).
- `train_model.py`: script opcional para entrenar y exportar `modelMNIST.h5` replicando `cuaderno2_ANN_MNIST.ipynb`.
- `cuaderno2_ANN_MNIST.ipynb`: cuaderno base original.
- `modelMNIST.h5`: modelo Keras entrenado (debe ubicarse en la raíz del repositorio antes de ejecutar o subir a GitHub).

## Cómo generar `modelMNIST.h5`

Como `cuaderno2_ANN_MNIST.ipynb` no guardaba el archivo `.h5` al final, puedes obtener `modelMNIST.h5` de cualquiera de estas dos formas:

1. **Desde Google Colab (en tu cuaderno):** añade y ejecuta una celda al final de `cuaderno2_ANN_MNIST.ipynb`:
   ```python
   model.save("modelMNIST.h5")
   ```
   y descarga `modelMNIST.h5` a la raíz de esta carpeta (`digits-mnist-app/`).
2. **En local (con Python 3.10–3.13 y TensorFlow instalado):**
   ```bash
   pip install -r requirements.txt
   python train_model.py
   ```

## Ejecución local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publicación en GitHub desde VS Code

1. Asegúrate de tener `modelMNIST.h5` en la raíz del repositorio.
2. En VS Code, abre la vista **Control de código fuente** (`Ctrl+Shift+G`), haz stage de todos los archivos y crea el primer commit.
3. Pulsa **Publicar rama** (*Publish Branch*) y crea el repositorio `digits-mnist-app` en tu cuenta de GitHub.
