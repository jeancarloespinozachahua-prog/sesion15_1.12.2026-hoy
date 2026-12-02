"""
Entrena un clasificador TinyML para clasificar temperaturas.
0 = NORMAL (< 25.0 C) y 1 = ALERTA (>= 25.0 C).
"""

import os
import numpy as np
import tensorflow as tf


UMBRAL = 25.0
SEMILLA = 42


def main() -> None:
    np.random.seed(SEMILLA)
    tf.random.set_seed(SEMILLA)

    temperaturas = np.random.uniform(18.0, 32.0, size=4000).astype(np.float32)
    temperaturas = np.concatenate(
        [
            temperaturas,
            np.arange(20.0, 31.0, 0.25, dtype=np.float32),
            np.arange(22.0, 28.0, 0.1, dtype=np.float32),
            np.array([24.9, 25.0, 25.1, 25.3], dtype=np.float32),
        ]
    )
    etiquetas = (temperaturas >= UMBRAL).astype(np.float32)

    indices = np.arange(temperaturas.shape[0])
    np.random.shuffle(indices)
    corte = int(len(indices) * 0.8)
    entrenamiento = indices[:corte]
    evaluacion = indices[corte:]

    X_entrenamiento = (temperaturas[entrenamiento, np.newaxis] / 32.0)
    y_entrenamiento = etiquetas[entrenamiento, np.newaxis]
    X_evaluacion = (temperaturas[evaluacion, np.newaxis] / 32.0)
    y_evaluacion = etiquetas[evaluacion, np.newaxis]

    modelo = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(1,)),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    modelo.fit(
        X_entrenamiento,
        y_entrenamiento,
        epochs=80,
        batch_size=64,
        validation_data=(X_evaluacion, y_evaluacion),
        verbose=1,
    )

    perdida, precision = modelo.evaluate(X_evaluacion, y_evaluacion, verbose=0)
    print(f"Precision de evaluacion: {precision:.4f}")
    print(f"Perdida de evaluacion: {perdida:.4f}")

    conversion = tf.lite.TFLiteConverter.from_keras_model(modelo)
    conversion.optimizations = [tf.lite.Optimize.DEFAULT]
    modelo_tflite = conversion.convert()

    ruta = os.path.join(os.path.dirname(__file__), "modelo.tflite")
    with open(ruta, "wb") as archivo:
        archivo.write(modelo_tflite)

    print(f"Modelo generado: {ruta}")
    print(f"Tamano: {os.path.getsize(ruta)} bytes")


if __name__ == "__main__":
    main()
