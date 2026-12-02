"""
Panel visual de monitoreo de temperatura con OpenCV y TensorFlow Lite.
"""

import argparse
import os
import sys
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf


UMBRAL = 25.0
ZONAS_VALIDAS = ("Recepcion", "Almacenamiento", "Despacho")


def cargar_interprete():
    ruta = os.path.join(os.path.dirname(__file__), "modelo.tflite")
    if not os.path.exists(ruta):
        raise FileNotFoundError(
            "No existe modelo.tflite. Ejecuta primero: python entrenar.py"
        )
    interprete = tf.lite.Interpreter(model_path=ruta)
    interprete.allocate_tensors()
    return interprete


def predecir(interprete, temperatura):
    entrada = interprete.get_input_details()[0]
    salida = interprete.get_output_details()[0]
    tensor_entrada = np.array([[temperatura / 32.0]], dtype=entrada["dtype"])
    interprete.set_tensor(entrada["index"], tensor_entrada)
    interprete.invoke()
    puntaje = float(interprete.get_tensor(salida["index"])[0][0])
    estado = "ALERTA" if puntaje >= 0.5 else "NORMAL"
    return puntaje, estado


def _texto(panel, contenido, posicion, escala, color, grosor=1):
    cv2.putText(
        panel, str(contenido), posicion, cv2.FONT_HERSHEY_SIMPLEX,
        escala, color, grosor, cv2.LINE_AA
    )


def _tarjeta(panel, esquina_inicio, esquina_fin, color, radio=16):
    x1, y1 = esquina_inicio
    x2, y2 = esquina_fin
    radio = min(radio, (x2 - x1) // 2, (y2 - y1) // 2)
    cv2.rectangle(panel, (x1 + radio, y1), (x2 - radio, y2), color, -1, cv2.LINE_AA)
    cv2.rectangle(panel, (x1, y1 + radio), (x2, y2 - radio), color, -1, cv2.LINE_AA)
    for centro in (
        (x1 + radio, y1 + radio), (x2 - radio, y1 + radio),
        (x1 + radio, y2 - radio), (x2 - radio, y2 - radio)
    ):
        cv2.circle(panel, centro, radio, color, -1, cv2.LINE_AA)


def _temperatura_grande(panel, temperatura, x, y, color):
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    valor = f"{temperatura:.1f}"
    escala = 2.65
    grosor = 4
    _texto(panel, valor, (x, y), escala, color, grosor)
    (ancho_texto, alto_texto), _ = cv2.getTextSize(valor, fuente, escala, grosor)
    centro_grado = (x + ancho_texto + 14, y - alto_texto + 9)
    cv2.circle(panel, centro_grado, 8, color, 3, cv2.LINE_AA)
    _texto(panel, "C", (centro_grado[0] + 20, y), 2.0, color, 4)


def dibujar_panel(zona, temperatura, puntaje, estado):
    ancho, alto = 1120, 640
    fondo = (242, 246, 250)
    panel = np.full((alto, ancho, 3), fondo, dtype=np.uint8)
    azul_noche = (35, 44, 62)
    azul = (214, 126, 35)
    texto = (43, 55, 72)
    tenue = (111, 126, 145)
    blanco = (255, 255, 255)
    verde = (55, 151, 94)
    rojo = (62, 70, 210)

    cv2.rectangle(panel, (0, 0), (ancho, 106), azul_noche, -1)
    _tarjeta(panel, (42, 25), (83, 80), azul, 12)
    cv2.line(panel, (63, 37), (63, 62), blanco, 4, cv2.LINE_AA)
    cv2.circle(panel, (63, 67), 7, blanco, -1, cv2.LINE_AA)
    _texto(panel, "MONITOR DE TEMPERATURA", (102, 54), 1.0, blanco, 2)
    _texto(panel, "PIAD-530  /  CLASIFICACION LOCAL", (103, 80), 0.43, (195, 207, 222), 1)

    _tarjeta(panel, (850, 32), (1075, 75), (53, 65, 84), 18)
    cv2.circle(panel, (875, 53), 5, (135, 178, 226), -1, cv2.LINE_AA)
    _texto(panel, "LECTURA ANALIZADA", (890, 58), 0.43, (228, 236, 245), 1)

    _tarjeta(panel, (40, 132), (675, 520), blanco, 18)
    _tarjeta(panel, (700, 132), (1080, 520), blanco, 18)

    _texto(panel, "LECTURA ACTUAL", (78, 177), 0.48, tenue, 1)
    _texto(panel, "ZONA", (78, 222), 0.46, tenue, 1)
    _texto(panel, zona.upper(), (78, 262), 0.88, texto, 2)
    _texto(panel, "TEMPERATURA MEDIDA", (78, 307), 0.46, tenue, 1)
    color_temperatura = rojo if estado == "ALERTA" else azul
    _temperatura_grande(panel, temperatura, 78, 382, color_temperatura)

    barra_x, barra_y, barra_ancho, barra_alto = 80, 431, 545, 11
    cv2.rectangle(panel, (barra_x, barra_y), (barra_x + barra_ancho, barra_y + barra_alto), (226, 232, 239), -1)
    proporcion = max(0.0, min(1.0, temperatura / 40.0))
    cv2.rectangle(
        panel, (barra_x, barra_y),
        (barra_x + int(barra_ancho * proporcion), barra_y + barra_alto),
        color_temperatura, -1
    )
    x_umbral = barra_x + int(barra_ancho * max(0.0, min(1.0, UMBRAL / 40.0)))
    cv2.line(panel, (x_umbral, barra_y - 8), (x_umbral, barra_y + barra_alto + 9), rojo, 2, cv2.LINE_AA)
    _texto(panel, "0 C", (barra_x, 468), 0.38, tenue, 1)
    _texto(panel, "40 C", (barra_x + barra_ancho - 42, 468), 0.38, tenue, 1)
    _texto(panel, f"Umbral de alerta: {UMBRAL:.1f} C", (78, 493), 0.48, texto, 1)

    es_alerta = estado == "ALERTA"
    color_estado = rojo if es_alerta else verde
    fondo_estado = (239, 238, 255) if es_alerta else (232, 247, 238)
    _texto(panel, "EVALUACION", (735, 177), 0.48, tenue, 1)
    _tarjeta(panel, (730, 195), (1050, 279), fondo_estado, 14)
    cv2.circle(panel, (766, 237), 8, color_estado, -1, cv2.LINE_AA)
    _texto(panel, estado, (790, 249), 1.0, color_estado, 2)
    descripcion = "Supera el limite permitido." if es_alerta else "Dentro del limite establecido."
    _texto(panel, descripcion, (735, 310), 0.53, texto, 1)
    _texto(panel, "PUNTAJE DEL MODELO", (735, 359), 0.43, tenue, 1)
    _texto(panel, f"{puntaje * 100:.1f} / 100", (735, 395), 0.75, texto, 2)

    barra_modelo_x, barra_modelo_y, barra_modelo_ancho = 735, 414, 315
    cv2.rectangle(
        panel, (barra_modelo_x, barra_modelo_y),
        (barra_modelo_x + barra_modelo_ancho, barra_modelo_y + 9), (226, 232, 239), -1
    )
    cv2.rectangle(
        panel, (barra_modelo_x, barra_modelo_y),
        (barra_modelo_x + int(barra_modelo_ancho * max(0.0, min(1.0, puntaje))), barra_modelo_y + 9),
        color_estado, -1
    )
    _texto(panel, "Corte de decision: 50 / 100", (735, 450), 0.43, tenue, 1)
    _texto(panel, f"Regla operativa: alerta desde {UMBRAL:.1f} C", (735, 486), 0.43, texto, 1)

    cv2.line(panel, (42, 554), (1078, 554), (219, 226, 235), 1, cv2.LINE_AA)
    _texto(panel, "FECHA Y HORA DE LA LECTURA", (48, 584), 0.38, tenue, 1)
    _texto(panel, datetime.now().strftime("%d/%m/%Y  %H:%M:%S"), (48, 612), 0.53, texto, 1)
    _texto(panel, "Presiona Q o ESC para cerrar", (823, 606), 0.43, tenue, 1)
    return panel


def probar_sistema(interprete):
    pruebas = [23.0, 24.9, 25.0, 25.1, 25.3]
    print("\nPRUEBA DE CINCO LECTURAS")
    print("-" * 64)
    print(f"{'Temperatura':>12} {'Esperado':>12} {'Puntaje':>12} {'Estado':>12}")
    print("-" * 64)
    for temperatura in pruebas:
        esperado = "ALERTA" if temperatura >= UMBRAL else "NORMAL"
        puntaje, estado = predecir(interprete, temperatura)
        print(
            f"{temperatura:10.1f} C {esperado:>12} "
            f"{puntaje:12.4f} {estado:>12}"
        )


def main():
    parser = argparse.ArgumentParser(description="Monitor de temperatura")
    parser.add_argument("--zona", default="Almacenamiento", choices=ZONAS_VALIDAS)
    parser.add_argument("--temperatura", type=float)
    parser.add_argument("--pruebas", action="store_true")
    args = parser.parse_args()

    try:
        interprete = cargar_interprete()
    except FileNotFoundError as error:
        print(error)
        sys.exit(1)

    if args.pruebas:
        probar_sistema(interprete)
        return

    temperatura = args.temperatura
    if temperatura is None:
        try:
            entrada = input("Ingrese temperatura simulada (C): ").strip().replace(",", ".")
            temperatura = float(entrada)
        except (ValueError, EOFError):
            print("Temperatura invalida.")
            sys.exit(1)

    if not np.isfinite(temperatura) or not -50 <= temperatura <= 100:
        print("La temperatura debe estar entre -50.0 C y 100.0 C.")
        sys.exit(1)

    puntaje, estado = predecir(interprete, temperatura)
    esperado = "ALERTA" if temperatura >= UMBRAL else "NORMAL"
    print(
        f"Zona: {args.zona} | Temperatura: {temperatura:.1f} C "
        f"| Esperado: {esperado} | Puntaje: {puntaje:.4f} | Estado: {estado}"
    )

    panel = dibujar_panel(args.zona, temperatura, puntaje, estado)
    cv2.namedWindow("Monitor de Temperatura", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Monitor de Temperatura", 1120, 640)
    cv2.imshow("Monitor de Temperatura", panel)
    cv2.setWindowProperty(
        "Monitor de Temperatura", cv2.WND_PROP_TOPMOST, 1
    )
    while True:
        tecla = cv2.waitKey(20) & 0xFF
        if tecla in (27, ord("q"), ord("Q")):
            break
        if cv2.getWindowProperty("Monitor de Temperatura", cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
