# ThermaControl: Monitor de Temperatura

Proyecto profesional PIAD-530 con panel OpenCV, clasificación TinyML y tablero web.

## Inicio rápido

Desde la carpeta `MonitorTemperatura`:

```powershell
cd "C:\Users\ESTUDIANTE\Desktop\sesion15_1.12.2026 hoy\MonitorTemperatura"
python .\entrenar.py
python .\monitor.py --pruebas
Start-Process .\index.html
```

En PowerShell, ejecuta los scripts con `python .\archivo.py`; no escribas solamente
el nombre del archivo.

## Operaciones principales

Entrenar y generar el modelo:

```powershell
python .\entrenar.py
```

Mostrar una lectura en OpenCV:

```powershell
python .\monitor.py --zona Almacenamiento --temperatura 24.9
python .\monitor.py --zona Recepcion --temperatura 25.1
```

El panel muestra la temperatura, zona, estado, puntaje del modelo, umbral y hora en
una ventana redimensionable. Cierra la ventana con `Q` o `Esc`. La temperatura manual
debe estar entre -50 y 100 C.

Ejecutar las cinco pruebas requeridas:

```powershell
python .\monitor.py --pruebas
```

El tablero web incorpora indicadores generales, estado por zona, gráfico de tendencia,
umbral ajustable, centro de alertas, búsqueda y filtros de historial, eliminación
individual de lecturas, datos de demostración y exportación del informe en CSV, Word
(`.doc`) y Excel (`.xls`). Desde **Reportes** también puedes imprimir el periodo elegido
o guardarlo como PDF en el cuadro de impresión del navegador. Los documentos de Office
se generan en formatos compatibles que se pueden abrir directamente con Microsoft Word
y Excel.

El historial se puede guardar en un respaldo JSON y volver a importar. La importación
valida las lecturas, evita duplicados y las agrega sin eliminar los datos existentes.

La sección **Analizar imagen** permite seleccionar o arrastrar fotos en los formatos
que admita el navegador y calcula una estimación visual preliminar sin necesidad de
entrenamiento; el archivo no se envía a ningún servidor. Si un formato no puede abrirse,
convierte la imagen a JPG o PNG. Es una heurística experimental, no un clasificador
meteorológico fiable ni una confirmación del clima. Para personalizarla, analiza una
foto, elige su etiqueta real (“lluvia” o “sin lluvia”) y pulsa **Guardar etiqueta**.
Reúne al menos 20 fotos variadas de cada clase para habilitar **Entrenar**; se recomiendan
30 o más por clase. El entrenamiento local usa rasgos visuales sencillos y una parte de
las muestras para validación. Solo se guardan esos rasgos y las etiquetas en el
almacenamiento del navegador, no las imágenes. El puntaje y la validación son
experimentales y no deben usarse como pronóstico oficial. El resultado desglosa
nubosidad aparente, patrones verticales y oscuridad de escena; el índice mostrado no
es una probabilidad de lluvia.

La sección **Reportes y comparación** permite consultar hoy, los últimos 7 o 30 días
o todo el historial, con lecturas, alertas, promedio y máxima; también compara
promedio, máxima y cantidad de lecturas por zona. Los filtros por fecha usan la hora
guardada en cada lectura.

Al registrar manualmente una lectura que alcanza el límite, aparece un simulacro visual
de peligro con voz grave tipo robot (prioriza voces masculinas en español si están
instaladas) y una alarma sonora intensa de hasta 12 segundos; puedes silenciarlas o
cerrar el aviso antes. Es una simulación local y no está conectada a sensores físicos.
En **Configuración del límite** también puedes activar notificaciones del navegador.
Se pide permiso solo al pulsar el botón; no envía correos ni detecta nuevas mediciones
por sí solo. Las notificaciones dependen del soporte y los permisos del navegador
(normalmente requieren HTTPS o localhost).

Toda la aplicación usa la imagen local `fondo-lluvia.jpg` como fondo; las tarjetas
semitransparentes permiten verla y mantienen el texto legible. No necesita Internet
para cargar la imagen.

También consulta la temperatura exterior actual y el rango del día para Huánuco
mediante Open-Meteo; necesita conexión a Internet. Estos datos meteorológicos son
independientes de las mediciones del almacén.

El historial y el umbral quedan guardados en el navegador de forma local. El ingreso es
manual o de demostración: el proyecto no se conecta a un sensor físico.
