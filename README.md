# Dog Detector (EfficientDet + TensorFlow Lite + OpenCV)

Detector de perros en tiempo real por visión computacional que ejecuta un modelo **EfficientDet** en formato **TensorFlow Lite** (`efficientdet.tflite`) sobre el flujo de video en vivo de una cámara web mediante **OpenCV** y **NumPy**. El sistema dibuja el cuadro delimitador (*bounding box*) con el porcentaje de confianza sobre la ventana de video y emite una alerta en consola cada vez que detecta un objetivo.

---

## Estado y Limitaciones

- **Estado actual del repositorio:** `v1.0.0` — Prototipo funcional de detección local en CPU con inferencia en vivo desde cámara web (`cv2.VideoCapture(0)`).
- **Contenido incluido:**
  - Script principal de captura e inferencia ([`main.py`](main.py)).
  - Modelo cuantizado/preentrenado **EfficientDet TFLite** con metadatos embebidos `labelmap.txt` de COCO ([`efficientdet.tflite`](efficientdet.tflite), ~4.35 MB).
  - Lista de dependencias ([`requirements.txt`](requirements.txt)), pruebas automatizadas de integridad ([`tests/test_dogdetector_artifacts.py`](tests/test_dogdetector_artifacts.py)) y flujo CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).
- **Limitaciones y notas técnicas conocidas:**
  - **Umbral de confianza:** En `main.py`, `CONFIDENCE_THRESHOLD` está configurado en `0.20` (20 %) para mejorar la sensibilidad ante pelajes oscuros o baja iluminación (el comentario histórico menciona 45 %). Puede ajustarse fácilmente según la cámara y el entorno para reducir falsos positivos.
  - **IDs de clase monitoreados (`DOG_CLASS_IDS = [16, 17]`):** En el `labelmap.txt` embebido en `efficientdet.tflite` (índice base 0), el índice `16` corresponde a `cat` y el `17` a `dog`. Se incluyeron ambos IDs por compatibilidad entre variantes de indexación (base 0 vs. base 1); si deseas detectar estrictamente perros con este modelo, ajusta `DOG_CLASS_IDS = [17]`.
  - **Canal de color BGR vs. RGB:** `cv2.VideoCapture` entrega fotogramas en formato `BGR` y `main.py` los redimensiona directamente sin convertir a `RGB`. Funciona en la práctica, aunque convertir a `RGB` (`cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`) suele mejorar la precisión en modelos entrenados con imágenes RGB.
  - **Una detección por fotograma:** El bucle de evaluación ejecuta `break` tras encontrar la primera coincidencia válida en cada *frame*.
  - **Dependencia de entorno gráfico:** Usa `cv2.imshow()`, por lo que requiere sesión gráfica (X11/Wayland/Windows/macOS). Para ejecución *headless* (ej. Raspberry Pi sin monitor), conviene reemplazar la visualización por envío de alertas o guardado de fotogramas.

---

## Arquitectura y Flujo de Procesamiento

```mermaid
flowchart LR
    CAM["Cámara Web<br/>cv2.VideoCapture(0)"] -->|"Frame BGR"| PREP["Preprocesamiento<br/>cv2.resize(W, H)<br/>Normalización uint8 / float32"]
    PREP --> TFLITE["Intérprete TFLite<br/>efficientdet.tflite<br/>(COCO 90 clases)"]
    TFLITE -->|"boxes, classes, scores"| FILTER["Filtro de Detección<br/>score > CONFIDENCE_THRESHOLD<br/>class in DOG_CLASS_IDS"]
    FILTER -->|"Coincidencia"| UI["Renderizado OpenCV<br/>Bounding Box + Confianza %<br/>Alerta en consola"]
    FILTER -->|"Sin coincidencia"| SHOW["Ventana en vivo<br/>cv2.imshow (salir con 'q')"]
    UI --> SHOW
```

### Estructura de carpetas

```text
.
├── .github/workflows/ci.yml               # Integración Continua (validación de artefactos en Python 3.12)
├── tests/
│   └── test_dogdetector_artifacts.py      # Pruebas automatizadas de integridad del modelo y código
├── efficientdet.tflite                    # Modelo TFLite preentrenado (con labelmap.txt COCO)
├── main.py                                # Script principal de captura e inferencia en tiempo real
├── requirements.txt                       # Dependencias de Python
├── CHANGELOG.md                           # Historial de versiones
├── LICENSE                                # Licencia MIT
├── .gitignore                             # Exclusiones de entornos virtuales, cachés y secretos
└── README.md                              # Este documento
```

---

## Requisitos y Stack Tecnológico

- **Python:** `3.10` – `3.12` (probado originalmente en Python `3.12.3`).
- **Bibliotecas principales:**
  - `opencv-python` (captura de cámara y visualización).
  - `numpy` (manipulación de tensores).
  - `tensorflow` (provee `tensorflow.lite.python.interpreter.Interpreter`).
- **Hardware:** Cualquier equipo con cámara web USB o integrada y CPU x86_64/ARM64.

---

## Instalación y Uso

### 1. Crear un entorno virtual e instalar dependencias

```bash
python3 -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Ejecutar el detector

Asegúrate de ejecutar el script desde la raíz del repositorio (donde se encuentra `efficientdet.tflite`):

```bash
python main.py
```

- Se abrirá la ventana **`Detector EfficientDet`** mostrando el video en tiempo real.
- Cada vez que se supere el umbral de confianza para una clase en `DOG_CLASS_IDS`, se dibujará un rectángulo verde con el porcentaje de confianza y se imprimirá `¡Perro detectado` en la terminal.
- Presiona la tecla **`q`** con la ventana activa para detener la captura y liberar la cámara.

### 3. Parámetros configurables (`main.py`)

| Constante / Parámetro | Valor por defecto | Descripción |
| :--- | :--- | :--- |
| `CONFIDENCE_THRESHOLD` | `0.20` | Umbral mínimo de confianza (`0.0`–`1.0`) para aceptar una detección. |
| `DOG_CLASS_IDS` | `[16, 17]` | IDs de clase COCO a filtrar (`17` = `dog`, `16` = `cat` en `labelmap.txt`). |
| `model_path` | `"efficientdet.tflite"` | Ruta del archivo de modelo TensorFlow Lite. |
| `cv2.VideoCapture(0)` | `0` | Índice de la cámara web (cámbialo a `1`, `2`, o una ruta/URL si usas otra cámara). |

---

## Verificación Automatizada

Sin necesidad de cámara física ni instalar TensorFlow, puedes validar la sintaxis de `main.py`, la integridad del modelo `efficientdet.tflite` y la ausencia de archivos sensibles:

```bash
python3 -m unittest discover -s tests -v
```

---

## Solución de Problemas Comunes

- **No abre la cámara (`Error al leer la cámara.`):** Verifica permisos de cámara del sistema operativo o prueba cambiar `cv2.VideoCapture(0)` a `1`.
- **Error al importar `tensorflow.lite`:** Comprueba que estás dentro del entorno virtual activo y que tu versión de Python es compatible con la rueda de `tensorflow` instalada.
- **Demasiados falsos positivos:** Incrementa `CONFIDENCE_THRESHOLD` (por ejemplo, a `0.45` o `0.50`) y restringe `DOG_CLASS_IDS = [17]`.

---

## Licencia

Distribuido bajo licencia **MIT**. Consulta el archivo [`LICENSE`](LICENSE) para más detalles.
