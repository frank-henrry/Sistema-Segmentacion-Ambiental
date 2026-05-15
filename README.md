# Sistema de Segmentación Semántica para Monitoreo Ambiental 🌍🛰️

Este proyecto forma parte de una investigación académica enfocada en la detección automatizada de daño ambiental mediante imágenes satelitales y aéreas. Utiliza un modelo de **Deep Learning (Asym-UNet)** para realizar segmentación semántica y clasificar diferentes tipos de uso de suelo y zonas afectadas por la actividad humana.

## 📌 Características Principales

El modelo ha sido entrenado con un dataset curado y etiquetado manualmente para identificar las siguientes categorías:

1. 🟡 **Área Rural** (`A_rural`)
2. 🔴 **Bosque Deforestado** (`A_bosque_deforestado`)
3. 🟢 **Bosque Fragmentado** (`A_bosque_fragmentado`)
4. 🔵 **Zona de Minería Ilegal** (`Z_mineria_ilegal`)
5. ⚫ **Fondo** (Áreas no clasificadas)

El sistema incluye una **API REST** y una **Interfaz Web** que permite a los usuarios subir imágenes o analizar áreas y visualizar de manera inmediata las máscaras de segmentación superpuestas sobre la imagen original.

---

## 🛠️ Tecnologías Utilizadas

- **Machine Learning & Visión Computacional:** TensorFlow, Keras, OpenCV.
- **Backend & Servidor:** Python, Flask.
- **Frontend:** HTML, CSS, JavaScript (Renderizado de Canvas y Base64).
- **Entrenamiento:** Google Colab (Manejo de tensores, optimización de métricas *Dice Loss* y *Focal Loss*).

---

## 🔄 Flujo del Sistema (Arquitectura)

```mermaid
graph TD
    A[Usuario / Frontend] -->|Sube Imagen / Selecciona Área| B(API Flask - app.py)
    B --> C{Pre-procesamiento}
    C -->|Redimensiona a 512x512| D[Modelo Asym-UNet - asymiunet.py]
    D -->|Predicción de Máscara| E[Post-procesamiento]
    E -->|OpenCV: Dibuja Contornos y Etiquetas| F(Genera Base64 de Imágenes)
    F -->|Devuelve JSON| B
    B -->|Renderiza| A
```

1. **Entrada de Datos:** El usuario sube una imagen a través de la interfaz web (`templates/index2.html`).
2. **Procesamiento Backend:** Flask recibe la imagen, la convierte a un formato manejable y la redimensiona a la resolución requerida por el modelo (512x512).
3. **Predicción (Deep Learning):** El modelo pre-entrenado (`.h5`) procesa el tensor de la imagen y devuelve una máscara de píxeles predicha.
4. **Post-Procesamiento (OpenCV):** Se asignan colores específicos a cada clase, se calculan los centroides y se dibujan etiquetas y contornos.
5. **Respuesta:** Las imágenes procesadas se codifican en Base64 y se envían de vuelta al navegador para su visualización.

---

## 🚀 Instalación y Ejecución Local

### 1. Requisitos Previos
Asegúrate de tener instalado **Python 3.8+**. Es altamente recomendable usar un entorno virtual.

### 2. Clonar el repositorio
```bash
git clone https://github.com/TU-USUARIO/TU-REPOSITORIO.git
cd TU-REPOSITORIO
```

### 3. Instalar Dependencias
Se requieren las siguientes librerías principales:
```bash
pip install tensorflow opencv-python matplotlib flask pillow numpy requests
```

*(Nota: Asegúrate de tener el archivo del modelo `v11_modelo_final.h5` en el directorio raíz. Debido a su peso, es posible que debas descargarlo por separado o usar Git LFS).*

### 4. Ejecutar la Aplicación
Inicia el servidor de Flask:
```bash
python app.py
```

### 5. Acceder a la Web
Abre tu navegador web y dirígete a:
```
http://localhost:5000
```

---

## 📁 Estructura del Proyecto

```text
├── app.py                  # Archivo principal del servidor Flask
├── asymiunet.py            # Lógica del modelo, métricas personalizadas y OpenCV
├── templates/              # Archivos HTML del Frontend
│   └── index2.html         # Interfaz web principal
├── input_images/           # Carpeta para probar imágenes localmente sin servidor
├── output_predictions/     # Resultados guardados de pruebas locales
├── v11_modelo_final.h5     # Modelo de Deep Learning entrenado (Pesos)
└── README.md               # Este archivo
```

---

## 📄 Contexto Académico
Este código acompaña una investigación científica en curso enfocada en el impacto ambiental y métodos automatizados de teledetección. **Artículo en proceso de publicación.**
