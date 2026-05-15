import os
from flask import Flask, request, render_template, jsonify
from PIL import Image
import numpy as np
import io
import base64
import requests # Necesario para descargar la imagen del mapa

# Importamos las funciones de nuestro script de modelo
from asymiunet import load_prediction_model, predict_image, CLASS_NAMES, CLASS_COLORS

app = Flask(__name__)

# --- Carga del Modelo (se hace una sola vez al iniciar la app) ---
print("Iniciando la carga del modelo. Esto puede tardar un momento...")
model = load_prediction_model()

@app.route('/', methods=['GET'])
def index():
    """Muestra la página principal para subir la imagen."""
    legend_data = [{
        "name": name, 
        "color": f"rgb({color[0]}, {color[1]}, {color[2]})"
    } for name, color in zip(CLASS_NAMES, CLASS_COLORS) if name != "Fondo"]
    # Por defecto, ahora mostramos la interfaz del mapa.
    return render_template('index2.html', legend=legend_data)

@app.route('/demo2', methods=['GET'])
def index2():
    """Muestra la página principal para subir la imagen."""
    legend_data = [{
        "name": name, 
        "color": f"rgb({color[0]}, {color[1]}, {color[2]})"
    } for name, color in zip(CLASS_NAMES, CLASS_COLORS) if name != "Fondo"]
    return render_template('index2.html', legend=legend_data)

@app.route('/analizar_area', methods=['POST'])
def analizar_area():
    """
    Recibe una imagen capturada del frontend (en Base64), la procesa y
    devuelve la máscara de superposición y la imagen con etiquetas.
    """
    data = request.get_json()
    image_b64 = data.get('image_b64')
    
    if not image_b64:
        return jsonify({"error": "No se recibió ninguna imagen del frontend."}), 400
        
    # Decodificar la imagen Base64
    # Se quita el prefijo 'data:image/png;base64,'
    image_data = image_b64.split(',')[1]
    image_bytes = base64.b64decode(image_data)

    # Realizar la predicción (devuelve la máscara de color y la imagen con etiquetas)
    mask_colored, image_with_labels = predict_image(model, image_bytes)
    
    # Función para convertir un array de numpy a una cadena Base64
    def numpy_to_base64(img_array):
        img = Image.fromarray(img_array.astype(np.uint8))
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode('utf-8')

    # Codificar ambas imágenes
    overlay_b64 = numpy_to_base64(mask_colored) # Para la superposición del mapa
    labeled_image_b64 = numpy_to_base64(image_with_labels) # Para el panel de detalle
    
    # Devolver un JSON con ambas imágenes
    return jsonify({
        "imagen_overlay": overlay_b64, # Se devuelve solo el Base64 para index2.html
        "labeled_image": "data:image/png;base64," + labeled_image_b64
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Recibe una imagen, la procesa y devuelve la predicción."""
    if 'file' not in request.files:
        return "No se encontró el archivo", 400
    
    file = request.files['file']

    if file.filename == '':
        return "No se seleccionó ningún archivo", 400

    if file:
        # Leer la imagen en memoria
        image_bytes = file.read()
        
        # Realizar la predicción (ahora devuelve 2 imágenes)
        mask_colored, image_with_labels = predict_image(model, image_bytes)
        
        # Función para convertir un array de numpy a una cadena Base64
        def numpy_to_base64(img_array):
            img = Image.fromarray(img_array.astype(np.uint8))
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            return base64.b64encode(buffered.getvalue()).decode('utf-8')

        # Codificar ambas imágenes
        colored_mask_b64 = numpy_to_base64(mask_colored)
        labels_image_b64 = numpy_to_base64(image_with_labels)
        
        # Devolver un JSON con ambas imágenes
        return jsonify({
            "colored_mask": "data:image/png;base64," + colored_mask_b64,
            "labeled_image": "data:image/png;base64," + labels_image_b64
        })

if __name__ == '__main__':
    app.run(debug=True, port=5000)