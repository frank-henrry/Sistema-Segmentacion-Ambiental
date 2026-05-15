import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
import tensorflow.keras.backend as K
import cv2

# ==========================================
# 1. CONFIGURACIÓN
# ==========================================
MODEL_PATH = r'D:\iniciacion cientifica\procesamieto de imagenes\A_MODELO\v11_modelo_final.h5'
INPUT_DIR = 'input_images'  # Carpeta para tus imágenes de prueba
OUTPUT_DIR = 'output_predictions' # Carpeta donde se guardarán los resultados
IMG_HEIGHT = 512
IMG_WIDTH = 512

# Nombres de las clases (deben coincidir con CLASS_COLORS)
CLASS_NAMES = [
    "Fondo",
    "A_rural",
    "A_bosque_deforestado",
    "A_bosque_fragmentado",
    "Z_mineria_ilegal"
]

# Tus colores exactos
CLASS_COLORS = [
    [0, 0, 0],         # 0: Fondo
    [51, 221, 255],    # 1: A_rural
    [250, 50, 83],     # 2: A_bosque_deforestado
    [52, 209, 183],    # 3: A_bosque_fragmentado
    [19, 128, 164]      # 4: Z_mineria_ilegal
]

# ==========================================
# 2. DEFINICIÓN DE MÉTRICAS Y PÉRDIDAS
# (Necesarias para que load_model no de error)
# ==========================================
def dice_coef(y_true, y_pred):
    smooth = 1e-15
    y_true = K.flatten(y_true)
    y_pred = K.flatten(y_pred)
    intersection = K.sum(y_true * y_pred)
    return (2. * intersection + smooth) / (K.sum(y_true) + K.sum(y_pred) + smooth)

def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)

# Redefinir class_weights y weighted_categorical_crossentropy
# exactamente como se hizo durante el entrenamiento en el Bloque 4
class_weights = tf.constant([0.5, 10.0, 10.0, 5.0, 5.0]) # Ajusta según tu necesidad

def weighted_categorical_crossentropy(weights):
    weights = K.variable(weights)
    def loss(y_true, y_pred):
        y_pred /= K.sum(y_pred, axis=-1, keepdims=True)
        y_pred = K.clip(y_pred, K.epsilon(), 1 - K.epsilon())
        loss = y_true * K.log(y_pred) * weights
        loss = -K.sum(loss, -1)
        return loss
    return loss

# Incluimos Focal Loss por si tu modelo se guardó con la "solución del desbalance"
def focal_loss(alpha=0.25, gamma=2.0):
    def focal_loss_fixed(y_true, y_pred):
        y_pred = K.clip(y_pred, 1e-7, 1.0 - 1e-7)
        cross_entropy = -y_true * K.log(y_pred)
        weight = alpha * y_true * K.pow((1 - y_pred), gamma)
        return K.sum(weight * cross_entropy, axis=-1)
    return focal_loss_fixed

def total_loss(y_true, y_pred):
    # Esta función total_loss no fue usada para guardar v7_modelo_final.h5
    # pero la mantenemos si fuera necesaria para otros modelos.
    return focal_loss()(y_true, y_pred) + (1 - dice_coef(y_true, y_pred))

# ==========================================
# 3. CARGAR EL MODELO DESDE DRIVE
# ==========================================
print(f"Intentando cargar modelo desde: {MODEL_PATH}")

# ==========================================
# 4. FUNCIÓN DE COLOREADO
# ==========================================
def label_to_rgb(mask_indices):
    h, w = mask_indices.shape
    mask_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for i, color in enumerate(CLASS_COLORS):
        mask_rgb[mask_indices == i] = color
    return mask_rgb

def draw_labels_on_image(original_image_np, mask_indices):
    """Dibuja etiquetas de texto sobre la imagen original basadas en la máscara."""
    # Convertir a 3 canales si es necesario y al tipo de dato correcto
    if len(original_image_np.shape) == 2:
        original_image_np = cv2.cvtColor(original_image_np, cv2.COLOR_GRAY2BGR)
    
    # Asegurarse de que la imagen esté en el rango 0-255, sea uint8 y en formato BGR para OpenCV
    img_to_draw_on = cv2.cvtColor((original_image_np * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    # Iterar sobre cada clase (excepto el fondo, que es la clase 0)
    for class_id in range(1, len(CLASS_NAMES)):
        # Crear una máscara binaria para la clase actual
        binary_mask = (mask_indices == class_id).astype(np.uint8)
        border_color = CLASS_COLORS[class_id] # Usar el color de la clase para el borde
        
        # Encontrar contornos en la máscara binaria
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Omitir contornos muy pequeños para evitar ruido
            if cv2.contourArea(contour) < 200:
                continue
            
            # ¡NUEVO! Dibujar el contorno sobre la imagen
            # El color se invierte (BGR -> RGB) porque CLASS_COLORS está en RGB y OpenCV usa BGR
            cv2.drawContours(img_to_draw_on, [contour], -1, (border_color[2], border_color[1], border_color[0]), 2)

            # Calcular el centroide del contorno para posicionar el texto
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                
                # ¡MEJORADO! Añadir un fondo al texto para mejor legibilidad
                text = CLASS_NAMES[class_id]
                (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(img_to_draw_on, (cX - w // 2 - 5, cY - h - 5), (cX + w // 2 + 5, cY + 5), (0,0,0), -1)
                cv2.putText(img_to_draw_on, text, (cX - w // 2, cY), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                            
    return cv2.cvtColor(img_to_draw_on, cv2.COLOR_BGR2RGB) # Devolver a formato RGB
# ==========================================
# 5. LÓGICA DE PREDICCIÓN (ENCAPSULADA)
# ==========================================
def load_prediction_model():
    """Carga el modelo Keras con sus objetos personalizados."""
    custom_objects_dict = {
        'dice_coef': dice_coef,
        'dice_loss': dice_loss,
        'loss': weighted_categorical_crossentropy(class_weights),
        'focal_loss_fixed': focal_loss()
    }
    try:
        model = load_model(MODEL_PATH, custom_objects=custom_objects_dict)
        print("¡Modelo cargado exitosamente!")
        return model
    except Exception as e:
        print(f"\nERROR CRÍTICO AL CARGAR EL MODELO:\n{e}")
        raise

def predict_image(model, image_bytes):
    """Realiza una predicción de segmentación sobre una imagen."""
    # A. Cargar imagen desde bytes
    img = tf.image.decode_image(image_bytes, channels=3)

    # B. Redimensionar a 512x512 (Obligatorio para la red)
    img_input = tf.image.resize(img, (IMG_HEIGHT, IMG_WIDTH))
    img_norm = img_input / 255.0

    # C. Expandir dimensiones (Batch size = 1) -> (1, 512, 512, 3)
    img_tensor = tf.expand_dims(img_norm, axis=0)

    # D. Predecir con el modelo cargado
    pred = model.predict(img_tensor, verbose=0)

    # E. Obtener la clase ganadora para cada píxel
    pred_mask_idx = tf.argmax(pred, axis=-1)[0]

    # F. Generar la máscara de colores
    mask_colored = label_to_rgb(pred_mask_idx.numpy())

    # G. Generar la imagen con etiquetas de texto
    image_with_labels = draw_labels_on_image(img_norm.numpy(), pred_mask_idx.numpy())

    return mask_colored, image_with_labels

# ==========================================
# 6. BLOQUE DE EJECUCIÓN (PARA PRUEBAS)
# ==========================================
if __name__ == '__main__':
    # Este bloque solo se ejecuta si corres `python asymiunet.py` directamente
    print("Ejecutando script en modo de prueba local...")
    
    # Crear directorios si no existen
    if not os.path.exists(INPUT_DIR):
        os.makedirs(INPUT_DIR)
        print(f"📁 Carpeta '{INPUT_DIR}' creada. Por favor, añade tus imágenes de prueba aquí.")

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"📁 Carpeta '{OUTPUT_DIR}' creada. Aquí se guardarán las predicciones.")

    model = load_prediction_model()
    image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not image_files:
        print(f"\n⚠️ No se encontraron imágenes en la carpeta '{INPUT_DIR}'.")
    
    for fn in image_files:
        print(f'\n🔍 Procesando imagen: "{fn}" ...')
        image_path = os.path.join(INPUT_DIR, fn)
        with open(image_path, 'rb') as f:
            image_bytes = f.read()
            mask_colored, _ = predict_image(model, image_bytes)
            
            # Guardar la imagen de predicción
            output_path = os.path.join(OUTPUT_DIR, f"pred_{fn}")
            plt.imsave(output_path, mask_colored)
            print(f"✅ Resultado guardado en: {output_path}")