import cv2
import numpy as np
from tensorflow.lite.python.interpreter import Interpreter

# --- CONFIGURACIÓN ---
# Bajamos el umbral al 45% para ayudar con el pelaje oscuro
CONFIDENCE_THRESHOLD = 0.20
# Buscamos ambos IDs porque dependiendo del modelo el índice puede ser 16 o 17
DOG_CLASS_IDS = [16, 17]  

def main():
    # 1. Cargar el nuevo modelo EfficientDet
    model_path = "efficientdet.tflite"
    print(f"Cargando modelo mejorado: {model_path}...")
    
    interpreter = Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    _, height, width, _ = input_details[0]['shape']

    # 2. Iniciar cámara web
    cap = cv2.VideoCapture(0)
    print("Cámara encendida. Presiona 'q' en la ventana para salir.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: 
            print("Error al leer la cámara.")
            break

        # 3. Preparar la imagen para EfficientDet
        img_resized = cv2.resize(frame, (width, height))
        input_data = np.expand_dims(img_resized, axis=0)
        
        if input_details[0]['dtype'] == np.float32:
            input_data = (np.float32(input_data) - 127.5) / 127.5
        else:
            input_data = np.uint8(input_data)

        # 4. Hacer la detección
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()

        # 5. Obtener resultados 
        # EfficientDet mantiene la misma estructura: [Cajas, Clases, Confianza, Número de objetos]
        boxes = interpreter.get_tensor(output_details[0]['index'])[0]
        classes = interpreter.get_tensor(output_details[1]['index'])[0]
        scores = interpreter.get_tensor(output_details[2]['index'])[0]

        perro_detectado = False

        # 6. Buscar al perro
        for i in range(len(scores)):
            if scores[i] > CONFIDENCE_THRESHOLD:
                clase_detectada = int(classes[i])
                
                if clase_detectada in DOG_CLASS_IDS:
                    perro_detectado = True
                    
                    # Coordenadas de la caja
                    ymin, xmin, ymax, xmax = boxes[i]
                    h, w = frame.shape[:2]
                    punto_inicio = (int(xmin * w), int(ymin * h))
                    punto_fin = (int(xmax * w), int(ymax * h))
                    
                    # Dibujar recuadro y texto en pantalla
                    cv2.rectangle(frame, punto_inicio, punto_fin, (0, 255, 0), 2)
                    texto = f"Perro detectado: {int(scores[i]*100)}%"
                    cv2.putText(frame, texto, (punto_inicio[0], punto_inicio[1] - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    break # Sale del bucle tras encontrar el primer perro

        # Acción en consola
        if perro_detectado:
            print("¡Perro detectado")

        # 7. Mostrar la ventana
        cv2.imshow('Detector EfficientDet', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Limpiar al cerrar
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
