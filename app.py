import gradio as gr
import cv2
from ultralytics import YOLO

# 1. Cargamos el modelo 
modelo_medico = YOLO('best.pt')

def detectar_fracturas(imagen_input):
    if imagen_input is None:
        return None
        
    # Inferencia con umbral de 10%
    resultados = modelo_medico.predict(source=imagen_input, conf=0.1, verbose=False)
    
    # Dibujar cajas y convertir color para la web
    imagen_con_cajas = resultados[0].plot()
    imagen_con_rgb = cv2.cvtColor(imagen_con_cajas, cv2.COLOR_BGR2RGB)
    
    return imagen_con_rgb

# 2. Construcción de la interfaz web
interfaz = gr.Interface(
    fn=detectar_fracturas,
    inputs=gr.Image(type="numpy", label="Upload X-Ray Image"),
    outputs=gr.Image(type="numpy", label="AI Analysis (Bounding Boxes)"),
    title="⚕️ Medical AI Diagnostics - Fracture Detection",
    description="Upload a radiograph to see real-time bounding box predictions. Powered by a custom-trained YOLOv8 neural network.",
    theme="soft"
)

# 3. Lanzamiento en producción
interfaz.launch()