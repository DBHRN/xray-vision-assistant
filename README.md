# ⚕️ Medical AI Diagnostics: Real-Time Bone Fracture Detection

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-yellow?logo=freelancer&logoColor=white)
![Gradio](https://img.shields.io/badge/Deployed_on-Gradio-orange?logo=gradio&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hosting-Hugging_Face-yellow?logo=huggingface&logoColor=white)

## 📌 Project Overview
An end-to-end Computer Vision pipeline leveraging a fine-tuned Deep Learning architecture to detect structural anomalies and fractures in X-ray imaging. Designed with a focus on inference optimization and MLOps, this project demonstrates the deployment of a lightweight, high-speed diagnostic assistance tool capable of real-time bounding box regression.

**[🔴 Live Demo: Try the Inference Engine Here]** *(https://huggingface.co/spaces/DBHRN/xray-vision-assistant)*

## 🧠 Technical Architecture

This repository contains the deployment configuration for the automated diagnostic system. The pipeline was constructed following industry-standard Machine Learning workflows:

1. **Data Curation & Preprocessing:** * Sourced a specialized dataset of ~1,500 clinical X-ray images.
   * Handled data augmentation and formatting for state-of-the-art object detection protocols.
2. **Model Training (Hardware Accelerated):**
   * **Architecture:** YOLOv8n (Nano) selected specifically for its balance between high precision and ultra-low latency, making it ideal for scalable cloud or edge deployments.
   * **Compute:** Trained utilizing NVIDIA T4 GPUs via Google Colab, optimizing loss functions over 25 epochs.
3. **Inference & Deployment:**
   * Calibrated confidence thresholds (`conf=0.1`) to account for the subtle visual nature of hairline fractures, minimizing false negatives in a clinical context.
   * Deployed via a continuous integration pipeline to a **Hugging Face Space** using **Gradio** for the UI, converting raw tensor outputs into an interactive visual dashboard.

## Repository Structure

```text
├── app.py                 # Main Gradio application and inference logic
├── best.pt                # Fine-tuned model weights (YOLOv8n)
├── requirements.txt       # Production dependencies (ultralytics, gradio, opencv-python-headless)
└── README.md              # Project documentation

```

## ⚙️ How to Run Locally

If you wish to run the inference engine on your local machine:

1. **Clone the repository:**
```bash
git clone [https://github.com/DBHRN/xray-vision-assistant.git](https://github.com/DBHRN/xray-vision-assistant.git)
cd xray-vision-assistant

```


2. **Install dependencies:**
```bash
pip install -r requirements.txt

```


3. **Launch the application:**
```bash
python app.py

```


*The Gradio server will start locally at `http://127.0.0.1:7860/`.*

## 🚀 Future Optimizations

* **TensorRT Conversion:** Planned optimization of the `.pt` weights into a `.engine` format to maximize throughput and minimize latency on NVIDIA hardware.
* **Extended Epochs:** Scaling the training process to 100+ epochs to further solidify the confidence threshold and precision recall (mAP) metrics.

---

*Developed as a demonstration of applied Artificial Intelligence in Healthcare Tech.*