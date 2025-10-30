from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import ViTForImageClassification, AutoImageProcessor
from PIL import Image
import torch
import os

app = Flask(__name__)
CORS(app)

# Model path - will auto-download on first run
MODEL_PATH = "Ahmadraaza52/Ahmad-vit-deepfake"device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = None
processor = None

def load_model():
    global model, processor
    try:
        print("Loading model...")
        model = ViTForImageClassification.from_pretrained(MODEL_PATH)
        processor = AutoImageProcessor.from_pretrained(MODEL_PATH)
        model.to(device)
        model.eval()
        print("✓ Model loaded successfully!")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        model = None

# Load model on startup
load_model()

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "TrueVisions Backend", "status": "running"})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if 'image' not in request.files:
            return jsonify({"success": False, "error": "No image file"}), 400
        
        if model is None:
            return jsonify({"success": False, "error": "Model not loaded"}), 500
        
        file = request.files['image']
        
        # Load and process image
        image = Image.open(file).convert('RGB')
        inputs = processor(images=image, return_tensors="pt").to(device)
        
        # Get prediction
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            scores = torch.softmax(logits, dim=-1)
        
        # Get class names from your model config
        class_names = ["Real", "Fake"]  # Based on your config.json: 0=real, 1=fake
        
        predictions = []
        for idx, class_name in enumerate(class_names):
            score = float(scores[0][idx].cpu())
            predictions.append({
                "label": class_name,
                "score": score
            })
        
        # Sort by score (highest first)
        predictions = sorted(predictions, key=lambda x: x['score'], reverse=True)
        
        return jsonify({
            "success": True,
            "predictions": predictions,
            "top_prediction": predictions[0]['label'],
            "confidence": round(predictions[0]['score'] * 100, 2)
        })
    
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == "__main__":
    from pyngrok import ngrok
    
    # Start ngrok tunnel
    public_url = ngrok.connect(5000)
    print("\n" + "="*50)
    print("TrueVisions Backend Running")
    print("="*50)
    print(f"Local: http://localhost:5000")
    print(f"PUBLIC URL: {public_url}")
    print("="*50 + "\n")
    
    app.run(debug=False, port=5000)
