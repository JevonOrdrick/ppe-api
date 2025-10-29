from flask import Flask, request, jsonify
from ultralytics import YOLO
from PIL import Image
import io
import base64
import os

app = Flask(__name__)

# Load model saat startup
MODEL_PATH = os.environ.get('MODEL_PATH', 'best.pt')
print(f"🔄 Loading model from {MODEL_PATH}...")
model = YOLO(MODEL_PATH)
print("✅ Model loaded successfully!")

@app.route('/')
def home():
    return jsonify({
        'status': 'online',
        'message': 'PPE Detection API by YOLO11',
        'endpoints': {
            'health': '/health',
            'detect': '/detect (POST)'
        }
    })

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model': 'loaded'})

@app.route('/detect', methods=['POST'])
def detect():
    try:
        # Validate request
        if not request.json or 'image' not in request.json:
            return jsonify({
                'success': False,
                'error': 'Missing "image" field in request body'
            }), 400
        
        # Decode base64 image
        img_b64 = request.json['image']
        img_bytes = base64.b64decode(img_b64)
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        
        print(f"📷 Processing image: {img.size}")
        
        # Get parameters (optional)
        conf_threshold = float(request.json.get('conf', 0.25))
        iou_threshold = float(request.json.get('iou', 0.45))
        
        # Run YOLO inference
        results = model.predict(
            img, 
            imgsz=736, 
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False
        )
        
        # Parse detections
        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                detections.append({
                    'class': model.names[int(box.cls)],
                    'confidence': round(float(box.conf), 4),
                    'bbox': [round(x, 2) for x in box.xyxy[0].tolist()]
                })
        
        print(f"✅ Found {len(detections)} detections")
        
        return jsonify({
            'success': True,
            'detections': detections,
            'image_size': list(img.size),
            'total_objects': len(detections)
        })
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)