# 🛡️ PPE Detection API

API untuk deteksi kelengkapan Alat Pelindung Diri (APD) menggunakan YOLOv11.

## 🚀 Endpoints

### GET `/`
Status API dan informasi endpoints

### GET `/health`
Health check untuk monitoring

### POST `/detect`
Deteksi APD dari gambar

**Request:**
```json
{
  "image": "base64_encoded_image_string",
  "conf": 0.25,
  "iou": 0.45
}
```

**Response:**
```json
{
  "success": true,
  "detections": [
    {
      "class": "Helm_Safety",
      "confidence": 0.8562,
      "bbox": [120.5, 200.3, 350.7, 450.2]
    }
  ],
  "image_size": [720, 1280],
  "total_objects": 5
}
```

## 📦 Classes Detected

1. Helm_Safety
2. Kacamata
3. Person
4. Rompi
5. Safety_boots
6. Sarung_Tangan
7. full-body-harness

## 🛠️ Tech Stack

- **Framework:** Flask
- **Model:** YOLOv11s
- **Deployment:** Render.com
```

---

#### **📄 File 5: Copy Model `best.pt`**

Copy file `best.pt` dari hasil training Colab Anda ke folder `ppe-api`:
```
ppe-api/
├── server.py
├── requirements.txt
├── .gitignore
├── README.md
└── best.pt          ← File model Anda (~18 MB)