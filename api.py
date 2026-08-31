from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os


app = FastAPI(
    title="Civic Issue Classification API",
    description="AI API for civic issue image classification",
    version="1.0.0"
)


# -----------------------------
# CORS
# -----------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------
# MODEL
# -----------------------------

MODEL_PATH = "civic_issue_classifier.h5"

model = tf.keras.models.load_model(MODEL_PATH)

classes = [
    "garbage",
    "electricity",
    "road"
]


# -----------------------------
# HOME
# -----------------------------

@app.get("/")
def home():

    return {
        "success": True,
        "message": "Civic Issue Classification API is running"
    }


# -----------------------------
# HEALTH CHECK
# -----------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": os.path.exists(MODEL_PATH)
    }


# -----------------------------
# PREDICT
# -----------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(image)

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    confidence = float(np.max(predictions))

    class_index = int(
        np.argmax(predictions)
    )

    if confidence < 0.60:

        prediction = "Other"

    else:

        prediction = classes[class_index]


    return {

        "success": True,

        "filename": file.filename,

        "prediction": prediction,

        "confidence": round(
            confidence * 100,
            2
        )
    }