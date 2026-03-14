from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io
import os
import uvicorn

from vision_model import get_image_description
from agent import plant_analysis

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Plant Disease Detection API"}

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))

    description = get_image_description(image)
    result = plant_analysis(description)

    return {
        "image_description": description,
        "analysis": result
    }

# 🔹 IMPORTANT FOR RENDER
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)