from flask import Flask, render_template, request, jsonify

import torch
import torch.nn.functional as F

import numpy as np
import base64
import io

from PIL import Image

from src.model.cnn import SketchCNN


app = Flask(
        __name__,
        template_folder="web/templates",
        static_folder="web/static"
        )


CLASSES = [
    "apple", "banana", "car", "cat", "dog",
    "house", "tree", "fish", "star", "circle",
    "clock", "bicycle", "flower", "sun", "airplane"
]


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Load model
model = SketchCNN().to(DEVICE)

model.load_state_dict(
    torch.load(
        "models/best_model.pth",
        map_location=DEVICE
    )
)

model.eval()


def preprocess_image(image_data):

    image = Image.open(
        io.BytesIO(image_data)
    ).convert("L")

    image_array = np.array(image)

    # Detect black drawing on white background
    mask = image_array < 245

    if not mask.any():
        raise ValueError("Empty drawing")

    # Find drawing boundaries
    y, x = np.where(mask)

    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()

    # Crop drawing
    cropped = image.crop((
        x_min,
        y_min,
        x_max + 1,
        y_max + 1
    ))

    # Preserve aspect ratio
    cropped.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # Create black background
    processed = Image.new("L", (28, 28), 0)

    # Invert drawing colors:
    # Black drawing becomes white
    cropped = Image.eval(
        cropped,
        lambda pixel: 255 - pixel
    )

    # Center drawing
    x_offset = (28 - cropped.width) // 2
    y_offset = (28 - cropped.height) // 2

    processed.paste(
        cropped,
        (x_offset, y_offset)
    )

    # Save for debugging
    processed.save("debug_processed.png")

    # Normalize
    image_array = np.array(
        processed,
        dtype=np.float32
    ) / 255.0

    tensor = torch.tensor(
        image_array,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    return tensor.to(DEVICE)

@app.route("/")
def home():

    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        image_string = data["image"]

        image_string = image_string.split(",")[1]

        image_bytes = base64.b64decode(image_string)

        image_tensor = preprocess_image(image_bytes)

        with torch.no_grad():

            outputs = model(image_tensor)

            probabilities = F.softmax(
                outputs,
                dim=1
            )

            confidence, predicted = torch.max(
                probabilities,
                dim=1
            )

        prediction = CLASSES[predicted.item()]

        return jsonify({
            "prediction": prediction,
            "confidence": round(
                confidence.item() * 100,
                2
            )
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
