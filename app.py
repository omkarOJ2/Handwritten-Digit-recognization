from flask import Flask, render_template, request, jsonify
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import io
import base64

app = Flask(__name__)

# Load your trained MNIST model
model = load_model("mnist_cnn_28x28.keras")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get the base64 image from frontend
        data_url = request.json['image']
        # Remove the header of base64
        header, encoded = data_url.split(',', 1)
        data = base64.b64decode(encoded)

        # Open image
        img = Image.open(io.BytesIO(data)).convert('L')
        img = img.resize((28, 28))  # MNIST size
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=(0, -1))  # (1,28,28,1)

        # Predict
        prediction = model.predict(img_array)
        digit = int(np.argmax(prediction))
        confidence = float(np.max(prediction))

        return jsonify({'digit': digit, 'confidence': confidence})

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
