from flask import Flask, render_template, request, url_for
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import numpy as np
import matplotlib.pyplot as plt
import os

# Flask App
app = Flask(__name__)


# Load Model
model = load_model('facial_emotions_detection_model.keras')

# Class Names
class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Upload Folder
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER





# Emotion Detection Function
def detect_emotions(img_path):
      img = image.load_img(img_path, target_size=(48,48), color_mode='grayscale')
      img = image.img_to_array(img) / 255
      img_array = np.expand_dims(img, axis=0)

      predictions = model.predict(img_array)
      predicted_index = np.argmax(predictions)
      predicted_class = class_names[predicted_index]
      confidence = round(predictions[0][predicted_index] * 100,2)

      return predicted_class, confidence








@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return "No file uploaded"
        file = request.files['file']
        if file.filename == '':
            return "File not selected"
        if file:
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(file_path)

            # detect emotion
            emotions, confidence = detect_emotions(file_path)
            return render_template('index.html', image_path=file_path, confidence=confidence, emotions=emotions)
    return render_template('index.html')

# Python main call
if __name__ == "__main__":
    app.run(debug=True)
