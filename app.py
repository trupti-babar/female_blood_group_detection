from flask import Flask, render_template, request, redirect, url_for, session
from werkzeug.utils import secure_filename
import tensorflow as tf
import numpy as np
import os
from datetime import datetime

# ─────────────────────────────────────────────
# Flask App Config
# ─────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = 'bloodgroup_secret_2024'

# Upload Folder
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create upload folder if not exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ─────────────────────────────────────────────
# Load Model
# ─────────────────────────────────────────────
MODEL_PATH = 'blood_group_model_girls_augmented.keras'

try:
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )
    print("✅ Model loaded successfully")

except Exception as e:
    print("❌ Error loading model:", e)
    model = None

# ─────────────────────────────────────────────
# Labels
# ─────────────────────────────────────────────
LABELS = {
    0: 'A',
    1: 'AB',
    2: 'B',
    3: 'O'
}

IMG_SIZE = (256, 256)

# ─────────────────────────────────────────────
# Image Preprocessing
# ─────────────────────────────────────────────
def preprocess_image(filepath):
    img = tf.keras.preprocessing.image.load_img(
        filepath,
        target_size=IMG_SIZE
    )

    img_array = tf.keras.preprocessing.image.img_to_array(img)

    img_array = img_array / 255.0

    img_array = np.expand_dims(img_array, axis=0)

    return img_array

# ─────────────────────────────────────────────
# Login Route
# ─────────────────────────────────────────────
@app.route('/', methods=['GET', 'POST'])
def login():

    error = None

    if request.method == 'POST':

        username = request.form.get('username')
        password = request.form.get('password')

        # Demo Login
        if username == 'admin' and password == 'admin123':

            session['user'] = username

            return redirect(url_for('home'))

        else:
            error = 'Invalid Username or Password'

    return render_template('login.html', error=error)

# ─────────────────────────────────────────────
# Logout
# ─────────────────────────────────────────────
@app.route('/logout')
def logout():

    session.clear()

    return redirect(url_for('login'))

# ─────────────────────────────────────────────
# Home Page
# ─────────────────────────────────────────────
@app.route('/home')
def home():

    return render_template('home.html')

# ─────────────────────────────────────────────
# About Page
# ─────────────────────────────────────────────
@app.route('/about')
def about():

    return render_template('about.html')

# ─────────────────────────────────────────────
# Detection Page
# ─────────────────────────────────────────────
@app.route('/detect')
def detect():

    return render_template('detect.html')

# ─────────────────────────────────────────────
# Prediction Route
# ─────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():

    try:

        # Form Data
        name = request.form['name']
        age = request.form['age']
        phone = request.form['phone']
        address = request.form['address']

        # File Upload
        file = request.files.get('fingerprint')

        if file is None or file.filename == '':

            return render_template(
                'detect.html',
                error='Please upload fingerprint image'
            )

        # Save File
        filename = secure_filename(file.filename)

        filepath = os.path.join(
            app.config['UPLOAD_FOLDER'],
            filename
        )

        file.save(filepath)

        # Preprocess Image
        processed_image = preprocess_image(filepath)

        # Prediction
        prediction = model.predict(processed_image)

        pred_class = int(np.argmax(prediction))

        blood_group = LABELS.get(pred_class, 'Unknown')

        confidence = round(
            float(prediction[0][pred_class]) * 100,
            2
        )

        # Render Result
        return render_template(
            'report.html',
            name=name,
            age=age,
            phone=phone,
            address=address,
            blood_group=blood_group,
            confidence=confidence,
            image_file=filename,
            date=datetime.now().strftime('%d-%m-%Y %H:%M:%S')
        )

    except Exception as e:

        print("FULL ERROR:", e)

        return render_template(
        'detect.html',
        error=f'Prediction Error: {str(e)}'
        )

# ─────────────────────────────────────────────
# Run App
# ─────────────────────────────────────────────
if __name__ == '__main__':

    app.run(debug=True)