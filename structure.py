import io
import base64
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from flask import Flask, request, session, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from matplotlib.colors import ListedColormap

# Add this at the top of your script
RUN_MODE = "batch"  # Change to "batch" for batch mode

# Flask app setup
app = Flask(__name__)
CORS(app)
app.secret_key = 'secret_key'
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

plt.ioff()
plt.switch_backend('Agg')

def trim_colormap(cmap, min_val=0.0, max_val=0.9):
    cmap_colors = cmap(np.linspace(min_val, max_val, 256))
    return ListedColormap(cmap_colors)

def extract_cyan_mask(resized_image, ksize, smooth_ksize, smooth_sigma):
    hsv_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2HSV)

    lower_cyan1 = np.array([70, 10, 20])
    upper_cyan1 = np.array([90, 255, 255])
    lower_cyan2 = np.array([90, 50, 50])
    upper_cyan2 = np.array([110, 255, 255])

    mask1 = cv2.inRange(hsv_image, lower_cyan1, upper_cyan1)
    mask2 = cv2.inRange(hsv_image, lower_cyan2, upper_cyan2)
    combined_mask = cv2.bitwise_or(mask1, mask2)
    cyan_region = cv2.bitwise_and(resized_image, resized_image, mask=combined_mask)

    image_gray = cv2.cvtColor(cyan_region, cv2.COLOR_BGR2GRAY)
    avg_brightness = np.mean(image_gray)
    brightness_threshold = 80

    if avg_brightness < brightness_threshold:
        gamma = 1
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        brightened_image = cv2.LUT(resized_image, table)
    else:
        brightened_image = resized_image

    blurred_mask = cv2.GaussianBlur(image_gray, (ksize, ksize), 0)
    circular_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded_mask = cv2.erode(blurred_mask, circular_kernel, iterations=5)
    smoothed_mask = cv2.GaussianBlur(eroded_mask, (smooth_ksize, smooth_ksize), smooth_sigma)

    return brightened_image, smoothed_mask

@app.route('/analyze', methods=['POST'])
def analyze_route():
    if 'file' not in request.files or request.files['file'].filename == '':
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['file']
    ksize = int(request.form.get('ksize', 3))
    smooth_ksize = int(request.form.get('smooth_ksize', 51))
    smooth_sigma = int(request.form.get('smooth_sigma', 50))

    # Decode image from bytes
    img_np = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({'error': 'Invalid image'}), 400

    # Apply mask extraction
    bright_img, mask = extract_cyan_mask(img, ksize, smooth_ksize, smooth_sigma)

    # Encode result image with colormap
    cmap = plt.get_cmap('nipy_spectral')
    normed = (mask - mask.min()) / (mask.max() - mask.min() + 1e-6)
    colored = (cmap(normed)[:, :, :3] * 255).astype(np.uint8)
    colored_bgr = cv2.cvtColor(colored, cv2.COLOR_RGB2BGR)

    # Encode result as base64
    _, buffer = cv2.imencode('.png', colored_bgr)
    base64_result = base64.b64encode(buffer).decode('utf-8')

    return jsonify({
        'status': 'success',
        'mean_brightness': float(np.mean(mask)),
        'image_base64': base64_result
    })

if __name__ == '__main__':
    if RUN_MODE == "flask":
        app.run(host='0.0.0.0', port=5001, debug=True)
    elif RUN_MODE == "batch":
        print("🔧 Batch mode active. Add batch logic here.")

