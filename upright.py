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

def calculate_cop(mask):
    y, x = np.nonzero(mask)
    values = mask[y, x]
    return np.average(x, weights=values), np.average(y, weights=values)

def heel_forefoot_ratio(mask):
    height = mask.shape[0]
    forefoot = mask[:height//2, :]
    heel = mask[height//2:, :]
    return np.sum(heel) / (np.sum(forefoot) + 1e-6)

def process_pair(left_img, right_img, ksize=3, smooth_ksize=51, smooth_sigma=50):
    left_bright, left_mask = extract_cyan_mask(left_img, ksize, smooth_ksize, smooth_sigma)
    right_bright, right_mask = extract_cyan_mask(right_img, ksize, smooth_ksize, smooth_sigma)

    max_pressure = 300
    pressure_per_val = max_pressure / 255
    left_weight = np.sum(left_mask)
    right_weight = np.sum(right_mask)
    total_weight = left_weight + right_weight

    data = {
        'left': {
            'max': np.max(left_mask) * pressure_per_val,
            'mean': np.mean(left_mask[left_mask > 0]) * pressure_per_val,
            'surface': np.count_nonzero(left_mask),
            'cop': calculate_cop(left_mask),
            'hf_ratio': heel_forefoot_ratio(left_mask),
        },
        'right': {
            'max': np.max(right_mask) * pressure_per_val,
            'mean': np.mean(right_mask[right_mask > 0]) * pressure_per_val,
            'surface': np.count_nonzero(right_mask),
            'cop': calculate_cop(right_mask),
            'hf_ratio': heel_forefoot_ratio(right_mask),
        },
        'left_percent': (left_weight / total_weight) * 100,
        'right_percent': (right_weight / total_weight) * 100,
    }
    data['asymmetry'] = abs(data['left_percent'] - data['right_percent'])

    # Generate visualization
    fig, axs = plt.subplots(1, 2, figsize=(10, 6))
    cmap = trim_colormap(plt.cm.nipy_spectral, 0, 0.9)

    axs[0].imshow(left_mask, cmap=cmap)
    axs[0].set_title(f"Left Foot\nMax: {data['left']['max']:.2f} kPa\nMean: {data['left']['mean']:.2f} kPa\nCOP: ({data['left']['cop'][0]:.1f}, {data['left']['cop'][1]:.1f})\nHeel-Forefoot Ratio: {data['left']['hf_ratio']:.2f}")
    axs[0].scatter(*data['left']['cop'], color='white', s=100, edgecolor='black')
    axs[0].axis('off')

    axs[1].imshow(right_mask, cmap=cmap)
    axs[1].set_title(f"Right Foot\nMax: {data['right']['max']:.2f} kPa\nMean: {data['right']['mean']:.2f} kPa\nCOP: ({data['right']['cop'][0]:.1f}, {data['right']['cop'][1]:.1f})\nHeel-Forefoot Ratio: {data['right']['hf_ratio']:.2f}")
    axs[1].scatter(*data['right']['cop'], color='white', s=100, edgecolor='black')
    axs[1].axis('off')

    fig.suptitle(f"Weight Distribution\nLeft: {data['left_percent']:.2f}% | Right: {data['right_percent']:.2f}%\nAsymmetry Index: {data['asymmetry']:.2f}%")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    plt.close()

    return data, base64.b64encode(buf.read()).decode()

@app.route('/analyze', methods=['POST'])
def analyze_route():
    if 'file' not in request.files or request.files['file'].filename == '':
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['file']
    ksize = int(request.form.get('ksize', 3))
    smooth_ksize = int(request.form.get('smooth_ksize', 51))
    smooth_sigma = int(request.form.get('smooth_sigma', 50))

    # Load full image
    full_img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if full_img is None:
        return jsonify({'error': 'Failed to load image'}), 400

    # ✅ Split image from vertical center
    h, w = full_img.shape[:2]
    mid = w // 2
    left_img = full_img[:, :mid]
    right_img = full_img[:, mid:]

    # Process both halves
    data, chart = process_pair(left_img, right_img, ksize, smooth_ksize, smooth_sigma)

    # Prepare text report
    report = f"""
=== Plantar Pressure Report ===

Left Foot Max Pressure: {data['left']['max']:.2f} kPa
Right Foot Max Pressure: {data['right']['max']:.2f} kPa
Left Foot Mean Pressure: {data['left']['mean']:.2f} kPa
Right Foot Mean Pressure: {data['right']['mean']:.2f} kPa
Left Foot Surface Area: {data['left']['surface']} px
Right Foot Surface Area: {data['right']['surface']} px
Left Foot COP: ({data['left']['cop'][0]:.2f}, {data['left']['cop'][1]:.2f})
Right Foot COP: ({data['right']['cop'][0]:.2f}, {data['right']['cop'][1]:.2f})
Left Foot Heel-Forefoot Pressure Ratio: {data['left']['hf_ratio']:.2f}
Right Foot Heel-Forefoot Pressure Ratio: {data['right']['hf_ratio']:.2f}
Weight Distribution: Left = {data['left_percent']:.2f}%, Right = {data['right_percent']:.2f}%
Asymmetry Index: {data['asymmetry']:.2f}%
"""

    return jsonify({
        'data': data,
        'chart': chart,
        'report': report.strip()
    })

if __name__ == '__main__':
    if RUN_MODE == "flask":
        app.run(host='0.0.0.0', port=5001, debug=True)

    elif RUN_MODE == "batch":
        from tkinter import Tk, filedialog
        Tk().withdraw()
        path = filedialog.askopenfilename(
            title="Select Plantar Pressure Image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")]
        )

        if not path:
            print("❌ No file selected.")
            exit()

        full_img = cv2.imread(path)
        if full_img is None:
            print("❌ Unable to load image.")
            exit()

        h, w = full_img.shape[:2]
        left_img = full_img[:, :w // 2]
        right_img = full_img[:, w // 2:]

        try:
            data, chart_base64 = process_pair(left_img, right_img)
        except Exception as e:
            print(f"❌ Error processing image: {e}")
            exit()

        print(f"\n✅ {os.path.basename(path)}")
        print(f"  Left Max Pressure: {data['left']['max']:.2f} kPa")
        print(f"  Right Max Pressure: {data['right']['max']:.2f} kPa")
        print(f"  Asymmetry Index: {data['asymmetry']:.2f}%")

        # Save and display chart
        out_dir = "outputs"
        os.makedirs(out_dir, exist_ok=True)
        out_img_path = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(path))[0]}_output.png")

        chart_bytes = base64.b64decode(chart_base64)
        with open(out_img_path, "wb") as f:
            f.write(chart_bytes)

        # Display chart image
        nparr = np.frombuffer(chart_bytes, np.uint8)
        chart_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if chart_img is not None:
            cv2.imshow("Plantar Pressure Output", chart_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print("⚠️ Failed to decode chart image for display.")
