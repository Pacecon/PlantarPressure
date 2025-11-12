import io
import base64
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from flask import Flask, render_template, request, session, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from matplotlib.colors import ListedColormap

# Disable interactive mode
plt.ioff()
# Use 'Agg' backend for non-GUI rendering
plt.switch_backend('Agg')

app = Flask(__name__)
CORS(app)
app.secret_key = 'secret_key'  # Required for session management
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
    
def process_image(image, ksize, blockSize, C, kernelSize, smooth_ksize, smooth_sigma):
    # Ensure ksize is an odd number
    if ksize % 2 == 0:
        ksize += 1

    # Convert the image to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply median filter for noise removal
    filtered_image = cv2.medianBlur(gray_image, ksize)

    # Apply Gaussian blur to smooth the image
    smooth_image = cv2.GaussianBlur(filtered_image, (smooth_ksize, smooth_ksize), smooth_sigma)

    # Enhance contrast using histogram equalization
    equalized = cv2.equalizeHist(gray_image)

    # Apply adaptive thresholding
    thresh = cv2.adaptiveThreshold(equalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blockSize, C)

    # Apply morphological operations to close gaps
    kernel = np.ones((kernelSize, kernelSize), np.uint8)
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # Find contours
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Find the largest contour which should be the object of interest
    contour = max(contours, key=cv2.contourArea)

    # Draw the contour on the original image
    image_contour = image.copy()
    #cv2.drawContours(image_contour, [contour], -1, (0, 255, 0), 3)

    # Calculate bounding box for the object
    x, y, w, h = cv2.boundingRect(contour)

    # Draw the bounding box
    #cv2.rectangle(image_contour, (x, y), (x + w, y + h), (255, 0, 0), 2)

    # Create Matplotlib figure without using interactive mode
    fig, axs = plt.subplots(1, 2, figsize=(15, 15))

    # Plot the image with contours
    axs[0].imshow(cv2.cvtColor(image_contour, cv2.COLOR_BGR2RGB))
    axs[0].set_title('Original Image')

    # Reverse the nipy_spectral colormap and plot the smoothed image
    axs[1].imshow(smooth_image, cmap="nipy_spectral_r")
    axs[1].set_title('Processed Image')

    # Save the plot to a BytesIO object
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    plt.close(fig)  # Close the figure to release memory

    # Encode the image_contour to PNG
    _, buffer = cv2.imencode('.png', image_contour)
    io_buf = io.BytesIO(buffer)

    return buf, io_buf

@app.route('/', methods=['GET', 'POST'])
def index():
    image_data = None
    plot_data = None
    if request.method == 'POST':
        file = request.files['file']
        ksize = int(request.form.get('ksize', 3))
        blockSize = int(request.form.get('blockSize', 11))
        C = int(request.form.get('C', 2))
        kernelSize = int(request.form.get('kernelSize', 3))
        smooth_ksize = int(request.form.get('smooth_ksize', 51))  # Default smooth_ksize value
        smooth_sigma = int(request.form.get('smooth_sigma', 50))  # Default smooth_sigma value
        if file:
            in_memory_file = io.BytesIO()
            file.save(in_memory_file)
            data = np.frombuffer(in_memory_file.getvalue(), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            io_buf, buf = process_image(image, ksize, blockSize, C, kernelSize, smooth_ksize, smooth_sigma)
            image_data = base64.b64encode(io_buf.read()).decode('utf-8')
            plot_data = base64.b64encode(buf.read()).decode('utf-8')
    #return render_template('index.html', image_data=image_data, plot_data=plot_data)
    return jsonify({
        'image_base64': image_data,
        'plot_data': plot_data
    })

# @app.route('/process_image', methods=['POST'])
# def process_image_endpoint():
#     file = request.files['file']
#     ksize = int(request.form.get('ksize', 3))
#     blockSize = int(request.form.get('blockSize', 11))
#     C = int(request.form.get('C', 2))
#     kernelSize = int(request.form.get('kernelSize', 3))
#     smooth_ksize = int(request.form.get('smooth_ksize', 51))  # Default smooth_ksize value
#     smooth_sigma = int(request.form.get('smooth_sigma', 50))  # Default smooth_sigma value
#     if file:
#         in_memory_file = io.BytesIO()
#         file.save(in_memory_file)
#         data = np.frombuffer(in_memory_file.getvalue(), dtype=np.uint8)
#         image = cv2.imdecode(data, cv2.IMREAD_COLOR)
#         io_buf, buf = process_image(image, ksize, blockSize, C, kernelSize, smooth_ksize, smooth_sigma)
#         return send_file(io_buf, mimetype='image/png')
#     return "No file uploaded", 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5002, debug=True)
