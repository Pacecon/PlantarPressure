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


def trim_colormap(cmap, min_val=0.0, max_val=1.0):
    """
    Trims a colormap to exclude unwanted color ranges.

    Args:
    - cmap: Original colormap to be trimmed.
    - min_val: Minimum value (fraction) to keep in the colormap.
    - max_val: Maximum value (fraction) to keep in the colormap.

    Returns:
    - new_cmap: A trimmed version of the original colormap.
    """
    cmap_colors = cmap(np.linspace(min_val, max_val, 256))
    new_cmap = ListedColormap(cmap_colors)
    return new_cmap

def process_image(image, ksize, smooth_ksize, smooth_sigma):
    if ksize % 2 == 0:
        ksize += 1

    # Resize image to within acceptable resolution
    min_resolution = (720, 1280)
    max_resolution = (1080, 1920)
    orig_height, orig_width = image.shape[:2]

    if orig_height < min_resolution[0] or orig_width < min_resolution[1]:
        scale = min(min_resolution[0] / orig_height, min_resolution[1] / orig_width)
    elif orig_height > max_resolution[0] or orig_width > max_resolution[1]:
        scale = min(max_resolution[0] / orig_height, max_resolution[1] / orig_width)
    else:
        scale = 1

    new_width = int(orig_width * scale)
    new_height = int(orig_height * scale)
    resized_image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

    # Convert the image to HSV color space for color masking
    hsv_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2HSV)

    # Define range for cyan or aqua color in HSV
    lower_cyan1 = np.array([70, 10, 20])     # Covers dim and darker cyan/aqua shades
    upper_cyan1 = np.array([90, 255, 255])    # Covers moderate cyan/aqua shades

    lower_cyan2 = np.array([90, 50, 50])      # Covers more vibrant and lighter cyan/aqua shades
    upper_cyan2 = np.array([110, 255, 255])   # Covers brighter and more saturated cyan

    # Create masks for the two different cyan/aqua ranges
    mask1 = cv2.inRange(hsv_image, lower_cyan1, upper_cyan1)
    mask2 = cv2.inRange(hsv_image, lower_cyan2, upper_cyan2)

    # Combine the two masks
    combined_mask = cv2.bitwise_or(mask1, mask2)

    # Apply the combined mask to get only the cyan/aqua regions
    cyan_region = cv2.bitwise_and(resized_image, resized_image, mask=combined_mask)

    # Convert the masked image to grayscale for further processing
    image_gray = cv2.cvtColor(cyan_region, cv2.COLOR_BGR2GRAY)

    # Calculate the average brightness
    avg_brightness = np.mean(image_gray)
    brightness_threshold = 80  # Adjust as needed

    # Brighten the image if it is dim
    if avg_brightness < brightness_threshold:
        gamma = 1  # Brightening factor; adjust based on results
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        brightened_image = cv2.LUT(resized_image, table)
        print("The image was dim. Increased the brightness.")
    else:
        brightened_image = resized_image

    # Use Gaussian blur (simulates a circular kernel smoothing)
    blurred_mask = cv2.GaussianBlur(image_gray, (ksize, ksize), 2)

    # Use Circular Kernel for Erosion
    circular_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # Replace square kernel with circular
    eroded_mask = cv2.erode(blurred_mask, circular_kernel, iterations=5)

    # Apply Gaussian Blur for Smoothing
    smoothed_mask = cv2.GaussianBlur(eroded_mask, (smooth_ksize, smooth_ksize), smooth_sigma)

    # Create Matplotlib figure without using interactive mode
    fig, axs = plt.subplots(1, 2, figsize=(18, 15))

    # Plot the original brightened image without background modification
    axs[0].imshow(cv2.cvtColor(brightened_image, cv2.COLOR_BGR2RGB))
    axs[0].set_title('Original Image')
    axs[0].axis('off')

    # Trim the "nipy_spectral" colormap to exclude white
    trimmed_cmap = trim_colormap(plt.cm.nipy_spectral, min_val=0.0, max_val=0.9)

    # Plot the Eroded Binary Mask using the trimmed colormap
    axs[1].imshow(smoothed_mask, cmap=trimmed_cmap)
    axs[1].set_title('End Result')
    axs[1].axis('off')

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    plt.close(fig)

    _, buffer = cv2.imencode('.png', brightened_image)
    io_buf = io.BytesIO(buffer)

    return buf, io_buf


@app.route('/', methods=['GET', 'POST'])
def index():
    image_data = None
    plot_data = None

    if request.method == 'POST':
        ksize = int(request.form.get('ksize', 1))
        smooth_ksize = int(request.form.get('smooth_ksize', 21))
        smooth_sigma = int(request.form.get('smooth_sigma', 20))

        if 'file' in request.files and request.files['file']:
            file = request.files['file']
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            session['uploaded_image_path'] = file_path

        if 'uploaded_image_path' in session:
            file_path = session['uploaded_image_path']
            image = cv2.imread(file_path)
            if image is not None:
                io_buf, buf = process_image(image, ksize, smooth_ksize, smooth_sigma)
                image_data = base64.b64encode(io_buf.read()).decode('utf-8')
                plot_data = base64.b64encode(buf.read()).decode('utf-8')

    #return render_template('index.html', image_data=image_data, plot_data=plot_data)
    return jsonify({
        'image_base64': image_data,
        'plot_data': plot_data
    })


# if __name__ == '__main__':
#     app.run(host='0.0.0.0', port=5001, debug=True)
