import io
import base64
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from flask import Flask, request, session, jsonify # Temporarily commented out for batch mode focus
from flask_cors import CORS # Temporarily commented out for batch mode focus
from werkzeug.utils import secure_filename
from matplotlib.colors import ListedColormap
from tkinter import Tk, filedialog
from leftupdate import analyze_left_foot_image
from rightupdate import analyze_right_foot_image

# Add this at the top of your script
RUN_MODE = "batch"  # Change to "batch" for batch mode

#Flask app setup (only active if RUN_MODE == "flask")
app = Flask(__name__)
CORS(app)
app.secret_key = 'secret_key'
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

plt.ioff()
plt.switch_backend('Agg')

def trim_colormap(cmap, min_val=0.0, max_val=0.9):
    cmap_colors = cmap(np.linspace(min_val, max_val, 256))
    return ListedColormap(cmap_colors)

def extract_cyan_mask(resized_image, ksize, smooth_ksize, smooth_sigma):
    if resized_image is None or resized_image.size == 0:
        return None, None # Handle empty image case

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
    
    # Check if image_gray is empty after conversion
    if image_gray.size == 0:
        return resized_image, np.zeros(resized_image.shape[:2], dtype=np.uint8) # Return empty mask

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
    if y.size == 0 or x.size == 0: # Handle empty mask case
        return (float('nan'), float('nan'))
    values = mask[y, x]
    return np.average(x, weights=values), np.average(y, weights=values)

def heel_forefoot_ratio(mask):
    height = mask.shape[0]
    forefoot = mask[:height//2, :]
    heel = mask[height//2:, :]
    # Add a small epsilon to avoid division by zero if forefoot is empty
    return np.sum(heel) / (np.sum(forefoot) + 1e-6)

# Function to rotate an image
def rotate_image(image, angle):
    if image is None or image.size == 0:
        return None
    (h, w) = image.shape[:2]
    center = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    # Adjust the bounding box to prevent cropping
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))
    M[0, 2] += (nW / 2) - center[0]
    M[1, 2] += (nH / 2) - center[1]
    return cv2.warpAffine(image, M, (nW, nH), borderValue=(0,0,0,0) if image.shape[2] == 4 else (0,0,0)) # Use black border

# Global variables for interactive rotation
g_start_angle = 0
g_current_angle = 0
g_start_mouse_x = 0
g_rotating = False
g_original_image = None
g_window_name = ""

def mouse_callback(event, x, y, flags, param):
    global g_start_angle, g_current_angle, g_start_mouse_x, g_rotating, g_original_image, g_window_name

    if event == cv2.EVENT_LBUTTONDOWN:
        g_rotating = True
        g_start_mouse_x = x
        g_start_angle = g_current_angle # Store the angle at the start of drag
    elif event == cv2.EVENT_MOUSEMOVE:
        if g_rotating:
            # Calculate rotation based on mouse movement (e.g., 0.1 degrees per pixel moved)
            angle_change = (x - g_start_mouse_x) * 0.2
            g_current_angle = g_start_angle + angle_change
            
            rotated_img = rotate_image(g_original_image, g_current_angle)
            if rotated_img is not None:
                # Resize to fit screen if image gets too big after rotation
                display_img = resize_for_display(rotated_img, 800, 600)
                cv2.imshow(g_window_name, display_img)
    elif event == cv2.EVENT_LBUTTONUP:
        g_rotating = False

def resize_for_display(image, max_width, max_height):
    h, w = image.shape[:2]
    scale = min(max_width / w, max_height / h) if w > 0 and h > 0 else 1
    if scale < 1:
        return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return image


def interactive_rotate(image, name="Image"):
    global g_start_angle, g_current_angle, g_start_mouse_x, g_rotating, g_original_image, g_window_name

    g_original_image = image.copy()
    g_current_angle = 0 # Reset angle for each new interactive rotation
    g_start_angle = 0
    g_rotating = False
    g_window_name = name

    cv2.namedWindow(g_window_name)
    cv2.setMouseCallback(g_window_name, mouse_callback)

    print(f"Interactive Rotation for '{name}':")
    print("  - Drag mouse left/right to rotate.")
    print("  - Press 'Enter' or 'Space' to accept.")
    print("  - Press 'Esc' to exit without saving rotation.")

    display_img = resize_for_display(image, 800, 600)
    cv2.imshow(g_window_name, display_img)

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == 13 or key == 32: # Enter or Space
            print(f"  Rotation accepted for '{name}': {g_current_angle:.2f} degrees")
            break
        elif key == 27: # Esc
            print(f"  Rotation discarded for '{name}'. Using original orientation.")
            g_current_angle = 0 # Discard changes if Esc is pressed
            break
    
    cv2.destroyWindow(g_window_name)
    return rotate_image(image, g_current_angle), g_current_angle


def process_pair(left_img_rotated, right_img_rotated, ksize=3, smooth_ksize=51, smooth_sigma=50):
    # Images are already rotated by interactive_rotate function

    left_bright, left_mask = extract_cyan_mask(left_img_rotated, ksize, smooth_ksize, smooth_sigma)
    right_bright, right_mask = extract_cyan_mask(right_img_rotated, ksize, smooth_ksize, smooth_sigma)

    max_pressure = 300
    pressure_per_val = max_pressure / 255
    
    # Ensure masks are not empty before calculating sum and mean
    left_weight = np.sum(left_mask) if left_mask is not None else 0
    right_weight = np.sum(right_mask) if right_mask is not None else 0
    total_weight = left_weight + right_weight

    data = {
        'left': {
            'max': (np.max(left_mask) * pressure_per_val) if left_mask is not None and np.any(left_mask > 0) else 0.0,
            'mean': (np.mean(left_mask[left_mask > 0]) * pressure_per_val) if left_mask is not None and np.any(left_mask > 0) else 0.0,
            'surface': np.count_nonzero(left_mask) if left_mask is not None else 0,
            'cop': calculate_cop(left_mask),
            'hf_ratio': heel_forefoot_ratio(left_mask),
        },
        'right': {
            'max': (np.max(right_mask) * pressure_per_val) if right_mask is not None and np.any(right_mask > 0) else 0.0,
            'mean': (np.mean(right_mask[right_mask > 0]) * pressure_per_val) if right_mask is not None and np.any(right_mask > 0) else 0.0,
            'surface': np.count_nonzero(right_mask) if right_mask is not None else 0,
            'cop': calculate_cop(right_mask),
            'hf_ratio': heel_forefoot_ratio(right_mask),
        },
        'left_percent': (left_weight / total_weight) * 100 if total_weight > 0 else 0,
        'right_percent': (right_weight / total_weight) * 100 if total_weight > 0 else 0,
    }
    data['asymmetry'] = abs(data['left_percent'] - data['right_percent']) if total_weight > 0 else 0

    # Generate visualization
    fig, axs = plt.subplots(1, 2, figsize=(10, 6))
    cmap = trim_colormap(plt.cm.nipy_spectral, 0, 0.9)

    # Plot left foot
    axs[0].imshow(left_mask, cmap=cmap)
    axs[0].set_title(f"Left Foot\nMax: {data['left']['max']:.2f} kPa\nMean: {data['left']['mean']:.2f} kPa\nCOP: ({data['left']['cop'][0]:.1f}, {data['left']['cop'][1]:.1f})\nHeel-Forefoot Ratio: {data['left']['hf_ratio']:.2f}")
    if not np.isnan(data['left']['cop'][0]): # Only scatter if COP is valid
        axs[0].scatter(*data['left']['cop'], color='white', s=100, edgecolor='black')
    axs[0].axis('off')

    # Plot right foot
    axs[1].imshow(right_mask, cmap=cmap)
    axs[1].set_title(f"Right Foot\nMax: {data['right']['max']:.2f} kPa\nMean: {data['right']['mean']:.2f} kPa\nCOP: ({data['right']['cop'][0]:.1f}, {data['right']['cop'][1]:.1f})\nHeel-Forefoot Ratio: {data['right']['hf_ratio']:.2f}")
    if not np.isnan(data['right']['cop'][0]): # Only scatter if COP is valid
        axs[1].scatter(*data['right']['cop'], color='white', s=100, edgecolor='black')
    axs[1].axis('off')

    # Create output folder
    os.makedirs("outputs", exist_ok=True)

    # Normalize masks and apply colormap
    left_colormap = (trim_colormap(plt.cm.nipy_spectral, 0, 0.9)(left_mask.astype(np.float32)/255.0)[:, :, :3] * 255).astype(np.uint8)
    right_colormap = (trim_colormap(plt.cm.nipy_spectral, 0, 0.9)(right_mask.astype(np.float32)/255.0)[:, :, :3] * 255).astype(np.uint8)

    # Save RGB colormaps (convert to BGR for OpenCV)
    cv2.imwrite("outputs/left_colormap_output.png", cv2.cvtColor(left_colormap, cv2.COLOR_RGB2BGR))
    cv2.imwrite("outputs/right_colormap_output.png", cv2.cvtColor(right_colormap, cv2.COLOR_RGB2BGR))

    analyze_left_foot_image("outputs/left_colormap_output.png")
    analyze_right_foot_image("outputs/right_colormap_output.png")

    fig.suptitle(f"Weight Distribution\nLeft: {data['left_percent']:.2f}% | Right: {data['right_percent']:.2f}%\nAsymmetry Index: {data['asymmetry']:.2f}%")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    plt.close()

    return data, base64.b64encode(buf.read()).decode()

#Flask route (only active if RUN_MODE == "flask")
@app.route('/', methods=['POST'])
def analyze_route():
    if 'file' not in request.files or request.files['file'].filename == '':
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['file']
    ksize = int(request.form.get('ksize', 3))
    smooth_ksize = int(request.form.get('smooth_ksize', 51))
    smooth_sigma = int(request.form.get('smooth_sigma', 50))
    left_rotation = float(request.form.get('left_rotation', 0))
    right_rotation = float(request.form.get('right_rotation', 0))

    full_img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if full_img is None:
        return jsonify({'error': 'Failed to load image'}), 400

    h, w = full_img.shape[:2]
    mid = w // 2
    left_img = full_img[:, :mid]
    right_img = full_img[:, mid:]

    rotated_left_img = rotate_image(left_img, left_rotation)
    rotated_right_img = rotate_image(right_img, right_rotation)

    try:
        data, chart = process_pair(rotated_left_img, rotated_right_img, ksize, smooth_ksize, smooth_sigma)

        # --- Add base64 encoding for saved colormap images ---
        def encode_image_to_base64(image_path):
            with open(image_path, "rb") as img_file:
                return base64.b64encode(img_file.read()).decode('utf-8')

        left_base64 = encode_image_to_base64("outputs/left_colormap_output.png")
        right_base64 = encode_image_to_base64("outputs/right_colormap_output.png")
        left_path = "outputs/left_colormap_output.png"
        right_path = "outputs/right_colormap_output.png"

        left_response = analyze_left_foot_image(left_path)
        right_response = analyze_right_foot_image(right_path)


        return jsonify({
            'data': data,
            'image_base64': chart,
            'left_colormap_image': left_base64,
            'right_colormap_image': right_base64,
            'left_analysis': left_response,
            'right_analysis': right_response,
        })

    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500



#     report = f"""
# === Plantar Pressure Report ===
# Left Foot Max Pressure: {data['left']['max']:.2f} kPa
# Right Foot Max Pressure: {data['right']['max']:.2f} kPa
# Left Foot Mean Pressure: {data['left']['mean']:.2f} kPa
# Right Foot Mean Pressure: {data['right']['mean']:.2f} kPa
# Left Foot Surface Area: {data['left']['surface']} px
# Right Foot Surface Area: {data['right']['surface']} px
# Left Foot COP: ({data['left']['cop'][0]:.2f}, {data['left']['cop'][1]:.2f})
# Right Foot COP: ({data['right']['cop'][0]:.2f}, {data['right']['cop'][1]:.2f})
# Left Foot Heel-Forefoot Pressure Ratio: {data['left']['hf_ratio']:.2f}
# Right Foot Heel-Forefoot Pressure Ratio: {data['right']['hf_hf_ratio']:.2f}
# Weight Distribution: Left = {data['left_percent']:.2f}%, Right = {data['right_percent']:.2f}%
# Asymmetry Index: {data['asymmetry']:.2f}%
# """


# if __name__ == '__main__':
#     if RUN_MODE == "flask":
#         app.run(host='0.0.0.0', port=5001, debug=True) # Uncomment if you want to run flask
#         print("Flask mode is commented out for interactive batch demo. Change RUN_MODE if needed.")

#     elif RUN_MODE == "batch":
#         Tk().withdraw()
#         path = filedialog.askopenfilename(
#             title="Select Plantar Pressure Image",
#             filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")]
#         )

#         if not path:
#             print("❌ No file selected.")
#             exit()

#         full_img = cv2.imread(path)
#         if full_img is None:
#             print("❌ Unable to load image.")
#             exit()

#         h, w = full_img.shape[:2]
#         left_img_original = full_img[:, :w // 2]
#         right_img_original = full_img[:, w // 2:]

#         # --- Interactive Rotation for Left Image ---
#         # Make a copy for interactive rotation so original isn't modified directly during interaction
#         # rotated_left_img, final_left_angle = interactive_rotate(left_img_original.copy(), "Rotate Left Foot (Drag, Enter/Space to Accept, Esc to Skip)")
        
#         # # --- Interactive Rotation for Right Image ---
#         # rotated_right_img, final_right_angle = interactive_rotate(right_img_original.copy(), "Rotate Right Foot (Drag, Enter/Space to Accept, Esc to Skip)")
#         # Directly assign original images as rotated
#         rotated_left_img = left_img_original.copy()
#         rotated_right_img = right_img_original.copy()
#         final_left_angle = 0.0
#         final_right_angle = 0.0



#         try:
#             # Pass the already rotated images to process_pair
#             data, chart_base64 = process_pair(rotated_left_img, rotated_right_img)
#         except Exception as e:
#             print(f"❌ Error processing image: {e}")
#             exit()

#         print(f"\n✅ {os.path.basename(path)}")
#         print(f"  Left Foot Final Rotation: {final_left_angle:.2f} degrees")
#         print(f"  Right Foot Final Rotation: {final_right_angle:.2f} degrees")
#         print(f"  Left Max Pressure: {data['left']['max']:.2f} kPa")
#         print(f"  Right Max Pressure: {data['right']['max']:.2f} kPa")
#         print(f"  Asymmetry Index: {data['asymmetry']:.2f}%")

#         # Save and display chart
#         out_dir = "outputs"
#         os.makedirs(out_dir, exist_ok=True)
#         out_img_path = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(path))[0]}_output.png")

#         chart_bytes = base64.b64decode(chart_base64)
#         with open(out_img_path, "wb") as f:
#             f.write(chart_bytes)

#         # Display chart image
#         nparr = np.frombuffer(chart_bytes, np.uint8)
#         chart_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
#         if chart_img is not None:
#             cv2.imshow("Plantar Pressure Output", chart_img)
#             cv2.waitKey(0)
#             cv2.destroyAllWindows()
#         else:
#             print("⚠️ Failed to decode chart image for display.")
if __name__ == '__main__':
    if RUN_MODE == "flask":
        app.run(host='0.0.0.0', port=5001, debug=True)

    elif RUN_MODE == "batch":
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
        left_img_original = full_img[:, :w // 2]
        right_img_original = full_img[:, w // 2:]

        # 🚫 Skip rotation and directly assign
        rotated_left_img = left_img_original.copy()
        rotated_right_img = right_img_original.copy()
        final_left_angle = 0.0
        final_right_angle = 0.0

        try:
            data, chart_base64 = process_pair(rotated_left_img, rotated_right_img)
        except Exception as e:
            print(f"❌ Error processing image: {e}")
            exit()

        print(f"\n✅ {os.path.basename(path)}")
        print(f"  Left Foot Final Rotation: {final_left_angle:.2f} degrees")
        print(f"  Right Foot Final Rotation: {final_right_angle:.2f} degrees")
        print(f"  Left Max Pressure: {data['left']['max']:.2f} kPa")
        print(f"  Right Max Pressure: {data['right']['max']:.2f} kPa")
        print(f"  Asymmetry Index: {data['asymmetry']:.2f}%")

        # Save and display chart
        out_dir = "outputs"
        os.makedirs(out_dir, exist_ok=True)
        out_img_path = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(path))[0]}_output.png")

        chart_bytes = base64.b64decode(chart_base64)
        with open(out_img_path, "wb") as f:
            f.write(chart_bytes)

        chart_img = cv2.imdecode(np.frombuffer(chart_bytes, np.uint8), cv2.IMREAD_COLOR)
        if chart_img is not None:
            cv2.imshow("Plantar Pressure Output", chart_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print("⚠️ Failed to decode chart image for display.")
