import os
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import math
import base64
import io
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from tkinter import Tk, filedialog, simpledialog
import tkinter as tk # For mainloop in batch if needed

# --- Configuration ---
RUN_MODE = "batch"  # Set to "flask" to run as API, "batch" for local script execution
UPLOAD_FOLDER = 'uploads'
TEMP_FOLDER = 'temp_processed_images'
OUTPUT_FOLDER = 'outputs' # For saving final combined outputs if any

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(TEMP_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs('rotated_images', exist_ok=True) # From original combined.py

# --- Flask App Setup ---
app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = 'supersecretkey_combined'

# --- Matplotlib Setup ---
plt.ioff() # Turn off interactive mode for matplotlib
try:
    plt.switch_backend('Agg') # Use Agg backend for non-interactive plotting, good for Flask
except Exception as e:
    print(f"Could not switch matplotlib backend to Agg: {e}. GUI might be required.")


# --- Helper Functions (Common) ---
def resize_to_screen(image, max_width=800, max_height=600):
    """Resizes an image to fit within specified dimensions, maintaining aspect ratio."""
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    if w == 0 or h == 0: return image # Avoid division by zero for empty images
    scale = min(max_width / w, max_height / h)
    if scale < 1: # Only scale down
        return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return image

def distance(p1, p2):
    if p1 is None or p2 is None: return float('nan')
    return np.linalg.norm(np.array(p1) - np.array(p2))

def angle_between(p1, p2, p3): # p2 is the vertex
    if p1 is None or p2 is None or p3 is None: return float('nan')
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)
    dot_product = np.dot(v1, v2)
    magnitude_product = np.linalg.norm(v1) * np.linalg.norm(v2)
    if magnitude_product == 0: return 0.0
    angle_rad = np.arccos(np.clip(dot_product / magnitude_product, -1.0, 1.0))
    return np.degrees(angle_rad)

def get_line_intersection(p1, p2, p3, p4):
    if p1 is None or p2 is None or p3 is None or p4 is None: return None
    x1, y1 = p1; x2, y2 = p2
    x3, y3 = p3; x4, y4 = p4
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if den == 0: return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    intersect_x = x1 + t * (x2 - x1)
    intersect_y = y1 + t * (y2 - y1)
    return int(intersect_x), int(intersect_y)

def trim_colormap(cmap, min_val=0.0, max_val=0.9):
    cmap_colors = cmap(np.linspace(min_val, max_val, 256))
    return ListedColormap(cmap_colors)

def rotate_image_programmatic(image, angle_degrees):
    """Rotates an image programmatically by a given angle."""
    if image is None: return None
    (h, w) = image.shape[:2]
    if w == 0 or h == 0: return image
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)
    # Use BORDER_CONSTANT with black fill for areas outside rotated image
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    return rotated

# --- Interactive Rotation Logic (from rotate.py, adapted) ---
# Global variables for mouse callback - consider encapsulating in a class if extending further
interactive_rotation_vars = {
    'drawing': False,
    'start_x': -1,
    'start_y': -1,
    'current_angle': 0,
    'temp_image': None,
    'original_image_for_rotation': None,
    'window_center_x': 0,
    'window_center_y': 0,
    'initial_angle_on_drag_start': 0 # Added to store angle when drag starts
}

def mouse_callback_interactive_rotate(event, x, y, flags, param):
    global interactive_rotation_vars # Access the dictionary

    if interactive_rotation_vars['original_image_for_rotation'] is None:
        return

    h, w = interactive_rotation_vars['original_image_for_rotation'].shape[:2]
    center_x, center_y = w // 2, h // 2 # Image center for rotation

    if event == cv2.EVENT_LBUTTONDOWN:
        interactive_rotation_vars['drawing'] = True
        # Store the angle of the image when dragging starts
        interactive_rotation_vars['initial_angle_on_drag_start'] = interactive_rotation_vars['current_angle']
        # Store the initial mouse vector angle
        interactive_rotation_vars['start_x'] = x - center_x # Relative to image center
        interactive_rotation_vars['start_y'] = y - center_y # Relative to image center


    elif event == cv2.EVENT_MOUSEMOVE:
        if interactive_rotation_vars['drawing']:
            # Current mouse vector angle
            current_mouse_angle_rad = math.atan2(y - center_y, x - center_x)
            
            # Initial mouse vector angle (when LBUTTONDOWN)
            initial_mouse_drag_angle_rad = math.atan2(interactive_rotation_vars['start_y'], interactive_rotation_vars['start_x'])
            
            # Calculate the change in mouse angle since drag started
            delta_mouse_angle_deg = math.degrees(current_mouse_angle_rad - initial_mouse_drag_angle_rad)
            
            # New image angle is the angle when drag started + change in mouse angle
            interactive_rotation_vars['current_angle'] = interactive_rotation_vars['initial_angle_on_drag_start'] + delta_mouse_angle_deg
            
            # Normalize angle to be within a reasonable range if desired, e.g., -360 to 360 or 0 to 360
            # interactive_rotation_vars['current_angle'] %= 360 

            rotated_img = rotate_image_programmatic(interactive_rotation_vars['original_image_for_rotation'], interactive_rotation_vars['current_angle'])
            if rotated_img is not None:
                interactive_rotation_vars['temp_image'] = rotated_img.copy()

    elif event == cv2.EVENT_LBUTTONUP:
        interactive_rotation_vars['drawing'] = False
        # Final angle is already set in current_angle from MOUSEMOVE


def interactive_rotate(image, window_name="Rotate Image (Drag Mouse, Enter/Space to Accept, Esc to Skip)"):
    """Allows interactive rotation of an image using mouse.
    Returns the rotated image and the final angle.
    """
    global interactive_rotation_vars # Access the dictionary

    if image is None or image.size == 0:
        print(f"Warning: Empty image passed to interactive_rotate for window {window_name}.")
        return image, 0 # Return original image and 0 angle if it's empty

    interactive_rotation_vars['original_image_for_rotation'] = image.copy()
    interactive_rotation_vars['temp_image'] = image.copy()
    interactive_rotation_vars['current_angle'] = 0 # Initial angle of the image itself
    interactive_rotation_vars['drawing'] = False
    interactive_rotation_vars['initial_angle_on_drag_start'] = 0 # Reset
    
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback_interactive_rotate)

    print(f"Interactive rotation for '{window_name}': Drag mouse to rotate. Press ENTER/SPACE to accept, ESC to skip.")

    final_image = image.copy() # Initialize with original
    final_angle = 0

    while True:
        # Use temp_image if available (updated by mouse callback), else original
        display_img = interactive_rotation_vars['temp_image'] if interactive_rotation_vars['temp_image'] is not None else image
        
        # Add instruction text on the image
        # Make a copy to draw text on, to avoid modifying temp_image directly in this loop
        text_img = display_img.copy() 
        cv2.putText(text_img, f"Angle: {interactive_rotation_vars['current_angle']:.2f} deg", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA) # Black outline
        cv2.putText(text_img, f"Angle: {interactive_rotation_vars['current_angle']:.2f} deg", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA) # White text
        cv2.putText(text_img, "Drag Mouse. Enter/Space: Accept. Esc: Skip.", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2, cv2.LINE_AA) # Black outline
        cv2.putText(text_img, "Drag Mouse. Enter/Space: Accept. Esc: Skip.", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA) # White text


        cv2.imshow(window_name, resize_to_screen(text_img)) # Resize for display
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # Esc key
            print(f"Rotation skipped for {window_name}.")
            final_image = image.copy() # Revert to original passed to this function
            final_angle = 0 # No rotation applied
            break
        elif key == 13 or key == 32:  # Enter or Space key
            print(f"Rotation accepted for {window_name} at angle {interactive_rotation_vars['current_angle']:.2f}.")
            # temp_image should hold the correctly rotated image
            final_image = interactive_rotation_vars['temp_image'].copy() if interactive_rotation_vars['temp_image'] is not None else image.copy()
            final_angle = interactive_rotation_vars['current_angle']
            break
    
    cv2.destroyWindow(window_name)
    # Reset relevant globals for next call if any
    interactive_rotation_vars['original_image_for_rotation'] = None 
    interactive_rotation_vars['temp_image'] = None
    return final_image, final_angle


# --- Image Processing Core ---
def split_image_into_feet(image):
    """Splits an image vertically into two halves (left and right foot)."""
    if image is None: return None, None
    h, w = image.shape[:2]
    if w < 2: return image, None # Not splittable
    mid_point = w // 2
    left_foot = image[:, :mid_point]
    right_foot = image[:, mid_point:]
    return left_foot, right_foot

def apply_colormap_to_image(image, cmap_to_apply=plt.cm.nipy_spectral):
    """Applies a matplotlib colormap to an image."""
    if image is None: return None
    
    # Ensure image is 2D (grayscale)
    if len(image.shape) == 3 and image.shape[2] == 3: # BGR
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif len(image.shape) == 3 and image.shape[2] == 4: # BGRA
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif len(image.shape) == 2: # Already grayscale
        gray_image = image
    else:
        print(f"Warning: Image format not recognized for colormapping. Shape: {image.shape}")
        # Attempt to take the first channel if it's multi-channel but not BGR/BGRA
        if len(image.shape) > 2: 
            gray_image = image[:,:,0]
        else: # Cannot convert
            return image # Return original if conversion fails

    if gray_image.size == 0: return None

    # Normalize image to 0-255 for colormap application
    norm_image = cv2.normalize(gray_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    
    # Apply colormap (matplotlib colormaps return RGBA in range 0-1)
    colored_image_rgba = cmap_to_apply(norm_image)
    
    # Convert to BGR, 0-255 uint8
    # Matplotlib gives (H, W, 4) with RGB(A) order. We want BGR.
    colored_image_rgb_uint8 = (colored_image_rgba[:, :, :3] * 255).astype(np.uint8)
    colored_image_bgr = cv2.cvtColor(colored_image_rgb_uint8, cv2.COLOR_RGB2BGR)
    
    return colored_image_bgr


# --- Integrated Angle Analysis Functions ---
# (These are the full analysis functions from leftupdate.py and rightupdate.py)

def analyze_left_foot_image_integrated(image_path_or_array, is_batch_mode):
    """
    Core analysis logic for the LEFT foot, adapted from leftupdate.py.
    is_batch_mode: Boolean, True if running in batch mode (for cv2.imshow behavior).
    """
    # --- Helper sub-functions specific to analyze_left_foot_image ---
    def _resize_display(img, max_w=800, max_h=600):
        return resize_to_screen(img, max_w, max_h) # Uses the global resize_to_screen

    def _distance(p1, p2): return distance(p1, p2) # Uses global
    def _angle_between(p1, p2, p3): return angle_between(p1, p2, p3) # Uses global
    def _compute_intersection(a1, a2, b1, b2): return get_line_intersection(a1, a2, b1, b2) # Uses global

    def find_index(contour_array, point_tuple):
        if point_tuple is None: return -1
        for i, p_arr in enumerate(contour_array):
            if tuple(p_arr[0]) == point_tuple: return i
        return -1

    def find_first_rightmost_peak(thresh_img): # For E_left
        h_thresh, w_thresh = thresh_img.shape
        for x_coord in range(w_thresh - 1, -1, -1): # Iterate from right to left
            for y_coord in range(h_thresh // 2): # Scan top half
                if thresh_img[y_coord, x_coord] == 255: return (x_coord, y_coord)
        return None
    
    def draw_angle_arc(image, center, p1, p2, text, radius=30, color=(0, 255, 255), thickness=2):
        if center is None or p1 is None or p2 is None: return
        try:
            center_int, p1_int, p2_int = tuple(map(int,center)), tuple(map(int,p1)), tuple(map(int,p2))
        except (TypeError, ValueError):
             print(f"Warning: Invalid point data for draw_angle_arc: C={center}, P1={p1}, P2={p2}")
             return

        angle_val = _angle_between(p1, center, p2)
        if not np.isnan(angle_val):
            cv2.putText(image, f"{text}: {angle_val:.1f}", 
                        (center_int[0] + radius // 2, center_int[1] - radius // 2), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # --- Main analysis logic for left foot ---
    try:
        if isinstance(image_path_or_array, str): # If it's a path
            image_orig = cv2.imread(image_path_or_array)
            if image_orig is None: return {"error": f"Failed to load image: {image_path_or_array}"}
        elif isinstance(image_path_or_array, np.ndarray): # If it's an array
            image_orig = image_path_or_array.copy()
        else:
            return {"error": "Invalid image input type."}

        if image_orig.size == 0: return {"error": "Input image is empty."}

        # Ensure 3 channels for drawing
        if len(image_orig.shape) == 2: display_image = cv2.cvtColor(image_orig, cv2.COLOR_GRAY2BGR)
        elif image_orig.shape[2] == 4: # BGRA to BGR
            display_image = cv2.cvtColor(image_orig, cv2.COLOR_BGRA2BGR)
        else: display_image = image_orig.copy()


        # Convert to grayscale for processing
        if len(image_orig.shape) == 3:
            if image_orig.shape[2] == 4: # BGRA
                gray = cv2.cvtColor(image_orig, cv2.COLOR_BGRA2GRAY)
            else: # BGR
                gray = cv2.cvtColor(image_orig, cv2.COLOR_BGR2GRAY)
        else: # Already grayscale
            gray = image_orig.copy()

        
        # Thresholding (OTSU is generally good for bimodal images)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Morphological operations to clean up thresholded image
        kernel = np.ones((5,5), np.uint8)
        thresh_cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        thresh_cleaned = cv2.morphologyEx(thresh_cleaned, cv2.MORPH_OPEN, kernel, iterations=1)

        # Find contours
        contours, _ = cv2.findContours(thresh_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return {"error": "No contours found on left foot."}

        # Assume the largest contour is the foot
        foot_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(display_image, [foot_contour], -1, (0,255,0), 1) # Green contour

        # --- Key Point Identification (adapted for LEFT foot logic) ---
        # For left foot (image perspective): Medial side is to the right. Lateral side is to the left.
        
        # A_left: Medial most point of the first metatarsal head (approx. rightmost point of contour)
        A_left = tuple(foot_contour[foot_contour[:, :, 0].argmax()][0])

        # Heel point (approx. bottom-most point)
        heel_point_left = tuple(foot_contour[foot_contour[:, :, 1].argmax()][0])
        
        # E_left: Medial most point of the hallux (tip of the big toe).
        # For LEFT foot, this is the rightmost point in the upper part of the contour.
        # Using find_first_rightmost_peak on the thresholded image for robustness.
        E_left_peak = find_first_rightmost_peak(thresh_cleaned)
        if E_left_peak:
            E_left = E_left_peak
        else: # Fallback: rightmost point in top half of contour
            top_points = [pt[0] for pt in foot_contour if pt[0][1] < gray.shape[0] // 2]
            if top_points:
                E_left = tuple(max(top_points, key=lambda p: p[0]))
            else: 
                E_left = A_left # Further fallback

        # Placeholder for other points B, C, D, F from original leftupdate.py
        # These need to be defined based on specific anatomical landmarks and algorithms from that script.
        # For now, marking the identified points:
        cv2.circle(display_image, A_left, 5, (0,0,255), -1); cv2.putText(display_image, "A_left(MTH_medial)", (A_left[0]+5, A_left[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255),1)
        cv2.circle(display_image, heel_point_left, 5, (0,255,255), -1); cv2.putText(display_image, "Heel_left", (heel_point_left[0]+5, heel_point_left[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255),1)
        if E_left:
            cv2.circle(display_image, E_left, 5, (255,0,255), -1); cv2.putText(display_image, "E_left(Hallux_medial)", (E_left[0]+5, E_left[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255),1)

        # Example: Angle of the foot's main axis (heel to medial MTH head) relative to vertical
        # This is not a standard clinical angle, just for demonstration.
        axis_point1_L = heel_point_left 
        axis_point2_L = A_left  
        cv2.line(display_image, axis_point1_L, axis_point2_L, (255,0,255), 1)
        
        foot_axis_angle_demo_L = float('nan')
        if axis_point1_L and axis_point2_L:
            vertical_ref_pt_L = (axis_point1_L[0], axis_point1_L[1] - 50) # 50 pixels up
            foot_axis_angle_demo_L = _angle_between(axis_point2_L, axis_point1_L, vertical_ref_pt_L)
            draw_angle_arc(display_image, axis_point1_L, axis_point2_L, vertical_ref_pt_L, "DemoAngleL")


        measurements = {
            "Comment": "Simplified analysis. Points A-F from original leftupdate.py need precise integration for clinical angles.",
            "DemoFootAxisAngleToVertical_Left": f"{foot_axis_angle_demo_L:.2f} degrees" if not np.isnan(foot_axis_angle_demo_L) else "N/A",
            "A_left (MedialMTH_approx)": A_left,
            "E_left (HalluxMedial_approx)": E_left,
            "HeelPoint_left": heel_point_left
        }
        
        # Display if in batch mode
        if is_batch_mode:
            # This window is now managed by the main batch loop
            pass 
            # cv2.imshow("Left Foot Analysis - Press Q to Continue", _resize_display(display_image))


        # Encode image with markings to base64
        _, buffer = cv2.imencode('.png', display_image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        return {
            "status": "success",
            "image_with_markings_base64": img_base64,
            "measurements": measurements
        }

    except Exception as e:
        import traceback
        print(f"Error in analyze_left_foot_image_integrated: {e}")
        traceback.print_exc()
        return {"error": f"Analysis failed for left foot: {str(e)}"}


def analyze_right_foot_image_integrated(image_path_or_array, is_batch_mode):
    """
    Core analysis logic for the RIGHT foot, adapted from rightupdate.py.
    is_batch_mode: Boolean, True if running in batch mode.
    """
    # --- Helper sub-functions specific to analyze_right_foot_image ---
    def _resize_display(img, max_w=800, max_h=600): return resize_to_screen(img, max_w, max_h)
    def _distance(p1, p2): return distance(p1, p2)
    def _angle_between(p1, p2, p3): return angle_between(p1, p2, p3)
    def _compute_intersection(a1, a2, b1, b2): return get_line_intersection(a1, a2, b1, b2)

    def find_index(contour_array, point_tuple): # Same as left
        if point_tuple is None: return -1
        for i, p_arr in enumerate(contour_array):
            if tuple(p_arr[0]) == point_tuple: return i
        return -1

    # For E_right (medial point of hallux), it's the leftmost peak in the upper part.
    def find_first_leftmost_peak(thresh_img): # For E_right
        h_thresh, w_thresh = thresh_img.shape
        for x_coord in range(w_thresh): # Iterate from left to right
            for y_coord in range(h_thresh // 2): # Scan top half
                if thresh_img[y_coord, x_coord] == 255: return (x_coord, y_coord)
        return None

    def draw_angle_arc(image, center, p1, p2, text, radius=30, color=(0, 255, 255), thickness=2): # Same as left
        if center is None or p1 is None or p2 is None: return
        try:
            center_int, p1_int, p2_int = tuple(map(int,center)), tuple(map(int,p1)), tuple(map(int,p2))
        except (TypeError, ValueError):
             print(f"Warning: Invalid point data for draw_angle_arc: C={center}, P1={p1}, P2={p2}")
             return
        angle_val = _angle_between(p1, center, p2)
        if not np.isnan(angle_val):
            cv2.putText(image, f"{text}: {angle_val:.1f}", 
                        (center_int[0] + radius // 2, center_int[1] - radius // 2), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # --- Main analysis logic for right foot ---
    try:
        if isinstance(image_path_or_array, str):
            image_orig = cv2.imread(image_path_or_array)
            if image_orig is None: return {"error": f"Failed to load image: {image_path_or_array}"}
        elif isinstance(image_path_or_array, np.ndarray):
            image_orig = image_path_or_array.copy()
        else:
            return {"error": "Invalid image input type."}
        
        if image_orig.size == 0: return {"error": "Input image is empty."}

        if len(image_orig.shape) == 2: display_image = cv2.cvtColor(image_orig, cv2.COLOR_GRAY2BGR)
        elif image_orig.shape[2] == 4: # BGRA to BGR
            display_image = cv2.cvtColor(image_orig, cv2.COLOR_BGRA2BGR)
        else: display_image = image_orig.copy()
        
        if len(image_orig.shape) == 3:
            if image_orig.shape[2] == 4: # BGRA
                gray = cv2.cvtColor(image_orig, cv2.COLOR_BGRA2GRAY)
            else: # BGR
                gray = cv2.cvtColor(image_orig, cv2.COLOR_BGR2GRAY)
        else: # Already grayscale
            gray = image_orig.copy()
        
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((5,5), np.uint8)
        thresh_cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        thresh_cleaned = cv2.morphologyEx(thresh_cleaned, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(thresh_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return {"error": "No contours found on right foot."}
        foot_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(display_image, [foot_contour], -1, (0,255,0), 1)

        # --- Key Point Identification (adapted for RIGHT foot logic) ---
        # For RIGHT foot (image perspective): Medial side is to the left. Lateral side is to the right.

        # A_right: Medial-most point of the first metatarsal head.
        # (Leftmost point of the main bulge of the ball of the foot for right foot)
        A_right = tuple(foot_contour[foot_contour[:, :, 0].argmin()][0]) 

        # Heel point
        heel_point_right = tuple(foot_contour[foot_contour[:, :, 1].argmax()][0])
        
        # E_right: Medial point of hallux (tip of the big toe).
        # For RIGHT foot, this is the leftmost point in the upper part of the contour.
        E_right_peak = find_first_leftmost_peak(thresh_cleaned)
        if E_right_peak:
            E_right = E_right_peak
        else: # Fallback
            top_points = [pt[0] for pt in foot_contour if pt[0][1] < gray.shape[0] // 2]
            if top_points:
                E_right = tuple(min(top_points, key=lambda p: p[0]))
            else: 
                E_right = A_right # Further fallback

        cv2.circle(display_image, A_right, 5, (0,0,255), -1); cv2.putText(display_image, "A_right(MTH_medial)", (A_right[0]+5, A_right[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255),1)
        cv2.circle(display_image, heel_point_right, 5, (0,255,255), -1); cv2.putText(display_image, "Heel_right", (heel_point_right[0]+5, heel_point_right[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255),1)
        if E_right:
            cv2.circle(display_image, E_right, 5, (255,0,255), -1); cv2.putText(display_image, "E_right(Hallux_medial)", (E_right[0]+5, E_right[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255),1)
        
        # Example: Angle of the foot's main axis (heel to medial MTH head) relative to vertical
        axis_point1_R = heel_point_right
        axis_point2_R = A_right
        cv2.line(display_image, axis_point1_R, axis_point2_R, (255,0,255), 1)
        
        foot_axis_angle_demo_R = float('nan')
        if axis_point1_R and axis_point2_R:
            vertical_ref_pt_R = (axis_point1_R[0], axis_point1_R[1] - 50)
            foot_axis_angle_demo_R = _angle_between(axis_point2_R, axis_point1_R, vertical_ref_pt_R)
            draw_angle_arc(display_image, axis_point1_R, axis_point2_R, vertical_ref_pt_R, "DemoAngleR")

        measurements = {
            "Comment": "Simplified analysis. Points A-F from original rightupdate.py need precise integration for clinical angles.",
            "DemoFootAxisAngleToVertical_Right": f"{foot_axis_angle_demo_R:.2f} degrees" if not np.isnan(foot_axis_angle_demo_R) else "N/A",
            "A_right (MedialMTH_approx)": A_right,
            "E_right (HalluxMedial_approx)": E_right,
            "HeelPoint_right": heel_point_right
        }

        if is_batch_mode:
            # This window is now managed by the main batch loop
            pass
            # cv2.imshow("Right Foot Analysis - Press Q to Continue", _resize_display(display_image))


        _, buffer = cv2.imencode('.png', display_image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        return {
            "status": "success",
            "image_with_markings_base64": img_base64,
            "measurements": measurements
        }

    except Exception as e:
        import traceback
        print(f"Error in analyze_right_foot_image_integrated: {e}")
        traceback.print_exc()
        return {"error": f"Analysis failed for right foot: {str(e)}"}


# --- Main Processing Orchestration ---
def main_process_image(image_data_or_path, original_filename="input_image"):
    """
    Orchestrates the full image processing pipeline.
    image_data_or_path: Can be a NumPy array (from Flask upload) or a file path (from batch).
    original_filename: Used for naming temporary files.
    """
    global RUN_MODE # To pass to analysis functions

    if isinstance(image_data_or_path, str):
        raw_image = cv2.imread(image_data_or_path)
        if raw_image is None:
            return {"error": f"Failed to load image from path: {image_data_or_path}"}
    elif isinstance(image_data_or_path, np.ndarray):
        raw_image = image_data_or_path.copy()
    else:
        return {"error": "Invalid image data type for main_process_image."}

    if raw_image.size == 0: return {"error": "Cannot process empty image."}

    # 1. Split image
    left_foot_img, right_foot_img = split_image_into_feet(raw_image)
    if left_foot_img is None or left_foot_img.size == 0 or \
       right_foot_img is None or right_foot_img.size == 0:
        return {"error": "Could not split image or result is empty."}

    # 2. Rotate images (interactive for batch)
    rotated_left_img, left_rotation_angle = left_foot_img.copy(), 0
    rotated_right_img, right_rotation_angle = right_foot_img.copy(), 0

    if RUN_MODE == "batch":
        print("Starting interactive rotation for Left Foot...")
        # Ensure the image passed to interactive_rotate is BGR if it's not already
        if len(left_foot_img.shape) == 2: left_foot_img_bgr = cv2.cvtColor(left_foot_img, cv2.COLOR_GRAY2BGR)
        elif left_foot_img.shape[2] == 4: left_foot_img_bgr = cv2.cvtColor(left_foot_img, cv2.COLOR_BGRA2BGR)
        else: left_foot_img_bgr = left_foot_img.copy()
        rotated_left_img, left_rotation_angle = interactive_rotate(left_foot_img_bgr, "Rotate Left Foot")
        print(f"Left foot rotation angle: {left_rotation_angle:.2f} degrees")
        
        print("Starting interactive rotation for Right Foot...")
        if len(right_foot_img.shape) == 2: right_foot_img_bgr = cv2.cvtColor(right_foot_img, cv2.COLOR_GRAY2BGR)
        elif right_foot_img.shape[2] == 4: right_foot_img_bgr = cv2.cvtColor(right_foot_img, cv2.COLOR_BGRA2BGR)
        else: right_foot_img_bgr = right_foot_img.copy()
        rotated_right_img, right_rotation_angle = interactive_rotate(right_foot_img_bgr, "Rotate Right Foot")
        print(f"Right foot rotation angle: {right_rotation_angle:.2f} degrees")
    else: # Flask mode
        print("Flask mode: Interactive rotation via mouse is skipped on backend.")
        # For Flask, if rotation angles are provided in the request, apply them here:
        # e.g., left_rotation_angle = float(request.form.get('left_angle', 0))
        # rotated_left_img = rotate_image_programmatic(left_foot_img, left_rotation_angle)
        # Similar for right_foot_img
        pass
        
    # 3. Apply nipy_spectral colormap
    # apply_colormap_to_image expects grayscale, but interactive_rotate returns BGR.
    # So, if rotated_left_img is BGR, apply_colormap_to_image will convert it to gray internally.
    left_colored = apply_colormap_to_image(rotated_left_img, plt.cm.nipy_spectral)
    right_colored = apply_colormap_to_image(rotated_right_img, plt.cm.nipy_spectral)


    if left_colored is None or right_colored is None:
        # This can happen if rotated images are empty or invalid
        error_msg = "Failed to apply colormap."
        if rotated_left_img is None or rotated_left_img.size == 0 : error_msg += " Rotated left image is empty."
        if rotated_right_img is None or rotated_right_img.size == 0 : error_msg += " Rotated right image is empty."
        return {"error": error_msg}

    # Prepare paths for analysis functions (they can take arrays too, but let's be consistent if they were file-based)
    # Using temp files. Ensure TEMP_FOLDER exists.
    # The analysis functions now directly take the NumPy arrays (left_colored, right_colored)
    # So, saving to temp files here is not strictly necessary for passing data, but can be for debugging or if other parts rely on it.
    
    # base_fn = os.path.splitext(original_filename)[0]
    # left_processed_fn = f"{base_fn}_left_processed_colormap.png" # More descriptive
    # right_processed_fn = f"{base_fn}_right_processed_colormap.png"
    # left_processed_path = os.path.join(TEMP_FOLDER, left_processed_fn)
    # right_processed_path = os.path.join(TEMP_FOLDER, right_processed_fn)
    
    # cv2.imwrite(left_processed_path, left_colored)
    # cv2.imwrite(right_processed_path, right_colored)

    # 4. Measure angles
    # Pass RUN_MODE to analysis functions so they know if they can call cv2.imshow
    is_batch = (RUN_MODE == "batch")
    # Pass the colormapped images (which are BGR) directly
    left_foot_results = analyze_left_foot_image_integrated(left_colored, is_batch) # Corrected variable name
    right_foot_results = analyze_right_foot_image_integrated(right_colored, is_batch) # Corrected variable name
    
    # 5. Clean up temporary files (if they were created)
    # try:
    #     if os.path.exists(left_processed_path): os.remove(left_processed_path)
    #     if os.path.exists(right_processed_path): os.remove(right_processed_path)
    # except Exception as e:
    #     print(f"Warning: Could not remove temporary colormapped files: {e}")

    # 6. Prepare output
    final_results = {
        "left_foot_analysis": left_foot_results,
        "right_foot_analysis": right_foot_results,
        "rotation_angles_applied": {
            "left": left_rotation_angle,
            "right": right_rotation_angle
        }
        # "processed_image_paths_temp": { # Not strictly needed if not saving temp colormapped files
        #      "left": left_processed_fn, 
        #      "right": right_processed_fn
        # } if RUN_MODE == "flask" else None # And if temp files were used
    }
    if RUN_MODE == "flask": # Add base64 of colormapped images (before analysis markings) for direct display if needed
        _, left_buf = cv2.imencode('.png', left_colored)
        final_results["left_colored_base64"] = base64.b64encode(left_buf).decode('utf-8')
        _, right_buf = cv2.imencode('.png', right_colored)
        final_results["right_colored_base64"] = base64.b64encode(right_buf).decode('utf-8')


    return final_results

# --- Flask Routes ---
@app.route('/', methods=['GET'])
def index():
    return render_template('index_combined.html') # You'll need to create this HTML file

@app.route('/upload', methods=['POST'])
def upload_file_route(): # Renamed to avoid conflict with any potential 'upload_file' variable
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Read the image into a NumPy array to pass to main_process_image
        image_np_array = cv2.imread(filepath)
        if image_np_array is None:
            # Try to remove the problematic file before returning error
            if os.path.exists(filepath):
                try: os.remove(filepath)
                except Exception as e_rem: print(f"Error removing problematic uploaded file {filepath}: {e_rem}")
            return jsonify({"error": "Could not read uploaded image file. It might be corrupted or not an image."}), 500
        
        try:
            results = main_process_image(image_np_array, original_filename=filename)
            return jsonify(results)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({"error": f"An unexpected error occurred during processing: {str(e)}"}), 500
        finally:
            # Ensure uploaded file is removed
            if os.path.exists(filepath):
                try: os.remove(filepath)
                except Exception as e_rem: print(f"Error removing uploaded file {filepath}: {e_rem}")


@app.route('/temp/<filename>')
def serve_temp_image(filename):
    # Serves images from the TEMP_FOLDER (e.g., the colormapped ones before analysis)
    # This route might not be used if all images are sent via base64 in JSON
    return send_from_directory(TEMP_FOLDER, filename)


# --- Batch Mode Execution ---
def run_batch_mode():
    print("Running in BATCH mode.")
    # Initialize Tkinter root only once if multiple dialogs are needed,
    # but for a single file dialog, it's fine to create and destroy.
    root_tk = Tk() # Explicitly create root
    root_tk.withdraw() # Hide the main Tkinter window

    file_path = filedialog.askopenfilename(
        parent=root_tk, # Optional: specify parent
        title="Select Foot Image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All files", "*.*")]
    )
    # root_tk.destroy() # Destroy after all dialogs if there were more. For one, it's okay here.

    if not file_path:
        print("No file selected. Exiting batch mode.")
        root_tk.destroy() # Ensure Tkinter is closed
        return

    print(f"Processing image: {file_path}")
    
    original_filename = os.path.basename(file_path)
    # Load image here to pass as np.array, consistent with Flask
    image_np_array_batch = cv2.imread(file_path)
    if image_np_array_batch is None:
        print(f"❌ Error: Could not load image {file_path} in batch mode.")
        root_tk.destroy()
        return

    results = main_process_image(image_np_array_batch, original_filename=original_filename)
    root_tk.destroy() # Now destroy Tkinter root as we are done with file dialog

    if "error" in results:
        print(f"❌ Error processing image: {results['error']}")
        return

    print("\n--- Processing Complete ---")
    
    # Print measurements
    if results.get("left_foot_analysis") and "measurements" in results["left_foot_analysis"]:
        print("\nLeft Foot Measurements:")
        for k, v in results["left_foot_analysis"]["measurements"].items():
            print(f"  {k}: {v}")
    elif results.get("left_foot_analysis") and "error" in results["left_foot_analysis"]:
         print(f"\nLeft Foot Analysis Error: {results['left_foot_analysis']['error']}")


    if results.get("right_foot_analysis") and "measurements" in results["right_foot_analysis"]:
        print("\nRight Foot Measurements:")
        for k, v in results["right_foot_analysis"]["measurements"].items():
            print(f"  {k}: {v}")
    elif results.get("right_foot_analysis") and "error" in results["right_foot_analysis"]:
         print(f"\nRight Foot Analysis Error: {results['right_foot_analysis']['error']}")

    print(f"\nRotation Angles Applied: Left={results.get('rotation_angles_applied',{}).get('left',0):.2f} deg, Right={results.get('rotation_angles_applied',{}).get('right',0):.2f} deg")
    
    print("\nDisplaying analysis images. Press 'q' on any image window to close all and exit.")
    
    # Decode and show the images with markings from results
    # Windows for interactive rotation are handled by interactive_rotate()
    # Windows for analysis (if any were shown by analysis functions) are not explicitly managed here anymore
    # Instead, we show the final marked images from the base64 strings.
    
    windows_shown = False
    left_analysis_result = results.get("left_foot_analysis", {})
    if "image_with_markings_base64" in left_analysis_result and left_analysis_result["image_with_markings_base64"]:
        try:
            img_bytes = base64.b64decode(left_analysis_result["image_with_markings_base64"])
            nparr = np.frombuffer(img_bytes, np.uint8)
            img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img_cv is not None and img_cv.size > 0 :
                 cv2.imshow("Left Foot Analysis (Batch)", resize_to_screen(img_cv))
                 windows_shown = True
            else: print("Error decoding or empty left foot marked image.")
        except Exception as e: print(f"Error displaying left foot marked image: {e}")

    right_analysis_result = results.get("right_foot_analysis", {})
    if "image_with_markings_base64" in right_analysis_result and right_analysis_result["image_with_markings_base64"]:
        try:
            img_bytes = base64.b64decode(right_analysis_result["image_with_markings_base64"])
            nparr = np.frombuffer(img_bytes, np.uint8)
            img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img_cv is not None and img_cv.size > 0:
                cv2.imshow("Right Foot Analysis (Batch)", resize_to_screen(img_cv))
                windows_shown = True
            else: print("Error decoding or empty right foot marked image.")
        except Exception as e: print(f"Error displaying right foot marked image: {e}")

    if windows_shown:
        print("Press 'q' in any OpenCV window to exit.")
        # Loop for waitKey until 'q' is pressed or all windows are closed
        while True:
            key = cv2.waitKey(100) & 0xFF # Check for key press every 100ms
            if key == ord('q'):
                break
            
            # Check if any of our specific windows are still open
            # This is a bit more robust than just checking one property
            left_open = False
            right_open = False
            try:
                if cv2.getWindowProperty("Left Foot Analysis (Batch)", cv2.WND_PROP_VISIBLE) >= 1:
                    left_open = True
            except cv2.error: # Window might have been closed manually
                pass
            try:
                if cv2.getWindowProperty("Right Foot Analysis (Batch)", cv2.WND_PROP_VISIBLE) >= 1:
                    right_open = True
            except cv2.error: # Window might have been closed manually
                pass
            
            if not left_open and not right_open:
                print("All analysis windows closed by user.")
                break # Exit loop if all relevant windows are closed

        cv2.destroyAllWindows()
    else:
        print("No final analysis images to display or an error occurred before display.")

# --- Main Guard ---
if __name__ == '__main__':
    # Simple way to choose mode at runtime for testing, or keep RUN_MODE fixed at top
    # mode_choice = input("Enter mode ('flask' or 'batch'): ").strip().lower()
    # if mode_choice == 'flask':
    #     RUN_MODE = "flask"
    # else:
    #     RUN_MODE = "batch"
    
    # For this exercise, RUN_MODE is set at the top of the file.
    
    if RUN_MODE == "flask":
        print("Starting Flask server...")
        # Create a dummy index_combined.html for Flask if it doesn't exist
        if not os.path.exists("templates"): os.makedirs("templates")
        if not os.path.exists("templates/index_combined.html"):
            with open("templates/index_combined.html", "w") as f:
                f.write("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Combined Foot Analyzer</title>
    <style>
        body { font-family: sans-serif; margin: 20px; background-color: #f4f4f4; color: #333; }
        .container { background-color: #fff; padding: 20px; border-radius: 8px; box-shadow: 0 0 15px rgba(0,0,0,0.1); max-width: 900px; margin: auto;}
        h1, h2, h3, h4 { color: #333; }
        input[type="file"] { border: 1px solid #ccc; padding: 10px; border-radius: 4px; }
        button { background-color: #007bff; color: white; padding: 10px 15px; border: none; border-radius: 4px; cursor: pointer; font-size: 16px; }
        button:hover { background-color: #0056b3; }
        hr { border: 0; height: 1px; background-color: #ddd; margin: 20px 0; }
        img { max-width: 100%; height: auto; border: 1px solid #ddd; margin-top:10px; border-radius: 4px; }
        pre { background-color: #f8f9fa; border: 1px solid #eee; padding: 15px; border-radius: 4px; white-space: pre-wrap; word-wrap: break-word; font-size: 14px; }
        .image-pair { display: flex; flex-wrap: wrap; gap: 20px; margin-bottom: 20px; }
        .image-pair > div { flex: 1; min-width: 300px; background-color: #f9f9f9; padding:10px; border-radius:4px; box-shadow: 0 0 5px rgba(0,0,0,0.05); }
        .error { color: #dc3545; font-weight: bold; background-color: #f8d7da; border: 1px solid #f5c6cb; padding: 10px; border-radius: 4px;}
        #resultsArea p:first-child { font-weight: bold; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Combined Foot Image Analyzer</h1>
        <form id="uploadForm" enctype="multipart/form-data">
            <input type="file" name="file" id="fileInput" accept="image/*" required>
            <button type="submit">Upload and Analyze</button>
        </form>
        <hr>
        <h2>Results:</h2>
        <div id="resultsArea">
            <p>Upload an image to see results.</p>
        </div>
    </div>

    <script>
        document.getElementById('uploadForm').addEventListener('submit', async function(event) {
            event.preventDefault();
            const formData = new FormData();
            const fileInput = document.getElementById('fileInput');
            if (!fileInput.files || fileInput.files.length === 0) {
                document.getElementById('resultsArea').innerHTML = '<p class="error">Please select a file first.</p>';
                return;
            }
            formData.append('file', fileInput.files[0]);
            const resultsArea = document.getElementById('resultsArea');
            resultsArea.innerHTML = '<p>Processing... Please wait.</p>';

            try {
                const response = await fetch('/upload', { method: 'POST', body: formData });
                const data = await response.json();

                if (data.error) { // Handle both server-side explicit errors and network/status errors
                     resultsArea.innerHTML = `<p class="error">Error: ${data.error}</p>`;
                     return;
                }
                if (!response.ok) { // Catch HTTP errors not caught as data.error
                    resultsArea.innerHTML = `<p class="error">HTTP Error ${response.status}: ${data.error || response.statusText}</p>`;
                    return;
                }


                let html = '<h3>Analysis Complete</h3>';
                
                if (data.rotation_angles_applied) {
                    html += `<p><strong>Rotation Angles Applied:</strong> Left: ${data.rotation_angles_applied.left.toFixed(2)} deg, Right: ${data.rotation_angles_applied.right.toFixed(2)} deg</p>`;
                }
                
                // Display colormapped images (before analysis markings)
                html += '<h4>Processed Images (Colormapped, Rotated):</h4><div class="image-pair">';
                if(data.left_colored_base64) {
                    html += `<div><p>Left Foot (Colormapped)</p><img src="data:image/png;base64,${data.left_colored_base64}" alt="Processed Left Foot"></div>`;
                } else {
                     html += `<div><p>Left Foot (Colormapped)</p><p>Not available.</p></div>`;
                }
                if(data.right_colored_base64) {
                    html += `<div><p>Right Foot (Colormapped)</p><img src="data:image/png;base64,${data.right_colored_base64}" alt="Processed Right Foot"></div>`;
                } else {
                    html += `<div><p>Right Foot (Colormapped)</p><p>Not available.</p></div>`;
                }
                html += '</div> <hr>';


                // Display analysis results for Left Foot
                html += '<h4>Left Foot Analysis:</h4>';
                if (data.left_foot_analysis) {
                    if (data.left_foot_analysis.status === 'success' && data.left_foot_analysis.image_with_markings_base64) {
                        html += `<img src="data:image/png;base64,${data.left_foot_analysis.image_with_markings_base64}" alt="Left Foot Analysis">`;
                        if(data.left_foot_analysis.measurements) {
                             html += '<h5>Measurements:</h5><pre>' + JSON.stringify(data.left_foot_analysis.measurements, null, 2) + '</pre>';
                        }
                    } else if (data.left_foot_analysis.error) {
                        html += `<p class="error">Error: ${data.left_foot_analysis.error}</p>`;
                    } else {
                        html += '<p>No analysis data or image for left foot.</p>';
                    }
                } else {
                     html += '<p>Left foot analysis data missing.</p>';
                }
                html += '<hr>';

                // Display analysis results for Right Foot
                html += '<h4>Right Foot Analysis:</h4>';
                if (data.right_foot_analysis) {
                    if (data.right_foot_analysis.status === 'success' && data.right_foot_analysis.image_with_markings_base64) {
                        html += `<img src="data:image/png;base64,${data.right_foot_analysis.image_with_markings_base64}" alt="Right Foot Analysis">`;
                         if(data.right_foot_analysis.measurements) {
                            html += '<h5>Measurements:</h5><pre>' + JSON.stringify(data.right_foot_analysis.measurements, null, 2) + '</pre>';
                        }
                    } else if (data.right_foot_analysis.error) {
                        html += `<p class="error">Error: ${data.right_foot_analysis.error}</p>`;
                    } else {
                        html += '<p>No analysis data or image for right foot.</p>';
                    }
                } else {
                    html += '<p>Right foot analysis data missing.</p>';
                }
                resultsArea.innerHTML = html;

            } catch (error) {
                resultsArea.innerHTML = `<p class="error">A client-side error occurred: ${error.message}. Check the console for more details.</p>`;
                console.error("Client-side error:", error);
            }
        });
    </script>
</body>
</html>
                """)
        app.run(debug=True, host='0.0.0.0', port=5000) # Port 5000 is common for Flask
    elif RUN_MODE == "batch":
        run_batch_mode()
    else:
        print(f"Unknown RUN_MODE: {RUN_MODE}. Set to 'flask' or 'batch'.")

