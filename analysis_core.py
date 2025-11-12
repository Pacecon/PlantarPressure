import os
import cv2
import numpy as np
import math
import base64
import io
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from tkinter import Tk, filedialog # Keep for interactive rotation in batch_processor.py

# --- Configuration for output directories (created if they don't exist) ---
# These directories are used by both Flask (for temporary processing) and batch mode
os.makedirs('uploads', exist_ok=True)
os.makedirs('outputs', exist_ok=True)
os.makedirs('rotated_images', exist_ok=True)

# --- Matplotlib Setup (for charts in process_pair) ---
# Prevents Matplotlib from opening GUI windows directly
plt.ioff()
plt.switch_backend('Agg')

# --- Helper Functions ---

def trim_colormap(cmap, min_val=0.0, max_val=0.9):
    """Trims a colormap to a specific range."""
    cmap_colors = cmap(np.linspace(min_val, max_val, 256))
    return ListedColormap(cmap_colors)

def resize_to_screen(image, max_width=1000, max_height=700):
    """Resizes an image to fit within specified screen dimensions while maintaining aspect ratio."""
    h, w = image.shape[:2]
    if w == 0 or h == 0:
        return image # Avoid division by zero for empty images

    scale = min(max_width / w, max_height / h) if w > max_width or h > max_height else 1
    if scale < 1:
        return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return image

def distance(p1, p2):
    """Calculates Euclidean distance between two points."""
    if p1 is None or p2 is None: return float('nan')
    return np.linalg.norm(np.array(p1) - np.array(p2))

def angle_between(p1, p2, p3): # p2 is the vertex
    """Calculates the angle (in degrees) between three points, with p2 as the vertex."""
    if p1 is None or p2 is None or p3 is None: return float('nan')
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)

    dot_product = np.dot(v1, v2)
    magnitude_v1 = np.linalg.norm(v1)
    magnitude_v2 = np.linalg.norm(v2)

    if magnitude_v1 == 0 or magnitude_v2 == 0: return float('nan')

    cosine_angle = dot_product / (magnitude_v1 * magnitude_v2)
    # Ensure cosine_angle is within [-1, 1] to avoid math domain error for arccos
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
    return angle

# --- Interactive Rotation Function (from rotate.py) ---

def rotate_image_interactive(image_original, window_name="Image Rotation"):
    """
    Allows interactive rotation of an image using mouse drag.
    Press 'r' to reset, 'Enter' or 'Space' to accept, 'Esc' to skip.
    Returns the rotated image and the final angle.
    """
    if image_original is None:
        print("Error: Input image for rotation is None.")
        return None, 0

    image = image_original.copy()
    rotated_image = image.copy()
    angle = 0
    start_drag_x = None

    h, w = image.shape[:2]
    center = (w // 2, h // 2)

    def mouse_callback(event, x, y, flags, param):
        nonlocal angle, start_drag_x, rotated_image

        if event == cv2.EVENT_LBUTTONDOWN:
            start_drag_x = x
        elif event == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_LBUTTON):
            if start_drag_x is not None:
                drag_dist = x - start_drag_x
                # Adjust sensitivity as needed
                new_angle = angle + drag_dist * 0.1
                M = cv2.getRotationMatrix2D(center, new_angle, 1.0)
                rotated_image = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
                cv2.imshow(window_name, rotated_image)
        elif event == cv2.EVENT_LBUTTONUP:
            if start_drag_x is not None:
                drag_dist = x - start_drag_x
                angle += drag_dist * 0.1
                start_drag_x = None

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    cv2.imshow(window_name, image)

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == 13 or key == 32:  # Enter or Spacebar
            break
        elif key == 27:  # Esc key
            angle = 0 # If escape, reset angle to 0 and use original image
            rotated_image = image.copy()
            break
        elif key == ord('r'): # Reset rotation
            angle = 0
            rotated_image = image.copy()
            cv2.imshow(window_name, rotated_image)

    cv2.destroyWindow(window_name)
    return rotated_image, angle

# --- Image Processing Functions (for Plantar Pressure Analysis) ---

def extract_cyan_mask(resized_image, ksize=5, smooth_ksize=5, smooth_sigma=0):
    """
    Extracts a binary mask for cyan/blue regions, typically representing pressure areas.
    Applies morphological operations and smoothing.
    Returns the mask and the area of the mask in pixels.
    """
    if resized_image is None or resized_image.size == 0:
        return None, None # Handle empty image case

    hsv_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2HSV)

    # Define a broader range for cyan/blue to capture more variations
    # These values might need fine-tuning based on your specific pressure mat colors
    lower_cyan1 = np.array([70, 10, 20])
    upper_cyan1 = np.array([90, 255, 255])
    lower_cyan2 = np.array([90, 50, 20])  # Additional range for darker blues
    upper_cyan2 = np.array([120, 255, 255])

    mask1 = cv2.inRange(hsv_image, lower_cyan1, upper_cyan1)
    mask2 = cv2.inRange(hsv_image, lower_cyan2, upper_cyan2)
    mask = cv2.bitwise_or(mask1, mask2)

    # Morphological operations to clean up the mask
    kernel_open = np.ones((ksize, ksize), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    kernel_close = np.ones((ksize, ksize), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    # Smooth the mask boundary
    if smooth_sigma > 0:
        mask = cv2.GaussianBlur(mask, (smooth_ksize, smooth_ksize), smooth_sigma)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    mask_area_pixels = np.sum(mask > 0)
    return mask, mask_area_pixels

def map_pressure_to_grayscale(original_image, cyan_mask):
    """
    Maps the intensity of the original image within the cyan mask to a grayscale pressure map.
    Assumes darker regions within the mask correspond to higher pressure.
    """
    if original_image is None or cyan_mask is None:
        return None

    grayscale_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    inverted_grayscale = cv2.bitwise_not(grayscale_image)

    # Apply the mask to the inverted grayscale image
    pressure_map = cv2.bitwise_and(inverted_grayscale, inverted_grayscale, mask=cyan_mask)

    # Normalize the pressure map to 0-255 range
    if pressure_map.max() > 0:
        pressure_map = cv2.normalize(pressure_map, None, 0, 255, cv2.NORM_MINMAX)
    return pressure_map

def calculate_pressure_metrics(pressure_map, mask_area_pixels, pixel_to_cm_ratio, max_pressure_value_kPa=600):
    """
    Calculates various pressure metrics from a pressure map.
    Converts pixel values to kPa based on a calibration factor.
    """
    if pressure_map is None or pressure_map.size == 0 or pixel_to_cm_ratio == 0:
        return {
            "total": 0.0, "max": 0.0, "mean": 0.0, "area_cm2": 0.0,
            "max_pixel_val": 0, "pressure_pixels": 0
        }

    # Pixel intensity to kPa conversion factor
    # max_pressure_value_kPa corresponds to a pixel intensity of 255
    pixel_to_kPa_factor = max_pressure_value_kPa / 255.0

    total_pressure_pixels = np.sum(pressure_map)
    max_pixel_val = np.max(pressure_map)
    pressure_pixels_count = np.sum(pressure_map > 0) # Number of pixels showing pressure

    total_pressure_kPa = total_pressure_pixels * pixel_to_kPa_factor
    max_pressure_kPa = max_pixel_val * pixel_to_kPa_factor

    mean_pressure_kPa = total_pressure_kPa / pressure_pixels_count if pressure_pixels_count > 0 else 0.0

    # Convert pixel area to cm^2
    # Area in pixels / (pixels/cm)^2
    area_cm2 = pressure_pixels_count / (pixel_to_cm_ratio ** 2) if pixel_to_cm_ratio > 0 else 0.0

    return {
        "total": float(total_pressure_kPa),
        "max": float(max_pressure_kPa),
        "mean": float(mean_pressure_kPa),
        "area_cm2": float(area_cm2),
        "max_pixel_val": int(max_pixel_val),
        "pressure_pixels": int(pressure_pixels_count)
    }

def process_pair(left_img_orig, right_img_orig, pixel_to_cm_ratio):
    """
    Processes a pair of left and right foot pressure images.
    Calculates pressure metrics for each and their asymmetry.
    Generates and returns base64 encoded pressure heatmaps.
    """
    results = {"left": {}, "right": {}, "asymmetry": float('nan')}
    chart_images = {"left_pressure_chart": None, "right_pressure_chart": None}

    if left_img_orig is None or right_img_orig is None:
        print("Warning: One or both input images for pair processing are None.")
        return results, chart_images

    # Resize images (optional, but good for consistency)
    left_img_resized = resize_to_screen(left_img_orig)
    right_img_resized = resize_to_screen(right_img_orig)

    # Extract cyan masks
    left_mask, left_mask_area_pixels = extract_cyan_mask(left_img_resized)
    right_mask, right_mask_area_pixels = extract_cyan_mask(right_img_resized)

    if left_mask is None or right_mask is None:
        print("Warning: Could not extract masks for one or both feet.")
        return results, chart_images

    # Map pressure to grayscale
    left_pressure_map = map_pressure_to_grayscale(left_img_resized, left_mask)
    right_pressure_map = map_pressure_to_grayscale(right_img_resized, right_mask)

    # Calculate metrics
    left_metrics = calculate_pressure_metrics(left_pressure_map, left_mask_area_pixels, pixel_to_cm_ratio)
    right_metrics = calculate_pressure_metrics(right_pressure_map, right_mask_area_pixels, pixel_to_cm_ratio)

    results["left"] = left_metrics
    results["right"] = right_metrics

    # Calculate Asymmetry Index
    if left_metrics["total"] > 0 and right_metrics["total"] > 0:
        asymmetry_index = ((left_metrics["total"] - right_metrics["total"]) /
                           (left_metrics["total"] + right_metrics["total"])) * 100
        results["asymmetry"] = float(asymmetry_index)
    else:
        results["asymmetry"] = 0.0 # Or float('nan') if no pressure detected

    # Generate Heatmaps
    cmap = plt.cm.jet
    trimmed_cmap = trim_colormap(cmap)

    def create_heatmap_chart(pressure_map, title):
        if pressure_map is None or pressure_map.size == 0 or pressure_map.max() == 0:
            # Create a blank image or text indicating no data
            fig, ax = plt.subplots(figsize=(6, 8))
            ax.text(0.5, 0.5, "No Pressure Data", horizontalalignment='center', verticalalignment='center', transform=ax.transAxes, fontsize=16, color='red')
            ax.axis('off')
            buf = io.BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, transparent=True)
            plt.close(fig)
            return base64.b64encode(buf.getvalue()).decode('utf-8')

        fig, ax = plt.subplots(figsize=(6, 8))
        im = ax.imshow(pressure_map, cmap=trimmed_cmap, origin='upper', vmin=0, vmax=255)
        fig.colorbar(im, ax=ax, label='Pressure Intensity (0-255)')
        ax.set_title(title)
        ax.axis('off')

        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, transparent=True)
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode('utf-8')

    chart_images["left_pressure_chart"] = create_heatmap_chart(left_pressure_map, "Left Foot Pressure Map")
    chart_images["right_pressure_chart"] = create_heatmap_chart(right_pressure_map, "Right Foot Pressure Map")

    return results, chart_images


# --- Main Analysis Function (Unified for Left/Right Foot Measurements) ---

def analyze_foot_image(image_path_or_np_array, is_left_foot=False):
    """
    Analyzes a foot image for measurements (angles, distances).
    Unified function for both left and right foot by using `is_left_foot` flag.
    Returns a dictionary of measurements and a base64 encoded visualization.
    """
    if isinstance(image_path_or_np_array, str):
        image_original = cv2.imread(image_path_or_np_array)
    else: # Assume it's a numpy array (image loaded already)
        image_original = image_path_or_np_array

    if image_original is None:
        return {"error": "Could not load image."}

    display_image = image_original.copy()
    display_image = resize_to_screen(display_image) # Resize for display

    # Preprocessing
    gray = cv2.cvtColor(image_original, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU) # Invert for foot to be white

    # Find the main foot contour
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    foot_contour = max(contours, key=cv2.contourArea) if contours else None

    if foot_contour is None or cv2.contourArea(foot_contour) < 1000: # Min area check
        return {"error": "No significant foot contour found."}

    # Create a mask of the foot contour
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [foot_contour], -1, 255, -1)
    foot_masked = cv2.bitwise_and(image_original, image_original, mask=mask)

    # Rotate the foot to align heel and toe vertically
    # Find heel (lowest point) and toe (highest point)
    heel_pt = tuple(foot_contour[foot_contour[:, :, 1].argmax()][0])
    toe_pt = tuple(foot_contour[foot_contour[:, :, 1].argmin()][0])

    # Calculate angle for rotation
    angle_rad = math.atan2(toe_pt[0] - heel_pt[0], heel_pt[1] - toe_pt[1])
    rotation_angle = math.degrees(angle_rad)

    (h, w) = image_original.shape[:2]
    M = cv2.getRotationMatrix2D(heel_pt, rotation_angle, 1.0)
    rotated_foot_masked = cv2.warpAffine(foot_masked, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    rotated_mask = cv2.warpAffine(mask, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0))

    # Find the rotated contour for landmark detection
    rotated_contours, _ = cv2.findContours(rotated_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rotated_foot_contour = max(rotated_contours, key=cv2.contourArea) if rotated_contours else None

    if rotated_foot_contour is None:
        return {"error": "Could not find contour after rotation."}

    # Re-find heel and toe in rotated image
    rotated_heel_pt = tuple(rotated_foot_contour[rotated_foot_contour[:, :, 1].argmax()][0])
    rotated_toe_pt = tuple(rotated_foot_contour[rotated_foot_contour[:, :, 1].argmin()][0])

    # Get bounding box of the rotated contour
    x, y, w_roi, h_roi = cv2.boundingRect(rotated_foot_contour)
    roi_rotated_mask = rotated_mask[y:y+h_roi, x:x+w_roi]

    landmarks = {}
    if is_left_foot:
        # Left Foot Landmark Detection
        # Medial Arch Point: Max X in lower 2/3 of rotated image
        mid_h = h_roi // 2
        medial_arch_roi = roi_rotated_mask[mid_h:, :w_roi//2] # Focus on the inner part for left foot
        if medial_arch_roi.size > 0 and np.any(medial_arch_roi > 0):
            coords = np.argwhere(medial_arch_roi > 0)
            if coords.size > 0:
                max_x_idx = np.argmax(coords[:, 1])
                landmarks['L_MedialArch'] = (coords[max_x_idx][1] + x, coords[max_x_idx][0] + y + mid_h)

        # Lateral Arch Point: Min X in lower 2/3 of rotated image
        lateral_arch_roi = roi_rotated_mask[mid_h:, w_roi//2:] # Focus on the outer part for left foot
        if lateral_arch_roi.size > 0 and np.any(lateral_arch_roi > 0):
            coords = np.argwhere(lateral_arch_roi > 0)
            if coords.size > 0:
                min_x_idx = np.argmin(coords[:, 1])
                landmarks['L_LateralArch'] = (coords[min_x_idx][1] + x + w_roi//2, coords[min_x_idx][0] + y + mid_h)


        # Forefoot width points (approximated)
        forefoot_top_y = y + int(h_roi * 0.2) # ~20% from top
        forefoot_bottom_y = y + int(h_roi * 0.4) # ~40% from top
        forefoot_roi = rotated_mask[forefoot_top_y:forefoot_bottom_y, x:x+w_roi]
        if forefoot_roi.size > 0 and np.any(forefoot_roi > 0):
            rows, cols = np.where(forefoot_roi > 0)
            if cols.size > 0:
                landmarks['L_ForefootMedial'] = (x + np.max(cols), forefoot_top_y + rows[np.argmax(cols)]) # Max X for medial
                landmarks['L_ForefootLateral'] = (x + np.min(cols), forefoot_top_y + rows[np.argmin(cols)]) # Min X for lateral


        # Hallux Point (Big Toe): Max X in upper 1/3
        hallux_roi = roi_rotated_mask[:h_roi//3, :]
        if hallux_roi.size > 0 and np.any(hallux_roi > 0):
            coords = np.argwhere(hallux_roi > 0)
            if coords.size > 0:
                max_x_idx = np.argmax(coords[:, 1])
                landmarks['L_Hallux'] = (coords[max_x_idx][1] + x, coords[max_x_idx][0] + y)

        # 5th Metatarsal (Pinky Toe side): Min X in upper 1/3
        fifth_met_roi = roi_rotated_mask[:h_roi//3, :]
        if fifth_met_roi.size > 0 and np.any(fifth_met_roi > 0):
            coords = np.argwhere(fifth_met_roi > 0)
            if coords.size > 0:
                min_x_idx = np.argmin(coords[:, 1])
                landmarks['L_FifthMet'] = (coords[min_x_idx][1] + x, coords[min_x_idx][0] + y)


    else: # Right Foot Landmark Detection
        # Medial Arch Point: Min X in lower 2/3 of rotated image
        mid_h = h_roi // 2
        medial_arch_roi = roi_rotated_mask[mid_h:, w_roi//2:] # Focus on the inner part for right foot
        if medial_arch_roi.size > 0 and np.any(medial_arch_roi > 0):
            coords = np.argwhere(medial_arch_roi > 0)
            if coords.size > 0:
                min_x_idx = np.argmin(coords[:, 1])
                landmarks['R_MedialArch'] = (coords[min_x_idx][1] + x + w_roi//2, coords[min_x_idx][0] + y + mid_h)


        # Lateral Arch Point: Max X in lower 2/3 of rotated image
        lateral_arch_roi = roi_rotated_mask[mid_h:, :w_roi//2] # Focus on the outer part for right foot
        if lateral_arch_roi.size > 0 and np.any(lateral_arch_roi > 0):
            coords = np.argwhere(lateral_arch_roi > 0)
            if coords.size > 0:
                max_x_idx = np.argmax(coords[:, 1])
                landmarks['R_LateralArch'] = (coords[max_x_idx][1] + x, coords[max_x_idx][0] + y + mid_h)

        # Forefoot width points (approximated)
        forefoot_top_y = y + int(h_roi * 0.2) # ~20% from top
        forefoot_bottom_y = y + int(h_roi * 0.4) # ~40% from top
        forefoot_roi = rotated_mask[forefoot_top_y:forefoot_bottom_y, x:x+w_roi]
        if forefoot_roi.size > 0 and np.any(forefoot_roi > 0):
            rows, cols = np.where(forefoot_roi > 0)
            if cols.size > 0:
                landmarks['R_ForefootMedial'] = (x + np.min(cols), forefoot_top_y + rows[np.argmin(cols)]) # Min X for medial
                landmarks['R_ForefootLateral'] = (x + np.max(cols), forefoot_top_y + rows[np.argmax(cols)]) # Max X for lateral

        # Hallux Point (Big Toe): Min X in upper 1/3
        hallux_roi = roi_rotated_mask[:h_roi//3, :]
        if hallux_roi.size > 0 and np.any(hallux_roi > 0):
            coords = np.argwhere(hallux_roi > 0)
            if coords.size > 0:
                min_x_idx = np.argmin(coords[:, 1])
                landmarks['R_Hallux'] = (coords[min_x_idx][1] + x, coords[min_x_idx][0] + y)

        # 5th Metatarsal (Pinky Toe side): Max X in upper 1/3
        fifth_met_roi = roi_rotated_mask[:h_roi//3, :]
        if fifth_met_roi.size > 0 and np.any(fifth_met_roi > 0):
            coords = np.argwhere(fifth_met_roi > 0)
            if coords.size > 0:
                max_x_idx = np.argmax(coords[:, 1])
                landmarks['R_FifthMet'] = (coords[max_x_idx][1] + x, coords[max_x_idx][0] + y)


    # Convert rotated landmarks back to original image coordinates for drawing
    # Need to inverse the rotation matrix for this
    M_inv = cv2.getRotationMatrix2D(heel_pt, -rotation_angle, 1.0) # Inverse rotation
    points_orig_coords = {}
    for name, pt_rotated in landmarks.items():
        # Apply inverse rotation
        pt_orig_x = M_inv[0,0]*pt_rotated[0] + M_inv[0,1]*pt_rotated[1] + M_inv[0,2]
        pt_orig_y = M_inv[1,0]*pt_rotated[0] + M_inv[1,1]*pt_rotated[1] + M_inv[1,2]
        points_orig_coords[name] = (int(pt_orig_x), int(pt_orig_y))

    # Add heel and toe points (in original coordinates)
    points_orig_coords['Heel'] = heel_pt
    points_orig_coords['Toe'] = toe_pt

    # --- Calculations ---
    measurements = {}

    # Foot Length (Toe to Heel)
    measurements['Foot_Length_px'] = distance(points_orig_coords.get('Toe'), points_orig_coords.get('Heel'))

    # Forefoot Width
    if is_left_foot:
        measurements['Forefoot_Width_px'] = distance(points_orig_coords.get('L_ForefootMedial'), points_orig_coords.get('L_ForefootLateral'))
    else:
        measurements['Forefoot_Width_px'] = distance(points_orig_coords.get('R_ForefootMedial'), points_orig_coords.get('R_ForefootLateral'))

    # Hallux Valgus Angle (Approximation using Hallux, Toe, and a point on lateral side)
    # This requires careful definition of the line for accurate angle.
    # For now, using Hallux, Toe, and a 5th metatarsal proxy if available
    if is_left_foot and points_orig_coords.get('L_Hallux') and points_orig_coords.get('Toe') and points_orig_coords.get('L_FifthMet'):
        measurements['Hallux_Valgus_Angle'] = angle_between(points_orig_coords['L_FifthMet'], points_orig_coords['Toe'], points_orig_coords['L_Hallux'])
    elif not is_left_foot and points_orig_coords.get('R_Hallux') and points_orig_coords.get('Toe') and points_orig_coords.get('R_FifthMet'):
        measurements['Hallux_Valgus_Angle'] = angle_between(points_orig_coords['R_FifthMet'], points_orig_coords['Toe'], points_orig_coords['R_Hallux'])

    # Arch Angle (Approximation using Medial Arch, Lateral Arch, and Heel)
    if is_left_foot and points_orig_coords.get('L_MedialArch') and points_orig_coords.get('Heel') and points_orig_coords.get('L_LateralArch'):
        measurements['Arch_Angle'] = angle_between(points_orig_coords['L_LateralArch'], points_orig_coords['Heel'], points_orig_coords['L_MedialArch'])
    elif not is_left_foot and points_orig_coords.get('R_MedialArch') and points_orig_coords.get('Heel') and points_orig_coords.get('R_LateralArch'):
        measurements['Arch_Angle'] = angle_between(points_orig_coords['R_LateralArch'], points_orig_coords['Heel'], points_orig_coords['R_MedialArch'])

    # --- Visualization ---
    # Draw landmarks
    for name, pt in points_orig_coords.items():
        if pt is not None and not math.isnan(pt[0]) and not math.isnan(pt[1]): # Check for valid points
            cv2.circle(display_image, pt, 5, (0, 255, 0), -1) # Green circle
            cv2.putText(display_image, name, (pt[0] + 10, pt[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Draw key measurement lines
    color_line = (255, 0, 0) # Blue
    thickness = 2
    if points_orig_coords.get('Toe') and points_orig_coords.get('Heel'):
        cv2.line(display_image, points_orig_coords['Toe'], points_orig_coords['Heel'], color_line, thickness)
        cv2.putText(display_image, f"Length: {measurements.get('Foot_Length_px', float('nan')):.2f}px",
                    (min(points_orig_coords['Toe'][0], points_orig_coords['Heel'][0]) + 20,
                     min(points_orig_coords['Toe'][1], points_orig_coords['Heel'][1]) + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_line, thickness)

    if is_left_foot and points_orig_coords.get('L_ForefootMedial') and points_orig_coords.get('L_ForefootLateral'):
        cv2.line(display_image, points_orig_coords['L_ForefootMedial'], points_orig_coords['L_ForefootLateral'], color_line, thickness)
        cv2.putText(display_image, f"Width: {measurements.get('Forefoot_Width_px', float('nan')):.2f}px",
                    (points_orig_coords['L_ForefootMedial'][0] - 50, points_orig_coords['L_ForefootMedial'][1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_line, thickness)
    elif not is_left_foot and points_orig_coords.get('R_ForefootMedial') and points_orig_coords.get('R_ForefootLateral'):
        cv2.line(display_image, points_orig_coords['R_ForefootMedial'], points_orig_coords['R_ForefootLateral'], color_line, thickness)
        cv2.putText(display_image, f"Width: {measurements.get('Forefoot_Width_px', float('nan')):.2f}px",
                    (points_orig_coords['R_ForefootMedial'][0] - 50, points_orig_coords['R_ForefootMedial'][1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_line, thickness)

    # Encode image to base64
    _, buffer = cv2.imencode('.png', display_image)
    visual_image_b64 = base64.b64encode(buffer).decode('utf-8')

    # Return measurements and visual image
    return {
        "measurements": {k: float(f"{v:.2f}") if isinstance(v, (int, float)) else v for k, v in measurements.items()},
        "visual_image": visual_image_b64,
        "landmarks_px": {k: tuple(map(int, v)) if v is not None and not any(math.isnan(x) for x in v) else None for k, v in points_orig_coords.items()}
    }