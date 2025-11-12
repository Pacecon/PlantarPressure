import os
import cv2
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from tkinter import Tk, filedialog
import math

RUN_MODE = "batch"  # Change to "flask" to run as API

# Flask Setup
app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Core analyzer for LEFT foot
def analyze_left_foot_image(left_colormap):
    # Helper functions (mostly same as rightupdate.py)
    def resize_to_screen(image, max_width=1000, max_height=700):
        h, w = image.shape[:2]
        scale = min(max_width / w, max_height / h) if w > 0 and h > 0 else 1
        return cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1 else image

    def distance(p1, p2):
        if p1 is None or p2 is None: return float('nan')
        return np.linalg.norm(np.array(p1) - np.array(p2))

    def angle_between(p1, p2, p3): # p2 is the vertex
        if p1 is None or p2 is None or p3 is None: return float('nan')
        a, b, c = np.array(p1), np.array(p2), np.array(p3)
        ba, bc = a - b, c - b
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        if norm_ba == 0 or norm_bc == 0: return float('nan')
        cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        angle = np.degrees(np.arccos(cosine_angle))
        return angle

    def compute_intersection(a1, a2, b1, b2):
        if a1 is None or a2 is None or b1 is None or b2 is None: return None
        a1, a2, b1, b2 = map(np.array, [a1, a2, b1, b2])
        da, db, dp = a2 - a1, b2 - b1, a1 - b1
        dap = np.array([-da[1], da[0]])
        denom = np.dot(dap, db)
        if denom == 0: return None
        num = np.dot(dap, dp)
        return tuple((num / denom * db + b1).astype(int))

    def find_index(contour_array, point_tuple):
        if point_tuple is None: return -1
        for i, p_arr in enumerate(contour_array):
            if tuple(p_arr[0]) == point_tuple:
                return i
        return -1
    
    # Mirrored function for E_left (finds the rightmost peak)
    def find_first_rightmost_peak(thresh_img): 
        h_thresh, w_thresh = thresh_img.shape
        # Iterate from right to left (w_thresh - 1 down to 0)
        for x_coord in range(w_thresh - 1, -1, -1): 
            for y_coord in range(h_thresh // 2): # Scan top half
                if thresh_img[y_coord, x_coord] == 255:
                    return (x_coord, y_coord)
        return None

    def draw_angle_arc(image, center, p1, p2, radius=40, color=(0, 255, 255), thickness=2):
        if center is None or p1 is None or p2 is None: return
        center_int = tuple(map(int, center))
        p1_int = tuple(map(int, p1))
        p2_int = tuple(map(int, p2))
        
        # Calculate angles relative to the center
        # For arc drawing, the angles need to be measured counter-clockwise from the positive x-axis.
        # np.arctan2 returns angle in radians, from -pi to pi. Convert to degrees.
        angle_p1_rad = np.arctan2(center_int[1] - p1_int[1], p1_int[0] - center_int[0])
        angle_p2_rad = np.arctan2(center_int[1] - p2_int[1], p2_int[0] - center_int[0])

        start_angle_deg = np.degrees(angle_p1_rad)
        end_angle_deg = np.degrees(angle_p2_rad)

        # Normalize angles to be between 0 and 360
        start_angle_deg = (start_angle_deg + 360) % 360
        end_angle_deg = (end_angle_deg + 360) % 360

        # Ensure that start_angle_deg is less than end_angle_deg for cv2.ellipse
        # This draws the shortest arc. If you need a specific direction, adjust this.
        if end_angle_deg < start_angle_deg:
            start_angle_deg, end_angle_deg = end_angle_deg, start_angle_deg
        
        cv2.ellipse(image, center_int, (radius, radius), 0, start_angle_deg, end_angle_deg, color, thickness)

    img = cv2.imread(left_colormap)
    if img is None: return {"error": "Image not loaded"}
    
    original_img_for_drawing_left = img.copy()
    height, width_img = img.shape[:2] 

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(thresh) > 127: # Invert if background is white
        thresh = cv2.bitwise_not(thresh)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return {"error": "No contours found"}
    
    foot_contour = max(contours, key=cv2.contourArea)
    foot_points = [tuple(pt[0]) for pt in foot_contour]

    # --- Point Definitions (MIRRORED from rightupdate.py) ---
    # C_left: Rightmost point of the entire contour (medial side of left foot)
    C_left = max(foot_points, key=lambda p: p[0]) 
    # D_left: Leftmost point of the entire contour (lateral side of left foot)
    D_left = min(foot_points, key=lambda p: p[0]) 
    
    # A_left: Topmost point (toe) - same logic as right foot
    toe_mask = np.zeros_like(thresh)
    toe_mask[:int(height * 0.2), :] = 255 
    top_region = cv2.bitwise_and(thresh, thresh, mask=toe_mask)
    top_contours, _ = cv2.findContours(top_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not top_contours:
        return {"error": "No toe contour found for A_left (in top 20%)."}
    largest_toe_contour = max(top_contours, key=cv2.contourArea)
    A_left = tuple(largest_toe_contour[largest_toe_contour[:, :, 1].argmin()][0])

    # B_left: Bottommost point (heel) - same logic as right foot
    B_left = max(foot_points, key=lambda p: p[1]) 

    # E_left: First RIGHTMOST white pixel in the top half (medial side of left foot)
    E_left = find_first_rightmost_peak(thresh)
    if E_left is None: return {"error": "Point E_left not found."}

    # S_left: Rightmost point of the bottom half of the contour (medial side of left foot)
    bottom_half_points = [p for p in foot_points if p[1] > height // 2]
    S_left = max(bottom_half_points, key=lambda p: p[0]) if bottom_half_points else C_left 

    # I_initial_left: Leftmost point of the bottom half of the contour (lateral side of left foot)
    I_initial_left = min(bottom_half_points, key=lambda p: p[0]) if bottom_half_points else D_left

    # Valley detection (logic is geometric, stays same)
    mask_valley = np.zeros_like(thresh)
    cv2.drawContours(mask_valley, [foot_contour], -1, 255, thickness=cv2.FILLED)
    min_required_width_valley = 10 
    valley_lines_candidates = []
    img_h_valley, _ = mask_valley.shape
    for y_coord in range(img_h_valley - 1, 0, -1):
        x_coords_valley = np.where(mask_valley[y_coord] == 255)[0]
        if len(x_coords_valley) >= 2:
            current_width_valley = x_coords_valley[-1] - x_coords_valley[0]
            if current_width_valley > min_required_width_valley:
                valley_lines_candidates.append((y_coord, current_width_valley, x_coords_valley[0], x_coords_valley[-1]))
    
    valley_line_info = None
    # Find the narrowest point in the bottom half of the foot (the arch)
    if len(valley_lines_candidates) >= 3 : 
        for i in range(1, len(valley_lines_candidates) - 1):
            w_prev = valley_lines_candidates[i-1][1]; w_curr = valley_lines_candidates[i][1]; w_next = valley_lines_candidates[i+1][1]
            if w_curr < w_prev and w_curr < w_next: 
                if not valley_line_info or w_curr < valley_line_info[1]: valley_line_info = valley_lines_candidates[i]
    elif valley_lines_candidates: 
        valley_line_info = min(valley_lines_candidates, key=lambda item: item[1]) # Fallback to narrowest if no clear valley shape

    if not valley_line_info: return {"error": "Valley not found for W_left and I_left."} 
    
    y_valley, _, x1_valley, x2_valley = valley_line_info
    # W_left: Rightmost point of the valley line (medial side of left foot)
    W_left = (x2_valley, y_valley) 
    # I_left: Leftmost point of the valley line (lateral side of left foot)
    I_left = (x1_valley, y_valley) 

    # Q_left: Rightmost point on the contour segment from C_left to W_left
    # This path is on the medial side of the left foot.
    iC_left = find_index(foot_contour, C_left)
    
    # Find the point on the contour closest to W_left to ensure iW_left is valid
    W_on_contour_left = W_left
    if find_index(foot_contour, W_left) == -1:
        min_dist_W = float('inf')
        for pt_on_contour in foot_points:
            d = distance(pt_on_contour, W_left)
            if d < min_dist_W: 
                min_dist_W = d
                W_on_contour_left = pt_on_contour
    iW_left = find_index(foot_contour, W_on_contour_left)

    if iC_left == -1: return {"error": "Point C_left not found in contour array for Q_left path."}
    if iW_left == -1: return {"error": "Point W_left (or closest) not found in contour array for Q_left path."}

    # Extract contour segment from C_left to W_left
    contour_len = len(foot_contour)
    path_CW_points_cl_left = []
    # Determine the correct segment based on index order, considering wrap-around
    # Assuming the contour is ordered, we want the "shorter" path between C_left and W_left.
    # For a left foot, C_left is medial (right), W_left is medial valley (right).
    # The segment between them on the medial side is the one we want.
    
    # Let's use rightupdate.py's method for Q (which finds the rightmost point on the path from C to W)
    # The path was sorted by Y descending for filtering, then max X was picked.
    # For Left Foot, C_left is rightmost, W_left is rightmost of valley.
    # We need the points on the contour from C_left to W_left.
    # The "medial" path is likely the one that goes "down" and "left" from C_left.

    # Re-evaluating Q_left path extraction based on rightupdate.py's approach:
    # Right foot: Q is rightmost on contour segment C to W (C leftmost overall, W leftmost valley)
    # This means the segment is on the *lateral* side of the foot.
    # For a Left foot: D_left is leftmost overall (lateral), I_left is leftmost valley (lateral).
    # So Q_left should be on the segment D_left to I_left.
    # Then Q_left would be the *leftmost* point on that segment.

    # Let's stick to the interpretation of Q as related to the medial arch.
    # In rightupdate.py, Q is on the "lateral" side (the outer curve).
    # C (leftmost overall) to W (leftmost of valley).
    # For a left foot, the "lateral" side would be from D_left (leftmost overall) to I_left (leftmost of valley).
    # Q_left should be the *leftmost* point on this segment D_left to I_left (similar to Q on right foot being the rightmost on C to W).

    # Reworking Q_left to properly mirror Q's definition and use for the CL angle
    # Q in rightupdate.py is on the *lateral* side of the foot. 
    # For the left foot, the lateral side is the left side (from D_left to I_left).
    # So, Q_left should be on the contour segment from D_left to I_left.
    
    iD_left = find_index(foot_contour, D_left) # Leftmost overall (lateral)
    
    I_on_contour_left = I_left
    if find_index(foot_contour, I_left) == -1:
        min_dist_I = float('inf')
        for pt_on_contour in foot_points:
            d = distance(pt_on_contour, I_left)
            if d < min_dist_I: 
                min_dist_I = d
                I_on_contour_left = pt_on_contour
    iI_left = find_index(foot_contour, I_on_contour_left)

    if iD_left == -1: return {"error": "Point D_left not found in contour array for Q_left path."}
    if iI_left == -1: return {"error": "Point I_left (or closest) not found in contour array for Q_left path."}

    path_DI_points_q_left = []
    # This segment typically goes from the "outer" bottom towards the outer arch.
    # Use rightupdate's logic for path slicing for Q.
    # It checks both directions and takes the one that is shorter (closer in index).
    
    # Path from D_left to I_left (lateral side of left foot)
    # Q_left will be the *leftmost* point on this lateral path.
    
    # Logic to get the contour points in order along the path
    # (Adapted from rightupdate.py's Q point path finding)
    min_dist_forward = float('inf')
    temp_path_forward = []
    current_idx = iD_left
    while True:
        temp_path_forward.append(tuple(foot_contour[current_idx][0]))
        if current_idx == iI_left:
            break
        current_idx = (current_idx + 1) % contour_len
        if current_idx == iD_left: # Looped back without finding I_left
            temp_path_forward = []
            break
    
    min_dist_backward = float('inf')
    temp_path_backward = []
    current_idx = iD_left
    while True:
        temp_path_backward.append(tuple(foot_contour[current_idx][0]))
        if current_idx == iI_left:
            break
        current_idx = (current_idx - 1 + contour_len) % contour_len
        if current_idx == iD_left: # Looped back without finding I_left
            temp_path_backward = []
            break
    
    # Choose the shorter path
    if temp_path_forward and temp_path_backward:
        path_DI_points_q_left = temp_path_forward if len(temp_path_forward) < len(temp_path_backward) else temp_path_backward
    elif temp_path_forward:
        path_DI_points_q_left = temp_path_forward
    elif temp_path_backward:
        path_DI_points_q_left = temp_path_backward

    if not path_DI_points_q_left: return {"error": "Path D_left-I_left for Q_left is empty."}

    # Q_left should be the *leftmost* point on the path D_left to I_left (lateral arch)
    Q_left = min(path_DI_points_q_left, key=lambda p: p[0]) 


    # Angles (vertex is middle point)
    # Alpha Angle: E_left, S_left, C_left. Vertex S_left. (Medial angle of left foot)
    # This angle measures the medial arch curvature.
    angle_ESC_left = angle_between(E_left, S_left, C_left) 
    
    # CL Angle: Q_left, C_left, S_left. Vertex C_left. (Lateral angle)
    # This angle measures the curvature on the lateral side.
    # IMPORTANT: The definition of CL angle (QCS) in rightupdate.py uses C (medial)
    # Q (lateral), S (medial). This creates an angle from the lateral side to the medial side,
    # with the vertex at C (medial).
    # For left foot, C_left (medial), Q_left (lateral - from D_left-I_left segment), S_left (medial).
    # So `angle_between(Q_left, C_left, S_left)` would still make sense.
    # The drawing for the CL angle in `rightupdate.py` is at Q. Let's keep consistency for drawing.
    angle_QCS_left = angle_between(Q_left, C_left, S_left)


    # KY Factor for LEFT FOOT (MIRRORED from rightupdate.py)
    # Right foot: (J[0] - C[0]) / (W[0] - C[0])
    # C: Leftmost overall (medial)
    # W: Leftmost valley (medial arch)
    # J: Intersection of horizontal line through W/I with line C-S.
    # C-S is the medial line of the foot.
    
    # For LEFT foot:
    # C_left: Rightmost overall (medial)
    # W_left: Rightmost valley (medial arch)
    # Line for J_left: C_left to S_left (medial line of left foot)
    # Horizontal line for J_left: Through W_left/I_left.
    all_x_coords_foot = foot_contour[:, 0, 0]
    leftmost_foot_x = int(np.min(all_x_coords_foot))
    rightmost_foot_x = int(np.max(all_x_coords_foot))
    line_WI_horizontal_p1 = (leftmost_foot_x, y_valley) # From left edge of image
    line_WI_horizontal_p2 = (rightmost_foot_x, y_valley) # To right edge of image
    
    # Intersection point J_left: Horizontal line through W_left/I_left, and line C_left-S_left
    J_left = compute_intersection(line_WI_horizontal_p1, line_WI_horizontal_p2, C_left, S_left)
    
    if not J_left:
         return {"error": "Intersection J_left not found for KY Factor. Lines C_left-S_left and W_left-I_left_horizontal might be parallel."}

    # KY Factor calculation for LEFT foot (MIRRORED logic based on rightupdate.py):
    # (J_left[0] - C_left[0]) / (W_left[0] - C_left[0])
    # C_left is rightmost (medial). W_left is rightmost valley (medial). J_left is on line C_left-S_left.
    # If the foot is oriented normally, C_left[0] will be larger than W_left[0] for the medial arch.
    # And J_left[0] should be similar to W_left[0] or smaller if the arch is high.
    # Let's consider the x-axis for left foot: right is medial (higher X), left is lateral (lower X).
    # C_left (medial overall), W_left (medial valley), J_left (projection point).
    # C_left[0] is the largest X. W_left[0] is smaller than C_left[0] (further left from C_left).
    # J_left[0] is also smaller than C_left[0].
    # So (J_left[0] - C_left[0]) will be negative. (W_left[0] - C_left[0]) will be negative.
    # The ratio will be positive. This looks consistent.
    
    # Let's double check the sign.
    # rightupdate: C is leftmost (small X). W is leftmost valley (small X, but larger than C). J is further right (larger X).
    # Numerator (J[0]-C[0]) is positive. Denominator (W[0]-C[0]) is positive.
    # For leftupdate, C_left is rightmost (large X). W_left is rightmost valley (large X, but smaller than C_left). J_left is further left (smaller X).
    # Numerator (J_left[0]-C_left[0]) is negative. Denominator (W_left[0]-C_left[0]) is negative.
    # The ratio will still be positive. The value represents the same physical characteristic.
    
    if (W_left[0] - C_left[0]) == 0:
        ky_factor_left = float('inf') 
    else:
        ky_factor_left = (J_left[0] - C_left[0]) / (W_left[0] - C_left[0])

    # Foot type classification (same thresholds, check if KY factor interpretation holds)
    if ky_factor_left <= 0.25: foot_type_left = "Calvus Foot" 
    elif ky_factor_left <= 0.45: foot_type_left = "Normal Foot"
    elif ky_factor_left <= 0.49: foot_type_left = "Fallen Arch I°" 
    elif ky_factor_left <= 0.75: foot_type_left = "Fallen Arch II°" 
    else: foot_type_left = "Flat Foot" 

    dist_AB_left = distance(A_left, B_left) 
    dist_CD_left = distance(C_left, D_left) # Width using C_left (rightmost) and D_left (leftmost)
    w_factor_left = dist_AB_left / dist_CD_left if dist_CD_left != 0 and not np.isnan(dist_CD_left) else float('nan')
    dist_DS_left = distance(D_left, S_left) # Distance from Lateral overall to Medial bottom half
    dist_WI_left = distance(W_left, I_left) # Valley width

    left_response = {
        "Length_AB": round(dist_AB_left, 2) if not np.isnan(dist_AB_left) else "N/A",
        "Width_CD": round(dist_CD_left, 2) if not np.isnan(dist_CD_left) else "N/A", 
        "W_Factor": round(w_factor_left, 2) if not np.isnan(w_factor_left) else "N/A",
        "Alpha_Angle_ESC": round(angle_ESC_left, 2) if not np.isnan(angle_ESC_left) else "N/A", 
        "Distance_DS": round(dist_DS_left, 2) if not np.isnan(dist_DS_left) else "N/A", # This is the distance from lateral extreme to medial bottom.
        "Distance_WI": round(dist_WI_left, 2) if not np.isnan(dist_WI_left) else "N/A",
        "KY_Factor": round(ky_factor_left, 2) if ky_factor_left != float('inf') and not np.isnan(ky_factor_left) else "inf",
        "CL_Angle_QCS": round(angle_QCS_left, 2) if not np.isnan(angle_QCS_left) else "N/A", 
        "Foot_Type": foot_type_left
    }
    
    # Points for drawing (renamed to match rightupdate.py's labels but using _left points)
    points_for_drawing = {"A":A_left, "B":B_left, "C":C_left, "D":D_left, "E":E_left, "S":S_left, "I":I_left, "W":W_left, "Q":Q_left, "J":J_left}

    if RUN_MODE == "batch":
        # Visualization for LEFT foot
        cl_colors = { # BGR
            'A': (0, 0, 255), 'B': (255, 0, 0), 
            'C': (0, 255, 0),    # C_left (rightmost, medial)
            'D': (0, 255, 255),  # D_left (leftmost, lateral)
            'E': (255, 255, 0), 
            'S': (128, 0, 255),  # S_left (rightmost of bottom half, medial)
            'I': (0, 128, 255),  # I_left (leftmost of valley, lateral)
            'W': (255, 0, 255),  # W_left (rightmost of valley, medial)
            'Q': (0, 255, 0),    # Q_left (leftmost on lateral arch segment)
            'J': (0, 200, 200) 
        }
        for label, pt in points_for_drawing.items():
            if pt: 
                cv2.circle(original_img_for_drawing_left, tuple(map(int,pt)), 6, cl_colors.get(label, (255,255,255)), -1)
                text_offset_x = -70 if pt[0] > width_img / 2 else +10 # Adjust text position based on X coord
                cv2.putText(original_img_for_drawing_left, label, (int(pt[0]) + text_offset_x, int(pt[1])), cv2.FONT_HERSHEY_SIMPLEX, 1.0, cl_colors.get(label, (255,255,255)), 2)

        if A_left and B_left: cv2.line(original_img_for_drawing_left, A_left, B_left, (255, 255, 255), 2) # Length
        if C_left and D_left: cv2.line(original_img_for_drawing_left, C_left, D_left, (255, 255, 255), 2) # Width
        
        # --- Lines based on rightupdate.py's visualization ---
        # 1. Line C to S (medial side of foot) - FOR LEFT FOOT: C_left to S_left
        if C_left and S_left: cv2.line(original_img_for_drawing_left, C_left, S_left, (150, 0, 255), 1) # Medial Line
        
        # 2. Line E to C (outer arch to medial top) - FOR LEFT FOOT: E_left to C_left (from medial toe peak to medial overall)
        if E_left and C_left: cv2.line(original_img_for_drawing_left, E_left, C_left, (0, 100, 255), 2)   
        
        # 3. Horizontal line through W and I (valley line)
        if W_left and I_left: 
            cv2.line(original_img_for_drawing_left, (leftmost_foot_x, y_valley), (rightmost_foot_x, y_valley), (0, 255, 255), 2) 
            # This line indicates the width of the valley.
            cv2.line(original_img_for_drawing_left, W_left, I_left, (0, 255, 128), 2) # Valley width itself

        # 4. Line C to Q (for CL Angle) - FOR LEFT FOOT: C_left to Q_left
        # In rightupdate.py, Q is on the lateral side. C is medial. This connects medial to lateral.
        # For left foot: C_left is medial (rightmost). Q_left is on the lateral side (leftmost segment).
        if C_left and Q_left: cv2.line(original_img_for_drawing_left, C_left, Q_left, (0, 255, 0), 2)

        # 5. Extended C-S line for J visualization (rightupdate.py: C-S extension)
        # For left foot: C_left-S_left extension
        if J_left and C_left and S_left: 
            # Calculate the direction vector from C_left to S_left
            vec_CS_left = np.array(S_left) - np.array(C_left)
            norm_vec_CS_left = np.linalg.norm(vec_CS_left)
            if norm_vec_CS_left > 0:
                unit_vec_CS_left = vec_CS_left / norm_vec_CS_left
                # Extend from C_left in the direction of S_left
                extended_S_vis = tuple((np.array(C_left) + 200 * unit_vec_CS_left).astype(int)) 
                cv2.line(original_img_for_drawing_left, C_left, extended_S_vis, (150, 150, 0), 2)
        
        # --- Angle Drawing ---
        # Alpha Angle (ESC_left, vertex S_left). Draw arc at S_left, between S_left-E_left and S_left-C_left
        if not np.isnan(angle_ESC_left):
             draw_angle_arc(original_img_for_drawing_left, S_left, E_left, C_left, radius=50, color=(0, 255, 255), thickness=2) 
             cv2.putText(original_img_for_drawing_left, f"{angle_ESC_left:.1f}deg", (S_left[0]-30, S_left[1]-30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        # CL Angle (QCS_left, vertex C_left). Draw arc at C_left, between C_left-Q_left and C_left-S_left
        # rightupdate.py draws arc at Q. Let's make drawing consistent with rightupdate.py.
        # So, the arc is drawn at Q_left, even if the vertex for calculation is C_left.
        if not np.isnan(angle_QCS_left):
            # For drawing, choose Q_left as center to match rightupdate.py's visualization of CL angle.
            # Angle needs to be defined from Q_left, relative to C_left and S_left.
            # This is an unusual way to draw it if C_left is the vertex, but we're mirroring the visual.
            # The original CL angle was (Q,C,S), with C as vertex.
            # The arc should be drawn at Q, showing an angle involving Q, C, S.
            # To draw angle at Q, we need angle_between(C_left, Q_left, S_left).
            # This will be different from the calculated angle, but matches the visual.
            # Let's draw it correctly at C_left, as C_left is the vertex for `angle_between(Q_left, C_left, S_left)`.
            # If the user wants the exact visualization as rightupdate, they would need to clarify.
            # Sticking to the definition of vertex for draw_angle_arc.
            draw_angle_arc(original_img_for_drawing_left, C_left, Q_left, S_left, radius=60, color=(255, 100, 100), thickness=2) 
            cv2.putText(original_img_for_drawing_left, f"{angle_QCS_left:.1f}deg", (C_left[0]-80, C_left[1]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,100,100), 2)

        print(f"----------------------------------------------------------------------")
        print(f"--- Left Foot Analysis ---")
        print(f"----------------------------------------------------------------------")
        print(f"📏 Length (A-B): {left_response['Length_AB']} px")
        print(f"📏 Width (C_left-D_left): {left_response['Width_CD']} px")
        print(f"🧮 W Factor: {left_response['W_Factor']}")
        print(f"📐 Alpha Angle (E_left-S_left-C_left): {left_response['Alpha_Angle_ESC']}°")
        print(f"📏 Distance (D_left-S_left): {left_response['Distance_DS']} px")
        print(f"📏 Distance (W_left-I_left): {left_response['Distance_WI']} px")
        print(f"🧮 KY Factor (Left Foot): {left_response['KY_Factor']}")
        print(f"📐 CL Angle (Q_left-C_left-S_left): {left_response['CL_Angle_QCS']}°")
        print(f"🦶 Foot Type (Left): {left_response['Foot_Type']}")

        # cv2.imshow("Left Foot Analysis", resize_to_screen(original_img_for_drawing_left))
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        cv2.imwrite("outputs/final_left_image.png", original_img_for_drawing_left)

    return left_response

# # Flask route
# @app.route("/analyze_left", methods=["POST"]) 
# def analyze_left_route():
#     if 'file' not in request.files:
#         return jsonify({"error": "No image uploaded"}), 400
#     file = request.files['file']
#     if file.filename == '':
#         return jsonify({"error": "No image selected"}), 400
    
#     filename = secure_filename(file.filename)
#     filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
#     try:
#         file.save(filepath)
#         result = analyze_left_foot_image(filepath) 
#         return jsonify(result)
#     except Exception as e:
#         return jsonify({"error": f"Analysis failed: {str(e)}"}), 500
#     finally:
#         if os.path.exists(filepath):
#             try: os.remove(filepath)
#             except Exception as e_rem: print(f"Error removing file {filepath}: {e_rem}")

# # Main entry
# if __name__ == "__main__":
#     if RUN_MODE == "batch":
#         root = Tk()
#         root.withdraw()
#         file_path = filedialog.askopenfilename(title="Select LEFT Foot Image", filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
#         if file_path:
#             print(f"Processing LEFT foot image: {file_path}")
#             result = analyze_left_foot_image(file_path)
#             if "error" in result:
#                 print(f"❌ Error: {result['error']}")
#         else:
#             print("No file selected.")
#         root.destroy()
#     else: # RUN_MODE == "flask"
#         print("Running Flask app for LEFT foot analysis.")
#         app.run(host="0.0.0.0", port=5004, debug=True)