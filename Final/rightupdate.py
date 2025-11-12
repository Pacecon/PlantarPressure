import os
import cv2
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from tkinter import Tk, filedialog
import math # Added for np.clip if not covered by numpy

RUN_MODE = "batch"  # Change to "flask" to run as API

# Flask Setup
app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Core analyzer
def analyze_right_foot_image(right_colormap):
    # Helper functions (some from cl.py, some pre-existing)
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
        if norm_ba == 0 or norm_bc == 0: return float('nan') # Avoid division by zero
        cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
        # Clip the cosine value to [-1, 1] to avoid domain errors with arccos
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        angle = np.degrees(np.arccos(cosine_angle))
        return angle

    def compute_intersection(a1, a2, b1, b2): # Line segment a1-a2 and b1-b2
        if a1 is None or a2 is None or b1 is None or b2 is None: return None
        a1, a2, b1, b2 = map(np.array, [a1, a2, b1, b2])
        da, db, dp = a2 - a1, b2 - b1, a1 - b1
        dap = np.array([-da[1], da[0]]) # Perpendicular to da
        denom = np.dot(dap, db)
        if denom == 0: return None # Parallel lines
        num = np.dot(dap, dp)
        return tuple((num / denom * db + b1).astype(int))

    def find_index(contour_array, point_tuple): # From cl.py
        # contour_array is like: [[[p1x, p1y]], [[p2x, p2y]], ...]
        # point_tuple is like: (px, py)
        for i, p_arr in enumerate(contour_array):
            if tuple(p_arr[0]) == point_tuple:
                return i
        return -1

    def find_first_leftmost_peak(thresh_img): # From cl.py
        h_thresh, w_thresh = thresh_img.shape
        for x_coord in range(w_thresh):
            for y_coord in range(h_thresh // 2): # Scan top half
                if thresh_img[y_coord, x_coord] == 255:
                    return (x_coord, y_coord)
        return None

    def draw_angle_arc(image, center, p1, p2, radius=40, color=(0, 255, 255), thickness=2): # From cl.py
        if center is None or p1 is None or p2 is None: return
        center_int = tuple(map(int, center))
        p1_int = tuple(map(int, p1))
        p2_int = tuple(map(int, p2))

        # Using cl.py's angle calculation for ellipse drawing consistency
        # np.arctan2(y,x)
        angle_p1_rad = np.arctan2(-(p1_int[1] - center_int[1]), p1_int[0] - center_int[0])
        angle_p2_rad = np.arctan2(-(p2_int[1] - center_int[1]), p2_int[0] - center_int[0])
        
        start_angle_deg = np.degrees(angle_p1_rad)
        end_angle_deg = np.degrees(angle_p2_rad)

        if end_angle_deg < start_angle_deg: # cl.py's swapping logic
            start_angle_deg, end_angle_deg = end_angle_deg, start_angle_deg
        
        cv2.ellipse(image, center_int, (radius, radius), 0, start_angle_deg, end_angle_deg, color, thickness)

    img = cv2.imread(right_colormap)
    if img is None: return {"error": "Image not loaded"}
    
    original_img_for_drawing = img.copy() # For batch mode drawing
    height, width = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(thresh) > 127: # Ensure foot is white on black background
        thresh = cv2.bitwise_not(thresh)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return {"error": "No contours found"}
    
    foot_contour = max(contours, key=cv2.contourArea)
    foot_points = [tuple(pt[0]) for pt in foot_contour] # List of (x,y) tuples

    # Point C (Leftmost of entire foot)
    C = min(foot_points, key=lambda p: p[0])
    # Point D (Rightmost of entire foot)
    D = max(foot_points, key=lambda p: p[0])
    # Point B (Bottommost of entire foot)
    B = max(foot_points, key=lambda p: p[1])

    # Point A (Topmost point of the largest contour in the top 20% of the image) - from cl.py
    toe_mask = np.zeros_like(thresh)
    toe_mask[:int(height * 0.2), :] = 255 
    top_region = cv2.bitwise_and(thresh, thresh, mask=toe_mask)
    top_contours, _ = cv2.findContours(top_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not top_contours:
        return {"error": "No toe contour found for A (in top 20%)."}
    largest_toe_contour = max(top_contours, key=cv2.contourArea)
    A = tuple(largest_toe_contour[largest_toe_contour[:, :, 1].argmin()][0])

    # Point E (First leftmost white pixel in the top half) - from cl.py logic
    E = find_first_leftmost_peak(thresh)
    if E is None: return {"error": "Point E not found."}

    # Points S and I (Leftmost and Rightmost of bottom half) - from cl.py (I is initial here)
    bottom_half_points = [p for p in foot_points if p[1] > height // 2]
    S = min(bottom_half_points, key=lambda p: p[0]) if bottom_half_points else D # Fallback to D for S
    I_initial = max(bottom_half_points, key=lambda p: p[0]) if bottom_half_points else D # Fallback to D for I_initial

    # Valley detection and W, I redefinition - from cl.py
    mask_valley = np.zeros_like(thresh)
    cv2.drawContours(mask_valley, [foot_contour], -1, 255, thickness=cv2.FILLED)
    
    min_required_width_valley = 10 
    valley_lines_candidates = []
    img_h_valley, _ = mask_valley.shape

    for y_coord in range(img_h_valley - 1, 0, -1): # Scan from bottom to top (cl.py was height-1 to -1, step -1)
        x_coords_valley = np.where(mask_valley[y_coord] == 255)[0]
        if len(x_coords_valley) >= 2:
            current_width = x_coords_valley[-1] - x_coords_valley[0]
            if current_width > min_required_width_valley:
                valley_lines_candidates.append((y_coord, current_width, x_coords_valley[0], x_coords_valley[-1]))
    
    valley_line_info = None
    if len(valley_lines_candidates) >= 3 : 
        for i in range(1, len(valley_lines_candidates) - 1):
            w_prev = valley_lines_candidates[i-1][1]
            w_curr = valley_lines_candidates[i][1]
            w_next = valley_lines_candidates[i+1][1]
            if w_curr < w_prev and w_curr < w_next: 
                if not valley_line_info or w_curr < valley_line_info[1]: 
                    valley_line_info = valley_lines_candidates[i]
    elif valley_lines_candidates: # Fallback: if not enough for local min, take narrowest
         valley_line_info = min(valley_lines_candidates, key=lambda item: item[1])

    if not valley_line_info:
        # cl.py exits here. To be robust for API, return error.
        return {"error": "Valley not found for W and I."} 
    
    y_valley, _, x1_valley, x2_valley = valley_line_info
    W = (x1_valley, y_valley)
    I = (x2_valley, y_valley) # I is redefined by valley

    # Point Q (Rightmost point on contour segment C to W) - from cl.py
    iC = find_index(foot_contour, C)
    
    # W might not be exactly on contour; find closest contour point for robust indexing
    W_on_contour = W
    if find_index(foot_contour, W) == -1:
        min_dist_W = float('inf')
        for pt_on_contour in foot_points:
            d = distance(pt_on_contour, W)
            if d < min_dist_W:
                min_dist_W = d
                W_on_contour = pt_on_contour
    
    iW = find_index(foot_contour, W_on_contour)

    if iC == -1: return {"error": "Point C not found in contour array for Q path."}
    if iW == -1: return {"error": "Point W (or closest) not found in contour array for Q path."}

    contour_len = len(foot_contour)
    path_CW_points = []
    # Traverse contour from C to W (handling wrap around)
    current_idx = iC
    while True:
        path_CW_points.append(tuple(foot_contour[current_idx][0]))
        if current_idx == iW:
            break
        current_idx = (current_idx + 1) % contour_len # Assuming CW path is "forward" along contour points
        # This path logic might need to match cl.py's specific range logic if it differs
        # cl.py: `if iC < iW: path_CW = [foot_contour[i][0] for i in range(iC, iW + 1)] else: path_CW = [foot_contour[i % contour_len][0] for i in range(iC, iW + contour_len + 1)]`
        # Reverting to cl.py's direct path slicing for Q:
    path_CW_points_cl = []
    if iC < iW:
        for i_idx in range(iC, iW + 1):
            path_CW_points_cl.append(tuple(foot_contour[i_idx][0]))
    else: # Wrapped path from C to W
        for i_idx in range(iC, iW + contour_len + 1): # Iterate iC ... end, then start ... iW
            path_CW_points_cl.append(tuple(foot_contour[i_idx % contour_len][0]))
    
    if not path_CW_points_cl: return {"error": "Path C-W for Q is empty."}

    path_CW_sorted_for_Q = sorted(path_CW_points_cl, key=lambda p: -p[1]) # Sort by Y descending
    Q = max(path_CW_sorted_for_Q, key=lambda p: p[0]) # Rightmost X 

    # Angles (p2 is vertex)
    angle_ESC = angle_between(E, S, C) # Vertex S for ESC (Alpha)
    angle_QCS = angle_between(Q, C, S) # Vertex C for QCS (CL Angle)

    # Intersection J for KY Factor - from cl.py
    all_x_coords_foot = foot_contour[:, 0, 0]
    leftmost_foot_x = int(np.min(all_x_coords_foot))
    rightmost_foot_x = int(np.max(all_x_coords_foot))
    
    # Horizontal line through W and I (at y_valley)
    line_WI_p1 = (leftmost_foot_x, y_valley)
    line_WI_p2 = (rightmost_foot_x, y_valley)
    J = compute_intersection(line_WI_p1, line_WI_p2, C, S)
    
    if not J:
         return {"error": "Intersection J not found (for KY Factor). Lines C-S and W-I_horizontal might be parallel."}

    # KY Factor calculation (CJx / CWx)
    if (W[0] - C[0]) == 0:
        ky_factor = float('inf') 
    else:
        ky_factor = (J[0] - C[0]) / (W[0] - C[0])

    # Foot type classification (from rightupdate/cl.py)
    if ky_factor <= 0.25: foot_type = "Calvus Foot" 
    elif ky_factor <= 0.45: foot_type = "Normal Foot"
    elif ky_factor <= 0.49: foot_type = "Fallen Arch I°" 
    elif ky_factor <= 0.75: foot_type = "Fallen Arch II°" 
    else: foot_type = "Flat Foot"

    # Distances and W-Factor
    dist_AB = distance(A, B) 
    dist_CD = distance(C, D) 
    w_factor = dist_AB / dist_CD if dist_CD != 0 and not np.isnan(dist_CD) else float('nan')
    dist_CS = distance(C, S)
    dist_WI = distance(W, I)

    right_response = {
        "Length_AB": round(dist_AB, 2) if not np.isnan(dist_AB) else "N/A",
        "Width_CD": round(dist_CD, 2) if not np.isnan(dist_CD) else "N/A",
        "W_Factor": round(w_factor, 2) if not np.isnan(w_factor) else "N/A",
        "Alpha_Angle_ESC": round(angle_ESC, 2) if not np.isnan(angle_ESC) else "N/A", # Vertex S
        "Distance_CS": round(dist_CS, 2) if not np.isnan(dist_CS) else "N/A",
        "Distance_WI": round(dist_WI, 2) if not np.isnan(dist_WI) else "N/A",
        "KY_Factor": round(ky_factor, 2) if ky_factor != float('inf') and not np.isnan(ky_factor) else "inf",
        "CL_Angle_QCS": round(angle_QCS, 2) if not np.isnan(angle_QCS) else "N/A", # Vertex C
        "Foot_Type": foot_type
    }
    # Store points separately for batch drawing, not for JSON by default
    points_for_drawing = {"A":A, "B":B, "C":C, "D":D, "E":E, "S":S, "I":I, "W":W, "Q":Q, "J":J}


    if RUN_MODE == "batch":
        # Visualization - using original_img_for_drawing and cl.py's style
        cl_colors = { # BGR
            'A': (0, 0, 255), 'B': (255, 0, 0), 'C': (0, 255, 0), 'D': (0, 255, 255),
            'E': (255, 255, 0), 'S': (128, 0, 255), 'I': (0, 128, 255), 'W': (255, 0, 255),
            'Q': (0, 255, 0), 'J': (0, 200, 200) 
        }
        for label, pt in points_for_drawing.items():
            if pt: 
                cv2.circle(original_img_for_drawing, tuple(map(int,pt)), 6, cl_colors.get(label, (255,255,255)), -1)
                cv2.putText(original_img_for_drawing, label, (int(pt[0])+10, int(pt[1])), cv2.FONT_HERSHEY_SIMPLEX, 1.0, cl_colors.get(label, (255,255,255)), 2)

        # Lines from cl.py
        if A and B: cv2.line(original_img_for_drawing, A, B, (255, 255, 255), 2)
        if C and D: cv2.line(original_img_for_drawing, C, D, (255, 255, 255), 2)
        if C and S: cv2.line(original_img_for_drawing, C, S, (150, 0, 255), 1)  
        if E and C: cv2.line(original_img_for_drawing, E, C, (0, 100, 255), 2)   
        
        # Extended W-I line (full contour width at y_valley)
        if W and I:
            cv2.line(original_img_for_drawing, (leftmost_foot_x, y_valley), (rightmost_foot_x, y_valley), (0, 255, 255), 2) 
            cv2.line(original_img_for_drawing, W, I, (0, 255, 128), 2) # W-I segment as per cl.py

        if C and Q: cv2.line(original_img_for_drawing, C, Q, (0, 255, 0), 2)

        # Extended C-S line for J visualization from cl.py
        if J and C and S: 
            vec_CS = np.array(C) - np.array(S) 
            norm_vec_CS = np.linalg.norm(vec_CS)
            if norm_vec_CS > 0:
                unit_vec_CS = vec_CS / norm_vec_CS
                extended_C_vis = tuple((np.array(C) + 100 * unit_vec_CS).astype(int)) # Extend beyond C from S
                cv2.line(original_img_for_drawing, S, extended_C_vis, (150, 150, 0), 2)
        
        # Angle Arcs and Text - mimicking cl.py's specific drawing choices
        # Alpha Angle (ESC, calc vertex S) - cl.py draws arc at C, between E and S from C.
        if not np.isnan(angle_ESC):
             draw_angle_arc(original_img_for_drawing, C, E, S, radius=50, color=(0, 255, 255), thickness=2) 
             cv2.putText(original_img_for_drawing, f"{angle_ESC:.1f}deg", (C[0]+20, C[1]-30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        # CL Angle (QCS, calc vertex C) - cl.py draws arc at Q, between C and S from Q. Text near C.
        if not np.isnan(angle_QCS):
            draw_angle_arc(original_img_for_drawing, Q, C, S, radius=60, color=(255, 100, 100), thickness=2) 
            cv2.putText(original_img_for_drawing, f"{angle_QCS:.1f}deg", (C[0]-50, C[1]-25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,100,100), 2)
        print(f"----------------------------------------------------------------------")
        print(f"--- RIght Foot Analysis ---")
        print(f"----------------------------------------------------------------------")
        print(f"📏 Length (A-B): {right_response['Length_AB']} px")
        print(f"📏 Width  (C-D): {right_response['Width_CD']} px")
        print(f"🧮 W Factor: {right_response['W_Factor']}")
        print(f"📐 Alpha Angle (ESC, vertex S): {right_response['Alpha_Angle_ESC']}°")
        print(f"📏 Distance (C-S): {right_response['Distance_CS']} px")
        print(f"📏 Distance (W-I): {right_response['Distance_WI']} px")
        print(f"🧮 KY Factor: {right_response['KY_Factor']}")
        print(f"📐 CL Angle (QCS, vertex C): {right_response['CL_Angle_QCS']}°")
        print(f"🦶 Foot Type: {right_response['Foot_Type']}")

        # cv2.imshow("Foot Analysis", resize_to_screen(original_img_for_drawing))
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        cv2.imwrite("outputs/final_right_image.png", original_img_for_drawing)


    return right_response

# Flask route
# @app.route("/", methods=["POST"])
# def analyze_route():
#     if 'file' not in request.files:
#         return jsonify({"error": "No image uploaded"}), 400
#     file = request.files['file']
#     if file.filename == '':
#         return jsonify({"error": "No image selected"}), 400
    
#     filename = secure_filename(file.filename)
#     filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
#     try:
#         file.save(filepath)
#         result = analyze_foot_image(filepath)
#         return jsonify(result)
#     except Exception as e:
#         return jsonify({"error": f"Analysis failed: {str(e)}"}), 500
#     finally:
#         if os.path.exists(filepath): # Clean up uploaded file
#             try:
#                 os.remove(filepath)
#             except Exception as e_rem:
#                 print(f"Error removing uploaded file {filepath}: {e_rem}")


# # Main entry
# if __name__ == "__main__":
#     if RUN_MODE == "batch":
#         root = Tk()
#         root.withdraw() # Hide the main Tkinter window
#         file_path = filedialog.askopenfilename(title="Select Foot Image", filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
#         if file_path:
#             print(f"Processing image: {file_path}")
#             result = analyze_foot_image(file_path)
#             if "error" in result:
#                 print(f"❌ Error: {result['error']}")
#             # Detailed printout is handled inside analyze_foot_image for batch mode
#         else:
#             print("No file selected.")
#         root.destroy() # Ensure Tkinter resources are released
#     else: # RUN_MODE == "flask"
#         app.run(host="0.0.0.0", port=5003, debug=True)