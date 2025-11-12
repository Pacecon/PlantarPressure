import os
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
import base64

# Import all necessary analysis functions from analysis_core
from analysis_core import (
    analyze_foot_image,
    process_pair,
    resize_to_screen # Needed for initial image loading/sizing if not using path
)

# --- Flask App Setup ---
app = Flask(__name__)
CORS(app) # Enable CORS for all routes
app.config['UPLOAD_FOLDER'] = 'uploads'
app.secret_key = 'supersecretkey' # Use a strong, random key in production!

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True) # Ensure upload directory exists

# --- Routes ---

@app.route('/')
def index():
    return "Foot Analysis API is running!"

@app.route('/analyze', methods=['POST'])
def analyze():
    foot_type = request.form.get('foot_type')

    if not foot_type:
        return jsonify({"error": "foot_type parameter is missing."}), 400

    try:
        if foot_type == 'pair':
            # Pressure analysis for a pair of feet
            if 'left_file' not in request.files or 'right_file' not in request.files:
                return jsonify({"error": "Missing left_file or right_file for 'pair' analysis."}), 400

            left_file = request.files['left_file']
            right_file = request.files['right_file']

            if left_file.filename == '' or right_file.filename == '':
                return jsonify({"error": "No selected file for left or right foot."}), 400

            # Get foot dimensions for calibration from form data
            foot_length_cm_str = request.form.get('foot_length_cm')
            foot_width_cm_str = request.form.get('foot_width_cm')

            if not foot_length_cm_str or not foot_width_cm_str:
                return jsonify({"error": "Missing foot_length_cm or foot_width_cm for 'pair' analysis."}), 400

            foot_length_cm = float(foot_length_cm_str)
            foot_width_cm = float(foot_width_cm_str)

            # Save files temporarily and load with OpenCV
            left_filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(left_file.filename))
            right_filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(right_file.filename))
            left_file.save(left_filepath)
            right_file.save(right_filepath)

            left_img_orig = cv2.imread(left_filepath)
            right_img_orig = cv2.imread(right_filepath)

            if left_img_orig is None or right_img_orig is None:
                return jsonify({"error": "Could not load one or both images. Ensure they are valid image files."}), 400

            # Determine pixel_to_cm_ratio from the input dimensions and image size
            # This is a simplified calibration. For more accuracy, you might need a scale object in the image.
            # Assuming the image is scaled such that its full width/height corresponds to the foot's width/length.
            # Use the smaller ratio to avoid overestimating if only one dimension is perfectly captured.
            h_left, w_left, _ = left_img_orig.shape
            h_right, w_right, _ = right_img_orig.shape

            pixel_to_cm_ratio_left = w_left / foot_width_cm if foot_width_cm > 0 else 0
            pixel_to_cm_ratio_right = w_right / foot_width_cm if foot_width_cm > 0 else 0 # Assuming width is consistent
            # Or perhaps better, average pixel/cm if both are expected to be present
            pixel_to_cm_ratio = (pixel_to_cm_ratio_left + pixel_to_cm_ratio_right) / 2
            if pixel_to_cm_ratio == 0: # Fallback if calibration failed
                 return jsonify({"error": "Invalid foot dimensions for calibration. pixel_to_cm_ratio is zero."}), 400

            # Process pressure pair
            data, chart_images = process_pair(left_img_orig, right_img_orig, pixel_to_cm_ratio)

            response_data = {
                "left_pressure_data": data['left'],
                "right_pressure_data": data['right'],
                "asymmetry_index": data['asymmetry'],
                "charts": {
                    "left_pressure": chart_images.get('left_pressure_chart'),
                    "right_pressure": chart_images.get('right_pressure_chart')
                }
            }
            return jsonify(response_data)

        elif foot_type in ['left', 'right']:
            # Measurement analysis for a single foot
            if 'file' not in request.files:
                return jsonify({"error": "No image uploaded for single foot analysis."}), 400
            file = request.files['file']
            if file.filename == '':
                return jsonify({"error": "No image selected."}), 400

            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            is_left_foot_param = (foot_type == 'left')
            result = analyze_foot_image(filepath, is_left_foot=is_left_foot_param)

            os.remove(filepath) # Clean up uploaded file

            if "error" in result:
                return jsonify(result), 500
            else:
                return jsonify(result)

        else:
            return jsonify({"error": "Invalid foot_type specified. Use 'left', 'right', or 'pair'."}), 400

    except Exception as e:
        import traceback
        traceback.print_exc() # Print full traceback to console for debugging
        return jsonify({"error": f"An unexpected error occurred: {str(e)}"}), 500
    finally:
        # Ensure cleanup for temporary files if they still exist due to an error
        # This block will execute regardless of try/except outcome
        if 'left_filepath' in locals() and os.path.exists(left_filepath):
            try: os.remove(left_filepath)
            except Exception as e_rem: print(f"Error removing file {left_filepath}: {e_rem}")
        if 'right_filepath' in locals() and os.path.exists(right_filepath):
            try: os.remove(right_filepath)
            except Exception as e_rem: print(f"Error removing file {right_filepath}: {e_rem}")
        if 'filepath' in locals() and os.path.exists(filepath): # For single image analysis
            try: os.remove(filepath)
            except Exception as e_rem: print(f"Error removing file {filepath}: {e_rem}")


# Main entry point for Flask application
if __name__ == '__main__':
    # When running this file, Flask development server starts
    app.run(debug=True, host='0.0.0.0', port=5000)