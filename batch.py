import os
import cv2
from tkinter import Tk, filedialog
import numpy as np

# Import core analysis functions
from analysis_core import analyze_foot_image, process_pair, rotate_image_interactive

# --- Batch Mode Configuration ---
# No RUN_MODE variable needed here, as this script is *always* for batch.

def run_batch_pressure_analysis():
    root = Tk()
    root.withdraw() # Hide the main Tkinter window

    file_path = filedialog.askopenfilename(
        title="Select Combined Left and Right Foot Image for Pressure Analysis",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
    )

    if not file_path:
        print("No file selected. Exiting batch pressure analysis.")
        return

    print(f"Processing combined image for pressure analysis: {file_path}")

    full_img_original = cv2.imread(file_path)
    if full_img_original is None:
        print("❌ Unable to load image.")
        return

    h, w = full_img_original.shape[:2]
    left_img_original = full_img_original[:, :w // 2]
    right_img_original = full_img_original[:, w // 2:]

    # Perform interactive rotation
    rotated_left_img, final_left_angle = rotate_image_interactive(
        left_img_original.copy(), "Rotate Left Foot (Drag, Enter/Space to Accept, Esc to Skip)"
    )
    rotated_right_img, final_right_angle = rotate_image_interactive(
        right_img_original.copy(), "Rotate Right Foot (Drag, Enter/Space to Accept, Esc to Skip)"
    )

    if rotated_left_img is None or rotated_right_img is None:
        print("Rotation cancelled or failed for one or both images. Exiting.")
        return

    # Get foot dimensions for calibration
    try:
        foot_length_cm = float(input("Enter actual foot length in cm (e.g., 25.5): "))
        foot_width_cm = float(input("Enter actual foot width in cm (e.g., 10.0): "))
    except ValueError:
        print("Invalid input for foot dimensions. Using default 25.0, 10.0 cm.")
        foot_length_cm = 25.0
        foot_width_cm = 10.0

    # Calculate pixel_to_cm_ratio (simplified)
    # This part might need adjustment if your calibration is more complex.
    # For pressure maps, you typically need to calibrate based on the overall area or a known object size.
    # Let's use the average aspect ratio of the original image relative to input dimensions.
    avg_pixel_per_cm_x = w / foot_width_cm
    avg_pixel_per_cm_y = h / foot_length_cm
    pixel_to_cm_ratio = (avg_pixel_per_cm_x + avg_pixel_per_cm_y) / 2 # A simple average, adjust as needed

    print(f"Calculated pixel_to_cm_ratio: {pixel_to_cm_ratio:.2f} pixels/cm")


    try:
        data, chart_images = process_pair(rotated_left_img, rotated_right_img, pixel_to_cm_ratio)

        print(f"\n--- Pressure Analysis Results for {os.path.basename(file_path)} ---")
        print(f"  Left Max Pressure: {data['left']['max']:.2f} kPa")
        print(f"  Right Max Pressure: {data['right']['max']:.2f} kPa")
        print(f"  Asymmetry Index: {data['asymmetry']:.2f}%")

        # Save chart images
        outputs_dir = 'outputs'
        os.makedirs(outputs_dir, exist_ok=True)
        if chart_images.get('left_pressure_chart'):
            with open(os.path.join(outputs_dir, f"{os.path.splitext(os.path.basename(file_path))[0]}_left_pressure.png"), "wb") as f:
                f.write(base64.b64decode(chart_images['left_pressure_chart']))
        if chart_images.get('right_pressure_chart'):
            with open(os.path.join(outputs_dir, f"{os.path.splitext(os.path.basename(file_path))[0]}_right_pressure.png"), "wb") as f:
                f.write(base64.b64decode(chart_images['right_pressure_chart']))
        print(f"Pressure charts saved to '{outputs_dir}'")

    except Exception as e:
        print(f"❌ Error during pressure analysis: {e}")
        import traceback
        traceback.print_exc()

def run_batch_measurement_analysis(foot_type_param):
    root = Tk()
    root.withdraw() # Hide the main Tkinter window

    title_str = f"Select {foot_type_param.upper()} Foot Image for Measurement Analysis"
    file_path = filedialog.askopenfilename(title=title_str, filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])

    if not file_path:
        print(f"No file selected for {foot_type_param} foot measurement analysis. Exiting.")
        return

    print(f"Processing {foot_type_param} foot image for measurements: {file_path}")

    try:
        is_left = (foot_type_param == 'left')
        result = analyze_foot_image(file_path, is_left_foot=is_left)

        if "error" in result:
            print(f"❌ Error: {result['error']}")
        else:
            print(f"\n--- {foot_type_param.capitalize()} Foot Measurements ---")
            for key, value in result.items():
                if key != 'visual_image': # Don't print base64 string
                    print(f"  {key}: {value}")

            # Save the visualized image
            if 'visual_image' in result and result['visual_image']:
                output_dir = 'outputs'
                os.makedirs(output_dir, exist_ok=True)
                output_img_path = os.path.join(output_dir, f"{os.path.splitext(os.path.basename(file_path))[0]}_{foot_type_param}_measurements.png")
                img_bytes = base64.b64decode(result['visual_image'])
                with open(output_img_path, "wb") as f:
                    f.write(img_bytes)
                print(f"Measurement visualization saved to '{output_img_path}'")

    except Exception as e:
        print(f"❌ An unexpected error occurred during measurement analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("Choose a batch mode:")
    print("1. Run Combined Pressure Analysis (with interactive rotation)")
    print("2. Run Left Foot Measurement Analysis")
    print("3. Run Right Foot Measurement Analysis")
    choice = input("Enter your choice (1, 2, or 3): ")

    if choice == '1':
        run_batch_pressure_analysis()
    elif choice == '2':
        run_batch_measurement_analysis('left')
    elif choice == '3':
        run_batch_measurement_analysis('right')
    else:
        print("Invalid choice. Exiting.")