import cv2
import numpy as np
from tkinter import Tk, filedialog

# Step 1: Select image
Tk().withdraw()
file_path = filedialog.askopenfilename(title="Select Foot Image", filetypes=[("Image files", "*.png;*.jpg;*.jpeg")])
if not file_path:
    print("No file selected.")
    exit()

# Step 2: Read image
image = cv2.imread(file_path)
if image is None:
    print("❌ Failed to load image.")
    exit()

def resize_to_fit_screen(img, max_width=800, max_height=600):
    h, w = img.shape[:2]
    scale = min(max_width / w, max_height / h)
    return cv2.resize(img, (int(w * scale), int(h * scale)))


# Step 3: Convert to HSV and extract cyan mask
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
lower_cyan1 = np.array([70, 10, 20])
upper_cyan1 = np.array([90, 255, 255])
lower_cyan2 = np.array([90, 50, 50])
upper_cyan2 = np.array([110, 255, 255])

mask1 = cv2.inRange(hsv, lower_cyan1, upper_cyan1)
mask2 = cv2.inRange(hsv, lower_cyan2, upper_cyan2)
combined_mask = cv2.bitwise_or(mask1, mask2)

# Step 4: Morphological closing to connect broken cyan regions
kernel = np.ones((15, 15), np.uint8)
closed = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

# Step 5: Find contours
contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Step 6: Draw contour around the largest cyan region
if contours:
    largest = max(contours, key=cv2.contourArea)
    result = image.copy()
    cv2.drawContours(result, [largest], -1, (0, 255, 0), 3)

    # Show results
    cv2.imshow("Original Image", resize_to_fit_screen(image))
    cv2.imshow("Cyan Mask (Closed)", resize_to_fit_screen(closed))
    cv2.imshow("Foot Contour on Cyan", resize_to_fit_screen(result))

    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("⚠️ No cyan contour found.")
