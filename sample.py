from tkinter.filedialog import askopenfilename
import cv2
from PIL import Image
import matplotlib.image as mpimg

import matplotlib.pyplot as plt

#====================== READ A INPUT IMAGE =========================


filename1 = askopenfilename()
img = mpimg.imread(filename1)
plt.imshow(img)
plt.title('Original Image') 
plt.axis ('off')
plt.show()



import cv2
import numpy as np

# Load the image
image = img

# Define the regions of interest (ROIs) for skin tone and wound
skin_roi = image[100:200, 100:200]  # Example ROI for skin tone
wound_roi = image[300:400, 300:400]  # Example ROI for wound

# Convert ROIs to grayscale
skin_gray = cv2.cvtColor(skin_roi, cv2.COLOR_BGR2GRAY)
wound_gray = cv2.cvtColor(wound_roi, cv2.COLOR_BGR2GRAY)

# Calculate average intensity
skin_intensity = np.mean(skin_gray)
wound_intensity = np.mean(wound_gray)

print("Skin tone intensity:", skin_intensity)
print("Wound intensity:", wound_intensity)


if (skin_intensity - wound_intensity) < 10:
    print('Non Severity')
else:
    print('Identified Severity')
    