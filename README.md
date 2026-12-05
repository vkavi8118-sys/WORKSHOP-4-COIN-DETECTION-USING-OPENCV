# WORKSHOP-4-COIN-DETECTION-USING-OPENCV
## Name : KAVINAYA V
## Reg.No: 212225230133



## Aim:
To develop an AI-based image processing system that can automatically detect and count coins in an image using Python and OpenCV, while visualizing all the intermediate processing steps such as grayscale conversion, blurring, edge detection, and contour detection.

## OBJECTIVE:
- To apply fundamental computer vision techniques to identify circular objects (coins).

- To understand the use of image preprocessing and feature extraction using OpenCV.

- To display all intermediate outputs to explain how detection is achieved.

- To count and label the number of coins accurately.

## ALGORITHM:
Start

- Input the image (coins image file).

- Convert the image to grayscale to simplify analysis.

- Apply Gaussian Blur to reduce image noise and smooth edges.

- Apply Canny Edge Detection to find edges of coins.

- Find Contours in the edge-detected image.

- Filter Contours based on area (to remove small noise).

- Draw circles around detected coins and assign serial numbers.

- Count the total number of coins detected.

End

### Program:
```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

image_path = "coin.jpeg"

# Load image
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Image not found at {image_path}")

# Convert image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply Gaussian Blur
blurred = cv2.GaussianBlur(gray, (11, 11), 0)

# Edge Detection using Canny
edges = cv2.Canny(blurred, 30, 150)

# Find contours
contours, _ = cv2.findContours(
    edges.copy(),
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Copy image for output
output = image.copy()

coin_count = 0

for contour in contours:

    # Filter out small contours (noise)
    area = cv2.contourArea(contour)

    if area < 300:
        continue

    # Draw contour
    ((x, y), radius) = cv2.minEnclosingCircle(contour)

    if radius > 15:
        coin_count += 1

        cv2.circle(
            output,
            (int(x), int(y)),
            int(radius),
            (0, 255, 0),
            2
        )

        cv2.putText(
            output,
            f"{coin_count}",
            (int(x - 10), int(y + 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

print(f"Total coins detected: {coin_count}")

# Display original and detected images
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title(f"Detected Coins: {coin_count}")
plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.show()

# Display all processing stages
fig, axs = plt.subplots(1, 5, figsize=(20, 6))

axs[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
axs[0].set_title("Original Image")
axs[0].axis("off")

axs[1].imshow(gray, cmap='gray')
axs[1].set_title("Grayscale Image")
axs[1].axis("off")

axs[2].imshow(blurred, cmap='gray')
axs[2].set_title("Blurred Image")
axs[2].axis("off")

axs[3].imshow(edges, cmap='gray')
axs[3].set_title("Edge Detection (Canny)")
axs[3].axis("off")

axs[4].imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
axs[4].set_title(f"Detected Coins: {coin_count}")
axs[4].axis("off")

plt.tight_layout()
plt.show()

```

# Output

<img width="1418" height="531" alt="Screenshot 2026-12-05 135926" src="https://github.com/user-attachments/assets/21e3bff3-b327-4c85-9099-d192dc5bab35" />
<img width="1635" height="266" alt="Screenshot 2026-12-05 135946" src="https://github.com/user-attachments/assets/07de8fcb-8eb4-4244-a055-dd9ad17a9d9e" />



## Result:
The system successfully detected and counted all coins in the given image.
