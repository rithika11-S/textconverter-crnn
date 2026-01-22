import cv2
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset

# Load dataset
dataset = load_dataset("Teklia/IAM-line")

def preprocess_image(img):
    # Convert PIL image to numpy
    img = np.array(img)

    # Ensure grayscale
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Resize (width, height)
    img = cv2.resize(img, (128, 32))

    # Normalize pixel values
    img = img / 255.0
    img = np.expand_dims(img, axis=-1)
    return img

# Test on one sample
sample = dataset["train"][0]
processed_img = preprocess_image(sample["image"])

# Show image
plt.imshow(processed_img, cmap="gray")
plt.title("Preprocessed Image")
plt.axis("off")
plt.show()

print("Processed image shape:", processed_img.shape)
