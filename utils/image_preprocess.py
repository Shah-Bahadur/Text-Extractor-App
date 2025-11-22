import os
import cv2 
import numpy as np


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Preprocess an image to improve OCR accuracy.

    Steps:
        1. Convert to grayscale
        2. Apply denoising
        3. Apply adaptive thresholding

    Args:
        image_path (str): Path to the input image.

    Returns:
        np.ndarray: Preprocessed image ready for OCR.

    Raises:
        FileNotFoundError: If the image_path does not exist or is invalid.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found:{image_path}")
    
    # Read the image 
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Convert the grayscale
    gray_form_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  
    
    # Apply bilateral filter to denoise the image
    denoised_form_image = cv2.bilateralFilter(gray_form_image, d=9, sigmaColor=75, sigmaSpace=75)
    
    # Apply adaptive threshholding for better text extraction 
    thresh = cv2.adaptiveThreshold(
        denoised_form_image,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=11,
        C=2
    )
    
    return thresh

    