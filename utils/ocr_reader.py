import pytesseract
from PIL import Image


def extract_text_from_image(processed_img):
    """
    Extract text from a preprocessed image using Tesseract OCR.
    Args:
        processed_img (np.ndarray): Preprocessed image (OpenCV format).
    Returns:
        str: Extracted text.
    """

    # Step 1: Convert OpenCV image (NumPy array) -> PIL Image
    pil_image = Image.fromarray(processed_img)

    #Step 2: Run OCR using pytesseract
    extracted_text = pytesseract.image_to_string(pil_image)

    #Step 3: Clean output (remove trailing newlines/spaces)
    return extracted_text.strip()
