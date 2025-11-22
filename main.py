from utils.image_preprocess import preprocess_image
from utils.ocr_reader import extract_text_from_image

# Step 1: Preprocess the image
processed = preprocess_image("images/testing_image1.png")

# Step 2: Extract text
text = extract_text_from_image(processed)

print("OCR Output:\n", text)
