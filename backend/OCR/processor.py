import easyocr
import cv2
import numpy as np
import re

# INIT OCR READER
reader = easyocr.Reader(['en'])

# IMAGE PREPROCESSING
def preprocess_image(img):
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Denoise
    gray = cv2.fastNlMeansDenoising(gray, h=30)

    # Increase contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 2
    )

    # Sharpen text
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    sharp = cv2.filter2D(thresh, -1, kernel)

    return sharp

# FIELD EXTRACTION
def extract_name(text):
    """
    Extract FIRST name 
    """
    match = re.search(
        r"(Full\s*Name|Name|Given Name)[:\s]+([A-Za-z]+)",
        text, re.IGNORECASE)
    return match.group(2).strip() if match else None


def extract_lastname(text):
    """
    Extract LAST name (surname).
    """
    match = re.search(
        r"(Surname|Last Name|Family Name)[:\s]+([A-Za-z]+)",
        text, re.IGNORECASE)
    return match.group(2).strip() if match else None


def extract_birthdate(text):
    """
    Extract DOB in YYYY-MM-DD or DD/MM/YYYY formats.
    """
    match = re.search(
        r"(Birth|DOB|Date of Birth)[:\s]+(\d{4}-\d{2}-\d{2})",
        text, re.IGNORECASE)
    return match.group(2) if match else None


def extract_issue_date(text):
    match = re.search(
        r"(Date of Issue|Issue Date|Issued On)[:\s]+(\d{4}-\d{2}-\d{2})",
        text, re.IGNORECASE)
    return match.group(2) if match else None


def extract_expiry_date(text):
    match = re.search(
        r"(Date of Expiry|Expiry Date|Valid Until)[:\s]+(\d{4}-\d{2}-\d{2})",
        text, re.IGNORECASE)
    return match.group(2) if match else None


def extract_id_number(text):
    """
    Find 6–14 digit ID numbers.
    """
    match = re.search(r"\b\d{6,14}\b", text)
    return match.group(0) if match else None


def extract_country(text):
    countries = [
        "United Kingdom", "Iraq", "Turkey", "Türkiye",
        "United States", "USA", "Canada", "UAE",
        "Qatar", "Saudi Arabia", "Oman", "Kuwait",
        "Jordan", "Syria", "Lebanon", "Egypt",
        "Germany", "France", "Netherlands",
        "India", "Pakistan","YEMEN"
    ]
    for c in countries:
        if re.search(c, text, re.IGNORECASE):
            return c
    return None

# PARSE ALL FIELDS FROM OCR TEXT
def parse_id_fields(text):
    return {
        "name": extract_name(text),
        "lastname": extract_lastname(text),
        "idNo": extract_id_number(text),
        "birthdate": extract_birthdate(text),
        "issued_date": extract_issue_date(text),
        "expiry_date": extract_expiry_date(text),
        "country": extract_country(text),
    }

# MAIN OCR FUNCTION
async def extract_fields(front_file, back_file):

    # READ FILES FIRST
    front_bytes = np.frombuffer(await front_file.read(), np.uint8)
    back_bytes = np.frombuffer(await back_file.read(), np.uint8)

    front = cv2.imdecode(front_bytes, cv2.IMREAD_COLOR)
    back = cv2.imdecode(back_bytes, cv2.IMREAD_COLOR)

    # PREPROCESS IMAGES
    front_processed = preprocess_image(front)
    back_processed = preprocess_image(back)

    # OCR
    front_text = reader.readtext(front_processed, detail=0, paragraph=True)
    back_text = reader.readtext(back_processed, detail=0, paragraph=True)

    # Merge OCR text
    full_text = " ".join(front_text + back_text)

    print("\n OCR OUTPUT:\n", full_text)

    # PARSE FIELDS
    return parse_id_fields(full_text)
