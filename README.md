📄 Smart Form Digitizer using OCR & CNN
An end-to-end Machine Learning and Computer Vision pipeline that automatically extracts printed text and handwritten digits from scanned forms. This project eliminates manual data entry by combining traditional image processing, Optical Character Recognition (OCR), and a custom Convolutional Neural Network (CNN).

🚀 Problem Statement
Offices, educational institutions, and hospitals still rely heavily on paper forms, registers, and answer sheets. Manually digitizing this data into spreadsheets is time-consuming, prone to human error, and inefficient.

This project solves this by building an automated form digitizer that:

1. Detects and crops specific fields from a form.

2. Reads printed text (Names, Dates).

3. Recognizes handwritten digits (Roll Numbers, Marks).

4. Exports the extracted data into a CSV/Excel format.

✨ Key Features
Automated Field Detection: Automatically detects rectangular fields and table lines using OpenCV contours.

Image Preprocessing: Includes deskewing (straightening tilted scans), binarization, and noise removal.

Dual Recognition Engine:

Text (Printed/Handwritten): Powered by EasyOCR for reading names and dates.

Digits (Handwritten): Custom PyTorch CNN trained on the EMNIST Digits dataset for highly accurate digit recognition.

Data Validation: Applies rule-based validation (e.g., Roll Number must be digits, Marks must be between 0-100).

Human-in-the-Loop UI: A modern Streamlit dashboard that flags low-confidence predictions for manual review and correction.

One-Click Export: Download the final verified data directly as a CSV file.

🛠️ Tech Stack

Programming Language: Python
Computer Vision & Preprocessing: OpenCV, NumPy
Deep Learning Framework: PyTorch, Torchvision
OCR Engine: EasyOCR (and Tesseract as fallback)
UI / Frontend: Streamlit
Data Handling: Pandas
