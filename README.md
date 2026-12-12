# 📄 Smart Form Digitizer using OCR & CNN

An end-to-end **Machine Learning** and **Computer Vision** pipeline that automatically extracts printed text and handwritten digits from scanned forms. This project eliminates manual data entry by combining traditional image processing, **Optical Character Recognition (OCR)**, and a custom **Convolutional Neural Network (CNN)**.

---

## 🚀 Problem Statement

Offices, educational institutions, and hospitals still rely heavily on paper forms, registers, and answer sheets. Manually typing this data into spreadsheets is slow, tiring, and leads to human errors.

**Smart Form Digitizer** automates this entire process in 4 simple steps:
1. **Detects and crops** specific fields from a scanned form.
2. **Reads printed text** (such as Names and Dates).
3. **Recognizes handwritten digits** (such as Roll Numbers and Marks).
4. **Exports** the clean, verified data directly into a **CSV/Excel** file.

---

## ✨ Key Features

* **🔍 Automated Field Detection:** Automatically locates rectangular boxes and table lines using OpenCV contours.
* **🖼️ Image Preprocessing:** Cleans up messy scans using deskewing (straightening tilted images), binarization, and noise removal.
* **🧠 Dual Recognition Engine:**
  * **Printed & Handwritten Text:** Uses **EasyOCR** to accurately read names and dates.
  * **Handwritten Digits:** Uses a custom **PyTorch CNN** trained on the **EMNIST Digits** dataset for high-precision number recognition.
* **✅ Smart Data Validation:** Applies rule-based checks to catch mistakes (e.g., making sure Roll Numbers only contain digits and Marks are between `0` and `100`).
* **🖥️ Human-in-the-Loop UI:** Includes an interactive **Streamlit** dashboard that highlights low-confidence predictions so a user can quickly review and fix them.
* **📥 One-Click Export:** Download the final, verified dataset as a ready-to-use **CSV** file.

---

## 🛠️ Tech Stack

| Category | Technologies Used |
| :--- | :--- |
| **Programming Language** | Python |
| **Computer Vision** | OpenCV, NumPy |
| **Deep Learning** | PyTorch, Torchvision |
| **OCR Engine** | EasyOCR, Tesseract *(fallback)* |
| **Frontend / UI** | Streamlit |
| **Data Handling** | Pandas |

---
## 📂 Project Structure

```text
form-digitizer/
│
├── app.py                 # Streamlit web application (Frontend)
├── pipeline.py            # Main orchestration pipeline
├── preprocess.py          # Image deskewing, binarization, and line removal
├── field_extractor.py     # Auto-detects bounding boxes for fields
├── ocr_engine.py          # EasyOCR wrapper for text recognition
├── cnn_digit.py           # PyTorch CNN model architecture
├── train_digit.py         # Script to train the CNN on EMNIST dataset
├── config.py              # Confidence thresholds and validation rules
├── requirements.txt       # Python dependencies
└── data/                  # Folder for sample form images

```

⚙️ Installation & Setup
Follow these steps to run the project on your local machine:

1. Clone the repository
```bash
git clone [https://github.com/harishnirmalkar2128-hub/form-digitizer.git](https://github.com/harishnirmalkar2128-hub/form-digitizer.git)
cd form-digitizer

```
2. Create and activate a virtual environment:
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Mac/Linux
python3 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```
(Note: If you are using EasyOCR and face DLL errors on Windows, ensure Microsoft Visual C++ Redistributable is installed).

4. Train the CNN Model (First time only):
The project requires a trained model file (models/digit_cnn.pth). Run the training script to download the EMNIST dataset and train the model:
```bash
python train_digit.py
```
Wait for the training to finish (approx. 10-15 mins on CPU). It will achieve ~98% accuracy on the test set.

5. Run the Streamlit App:
```bash
streamlit run app.py
```
## 🖥️ Application Preview

### 1. Main Dashboard
![Main Dashboard](screenshots/home.png)

### 2. Extracted Results & Verification
![Extracted Results](screenshots/results.png)

---

## 🔄 How It Works

The project processes a scanned form from start to finish in 7 simple steps:

1. **Upload Form:** The user uploads a scanned form image through the **Streamlit** web app.
2. **Image Cleaning:** The image is automatically cleaned—tilted scans are straightened (deskewed), converted to black-and-white (binarized), and table lines are removed.
3. **Field Detection:** **OpenCV** detects the bounding boxes around each form field.
4. **Text Extraction:** **EasyOCR** reads and extracts printed/handwritten text from the **Name** and **Date** fields.
5. **Digit Recognition:** The custom **PyTorch CNN** model recognizes handwritten digits in the **Roll Number** and **Marks** fields.
6. **Smart Validation:** The extracted results are checked against validation rules, and any fields with low confidence are highlighted in **red** for manual review.
7. **CSV Export:** Once verified, the final clean data can be downloaded directly as a **CSV** file.

---

🚀 Future Enhancements
* **Support for multi-page PDF forms**
* **Integration with Google Sheets API for direct cloud syncing**
* **Expanding the CNN to recognize handwritten alphabets (EMNIST Letters) for fully handwritten forms**

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!  
Feel free to check the [issues page](https://github.com/harishnirmalkar2128-hub/form-digitizer/issues) if you want to report a bug or suggest a new feature.

---

## 📝 License

This project is created for academic purposes (**MCA Final Year Project**). It is open-source and free to use for learning and research.

---

## 👨‍💻 Author

* **Name:** Harish Nirmalkar
* **Course:** Master of Computer Applications (MCA)
* **GitHub:** [@harishnirmalkar2128-hub](https://github.com/harishnirmalkar2128-hub)
* **LinkedIn:** [Harish Nirmalkar](https://www.linkedin.com/in/harish-nirmalkar2128/)
