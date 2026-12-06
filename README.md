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
