# ANGEL — Image Processing & Face Similarity App

ANGEL is a Streamlit web application developed as a team assignment for the Linear Algebra course. The application demonstrates several image-processing techniques, including grayscale conversion, PCA-based image compression, and face-similarity comparison.

> This repository is a fork of the original project: [FACE-SIMILARITY-PCA](https://github.com/lunabruhbgt/FACE-SIMILARITY-PCA). The team adapted the application collaboratively in Visual Studio Code. This fork was used to connect the project to Streamlit for deployment.

## Features

### 1. Grayscale Conversion
- Upload an image in JPG, JPEG, PNG, or WEBP format.
- Convert the uploaded image to grayscale.
- Preview and download the processed image as PNG.

### 2. Image Compression with PCA
- Compress an RGB image using Principal Component Analysis (PCA), applied separately to each color channel.
- Choose the number of PCA components or set a target variance percentage.
- Compare the original image with the reconstructed result.
- Review image-quality and compression metrics, including SSIM, PSNR, estimated storage reduction, and compression ratio.
- View the cumulative explained-variance curve.

### 3. Face-Similarity Comparison
- Upload two face images for comparison.
- Detect and preprocess faces using OpenCV, including grayscale conversion, CLAHE, and resizing.
- Use the Labeled Faces in the Wild (LFW) dataset as the default training data, or upload a ZIP file containing face images.
- Project image features with PCA and calculate a similarity score using cosine similarity and a normalized Euclidean-distance score.
- Adjust the retained-variance percentage and similarity threshold.

**Note:** The face-similarity score is an experimental output of this academic project. It should not be treated as identity verification or as a reliable determination that two images show the same person.

## Tech Stack

- Python
- Streamlit
- NumPy
- Pillow
- OpenCV
- scikit-learn
- scikit-image
- Matplotlib

## Run Locally

1. Clone this repository:

   ```bash
   git clone https://github.com/oceanadya/FACE-SIMILARITY-PCA.git
   ```

2. Move into the project directory:

   ```bash
   cd FACE-SIMILARITY-PCA
   ```

3. (Recommended) Create and activate a virtual environment.

   **Windows:**

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

   **macOS / Linux:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the Streamlit application:

   ```bash
   streamlit run app.py
   ```

## Project Structure

```text
FACE-SIMILARITY-PCA/
├── .devcontainer/
├── app.py
├── logo-kelompok.PNG
├── requirements.txt
└── README.md
```

## Academic Context & Attribution

- **Course:** Linear Algebra
- **Project type:** Team assignment
- **Application name:** ANGEL
- **Original repository:** [lunabruhbgt/FACE-SIMILARITY-PCA](https://github.com/lunabruhbgt/FACE-SIMILARITY-PCA)
- **Deployment repository:** [oceanadya/FACE-SIMILARITY-PCA](https://github.com/oceanadya/FACE-SIMILARITY-PCA)

The application code was adapted collaboratively by the project team. This repository is maintained as a fork and was connected to Streamlit for hosting.
[🚀 Live Demo — Coba ANGEL](https://face-similarity-pca-2zsyeiuxlkwnn9qzaarawg.streamlit.app/)











