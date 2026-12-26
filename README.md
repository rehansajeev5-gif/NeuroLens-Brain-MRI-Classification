# NeuroLens

**Live Website:** [https://neurolens-mri-4y6h.onrender.com/](https://neurolens-mri-4y6h.onrender.com/)

Educational MRI classification with ResNet18, class probabilities, Grad-CAM and printable reports. Use de-identified images only.

## Local setup

Run from the repository root with Python 3.12.

    python -m pip install -r requirements.txt
    python app.py

In a second terminal run `python -m http.server 8000 --directory frontend` and visit http://localhost:8000.

## Render

- Free Python web service on the neurolens-split branch. Build with `pip install -r requirements.txt` and start with `gunicorn app:app --workers 1 --timeout 180`. Health endpoint is `/health`.
- Static site on the same branch. Leave the build command empty and publish `frontend`.
- If domains change, update the API URL in frontend/app.js and set FRONTEND_ORIGINS on the API to the exact site origin. Separate multiple origins with commas.

POST multipart files under the field `images` to `/predict`. The API accepts up to 10 JPEG, PNG or WebP images per request, 12 MB total and 16 megapixels per image. The ONNX export exposes the final feature map and classifier weights for Grad-CAM. The original training files and checkpoint are in the Git history.
