# Crop Doctor

A final-year computer vision prototype for **sugarcane and grape leaf images**. The Flask app lets you choose a crop, validate and preview an image, and optionally pass it to a local Keras classifier.

![Crop Doctor running in preview mode with a synthetic grape leaf illustration](docs/preview-demo.png)

Actual browser capture using a [synthetic illustration](docs/synthetic-leaf.png). Preview mode does not run a model or report a diagnosis.

## Run the preview

The lightweight preview was tested on macOS with Python 3.13. It does not require TensorFlow or a model download.

```bash
git clone https://github.com/CoderFatherBB/Crop-Doctor-Final-Year-Project-.git
cd Crop-Doctor-Final-Year-Project-
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000**, choose **Grapes**, upload `docs/synthetic-leaf.png`, and select **Preview image**. If port 5000 is in use, start with `PORT=5183 python app.py` instead and open **http://127.0.0.1:5183**.

Run the tests with `python -m unittest -v`. They exercise image validation and preview, admin access, dataset collection, and the inference route with a mocked classifier.

## Optional local inference

The inference path expects trusted `models/sugarcane.keras` and `models/grapes_model.keras` artifacts. With a TensorFlow-supported Python environment and the model files present:

```bash
python -m pip install -r requirements-inference.txt
CROP_DOCTOR_ENABLE_INFERENCE=1 python app.py
```

Inference is opt-in and loads only the chosen model. It resizes the validated RGB image to the model’s declared input size, normalizes pixels, and maps class scores to crop-specific labels. Scores below 50% are shown as uncertain. The current smoke-test run did not validate the legacy weights, model outputs, label order, diagnostic accuracy, or that threshold. Do not use predictions to make treatment decisions.

## Scope and limits

- **Preview:** The app re-encodes uploaded JPEG, PNG, or WebP images for display and does not retain an application-level copy.
- **Dataset collection:** Optionally set `CROP_DOCTOR_ADMIN_PASSWORD` to a strong local password before launch and open `/admin_dashboard`. The form saves validated and re-encoded batches to the ignored `instance/datasets/` directory. It does not train models. Use only photos you have permission to store.
- **AgriBot:** The repository includes a tokenizer and configuration, but no model weights. The chatbot is not runnable from the public checkout.
- **Deployment:** This is a localhost research prototype, not a hosted upload service or a substitute for an agronomist’s assessment.

## Team

[Bhavin Baldota](https://www.linkedin.com/in/bhavin-baldota-103553234/), Bramha Nimbalkar, Nishant Musmade, and Vidita Dhavane.

[MIT License](LICENSE)
