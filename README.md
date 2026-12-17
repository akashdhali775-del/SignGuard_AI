# SignGuard AI

SignGuard AI is a local web application for image-based digit recognition, character recognition, signature verification, and handwritten-word OCR. The frontend is plain HTML, CSS, and JavaScript; the API is built with FastAPI and uses the model artifacts in `backend/artifacts/`.

## Features

- **Digit recognition** using the existing MNIST model.
- **Character recognition** using the existing EMNIST Letters model.
- **Signature verification** using the existing CEDAR signature model.
- **Handwriting OCR** using the reconstructed IAM CRNN checkpoint.
- Drag-and-drop image uploads, previews, predictions, and browser-local request history.

The application uses existing checkpoints. It does not train models when the backend starts.

## Technology

- Python 3.12 and FastAPI
- TensorFlow and Keras
- OpenCV and Pillow
- HTML, CSS, and vanilla JavaScript

The frontend does not require Node.js, npm, or a build step.

## Repository layout

```text
SignGuard_AI/
|-- backend/
|   |-- artifacts/        # Existing model checkpoints and metadata
|   `-- src/              # FastAPI application, routes, and services
|-- frontend/
|   |-- css/
|   |-- js/
|   `-- *.html            # Dashboard and recognition pages
|-- ml/                   # Model and ML-related source
|-- scripts/              # Existing diagnostics and utilities
|-- reports/              # Project reports
|-- requirements.txt
`-- README.md
```

## Requirements

- Windows, macOS, or Linux
- Python 3.12 recommended
- Git

The model files required for inference are stored in `backend/artifacts/`. Keep these files in place when cloning or uploading the repository.

## Setup on Windows PowerShell

Clone the repository and create a virtual environment from the project root:

```powershell
git clone https://github.com/akashdhali775-del/SignGuard_AI.git
cd SignGuard_AI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks environment activation, run the interpreter directly with `.\.venv\Scripts\python.exe` in the commands below.

## Run the application

Open two terminals in VS Code, with the project root as the working directory.

### Terminal 1: FastAPI backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

The backend health endpoint is [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health). Interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### Terminal 2: static frontend

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

Open [http://127.0.0.1:5500/](http://127.0.0.1:5500/) in a browser. The frontend calls the API at `http://127.0.0.1:8000`; the backend allows the local frontend origins on port 5500.

If either port is already in use, stop the previous server instance before starting another.

## Recognition API

Each endpoint accepts an image upload using the multipart form field `file`. The frontend accepts PNG and JPEG images up to 5 MB.

| Module | Method and endpoint | Response fields |
|---|---|---|
| Digits | `POST /api/recognition/digits` | `result.predicted_digit`, `result.confidence_score` |
| Characters | `POST /api/recognition/characters` | `result.predicted_character`, `result.confidence_score` |
| Signatures | `POST /api/recognition/signatures` | `result.prediction`, `result.confidence_score`, `result.raw_probability` |
| Handwriting | `POST /api/recognition/handwriting` | `result.transcription`, `result.character_count`, `result.preprocessing_status`, `result.accuracy_status` |

## IAM handwriting OCR limitation

The IAM endpoint uses the existing reconstructed checkpoint and vocabulary. Its current grayscale, direct-resize preprocessing is experimental because the original training preprocessing was not recovered. Recognition accuracy has not been production-validated; endpoint availability or a successful response should not be treated as an accuracy claim.

## GitHub upload notes

The current model artifacts are part of `backend/artifacts/` and are each below GitHub's 100 MB single-file limit. The local virtual environment, datasets, logs, and secrets are excluded by `.gitignore`. Do not commit API keys, `.env` files, or private datasets.
