# Flickr30k Image Captioning AI

A local web application that returns two predictions for one uploaded image:

1. **ResNet101 top-1 ImageNet classification** — label and confidence from the pretrained ImageNet classifier.
2. **Generated image caption** — a Flickr30k-trained ResNet101 spatial-feature + additive-attention + LSTM captioning model.

The application is written from scratch around the architecture and inference logic in the original training cells. It does not retrain the model.

## Project structure

```text
Flickr30k_Image_Captioning_GUI/
├── backend/
│   ├── __init__.py
│   ├── main.py
│   └── model_service.py
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── models/
│   └── resnet101_attention_lstm_flickr30k.pth
├── vocabulary.json
├── requirements.txt
└── README.md
```

## Requirements

- Windows 10/11 or another Python-supported operating system
- Python 3.12 recommended
- CPU is supported; CUDA is used automatically when available
- Internet is needed on the first run if the pretrained ResNet101 ImageNet weights are not already cached

## Setup on Windows PowerShell

Open PowerShell in this project folder.

### 1. Create and activate a virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install PyTorch

For a laptop without an NVIDIA GPU, install the CPU build:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

If PyTorch and Torchvision are already installed in the virtual environment, do not reinstall them.

### 3. Install the web application dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Start the application

Run this command from the project root (the folder containing `backend` and `frontend`):

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Wait for the terminal to report that the application is ready, then open:

**http://127.0.0.1:8000**

The FastAPI documentation is available at **http://127.0.0.1:8000/docs**.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Reports whether the model is loaded and which device is being used |
| POST | `/api/predict` | Accepts an image in the `image` multipart form field and returns both predictions |

Accepted image formats: JPG/JPEG, PNG and WEBP. Maximum upload size: 10 MB.

## How inference follows the training cells

- Uses `ResNet101_Weights.IMAGENET1K_V2`.
- Uses the weight preset's own `weights.transforms()` preprocessing, matching feature extraction in the notebook.
- Runs the same ResNet101 stages through `layer4` to obtain a `[B, 2048, 7, 7]` feature map.
- Converts that map to `[B, 49, 2048]` using `flatten(2).transpose(1, 2).contiguous()`.
- Recreates the notebook's `AdditiveAttention` and `AttentionCaptioner` modules, including their parameter names and dimensions.
- Uses the notebook's greedy `generate()` method with the checkpoint's special-token IDs and maximum caption length.
- Strictly loads the caption decoder checkpoint (`strict=True`). The separate vocabulary JSON is checked against the vocabulary embedded in the checkpoint.
- The ImageNet classification head (`avgpool` + `fc`) receives the same ResNet feature map. It shares the ResNet backbone rather than loading another ResNet101.

The ImageNet label is a classification result, not a second caption. Its confidence is the softmax probability for the top-1 ImageNet class.

## Notes

- The model and vocabulary are included in this project.
- The web server loads model weights once at startup; uploading another image does not reload the models.
- Uploaded images are processed in memory and are not saved by the application.
- On CPU, prediction can take longer than on a GPU.
