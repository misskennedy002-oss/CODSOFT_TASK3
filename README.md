# Flickr30k Image Captioning AI

A local web application that analyses an uploaded image and returns two results:

1. **ResNet101 ImageNet classification** — the top-1 ImageNet class label and its classification confidence.
2. **Generated image caption** — a sentence produced by the Flickr30k-trained ResNet101 + Additive Attention + LSTM captioning model.

The application provides a browser-based interface backed by FastAPI. It runs locally on your computer; a separately hosted service or GitHub Pages is not required for local predictions.

## Model download and placement

The trained model weights must be downloaded separately before starting the application.

1. Open the project's [v1.0.0 GitHub Release](https://github.com/misskennedy002-oss/CODSOFT_TASK3/releases/tag/v1.0.0).
2. In the release assets, download **`resnet101_attention_lstm_flickr30k.zip`**. GitHub also displays automatically generated source-code archives; those are not the trained model.
3. Extract the downloaded ZIP file.
4. Copy the extracted file **`resnet101_attention_lstm_flickr30k.pth`** into the repository's `models` folder.

The expected model path is:

```text
models/resnet101_attention_lstm_flickr30k.pth
```

Do not place the ZIP file itself in `models`; the application expects the extracted `.pth` checkpoint. The separate `vocabulary.json` file is included in the repository and must remain at the repository root.

The Flickr30k dataset is not required to run inference and is not included in the repository or model release.

## Requirements

- Windows 10/11 or another operating system supported by Python and PyTorch.
- Python 3.12 is recommended.
- CPU inference is supported. CUDA is selected automatically when available.
- An internet connection is needed on the first run if the pretrained ResNet101 ImageNet weights are not already cached by Torchvision.

## Installation on Windows

Open PowerShell in the cloned repository folder (the folder containing `backend`, `frontend`, `models`, and `requirements.txt`).

### 1. Create and activate a virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install PyTorch

For a Windows computer without an NVIDIA GPU, install the CPU builds of PyTorch and Torchvision:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

If compatible PyTorch and Torchvision versions are already installed in the active virtual environment, do not reinstall them.

### 3. Install the application dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Confirm the required model files are present

Check that both files exist:

```text
models/resnet101_attention_lstm_flickr30k.pth
vocabulary.json
```

### 5. Start the application

Run this command from the repository root:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

When the server has started, open the application in a browser:

**http://127.0.0.1:8000**

The interactive FastAPI API documentation is available at:

**http://127.0.0.1:8000/docs**

Keep the terminal window open while using the application. Stop the server with `Ctrl+C`.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Reports whether the model service has loaded and which device is being used. |
| `POST` | `/api/predict` | Accepts an uploaded image and returns the ResNet101 top-1 classification and generated caption. |

The prediction endpoint expects the image in a multipart form field named `image`.

Supported formats: JPG/JPEG, PNG, and WEBP. Maximum upload size: 10 MB.

## Model and inference details

The captioning model was trained using the Flickr30k dataset and the following architecture:

- **Visual encoder:** ResNet101 with ImageNet `IMAGENET1K_V2` pretrained weights.
- **Encoder usage during training:** the ResNet101 feature extractor was frozen while spatial image features were extracted.
- **Spatial representation:** a `7 × 7` feature map, represented as 49 regions with 2048 features per region.
- **Attention:** additive spatial attention with a 512-dimensional attention representation.
- **Decoder:** LSTM with 256-dimensional word embeddings and a 512-dimensional hidden state.
- **Vocabulary:** 11,708 tokens, including the special tokens `<PAD>`, `<START>`, `<END>`, and `<UNK>`.
- **Maximum generation length:** 40 tokens.

The inference implementation follows the model definition and generation procedure in the training notebook. It uses the Torchvision weight preset's `weights.transforms()` preprocessing and strictly loads the decoder state dictionary.

The ImageNet classification result and the generated caption are different outputs. The classification confidence is the probability assigned to the top-1 ImageNet class; it is not a confidence score for the generated caption.

The checkpoint records a best epoch of 12, training loss of approximately 2.6817, and validation loss of approximately 3.1174. Validation loss is a training metric and should not be interpreted as caption accuracy.

## Behaviour and limitations

- The model service loads the checkpoint and ResNet101 when the FastAPI application starts; the models are not reloaded for every uploaded image.
- Uploaded image data is processed in memory. The application does not save uploaded images as part of the prediction endpoint.
- CPU inference can take longer than GPU inference.
- The captioning model learned from Flickr30k. It may perform better on scenes and activities similar to that dataset and may produce incomplete, repetitive, or inaccurate captions for unfamiliar scenes.
- The ImageNet classifier is limited to its predefined ImageNet categories. Its top-1 label may not describe every detail in an image.

## Dataset

The model was trained using Flickr30k. The dataset, source image archive, and extracted feature cache are not distributed in this repository. The GitHub release provides the trained model checkpoint inside the downloadable ZIP asset, not the Flickr30k photographs.
