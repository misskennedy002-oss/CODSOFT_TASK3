# Flickr30k Image Captioning AI

A local web application that analyses an uploaded photograph in two ways:

1. **ResNet101 ImageNet top-1 classification** — predicts the most likely ImageNet class and its confidence.
2. **Flickr30k image caption generation** — uses a ResNet101 spatial feature map with additive attention and an LSTM decoder trained on Flickr30k.

The application does not retrain the model. The FastAPI backend serves the HTML/CSS/JavaScript frontend and the prediction API from one local address.

## 1. Download the trained model checkpoint

The trained checkpoint is **not stored in the Git repository** because it is approximately 169 MB. Download it from the project's GitHub Release:

**[Download the trained model — GitHub Release v1.0.0](https://github.com/misskennedy002-oss/CODSOFT_TASK3/releases/tag/v1.0.0)**

On the release page, download the asset named:

```text
resnet101_attention_lstm_flickr30k.zip
```

Extract the ZIP. It should contain:

```text
resnet101_attention_lstm_flickr30k.pth
```

Put that `.pth` file directly inside the `models` folder in the project root. The final path must be:

```text
Image_Captioning_AI/models/resnet101_attention_lstm_flickr30k.pth
```

Do not put the ZIP itself in `models`, and do not leave the `.pth` file inside an extra nested folder. `vocabulary.json` is already included in the repository; no separate vocabulary download is needed.

On Windows PowerShell, verify the checkpoint is in the right place:

```powershell
Test-Path .\models\resnet101_attention_lstm_flickr30k.pth
```

The expected result is `True`.

> Only load the checkpoint obtained from the project's official release. PyTorch checkpoint files can contain data that should not be loaded from untrusted sources.

## 2. Requirements

- Windows 10/11 or another Python-supported operating system
- Python 3.12 recommended
- CPU supported; CUDA is used automatically when available
- Internet access on the first run if Torchvision's pretrained ResNet101 ImageNet weights are not already cached

The first run may download the pretrained ResNet101 weights (`ResNet101_Weights.IMAGENET1K_V2`) using Torchvision. This is separate from the Flickr30k-trained `.pth` decoder checkpoint downloaded above.

## 3. Setup on Windows

Open PowerShell in the repository root (the folder containing `backend`, `frontend`, `models` and `requirements.txt`).

Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install CPU PyTorch and Torchvision on a laptop without an NVIDIA GPU:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

If PyTorch and Torchvision are already installed and working in this environment, do not reinstall them.

Install the application dependencies:

```powershell
python -m pip install -r requirements.txt
```

## 4. Run the application

From the repository root, run:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open:

**http://127.0.0.1:8000**

The frontend is served by FastAPI at `/`; its CSS and JavaScript are served under `/static`. The API documentation is at **http://127.0.0.1:8000/docs**.

Keep the terminal open while using the app. The first startup loads the caption checkpoint and ResNet101. The models are loaded once at startup, not once per image.

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Reports model readiness and selected device |
| `POST` | `/api/predict` | Accepts an image in multipart field `image` and returns both predictions |

Accepted formats: JPG/JPEG, PNG and WEBP. Maximum upload size: 10 MB. Images are processed in memory and are not saved by the backend.

## 5. Run tests

Install the development/test dependencies:

```powershell
python -m pip install -r requirements-dev.txt
```

Run the automated tests:

```powershell
python -m pytest -q
```

The API tests use a lightweight fake prediction service to test HTTP routes, upload validation, static frontend delivery and response shape without downloading the ImageNet model. The checkpoint tests load the actual `.pth` file, compare the vocabulary and strictly load the trained decoder. If the checkpoint has not been downloaded, checkpoint-dependent tests are skipped; download it using Section 1 to run those checks.

See [docs/TESTING.md](docs/TESTING.md) for the test plan and manual GUI checklist.

## 6. Add and evaluate sample photographs

Place photos that you are permitted to redistribute in `sample_photos/`. Prefer photographs showing people doing everyday outdoor activities (walking, cycling, running, playing sports, hiking, or interacting in public spaces), because these are closer to many Flickr30k scenes.

For each photo, record the creator, source page URL, licence name and licence URL in `sample_photos/ATTRIBUTION.csv`. A photo being visible on a website does **not** mean it is free to redistribute. Use only images whose licence permits redistribution in this repository, and follow any attribution requirements. Do not upload Flickr30k dataset images unless you have independently confirmed that redistribution is allowed.

Once sample photos have been added, run the batch evaluation script from the repository root:

```powershell
python scripts/evaluate_sample_photos.py
```

It runs both predictions on every supported image in `sample_photos/` and writes local reports to `sample_photos/results/`. These generated reports are ignored by Git. Review the captions manually before marking any image as a good example; a plausible ImageNet class does not automatically mean the generated sentence is accurate.

The `sample_photos/` folder currently contains its instructions and attribution manifest template. Add the actual licensed image files only after their source and reuse terms are verified.

## 7. How inference follows the training notebook

The inference service follows the supplied training cells:

- `ResNet101_Weights.IMAGENET1K_V2` and the preset's `weights.transforms()` preprocessing.
- ResNet101 convolutional stages through `layer4` produce a `[B, 2048, 7, 7]` feature map.
- The feature map is transformed to `[B, 49, 2048]` using `flatten(2).transpose(1, 2).contiguous()`.
- The `AdditiveAttention` and `AttentionCaptioner` classes preserve the training module names, dimensions and forward/generation logic.
- Greedy generation uses the special-token IDs and `max_length` stored in the checkpoint configuration.
- The decoder checkpoint is loaded with `strict=True`; `vocabulary.json` is checked against the vocabulary embedded in the checkpoint.
- The ResNet101 ImageNet classification head uses the same spatial map as the caption decoder, so a second ResNet101 backbone is not loaded.

The ResNet top-1 result is a 1,000-class ImageNet classification, not a caption and not a Flickr30k accuracy score.

## 8. Model and evaluation notes

The supplied checkpoint records best epoch 12, training loss `2.6817` and validation loss `3.1174`. These are the training run's loss values, not a BLEU/METEOR score or a guarantee that every generated caption is correct. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for model details and limitations.

## 9. GitHub Pages note

GitHub Pages can host static HTML/CSS/JavaScript, but it cannot run this Python FastAPI/PyTorch backend. The current frontend is already integrated with FastAPI for local use. Making the application work as a public website would require deploying the backend separately and configuring the frontend to call that backend over HTTPS.
