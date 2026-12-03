from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision.models import ResNet101_Weights, resnet101


class AdditiveAttention(nn.Module):
    """Additive spatial attention used by the original training notebook."""

    def __init__(
        self,
        feature_dim: int = 2048,
        hidden_dim: int = 512,
        attention_dim: int = 512,
    ) -> None:
        super().__init__()
        self.encoder_att = nn.Linear(feature_dim, attention_dim)
        self.decoder_att = nn.Linear(hidden_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)

    def forward(
        self,
        features: torch.Tensor,
        projected_features: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        decoder_projection = self.decoder_att(hidden).unsqueeze(1)
        scores = self.full_att(
            torch.tanh(projected_features + decoder_projection)
        ).squeeze(-1)

        attention_weights = torch.softmax(scores.float(), dim=1).to(features.dtype)
        context = (features * attention_weights.unsqueeze(-1)).sum(dim=1)
        return context, attention_weights


class AttentionCaptioner(nn.Module):
    """The same AttentionCaptioner architecture and generation logic as training."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        feature_dim: int = 2048,
        attention_dim: int = 512,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_idx,
        )
        self.attention = AdditiveAttention(
            feature_dim,
            hidden_dim,
            attention_dim,
        )
        self.init_hidden = nn.Linear(feature_dim, hidden_dim)
        self.init_cell = nn.Linear(feature_dim, hidden_dim)
        self.lstm = nn.LSTM(
            embedding_dim + feature_dim,
            hidden_dim,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(hidden_dim + feature_dim, vocab_size)

    def initialise_states(
        self,
        features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean_features = features.mean(dim=1)
        hidden = torch.tanh(self.init_hidden(mean_features)).unsqueeze(0)
        cell = torch.tanh(self.init_cell(mean_features)).unsqueeze(0)
        return hidden, cell

    def forward(
        self,
        features: torch.Tensor,
        captions: torch.Tensor,
    ) -> torch.Tensor:
        features = features.float()
        hidden, cell = self.initialise_states(features)
        projected_features = self.attention.encoder_att(features)
        outputs: list[torch.Tensor] = []

        for step in range(captions.size(1)):
            context, _ = self.attention(
                features,
                projected_features,
                hidden[-1],
            )
            word_embedding = self.embedding(captions[:, step])
            lstm_input = torch.cat([word_embedding, context], dim=1).unsqueeze(1)
            lstm_output, (hidden, cell) = self.lstm(
                lstm_input,
                (hidden, cell),
            )
            combined = torch.cat([lstm_output.squeeze(1), context], dim=1)
            logits = self.fc(self.dropout(combined))
            outputs.append(logits)

        return torch.stack(outputs, dim=1)

    @torch.inference_mode()
    def generate(
        self,
        features: torch.Tensor,
        start_idx: int,
        end_idx: int,
        pad_idx: int,
        max_length: int = 40,
    ) -> list[int]:
        self.eval()
        features = features.float()
        hidden, cell = self.initialise_states(features)
        projected_features = self.attention.encoder_att(features)

        token = torch.tensor(
            [[start_idx]],
            dtype=torch.long,
            device=features.device,
        )
        generated: list[int] = []

        for _ in range(max_length):
            context, _ = self.attention(
                features,
                projected_features,
                hidden[-1],
            )
            word_embedding = self.embedding(token)
            lstm_input = torch.cat(
                [word_embedding[:, 0], context],
                dim=1,
            ).unsqueeze(1)
            output, (hidden, cell) = self.lstm(
                lstm_input,
                (hidden, cell),
            )
            combined = torch.cat([output[:, 0], context], dim=1)
            logits = self.fc(combined)
            token = logits.argmax(dim=1)
            token_id = token.item()

            if token_id == end_idx:
                break
            if token_id not in (start_idx, pad_idx):
                generated.append(token_id)
            token = token.unsqueeze(1)

        return generated


class ImageCaptioningService:
    """Loads the trained captioner once and serves image predictions."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_path = project_root / "models" / "resnet101_attention_lstm_flickr30k.pth"
        vocabulary_path = project_root / "vocabulary.json"
        if not model_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        if not vocabulary_path.is_file():
            raise FileNotFoundError(f"Vocabulary file not found: {vocabulary_path}")

        # The checkpoint is the trusted model bundle produced by our own training run.
        bundle: dict[str, Any] = torch.load(
            model_path,
            map_location="cpu",
            weights_only=False,
        )
        with vocabulary_path.open("r", encoding="utf-8") as file:
            vocabulary_from_file = json.load(file)

        self.word2idx = bundle["word2idx"]
        if vocabulary_from_file != self.word2idx:
            raise ValueError(
                "vocabulary.json does not match the vocabulary embedded in the checkpoint."
            )

        config = bundle["config"]
        expected_values = {
            "feature_dim": 2048,
            "num_regions": 49,
            "embedding_dim": 256,
            "hidden_dim": 512,
            "attention_dim": 512,
        }
        for key, expected in expected_values.items():
            if int(config[key]) != expected:
                raise ValueError(
                    f"Unexpected checkpoint setting {key}={config[key]!r}; expected {expected}."
                )

        self.pad_idx = int(config["pad_idx"])
        self.start_idx = int(config["start_idx"])
        self.end_idx = int(config["end_idx"])
        self.max_length = int(config.get("max_length", 40))
        self.idx2word = {int(index): word for word, index in self.word2idx.items()}

        self.captioner = AttentionCaptioner(
            vocab_size=int(config["vocab_size"]),
            embedding_dim=int(config["embedding_dim"]),
            hidden_dim=int(config["hidden_dim"]),
            feature_dim=int(config["feature_dim"]),
            attention_dim=int(config["attention_dim"]),
            pad_idx=self.pad_idx,
        )
        self.captioner.load_state_dict(bundle["model_state_dict"], strict=True)
        self.captioner.to(self.device).eval()

        # Keep the complete pretrained ResNet101 so its ImageNet classification
        # head can run on the exact same spatial feature map used by the captioner.
        self.weights = ResNet101_Weights.IMAGENET1K_V2
        self.resnet = resnet101(weights=self.weights).to(self.device).eval()
        self.image_transform = self.weights.transforms()
        self.class_names = self.weights.meta["categories"]

        self.training_info = bundle.get("training", {})
        print(f"Image Captioning AI ready on {self.device}.")
        print("Caption checkpoint loaded with strict=True.")

    def _extract_spatial_map(self, images: torch.Tensor) -> torch.Tensor:
        """Mirror the training notebook's ResNet101 backbone stages exactly."""
        x = self.resnet.conv1(images)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)
        return x

    @staticmethod
    def _format_caption(words: list[str]) -> str:
        caption = " ".join(words).strip()
        if not caption:
            return "The model could not generate a caption for this image."
        caption = caption[0].upper() + caption[1:]
        if caption[-1] not in ".!?":
            caption += "."
        return caption

    @torch.inference_mode()
    def predict(self, image: Any) -> dict[str, Any]:
        image_tensor = self.image_transform(image.convert("RGB"))
        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        spatial_map = self._extract_spatial_map(image_tensor)
        if tuple(spatial_map.shape[1:]) != (2048, 7, 7):
            raise RuntimeError(
                f"Unexpected ResNet feature-map shape: {tuple(spatial_map.shape)}"
            )

        # ImageNet top-1 classification from the same ResNet101 feature map.
        pooled = self.resnet.avgpool(spatial_map)
        classification_logits = self.resnet.fc(torch.flatten(pooled, 1))
        probabilities = torch.softmax(classification_logits.float(), dim=1)
        confidence, class_index = probabilities[0].max(dim=0)
        class_id = int(class_index.item())
        class_label = self.class_names[class_id]

        # This is the same [B, 2048, 7, 7] -> [B, 49, 2048] operation
        # used during spatial feature extraction in the training notebook.
        spatial_features = spatial_map.flatten(2).transpose(1, 2).contiguous()
        generated_ids = self.captioner.generate(
            spatial_features,
            start_idx=self.start_idx,
            end_idx=self.end_idx,
            pad_idx=self.pad_idx,
            max_length=self.max_length,
        )
        generated_words = [
            self.idx2word.get(token_id, "<UNK>")
            for token_id in generated_ids
        ]
        generated_words = [
            word for word in generated_words
            if word not in {"<PAD>", "<START>", "<END>"}
        ]
        caption = self._format_caption(generated_words)

        return {
            "generated_caption": caption,
            "resnet_prediction": {
                "label": class_label,
                "confidence": round(float(confidence.item()), 6),
                "confidence_percent": round(float(confidence.item()) * 100, 2),
                "class_index": class_id,
            },
        }
