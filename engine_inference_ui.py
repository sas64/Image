import gc
import json
import math
import random
import warnings
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchvision.transforms as T
import timm

warnings.filterwarnings("ignore")

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SR          = 22050
DURATION    = 5.0
SAMPLES     = int(SR * DURATION)
N_MELS      = 128
N_FFT       = 2048
HOP_LENGTH  = 512
IMG_SIZE    = 224
BACKBONE    = "efficientnet_b2"

_mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR, n_fft=N_FFT, hop_length=HOP_LENGTH,
    n_mels=N_MELS, f_min=20, f_max=SR // 2
)
_db_transform = torchaudio.transforms.AmplitudeToDB(top_db=80)
_resize       = T.Resize((IMG_SIZE, IMG_SIZE), antialias=True)
_norm         = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def _load_wave(path: str) -> torch.Tensor:
    try:
        w, orig_sr = torchaudio.load(path)
    except Exception:
        return torch.zeros(1, SAMPLES)
    if w.shape[0] > 1:
        w = w.mean(0, keepdim=True)
    if orig_sr != SR:
        w = torchaudio.functional.resample(w, orig_sr, SR)
    n = w.shape[1]
    if n >= SAMPLES:
        start = random.randint(0, n - SAMPLES)
        w = w[:, start:start + SAMPLES]
    else:
        reps = math.ceil(SAMPLES / n)
        w = w.repeat(1, reps)[:, :SAMPLES]
    return w


def _preprocess(path: str) -> torch.Tensor:
    w   = _load_wave(path)
    mel = _mel_transform(w)
    mel = _db_transform(mel)
    mel = (mel - mel.mean()) / (mel.std() + 1e-6)
    mel = mel.repeat(3, 1, 1)
    mel = _resize(mel)
    mel = _norm(mel)
    return mel.unsqueeze(0)


class _EngineNet(nn.Module):
    def __init__(self, backbone_name: str, num_classes: int, drop_rate: float = 0.4):
        super().__init__()
        self._bb   = timm.create_model(backbone_name, pretrained=False, num_classes=0,
                                        global_pool="avg", drop_rate=drop_rate)
        _feat_dim  = self._bb.num_features
        self._head = nn.Sequential(
            nn.LayerNorm(_feat_dim),
            nn.Dropout(drop_rate),
            nn.Linear(_feat_dim, 512),
            nn.GELU(),
            nn.Dropout(drop_rate / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self._head(self._bb(x))


_model_cache: dict = {}


def _load_model(ckpt_path: str, label_map_path: str):
    key = (ckpt_path, label_map_path)
    if key in _model_cache:
        return _model_cache[key]

    with open(label_map_path) as f:
        raw = json.load(f)
    idx2label = {int(k): v for k, v in raw.items()}
    num_classes = len(idx2label)

    model = _EngineNet(BACKBONE, num_classes).to(DEVICE)
    ckpt  = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    _model_cache[key] = (model, idx2label)
    return model, idx2label


def _tta_predict(model, path: str, n_tta: int = 7):
    preds = []
    with torch.no_grad():
        for _ in range(n_tta):
            x   = _preprocess(path).to(DEVICE)
            out = F.softmax(model(x), dim=1)
            preds.append(out)
    avg = torch.stack(preds).mean(0).squeeze(0)
    return avg.cpu().numpy()


def predict(audio_path, ckpt_path, label_map_path, n_tta):
    if audio_path is None:
        return "Please upload an audio file.", {}
    if not ckpt_path or not Path(ckpt_path).exists():
        return "Checkpoint file not found. Check the path.", {}
    if not label_map_path or not Path(label_map_path).exists():
        return "label_map.json not found. Check the path.", {}

    try:
        model, idx2label = _load_model(ckpt_path, label_map_path)
    except Exception as e:
        return f"Failed to load model: {e}", {}

    try:
        probs = _tta_predict(model, audio_path, n_tta=int(n_tta))
    except Exception as e:
        return f"Inference error: {e}", {}

    top_idx   = int(np.argmax(probs))
    top_label = idx2label[top_idx]
    top_conf  = float(probs[top_idx])

    label_probs = {idx2label[i]: float(probs[i]) for i in range(len(probs))}

    summary = f"Predicted fault: {top_label}   |   Confidence: {top_conf:.1%}"

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary, label_probs


with gr.Blocks(title="Engine Fault Detector", theme=gr.themes.Monochrome()) as demo:
    gr.Markdown("## Engine Fault Detector")
    gr.Markdown("Upload an engine audio file and provide the paths to your trained model checkpoint and label map.")

    with gr.Row():
        with gr.Column(scale=1):
            audio_input    = gr.Audio(type="filepath", label="Engine Audio")
            ckpt_input     = gr.Textbox(
                label="Checkpoint Path (.pt)",
                placeholder="/content/drive/MyDrive/EngineAI/best_model.pt"
            )
            labelmap_input = gr.Textbox(
                label="Label Map Path (label_map.json)",
                placeholder="/content/drive/MyDrive/EngineAI/label_map.json"
            )
            tta_slider     = gr.Slider(minimum=1, maximum=15, value=7, step=1,
                                       label="TTA Passes (higher = more accurate, slower)")
            run_btn        = gr.Button("Run Inference", variant="primary")

        with gr.Column(scale=1):
            result_text  = gr.Textbox(label="Result", interactive=False)
            result_chart = gr.Label(label="Class Probabilities", num_top_classes=10)

    run_btn.click(
        fn=predict,
        inputs=[audio_input, ckpt_input, labelmap_input, tta_slider],
        outputs=[result_text, result_chart]
    )

if __name__ == "__main__":
    demo.launch(share=True, debug=False)
