# LSC-Recognizer

Real-time Colombian Sign Language (LSC) recognition using computer vision and machine learning.

## What does it do?

Captures video from a camera, detects the hand with MediaPipe, and classifies LSC signs, converting them into on-screen text.

In development: static letters from the fingerspelling alphabet.

## Demo



## Quick Start

```bash
git clone https://github.com/tuusuario/LSC-Recognizer
cd LSC-Recognizer
pip install -r requirements.txt
python app/main.py
```

## Project Structure

```text
lsc_recognizer/
├── app/        # Entry point, camera, inference loop, overlay
├── vision/     # Hand detection with MediaPipe
├── features/   # Landmark extraction and buffer
├── models/     # Static and dynamic models, postprocessing
├── training/   # Data collection, training, evaluation
├── datasets/   # Raw data, processed data, labels
└── configs/    # Camera and model parameters in YAML
```

## Supported Signs

| Type             | Status             | Classes                    |
|------------------|--------------------|----------------------------|
| Fingerspelling   | ✅ In development  | A–Z, excluding ñ for now   |
| Basic signs      | 🔄 Planned         | —                          |
| Common phrases   | 📋 Planned         | —                          |

## Tech Stack

- Python 3.10+
- MediaPipe — landmark detection
- TensorFlow / TFLite — classification
- OpenCV — capture and visualization

## Context

Colombian Sign Language is the natural language of the Deaf community in Colombia. This project aims to contribute to open accessibility tools adapted to the local context.

## Current Limitations

- Requires good lighting
- Supports one hand only for now
- Trained with a limited sample of people

## Roadmap

- [ ] Dynamic signs with LSTM
- [ ] Body pose support for signs that reference the body
- [ ] Public dataset with native LSC signers
- [ ] Desktop app with interface

## Contributing

Contributions from native LSC signers to validate signs and expand the dataset are especially welcome.

## Detailed Project Structure

```text
lsc_recognizer/
│
├── app/
│   ├── main.py                    # Main entry point
│   ├── camera.py                  # Capture with OpenCV
│   ├── realtime_loop.py           # Inference loop
│   └── ui_overlay.py              # Text, confidence, FPS
│
├── vision/
│   ├── hand_tracker.py            # MediaPipe Hands
│   ├── pose_tracker.py            # Future: body/face
│   └── preprocessing.py           # Landmark normalization
│
├── features/
│   ├── landmark_extractor.py      # Converts frame → vector
│   ├── sequence_buffer.py         # Stores last N frames
│   └── feature_schema.py          # Defines input format
│
├── models/
│   ├── static_letter_model.py     # Static letters
│   ├── dynamic_sign_model.py      # Future: dynamic signs
│   ├── model_loader.py            # Loads .h5, .pt, .tflite
│   └── postprocessing.py          # Smoothing and thresholds
│
├── training/
│   ├── collect_data.py            # Captures custom samples
│   ├── train_static.py            # Trains letters
│   ├── train_dynamic.py           # Trains sequences
│   ├── evaluate.py                # Confusion matrix, metrics
│   └── export_model.py            # Exports to TFLite/ONNX
│
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── labels.yaml
│
├── configs/
│   ├── static_letters.yaml
│   ├── dynamic_signs.yaml
│   └── camera.yaml
│
└── tests/
```

## 🇨🇴 Nota para la comunidad hispanohablante

Este proyecto está documentado en inglés para mayor alcance,
pero las contribuciones en español son bienvenidas.
Si trabajas con LSC o con la comunidad sorda colombiana,
nos interesa especialmente tu aporte.