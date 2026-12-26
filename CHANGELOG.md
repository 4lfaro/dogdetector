# Changelog

Todos los cambios notables de **Dog Detector** se documentarán en este archivo.

El formato está basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/),
y este proyecto adhiere a [Semantic Versioning](https://semver.org/lang/es/).

## [1.0.0] - 2026-12-26

### Agregado
- Script principal `main.py` con detección en tiempo real usando `TensorFlow Lite` (`efficientdet.tflite`), `OpenCV` y `NumPy`.
- Modelo `efficientdet.tflite` con metadatos de etiquetas COCO (`labelmap.txt`).
- Documentación técnica completa (`README.md`), lista de dependencias (`requirements.txt`), licencia `MIT` y `.gitignore`.
- Pruebas automatizadas de integridad de artefactos (`tests/test_dogdetector_artifacts.py`) y flujo de CI (`.github/workflows/ci.yml`).
