# 🌙 MoonBaby AI — Stable Diffusion Video Generator

<div align="center">

### Ultra Cinematic AI Video Generation Studio

**Text → Image → Video Pipeline**

Built with **Stable Diffusion XL** + **Stable Video Diffusion**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red.svg)](https://pytorch.org)
[![Gradio](https://img.shields.io/badge/Gradio-4.0+-orange.svg)](https://gradio.app)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## 🎬 What is This?

MoonBaby AI is a **complete Python-based AI video generation studio** that creates stunning cinematic videos using Stable Diffusion. It works in two stages:

1. **Stage 1 (SDXL)**: Generates a high-quality conditioning image from your text prompt
2. **Stage 2 (SVD)**: Animates that image into a smooth video with cinematic motion

The app comes with **pre-engineered viral prompts** optimized for Instagram Reels, YouTube Shorts, and TikTok.

## ✨ Features

- 🎬 **Text → Video** — Full pipeline from text to cinematic video
- 🖼️ **Image → Video** — Upload your own image to animate
- 🎨 **Text → Image** — Generate just the conditioning frame
- 📚 **Prompt Library** — 6+ pre-built cinematic prompts
- 🎛️ **Full Control** — Adjust every generation parameter
- 🖥️ **Beautiful UI** — Dark-themed Gradio web interface
- 💻 **CLI Mode** — Command-line generation for automation
- 🚀 **GPU Optimized** — xformers, attention slicing, CPU offloading

## 📋 Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **GPU** | NVIDIA 8GB VRAM | NVIDIA 16GB+ VRAM |
| **RAM** | 16 GB | 32 GB |
| **Disk** | 30 GB free | 50 GB free |
| **CUDA** | 11.8+ | 12.1+ |
| **Python** | 3.9+ | 3.10+ |

> ⚠️ **CPU mode** is supported but will be **extremely slow** (hours per video).

## 🚀 Quick Start

### Option 1: One-Click (Windows)

```
Double-click start.bat
```

This creates a virtual environment, installs everything, and launches the app.

### Option 2: Manual Setup

```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate it
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 3. Install PyTorch with CUDA (pick your CUDA version)
# CUDA 12.1:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
# CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 4. Install dependencies
pip install -r requirements.txt

# 5. Launch the app
python app.py
```

Then open **http://localhost:7860** in your browser.

## 💻 CLI Usage

```bash
# Default cinematic baby astronaut prompt
python generate.py

# Premium viral version
python generate.py --preset premium

# Custom prompt
python generate.py --prompt "A kitten floating in space with aurora lights"

# Image to video
python generate.py --image my_photo.png

# Generate image only (no video)
python generate.py --image-only

# Full custom settings
python generate.py --preset main --width 1024 --height 576 --steps 40 --cfg 8.0 \
    --frames 25 --fps 24 --video-steps 30 --motion 127 --seed 42 --format mp4
```

## 📁 Project Structure

```
stable/
├── app.py              # 🖥️ Gradio web application (main entry)
├── generate.py         # 💻 CLI generation script
├── video_generator.py  # 🧠 Core AI pipeline (SDXL + SVD)
├── prompts.py          # 📝 Pre-engineered prompt templates
├── requirements.txt    # 📦 Python dependencies
├── start.bat           # 🚀 Windows one-click launcher
├── README.md           # 📖 This file
└── outputs/            # 💾 Generated videos & images
```

## 🎯 Pre-Built Prompts

| Prompt | Description |
|--------|-------------|
| 🎬 **Main Cinematic** | Baby astronaut walking on the moon |
| 🌙 **Premium Viral** | Baby discovers glowing crystal on moon |
| 🌌 **Space Explorer** | Baby floating in zero gravity |
| 🪐 **Saturn Ring Ride** | Baby sitting on Saturn's rings |
| 🌠 **Star Catcher** | Baby catching a falling star |
| 🚀 **First Launch** | Baby in a rocket on launch pad |

## ⚙️ Recommended Settings

| Parameter | Value | Description |
|-----------|-------|-------------|
| Duration | 6 seconds | ~25 frames at 24fps |
| Resolution | 1024×576 | SVD native resolution |
| Image CFG | 7.0–9.0 | Prompt adherence strength |
| Image Steps | 30–40 | Quality vs speed tradeoff |
| Video Steps | 25–30 | Motion quality |
| Motion Strength | 100–150 | Amount of animation |

## 🔧 Supported Models

This prompt collection is optimized for:

- ✅ **Stable Diffusion Video (SVD)** — Built-in
- ✅ **Stable Diffusion XL (SDXL)** — Built-in
- 📋 **Wan 2.1** — Copy prompts to use
- 📋 **Kling** — Copy prompts to use
- 📋 **Hunyuan Video** — Copy prompts to use
- 📋 **LTX Video** — Copy prompts to use

## 🐛 Troubleshooting

**CUDA out of memory:**
- Reduce `--frames` to 14
- Reduce image resolution to 768×432
- Motion strength automatically enables CPU offloading for <16GB GPUs

**Slow generation:**
- Ensure CUDA is properly installed: `python -c "import torch; print(torch.cuda.is_available())"`
- Install xformers: `pip install xformers`

**Model download fails:**
- Models download from Hugging Face on first run (~15 GB total)
- Ensure stable internet connection
- Set `HF_HOME` to change download location

---

<div align="center">

**Built with ❤️ using Python, PyTorch, Diffusers & Gradio**

🌙 MoonBaby AI — Making cinematic AI videos accessible to everyone

</div>
