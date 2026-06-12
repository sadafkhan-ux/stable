# ============================================
# 🌙 MoonBaby AI - Gradio Web Application
# Full-featured AI Video Generation Studio
# ============================================
# 
# Usage:
#   python app.py
#   Then open http://localhost:7860 in your browser
#
# Requirements:
#   pip install -r requirements.txt
#   NVIDIA GPU with 12+ GB VRAM recommended
# ============================================

import os
import sys
import time
import logging
from pathlib import Path

import gradio as gr
from PIL import Image

from prompts import PromptTemplates
from video_generator import (
    MoonBabyPipeline,
    TextToImageGenerator,
    ImageToVideoGenerator,
    get_device,
    export_video,
    export_gif,
)

# ──────────────────────────────────────
# Logging Setup
# ──────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────
# Output Directory
# ──────────────────────────────────────
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────
# Global Pipeline (lazy loaded)
# ──────────────────────────────────────
pipeline: MoonBabyPipeline = None


def ensure_pipeline():
    """Lazy-load the pipeline on first use."""
    global pipeline
    if pipeline is None:
        pipeline = MoonBabyPipeline(output_dir=str(OUTPUT_DIR))
    return pipeline


# ╔══════════════════════════════════════╗
# ║  GENERATION FUNCTIONS                ║
# ╚══════════════════════════════════════╝

def generate_text_to_video(
    prompt, negative_prompt, 
    image_width, image_height, image_steps, image_cfg,
    video_frames, video_fps, video_steps, motion_strength,
    seed, export_format,
    progress=gr.Progress(track_tqdm=True),
):
    """Full Text → Image → Video pipeline."""
    try:
        progress(0.0, desc="🚀 Initializing pipeline...")
        pipe = ensure_pipeline()

        def progress_cb(val, msg):
            progress(val, desc=msg)

        video_path, cond_image = pipe.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image_width=int(image_width),
            image_height=int(image_height),
            image_steps=int(image_steps),
            image_cfg=float(image_cfg),
            video_frames=int(video_frames),
            video_fps=int(video_fps),
            video_steps=int(video_steps),
            motion_strength=int(motion_strength),
            seed=int(seed),
            export_format=export_format,
            progress_callback=progress_cb,
        )

        return video_path, cond_image, f"✅ Video saved: {video_path}"

    except Exception as e:
        logger.error(f"Generation failed: {e}", exc_info=True)
        return None, None, f"❌ Error: {str(e)}"


def generate_image_to_video(
    input_image,
    video_frames, video_fps, video_steps, motion_strength,
    seed, export_format,
    progress=gr.Progress(track_tqdm=True),
):
    """Image → Video pipeline (upload your own image)."""
    try:
        if input_image is None:
            return None, "❌ Please upload an image first."

        progress(0.0, desc="🚀 Initializing pipeline...")
        pipe = ensure_pipeline()

        if isinstance(input_image, str):
            input_image = Image.open(input_image)

        def progress_cb(val, msg):
            progress(val, desc=msg)

        video_path = pipe.generate_from_image(
            image=input_image,
            video_frames=int(video_frames),
            video_fps=int(video_fps),
            video_steps=int(video_steps),
            motion_strength=int(motion_strength),
            seed=int(seed),
            export_format=export_format,
            progress_callback=progress_cb,
        )

        return video_path, f"✅ Video saved: {video_path}"

    except Exception as e:
        logger.error(f"Generation failed: {e}", exc_info=True)
        return None, f"❌ Error: {str(e)}"


def generate_image_only(
    prompt, negative_prompt,
    width, height, steps, cfg, seed,
    progress=gr.Progress(track_tqdm=True),
):
    """Generate only the conditioning image (no video)."""
    try:
        progress(0.0, desc="🚀 Loading SDXL...")
        pipe = ensure_pipeline()

        if pipe.text_to_image.pipe is None:
            pipe.text_to_image.load_model()

        def progress_cb(val, msg):
            progress(val, desc=msg)

        image = pipe.text_to_image.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=int(width),
            height=int(height),
            num_inference_steps=int(steps),
            guidance_scale=float(cfg),
            seed=int(seed),
            progress_callback=progress_cb,
        )

        # Save image
        timestamp = int(time.time())
        image_path = str(OUTPUT_DIR / f"image_{timestamp}.png")
        image.save(image_path)

        return image, f"✅ Image saved: {image_path}"

    except Exception as e:
        logger.error(f"Image generation failed: {e}", exc_info=True)
        return None, f"❌ Error: {str(e)}"


def load_preset(preset_name):
    """Load a preset prompt."""
    if preset_name == "🎬 Main Cinematic":
        return PromptTemplates.MAIN_PROMPT, PromptTemplates.NEGATIVE_PROMPT
    elif preset_name == "🌙 Premium Viral":
        return PromptTemplates.PREMIUM_PROMPT, PromptTemplates.NEGATIVE_PROMPT
    elif preset_name in PromptTemplates.VARIATIONS:
        return PromptTemplates.VARIATIONS[preset_name], PromptTemplates.NEGATIVE_PROMPT
    return "", ""


def get_system_info():
    """Return system information string."""
    import torch
    info = []
    info.append(f"🐍 Python: {sys.version.split()[0]}")
    info.append(f"🔥 PyTorch: {torch.__version__}")
    info.append(f"🤗 Diffusers: Available")

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_mem / (1024**3)
        info.append(f"🚀 GPU: {gpu_name}")
        info.append(f"💾 VRAM: {vram:.1f} GB")
        info.append(f"✅ CUDA: {torch.version.cuda}")
    else:
        info.append("⚠️ GPU: Not available (CPU mode)")

    return "\n".join(info)


# ╔══════════════════════════════════════╗
# ║  GRADIO UI THEME                     ║
# ╚══════════════════════════════════════╝

custom_css = """
/* ── Global Dark Theme ── */
.gradio-container {
    background: linear-gradient(135deg, #0a0a1a 0%, #0d1117 50%, #0a0a1a 100%) !important;
    font-family: 'Segoe UI', system-ui, sans-serif !important;
}

/* ── Header ── */
.app-header {
    text-align: center;
    padding: 2rem 1rem;
    background: linear-gradient(180deg, rgba(99, 102, 241, 0.1) 0%, transparent 100%);
    border-bottom: 1px solid rgba(99, 102, 241, 0.2);
    margin-bottom: 1rem;
}
.app-header h1 {
    font-size: 2.5rem;
    background: linear-gradient(135deg, #c084fc, #818cf8, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    font-weight: 800;
}
.app-header p {
    color: #94a3b8;
    font-size: 1.1rem;
    margin: 0.5rem 0 0 0;
}

/* ── Tabs ── */
.tab-nav button {
    font-size: 1rem !important;
    font-weight: 600 !important;
    padding: 0.75rem 1.5rem !important;
    border-radius: 12px 12px 0 0 !important;
}
.tab-nav button.selected {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
}

/* ── Cards ── */
.prompt-card-container {
    background: rgba(15, 23, 42, 0.8) !important;
    border: 1px solid rgba(99, 102, 241, 0.2) !important;
    border-radius: 16px !important;
    padding: 1.5rem !important;
}

/* ── Preset Buttons ── */
.preset-btn {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.2), rgba(139, 92, 246, 0.2)) !important;
    border: 1px solid rgba(99, 102, 241, 0.3) !important;
    border-radius: 12px !important;
    transition: all 0.3s ease !important;
}
.preset-btn:hover {
    border-color: rgba(99, 102, 241, 0.6) !important;
    transform: translateY(-2px) !important;
}

/* ── Generate Button ── */
.generate-btn {
    background: linear-gradient(135deg, #6366f1, #8b5cf6, #a855f7) !important;
    border: none !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    padding: 0.9rem 2rem !important;
    border-radius: 14px !important;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.4) !important;
    transition: all 0.3s ease !important;
}
.generate-btn:hover {
    box-shadow: 0 6px 30px rgba(99, 102, 241, 0.6) !important;
    transform: translateY(-2px) !important;
}

/* ── Output Video ── */
.output-video {
    border: 2px solid rgba(99, 102, 241, 0.3) !important;
    border-radius: 16px !important;
    overflow: hidden !important;
}

/* ── System Info ── */
.system-info {
    background: rgba(15, 23, 42, 0.6) !important;
    border: 1px solid rgba(56, 189, 248, 0.2) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
    font-family: 'Courier New', monospace !important;
}

/* ── Model Tags ── */
.model-tag {
    display: inline-block;
    background: rgba(99, 102, 241, 0.15);
    border: 1px solid rgba(99, 102, 241, 0.3);
    color: #a5b4fc;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.85rem;
    margin: 4px;
}

/* ── Footer ── */
.app-footer {
    text-align: center;
    padding: 1.5rem;
    color: #64748b;
    font-size: 0.85rem;
    border-top: 1px solid rgba(99, 102, 241, 0.1);
    margin-top: 2rem;
}
"""


# ╔══════════════════════════════════════╗
# ║  BUILD GRADIO INTERFACE              ║
# ╚══════════════════════════════════════╝

def build_app() -> gr.Blocks:
    """Construct the full Gradio application."""

    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.purple,
        neutral_hue=gr.themes.colors.slate,
        font=gr.themes.GoogleFont("Inter"),
    ).set(
        body_background_fill="*neutral_950",
        body_background_fill_dark="*neutral_950",
        block_background_fill="*neutral_900",
        block_background_fill_dark="*neutral_900",
        block_border_color="*neutral_800",
        block_label_text_color="*neutral_300",
        block_title_text_color="*neutral_100",
        input_background_fill="*neutral_800",
        input_background_fill_dark="*neutral_800",
        button_primary_background_fill="*primary_600",
        button_primary_text_color="white",
    )

    with gr.Blocks(
        title="🌙 MoonBaby AI — Video Generator",
        theme=theme,
        css=custom_css,
    ) as app:

        # ── Header ──
        gr.HTML("""
        <div class="app-header">
            <h1>🌙 MoonBaby AI</h1>
            <p>Stable Diffusion Video Generator — Ultra Cinematic AI Videos</p>
            <div style="margin-top: 12px;">
                <span class="model-tag">Stable Diffusion XL</span>
                <span class="model-tag">Stable Video Diffusion</span>
                <span class="model-tag">Wan 2.1</span>
                <span class="model-tag">Kling</span>
                <span class="model-tag">Hunyuan Video</span>
                <span class="model-tag">LTX Video</span>
            </div>
        </div>
        """)

        # ── Main Tabs ──
        with gr.Tabs():

            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # TAB 1: Text → Video
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━
            with gr.TabItem("🎬 Text → Video", id="text2video"):
                with gr.Row():
                    # Left Panel: Controls
                    with gr.Column(scale=1):
                        gr.Markdown("### 📝 Prompt Configuration")

                        # Preset Selector
                        preset_names = ["🎬 Main Cinematic", "🌙 Premium Viral"] + \
                                       PromptTemplates.get_all_variation_names()

                        preset_dropdown = gr.Dropdown(
                            label="🎯 Load Preset Prompt",
                            choices=preset_names,
                            value="🎬 Main Cinematic",
                            interactive=True,
                        )

                        prompt_input = gr.Textbox(
                            label="✨ Prompt",
                            value=PromptTemplates.MAIN_PROMPT,
                            lines=6,
                            placeholder="Describe your cinematic video scene...",
                        )

                        negative_input = gr.Textbox(
                            label="🚫 Negative Prompt",
                            value=PromptTemplates.NEGATIVE_PROMPT,
                            lines=3,
                        )

                        # Image Settings
                        gr.Markdown("### 🎨 Image Settings (Stage 1: SDXL)")
                        with gr.Row():
                            img_width = gr.Slider(512, 1536, value=1024, step=64,
                                                  label="Width")
                            img_height = gr.Slider(512, 1536, value=576, step=64,
                                                   label="Height")
                        with gr.Row():
                            img_steps = gr.Slider(10, 50, value=35, step=1,
                                                  label="Steps")
                            img_cfg = gr.Slider(1.0, 15.0, value=7.5, step=0.5,
                                                label="CFG Scale")

                        # Video Settings
                        gr.Markdown("### 🎬 Video Settings (Stage 2: SVD)")
                        with gr.Row():
                            vid_frames = gr.Slider(14, 50, value=25, step=1,
                                                   label="Frames")
                            vid_fps = gr.Slider(8, 30, value=24, step=1,
                                                label="FPS")
                        with gr.Row():
                            vid_steps = gr.Slider(10, 50, value=30, step=1,
                                                  label="Steps")
                            motion = gr.Slider(1, 255, value=127, step=1,
                                               label="Motion Strength")

                        # General
                        with gr.Row():
                            seed_input = gr.Number(label="🎲 Seed (-1 = random)",
                                                   value=-1, precision=0)
                            format_input = gr.Radio(["mp4", "gif"],
                                                    label="📦 Format", value="mp4")

                        generate_btn = gr.Button(
                            "🚀 Generate Video",
                            variant="primary",
                            elem_classes=["generate-btn"],
                            size="lg",
                        )

                    # Right Panel: Output
                    with gr.Column(scale=1):
                        gr.Markdown("### 🖥️ Output")
                        video_output = gr.Video(
                            label="Generated Video",
                            elem_classes=["output-video"],
                        )
                        image_output = gr.Image(
                            label="Conditioning Image (Stage 1)",
                            type="pil",
                        )
                        status_output = gr.Textbox(
                            label="📊 Status",
                            interactive=False,
                        )

                # Wire up events
                preset_dropdown.change(
                    fn=load_preset,
                    inputs=[preset_dropdown],
                    outputs=[prompt_input, negative_input],
                )

                generate_btn.click(
                    fn=generate_text_to_video,
                    inputs=[
                        prompt_input, negative_input,
                        img_width, img_height, img_steps, img_cfg,
                        vid_frames, vid_fps, vid_steps, motion,
                        seed_input, format_input,
                    ],
                    outputs=[video_output, image_output, status_output],
                )

            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # TAB 2: Image → Video
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━
            with gr.TabItem("🖼️ Image → Video", id="img2video"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 📤 Upload Conditioning Image")
                        gr.Markdown(
                            "Upload your own image to animate with "
                            "Stable Video Diffusion. Best results at **1024×576**."
                        )

                        upload_image = gr.Image(
                            label="Upload Image",
                            type="pil",
                            height=300,
                        )

                        gr.Markdown("### 🎬 Video Settings")
                        with gr.Row():
                            i2v_frames = gr.Slider(14, 50, value=25, step=1,
                                                   label="Frames")
                            i2v_fps = gr.Slider(8, 30, value=24, step=1,
                                                label="FPS")
                        with gr.Row():
                            i2v_steps = gr.Slider(10, 50, value=30, step=1,
                                                  label="Steps")
                            i2v_motion = gr.Slider(1, 255, value=127, step=1,
                                                   label="Motion Strength")
                        with gr.Row():
                            i2v_seed = gr.Number(label="🎲 Seed", value=-1,
                                                 precision=0)
                            i2v_format = gr.Radio(["mp4", "gif"],
                                                  label="📦 Format", value="mp4")

                        i2v_btn = gr.Button(
                            "🎬 Generate Video from Image",
                            variant="primary",
                            elem_classes=["generate-btn"],
                            size="lg",
                        )

                    with gr.Column(scale=1):
                        gr.Markdown("### 🖥️ Output")
                        i2v_video_output = gr.Video(
                            label="Generated Video",
                            elem_classes=["output-video"],
                        )
                        i2v_status = gr.Textbox(
                            label="📊 Status",
                            interactive=False,
                        )

                i2v_btn.click(
                    fn=generate_image_to_video,
                    inputs=[
                        upload_image,
                        i2v_frames, i2v_fps, i2v_steps, i2v_motion,
                        i2v_seed, i2v_format,
                    ],
                    outputs=[i2v_video_output, i2v_status],
                )

            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # TAB 3: Text → Image Only
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━
            with gr.TabItem("🎨 Text → Image", id="text2image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 🎨 Generate Conditioning Image Only")

                        t2i_preset = gr.Dropdown(
                            label="🎯 Load Preset",
                            choices=preset_names,
                            value="🎬 Main Cinematic",
                        )

                        t2i_prompt = gr.Textbox(
                            label="✨ Prompt",
                            value=PromptTemplates.MAIN_PROMPT,
                            lines=5,
                        )
                        t2i_negative = gr.Textbox(
                            label="🚫 Negative Prompt",
                            value=PromptTemplates.NEGATIVE_PROMPT,
                            lines=3,
                        )

                        with gr.Row():
                            t2i_width = gr.Slider(512, 1536, value=1024, step=64,
                                                  label="Width")
                            t2i_height = gr.Slider(512, 1536, value=576, step=64,
                                                   label="Height")
                        with gr.Row():
                            t2i_steps = gr.Slider(10, 50, value=35, step=1,
                                                  label="Steps")
                            t2i_cfg = gr.Slider(1.0, 15.0, value=7.5, step=0.5,
                                                label="CFG Scale")
                        t2i_seed = gr.Number(label="🎲 Seed", value=-1, precision=0)

                        t2i_btn = gr.Button(
                            "🎨 Generate Image",
                            variant="primary",
                            elem_classes=["generate-btn"],
                            size="lg",
                        )

                    with gr.Column(scale=1):
                        gr.Markdown("### 🖥️ Output")
                        t2i_output = gr.Image(label="Generated Image", type="pil")
                        t2i_status = gr.Textbox(label="📊 Status", interactive=False)

                t2i_preset.change(
                    fn=load_preset,
                    inputs=[t2i_preset],
                    outputs=[t2i_prompt, t2i_negative],
                )

                t2i_btn.click(
                    fn=generate_image_only,
                    inputs=[
                        t2i_prompt, t2i_negative,
                        t2i_width, t2i_height, t2i_steps, t2i_cfg, t2i_seed,
                    ],
                    outputs=[t2i_output, t2i_status],
                )

            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # TAB 4: Prompt Library
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━
            with gr.TabItem("📚 Prompt Library", id="library"):
                gr.Markdown("## 📚 Cinematic Prompt Library")
                gr.Markdown("Pre-engineered prompts optimized for viral AI video content.")

                gr.Markdown("### 🎬 Main Cinematic Prompt")
                gr.Textbox(value=PromptTemplates.MAIN_PROMPT, lines=4,
                           interactive=False, show_copy_button=True)

                gr.Markdown("### 🌙 Premium Viral Prompt")
                gr.Textbox(value=PromptTemplates.PREMIUM_PROMPT, lines=4,
                           interactive=False, show_copy_button=True)

                gr.Markdown("### 🎥 Camera Motion")
                gr.Textbox(value=PromptTemplates.CAMERA_MOTION, lines=2,
                           interactive=False, show_copy_button=True)

                gr.Markdown("### ✨ Visual Effects")
                gr.Textbox(value=PromptTemplates.EFFECTS, lines=2,
                           interactive=False, show_copy_button=True)

                gr.Markdown("### 🚫 Negative Prompt")
                gr.Textbox(value=PromptTemplates.NEGATIVE_PROMPT, lines=3,
                           interactive=False, show_copy_button=True)

                gr.Markdown("---")
                gr.Markdown("### 🎭 Bonus Variations")
                for name, prompt in PromptTemplates.VARIATIONS.items():
                    gr.Markdown(f"#### {name}")
                    gr.Textbox(value=prompt, lines=3, interactive=False,
                               show_copy_button=True)

            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # TAB 5: System Info
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━
            with gr.TabItem("⚙️ System Info", id="system"):
                gr.Markdown("## ⚙️ System Information")

                sys_info = gr.Textbox(
                    label="System Details",
                    value=get_system_info(),
                    lines=8,
                    interactive=False,
                    elem_classes=["system-info"],
                )

                refresh_btn = gr.Button("🔄 Refresh", size="sm")
                refresh_btn.click(fn=get_system_info, outputs=[sys_info])

                gr.Markdown("""
                ### 📋 Requirements
                | Component | Minimum | Recommended |
                |-----------|---------|-------------|
                | GPU | NVIDIA 8GB VRAM | NVIDIA 16GB+ VRAM |
                | RAM | 16 GB | 32 GB |
                | Disk | 30 GB free | 50 GB free |
                | CUDA | 11.8+ | 12.1+ |
                | Python | 3.9+ | 3.10+ |

                ### 📐 Recommended Settings
                | Parameter | Value | Description |
                |-----------|-------|-------------|
                | Duration | 6 seconds | ~25 frames at 24fps |
                | Resolution | 1024×576 | SVD native resolution |
                | Image CFG | 7.0-9.0 | Prompt adherence |
                | Image Steps | 30-40 | Quality vs speed |
                | Video Steps | 25-30 | Motion quality |
                | Motion Strength | 100-150 | Amount of movement |
                """)

        # ── Footer ──
        gr.HTML("""
        <div class="app-footer">
            🌙 MoonBaby AI — Cinematic Video Generator<br>
            Powered by Stable Diffusion XL + Stable Video Diffusion<br>
            Compatible with: Stable Diffusion Video • Wan 2.1 • Kling • Hunyuan Video • LTX Video
        </div>
        """)

    return app


# ╔══════════════════════════════════════╗
# ║  MAIN ENTRY POINT                    ║
# ╚══════════════════════════════════════╝

if __name__ == "__main__":
    print("""
    ╔═══════════════════════════════════════════════╗
    ║  🌙  MoonBaby AI — Video Generation Studio    ║
    ║  ─────────────────────────────────────────    ║
    ║  Text → Image → Video Pipeline                ║
    ║  Powered by SDXL + Stable Video Diffusion     ║
    ╚═══════════════════════════════════════════════╝
    """)

    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
        show_error=True,
    )
