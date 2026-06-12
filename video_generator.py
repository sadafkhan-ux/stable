# ============================================
# 🌙 MoonBaby AI - Video Generation Engine
# Core pipeline: Text → Image → Video
# ============================================

import os
import gc
import time
import logging
from pathlib import Path
from typing import Optional, Tuple

import torch
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# GPU / Device Detection
# ──────────────────────────────────────────────

def get_device() -> torch.device:
    """Detect best available device."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_mem / (1024**3)
        logger.info(f"🚀 GPU detected: {gpu_name} ({vram:.1f} GB VRAM)")
        return torch.device("cuda")
    else:
        logger.warning("⚠️  No GPU detected. Using CPU (will be very slow).")
        return torch.device("cpu")


def get_dtype(device: torch.device) -> torch.dtype:
    """Select optimal dtype for device."""
    if device.type == "cuda":
        if torch.cuda.get_device_capability(0)[0] >= 8:
            return torch.bfloat16  # Ampere+ GPUs
        return torch.float16
    return torch.float32


def flush_memory():
    """Free GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ──────────────────────────────────────────────
# Stage 1: Text → Image (SDXL)
# ──────────────────────────────────────────────

class TextToImageGenerator:
    """
    Generates high-quality images from text prompts using
    Stable Diffusion XL (SDXL).
    """

    MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
    REFINER_ID = "stabilityai/stable-diffusion-xl-refiner-1.0"

    def __init__(self, device: Optional[torch.device] = None,
                 use_refiner: bool = False):
        self.device = device or get_device()
        self.dtype = get_dtype(self.device)
        self.use_refiner = use_refiner
        self.pipe = None
        self.refiner = None

    def load_model(self, progress_callback=None):
        """Load SDXL model (downloads on first run ~6.5 GB)."""
        from diffusers import StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline

        if progress_callback:
            progress_callback(0.1, "📥 Loading SDXL base model...")

        logger.info(f"Loading SDXL from {self.MODEL_ID}...")
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            self.MODEL_ID,
            torch_dtype=self.dtype,
            variant="fp16" if self.dtype != torch.float32 else None,
            use_safetensors=True,
        )
        self.pipe.to(self.device)

        # Enable memory optimizations
        if self.device.type == "cuda":
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                logger.info("✅ xformers enabled")
            except Exception:
                self.pipe.enable_attention_slicing()
                logger.info("✅ Attention slicing enabled (xformers not available)")

        # Optional refiner for even higher quality
        if self.use_refiner:
            if progress_callback:
                progress_callback(0.3, "📥 Loading SDXL refiner...")
            self.refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                self.REFINER_ID,
                torch_dtype=self.dtype,
                variant="fp16" if self.dtype != torch.float32 else None,
                use_safetensors=True,
            )
            self.refiner.to(self.device)

        if progress_callback:
            progress_callback(0.5, "✅ SDXL loaded successfully!")

        logger.info("✅ Text-to-Image model ready.")

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 576,
        num_inference_steps: int = 35,
        guidance_scale: float = 7.5,
        seed: int = -1,
        progress_callback=None,
    ) -> Image.Image:
        """Generate image from text prompt."""
        if self.pipe is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Handle seed
        generator = None
        if seed >= 0:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            seed = int(torch.randint(0, 2**32 - 1, (1,)).item())
            generator = torch.Generator(device=self.device).manual_seed(seed)

        logger.info(f"🎨 Generating image (seed={seed}, {width}x{height})...")
        if progress_callback:
            progress_callback(0.55, f"🎨 Generating image (seed: {seed})...")

        # Stage 1: Base generation
        if self.use_refiner and self.refiner is not None:
            # Use denoising_end for handoff to refiner
            image = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                denoising_end=0.8,
                output_type="latent",
            ).images[0]

            if progress_callback:
                progress_callback(0.7, "✨ Refining image quality...")

            image = self.refiner(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=image[None, :],
                num_inference_steps=num_inference_steps,
                denoising_start=0.8,
                generator=generator,
            ).images[0]
        else:
            image = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            ).images[0]

        if progress_callback:
            progress_callback(0.8, "✅ Image generated!")

        logger.info("✅ Image generation complete.")
        return image

    def unload(self):
        """Unload model from memory."""
        del self.pipe
        del self.refiner
        self.pipe = None
        self.refiner = None
        flush_memory()


# ──────────────────────────────────────────────
# Stage 2: Image → Video (SVD)
# ──────────────────────────────────────────────

class ImageToVideoGenerator:
    """
    Generates video from a conditioning image using
    Stable Video Diffusion (SVD-XT).
    """

    MODEL_ID = "stabilityai/stable-video-diffusion-img2vid-xt"

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or get_device()
        self.dtype = get_dtype(self.device)
        self.pipe = None

    def load_model(self, progress_callback=None):
        """Load SVD model (downloads on first run ~9 GB)."""
        from diffusers import StableVideoDiffusionPipeline

        if progress_callback:
            progress_callback(0.1, "📥 Loading Stable Video Diffusion...")

        logger.info(f"Loading SVD from {self.MODEL_ID}...")
        self.pipe = StableVideoDiffusionPipeline.from_pretrained(
            self.MODEL_ID,
            torch_dtype=self.dtype,
            variant="fp16" if self.dtype != torch.float32 else None,
        )
        self.pipe.to(self.device)

        # Memory optimizations
        if self.device.type == "cuda":
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                self.pipe.enable_attention_slicing()

            # Enable model CPU offloading for lower VRAM GPUs
            vram = torch.cuda.get_device_properties(0).total_mem / (1024**3)
            if vram < 16:
                logger.info("📦 Enabling sequential CPU offload (< 16GB VRAM)")
                self.pipe.enable_sequential_cpu_offload()

        if progress_callback:
            progress_callback(0.5, "✅ SVD loaded successfully!")

        logger.info("✅ Image-to-Video model ready.")

    def generate(
        self,
        image: Image.Image,
        num_frames: int = 25,
        fps: int = 24,
        motion_bucket_id: int = 127,
        noise_aug_strength: float = 0.02,
        num_inference_steps: int = 30,
        decode_chunk_size: int = 8,
        seed: int = -1,
        progress_callback=None,
    ) -> list:
        """Generate video frames from conditioning image."""
        if self.pipe is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Prepare conditioning image (SVD expects 1024x576)
        image = image.resize((1024, 576), Image.Resampling.LANCZOS)

        # Handle seed
        generator = None
        if seed >= 0:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            seed = int(torch.randint(0, 2**32 - 1, (1,)).item())
            generator = torch.Generator(device=self.device).manual_seed(seed)

        logger.info(f"🎬 Generating {num_frames} video frames (seed={seed})...")
        if progress_callback:
            progress_callback(0.6, f"🎬 Generating {num_frames} frames...")

        frames = self.pipe(
            image=image,
            num_frames=num_frames,
            fps=fps,
            motion_bucket_id=motion_bucket_id,
            noise_aug_strength=noise_aug_strength,
            num_inference_steps=num_inference_steps,
            decode_chunk_size=decode_chunk_size,
            generator=generator,
        ).frames[0]

        if progress_callback:
            progress_callback(0.95, "✅ Video frames generated!")

        logger.info(f"✅ Generated {len(frames)} frames.")
        return frames

    def unload(self):
        """Unload model from memory."""
        del self.pipe
        self.pipe = None
        flush_memory()


# ──────────────────────────────────────────────
# Video Export Utilities
# ──────────────────────────────────────────────

def export_video(
    frames: list,
    output_path: str,
    fps: int = 24,
    quality: int = 8,
) -> str:
    """Export frames to MP4 video file."""
    import imageio

    output_path = str(Path(output_path).with_suffix(".mp4"))
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    logger.info(f"💾 Exporting video to {output_path}...")

    # Convert PIL images to numpy arrays
    np_frames = []
    for frame in frames:
        if isinstance(frame, Image.Image):
            np_frames.append(np.array(frame))
        elif isinstance(frame, np.ndarray):
            np_frames.append(frame)

    writer = imageio.get_writer(
        output_path,
        fps=fps,
        codec="libx264",
        quality=quality,
        pixelformat="yuv420p",
        macro_block_size=1,
    )

    for frame in np_frames:
        writer.append_data(frame)

    writer.close()
    logger.info(f"✅ Video saved: {output_path}")
    return output_path


def export_gif(
    frames: list,
    output_path: str,
    fps: int = 12,
) -> str:
    """Export frames to animated GIF."""
    output_path = str(Path(output_path).with_suffix(".gif"))
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    pil_frames = []
    for frame in frames:
        if isinstance(frame, Image.Image):
            pil_frames.append(frame)
        elif isinstance(frame, np.ndarray):
            pil_frames.append(Image.fromarray(frame))

    duration = int(1000 / fps)
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )

    logger.info(f"✅ GIF saved: {output_path}")
    return output_path


# ──────────────────────────────────────────────
# Full Pipeline: Text → Image → Video
# ──────────────────────────────────────────────

class MoonBabyPipeline:
    """
    Complete text-to-video pipeline combining SDXL + SVD.

    Usage:
        pipeline = MoonBabyPipeline()
        pipeline.load_models()
        video_path = pipeline.generate(prompt, negative_prompt)
    """

    def __init__(self, output_dir: str = "outputs"):
        self.device = get_device()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.text_to_image = TextToImageGenerator(self.device)
        self.image_to_video = ImageToVideoGenerator(self.device)
        self._models_loaded = False

    def load_models(self, progress_callback=None):
        """Load all models."""
        self.text_to_image.load_model(progress_callback)
        self.image_to_video.load_model(progress_callback)
        self._models_loaded = True

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        image_width: int = 1024,
        image_height: int = 576,
        image_steps: int = 35,
        image_cfg: float = 7.5,
        video_frames: int = 25,
        video_fps: int = 24,
        video_steps: int = 30,
        motion_strength: int = 127,
        seed: int = -1,
        export_format: str = "mp4",
        progress_callback=None,
    ) -> Tuple[str, Image.Image]:
        """
        Full pipeline: Text → Image → Video.

        Returns:
            Tuple of (video_path, conditioning_image)
        """
        if not self._models_loaded:
            self.load_models(progress_callback)

        timestamp = int(time.time())

        # Stage 1: Generate conditioning image
        if progress_callback:
            progress_callback(0.1, "🎨 Stage 1: Generating conditioning image...")

        image = self.text_to_image.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=image_width,
            height=image_height,
            num_inference_steps=image_steps,
            guidance_scale=image_cfg,
            seed=seed,
            progress_callback=progress_callback,
        )

        # Save conditioning image
        image_path = self.output_dir / f"frame_{timestamp}.png"
        image.save(str(image_path))
        logger.info(f"💾 Conditioning image saved: {image_path}")

        # Stage 2: Generate video from image
        if progress_callback:
            progress_callback(0.5, "🎬 Stage 2: Generating video frames...")

        frames = self.image_to_video.generate(
            image=image,
            num_frames=video_frames,
            fps=video_fps,
            motion_bucket_id=motion_strength,
            num_inference_steps=video_steps,
            seed=seed,
            progress_callback=progress_callback,
        )

        # Export video
        if progress_callback:
            progress_callback(0.95, "💾 Exporting video...")

        video_path = str(self.output_dir / f"video_{timestamp}")
        if export_format == "gif":
            video_path = export_gif(frames, video_path, fps=video_fps)
        else:
            video_path = export_video(frames, video_path, fps=video_fps)

        if progress_callback:
            progress_callback(1.0, "🎉 Video generation complete!")

        return video_path, image

    def generate_from_image(
        self,
        image: Image.Image,
        video_frames: int = 25,
        video_fps: int = 24,
        video_steps: int = 30,
        motion_strength: int = 127,
        seed: int = -1,
        export_format: str = "mp4",
        progress_callback=None,
    ) -> str:
        """Generate video from an existing image (skip text-to-image stage)."""
        if self.image_to_video.pipe is None:
            self.image_to_video.load_model(progress_callback)

        timestamp = int(time.time())

        if progress_callback:
            progress_callback(0.3, "🎬 Generating video from image...")

        frames = self.image_to_video.generate(
            image=image,
            num_frames=video_frames,
            fps=video_fps,
            motion_bucket_id=motion_strength,
            num_inference_steps=video_steps,
            seed=seed,
            progress_callback=progress_callback,
        )

        video_path = str(self.output_dir / f"video_{timestamp}")
        if export_format == "gif":
            video_path = export_gif(frames, video_path, fps=video_fps)
        else:
            video_path = export_video(frames, video_path, fps=video_fps)

        if progress_callback:
            progress_callback(1.0, "🎉 Video generation complete!")

        return video_path

    def unload_all(self):
        """Unload all models and free memory."""
        self.text_to_image.unload()
        self.image_to_video.unload()
        self._models_loaded = False
        logger.info("🧹 All models unloaded.")
