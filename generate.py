# ============================================
# 🌙 MoonBaby AI - Standalone CLI Script
# Run without Gradio UI for quick generation
# ============================================
# Usage:
#   python generate.py                           # Use default main prompt
#   python generate.py --preset premium          # Use premium viral prompt
#   python generate.py --prompt "your prompt"    # Custom prompt
#   python generate.py --image path/to/image.png # Image-to-video only
# ============================================

import argparse
import sys
import time
import logging

from prompts import PromptTemplates
from video_generator import MoonBabyPipeline, get_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)s │ %(message)s",
    datefmt="%H:%M:%S",
)


def main():
    parser = argparse.ArgumentParser(
        description="🌙 MoonBaby AI — Cinematic Video Generator (CLI)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python generate.py                                  # Default cinematic prompt
  python generate.py --preset premium                 # Premium viral prompt
  python generate.py --prompt "A cat on mars..."      # Custom prompt
  python generate.py --image hero.png                 # Animate an image
  python generate.py --image-only                     # Generate image only
  python generate.py --seed 42 --steps 40             # Custom settings
        """,
    )

    # Prompt options
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument(
        "--prompt", type=str, default=None,
        help="Custom text prompt for generation",
    )
    prompt_group.add_argument(
        "--preset", type=str, default="main",
        choices=["main", "premium", "explorer", "saturn", "star", "rocket"],
        help="Use a preset prompt (default: main)",
    )
    prompt_group.add_argument(
        "--image", type=str, default=None,
        help="Path to image for image-to-video (skips text-to-image)",
    )

    # Generation settings
    parser.add_argument("--negative", type=str, default=None,
                        help="Custom negative prompt")
    parser.add_argument("--width", type=int, default=1024,
                        help="Image width (default: 1024)")
    parser.add_argument("--height", type=int, default=576,
                        help="Image height (default: 576)")
    parser.add_argument("--steps", type=int, default=35,
                        help="Image generation steps (default: 35)")
    parser.add_argument("--cfg", type=float, default=7.5,
                        help="Image CFG scale (default: 7.5)")
    parser.add_argument("--frames", type=int, default=25,
                        help="Number of video frames (default: 25)")
    parser.add_argument("--fps", type=int, default=24,
                        help="Video FPS (default: 24)")
    parser.add_argument("--video-steps", type=int, default=30,
                        help="Video generation steps (default: 30)")
    parser.add_argument("--motion", type=int, default=127,
                        help="Motion strength 1-255 (default: 127)")
    parser.add_argument("--seed", type=int, default=-1,
                        help="Random seed (-1 for random)")
    parser.add_argument("--format", type=str, default="mp4",
                        choices=["mp4", "gif"],
                        help="Output format (default: mp4)")
    parser.add_argument("--output", type=str, default="outputs",
                        help="Output directory (default: outputs)")
    parser.add_argument("--image-only", action="store_true",
                        help="Generate conditioning image only (no video)")

    args = parser.parse_args()

    # ── Resolve Prompt ──
    preset_map = {
        "main": PromptTemplates.MAIN_PROMPT,
        "premium": PromptTemplates.PREMIUM_PROMPT,
        "explorer": PromptTemplates.VARIATIONS.get("🌌 Space Explorer", ""),
        "saturn": PromptTemplates.VARIATIONS.get("🪐 Saturn Ring Ride", ""),
        "star": PromptTemplates.VARIATIONS.get("🌠 Star Catcher", ""),
        "rocket": PromptTemplates.VARIATIONS.get("🚀 First Launch", ""),
    }

    if args.image:
        # Image-to-video mode
        prompt = None
    elif args.prompt:
        prompt = args.prompt
    else:
        prompt = preset_map.get(args.preset, PromptTemplates.MAIN_PROMPT)

    negative_prompt = args.negative or PromptTemplates.NEGATIVE_PROMPT

    # ── Print Configuration ──
    print()
    print("╔═══════════════════════════════════════════════╗")
    print("║  🌙  MoonBaby AI — CLI Generator              ║")
    print("╚═══════════════════════════════════════════════╝")
    print()

    device = get_device()
    print(f"  Device:          {device}")
    print(f"  Output:          {args.output}/")
    print(f"  Format:          {args.format}")
    print(f"  Seed:            {args.seed}")
    print()

    if args.image:
        print(f"  Mode:            Image → Video")
        print(f"  Input Image:     {args.image}")
    elif args.image_only:
        print(f"  Mode:            Text → Image only")
    else:
        print(f"  Mode:            Text → Image → Video")

    print(f"  Image Size:      {args.width}×{args.height}")
    print(f"  Image Steps:     {args.steps}")
    print(f"  Image CFG:       {args.cfg}")
    print(f"  Video Frames:    {args.frames}")
    print(f"  Video FPS:       {args.fps}")
    print(f"  Video Steps:     {args.video_steps}")
    print(f"  Motion:          {args.motion}")
    print()

    if prompt:
        display_prompt = prompt[:100] + "..." if len(prompt) > 100 else prompt
        print(f"  Prompt:          {display_prompt}")
    print()

    # ── Generate ──
    start_time = time.time()
    pipeline = MoonBabyPipeline(output_dir=args.output)

    try:
        if args.image:
            # Image-to-video
            from PIL import Image
            input_img = Image.open(args.image)
            print("🎬 Starting Image → Video generation...")

            video_path = pipeline.generate_from_image(
                image=input_img,
                video_frames=args.frames,
                video_fps=args.fps,
                video_steps=args.video_steps,
                motion_strength=args.motion,
                seed=args.seed,
                export_format=args.format,
            )
            elapsed = time.time() - start_time
            print(f"\n🎉 Done! Video saved: {video_path}")
            print(f"⏱️  Total time: {elapsed:.1f}s")

        elif args.image_only:
            # Text-to-image only
            print("🎨 Starting Text → Image generation...")
            pipeline.text_to_image.load_model()
            image = pipeline.text_to_image.generate(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=args.width,
                height=args.height,
                num_inference_steps=args.steps,
                guidance_scale=args.cfg,
                seed=args.seed,
            )
            timestamp = int(time.time())
            image_path = f"{args.output}/image_{timestamp}.png"
            image.save(image_path)
            elapsed = time.time() - start_time
            print(f"\n🎉 Done! Image saved: {image_path}")
            print(f"⏱️  Total time: {elapsed:.1f}s")

        else:
            # Full pipeline
            print("🚀 Starting Text → Image → Video generation...")

            video_path, cond_image = pipeline.generate(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image_width=args.width,
                image_height=args.height,
                image_steps=args.steps,
                image_cfg=args.cfg,
                video_frames=args.frames,
                video_fps=args.fps,
                video_steps=args.video_steps,
                motion_strength=args.motion,
                seed=args.seed,
                export_format=args.format,
            )
            elapsed = time.time() - start_time
            print(f"\n🎉 Done! Video saved: {video_path}")
            print(f"⏱️  Total time: {elapsed:.1f}s")

    except KeyboardInterrupt:
        print("\n\n⛔ Generation cancelled by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        logging.exception("Generation failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
