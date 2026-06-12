# ============================================
# 🌙 MoonBaby AI - Prompt Templates
# Pre-engineered cinematic prompts for viral AI videos
# ============================================

class PromptTemplates:
    """All cinematic prompt templates for AI video generation."""

    # ──────────────────────────────────────
    # 🎬 Main Cinematic Prompt
    # ──────────────────────────────────────
    MAIN_PROMPT = (
        "A cute 1-year-old baby astronaut happily walking and laughing on the "
        "surface of the moon, holding a tiny glowing moon rock in his hands, "
        "realistic baby face, adorable smile, fluffy space suit, moon dust "
        "floating with every step, Earth visible in the background, magical "
        "cosmic lighting, cinematic camera movement, ultra realistic, "
        "photorealistic skin details, volumetric lighting, soft shadows, "
        "breathtaking space environment, highly detailed lunar landscape, "
        "sparkling stars, emotional and heartwarming atmosphere, Pixar-quality "
        "storytelling, Hollywood VFX, shallow depth of field, dynamic "
        "reflections on helmet, smooth motion, masterpiece, 8K quality, "
        "cinematic color grading, award-winning visual effects."
    )

    # ──────────────────────────────────────
    # 🌙 Premium Viral Prompt
    # ──────────────────────────────────────
    PREMIUM_PROMPT = (
        "A laughing baby astronaut discovers a glowing crystal on the moon, "
        "kneels down and picks it up, the crystal illuminates the baby's face "
        "with magical blue light, moon dust swirls around, Earth slowly rises "
        "in the background, cinematic orbit camera, emotional wonder and "
        "curiosity, photorealistic, ultra detailed, Hollywood sci-fi fantasy, "
        "8K masterpiece, volumetric lighting, award-winning animation quality."
    )

    # ──────────────────────────────────────
    # 🎥 Camera Motion Prompt
    # ──────────────────────────────────────
    CAMERA_MOTION = (
        "Slow cinematic dolly-in shot, slight orbit around the baby, gentle "
        "camera shake, smooth movement, professional movie camera, 24fps film look."
    )

    # ──────────────────────────────────────
    # ✨ Effects Prompt
    # ──────────────────────────────────────
    EFFECTS = (
        "Floating moon dust particles, subtle lens flares, glowing reflections, "
        "atmospheric space particles, realistic lighting transitions."
    )

    # ──────────────────────────────────────
    # 🚫 Negative Prompt
    # ──────────────────────────────────────
    NEGATIVE_PROMPT = (
        "blurry, low quality, deformed face, extra fingers, extra limbs, "
        "duplicate baby, bad anatomy, distorted body, watermark, text, logo, "
        "cropped, noisy, low resolution, oversaturated colors, cartoon, ugly "
        "face, artifacts, flickering, jittery motion, nsfw, nude, violence."
    )

    # ──────────────────────────────────────
    # 📦 Extra Prompt Variations
    # ──────────────────────────────────────
    VARIATIONS = {
        "🌌 Space Explorer": (
            "A tiny baby astronaut floating in zero gravity inside a space station, "
            "reaching for colorful floating bubbles, Earth visible through a large "
            "window, warm interior lighting, photorealistic, cinematic, 8K, "
            "volumetric light rays, emotional, heartwarming, Pixar quality."
        ),
        "🪐 Saturn Ring Ride": (
            "An adorable baby astronaut sitting on the rings of Saturn, legs dangling, "
            "looking at a tiny toy rocket, cosmic nebula background, magical glow, "
            "ultra realistic, cinematic color grading, 8K masterpiece, Hollywood VFX, "
            "soft bokeh, volumetric lighting."
        ),
        "🌠 Star Catcher": (
            "A cute baby astronaut standing on a tiny asteroid, reaching up to catch "
            "a falling star, starlight illuminating the baby's face, cosmic dust trail, "
            "deep space background with colorful nebulas, photorealistic, cinematic, "
            "8K quality, emotional atmosphere, award-winning visual effects."
        ),
        "🚀 First Launch": (
            "A baby astronaut sitting inside a tiny colorful rocket ship on the launch "
            "pad, countdown smoke rising, excited expression, mission control in "
            "background, golden hour lighting, cinematic camera dolly, photorealistic, "
            "8K, Hollywood quality, volumetric fog, lens flares."
        ),
    }

    @classmethod
    def get_full_prompt(cls, base_prompt: str, include_camera: bool = True,
                        include_effects: bool = True) -> str:
        """Combine base prompt with camera and effects."""
        parts = [base_prompt]
        if include_camera:
            parts.append(cls.CAMERA_MOTION)
        if include_effects:
            parts.append(cls.EFFECTS)
        return " ".join(parts)

    @classmethod
    def get_all_variation_names(cls) -> list:
        """Return all available variation names."""
        return list(cls.VARIATIONS.keys())

    @classmethod
    def get_variation(cls, name: str) -> str:
        """Get a specific variation prompt."""
        return cls.VARIATIONS.get(name, cls.MAIN_PROMPT)
