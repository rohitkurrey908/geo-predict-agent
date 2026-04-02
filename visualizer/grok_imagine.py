"""
Grok Imagine via fal.ai — text-to-image + text-to-video.
xAI models: xai/grok-imagine-image, xai/grok-imagine-video/text-to-video
"""
from __future__ import annotations

import logging
import os
from typing import Any

import config

logger = logging.getLogger(__name__)

FAL_IMAGE_MODEL = "xai/grok-imagine-image"
FAL_VIDEO_MODEL = "xai/grok-imagine-video/text-to-video"


def _ensure_fal_key() -> bool:
    key = config.FAL_KEY
    if key:
        os.environ["FAL_KEY"] = key
        return True
    logger.warning("FAL_KEY missing — visual generation disabled.")
    return False


def generate_image(prompt: str, aspect_ratio: str = "16:9") -> str | None:
    """Returns hosted image URL or None."""
    if not _ensure_fal_key():
        return None
    try:
        import fal_client

        result: dict[str, Any] = fal_client.subscribe(
            FAL_IMAGE_MODEL,
            arguments={
                "prompt": prompt[:4000],
                "num_images": 1,
                "aspect_ratio": aspect_ratio,
                "output_format": "jpeg",
            },
        )
        images = result.get("images") or []
        if images and isinstance(images[0], dict):
            return images[0].get("url")
        return None
    except Exception as e:
        logger.exception("fal image error: %s", e)
        return None


def generate_video(
    prompt: str,
    duration_sec: int = 6,
    aspect_ratio: str = "16:9",
    resolution: str = "720p",
) -> str | None:
    """Returns hosted mp4 URL or None."""
    if not _ensure_fal_key():
        return None
    try:
        import fal_client

        result: dict[str, Any] = fal_client.subscribe(
            FAL_VIDEO_MODEL,
            arguments={
                "prompt": prompt[:4000],
                "duration": max(4, min(int(duration_sec), 12)),
                "aspect_ratio": aspect_ratio,
                "resolution": resolution,
            },
        )
        video = result.get("video")
        if isinstance(video, dict):
            return video.get("url")
        return None
    except Exception as e:
        logger.exception("fal video error: %s", e)
        return None


def generate_photo_and_video(
    image_prompt: str,
    video_prompt: str,
) -> tuple[str | None, str | None]:
    """
    Sequential generation — हर prediction के लिए 1 image + 1 short video.
    """
    img = generate_image(image_prompt)
    vid = generate_video(video_prompt, duration_sec=6)
    return img, vid
