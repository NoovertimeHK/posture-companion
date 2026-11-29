from __future__ import annotations

from math import isfinite

from PIL import Image, ImageDraw

from .vision import VisionResult


PREVIEW_BACKGROUND = "#101522"
POSE_EDGES = (
    (0, 7), (0, 8), (7, 11), (8, 12),
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
)
POSE_JOINTS = frozenset(joint for edge in POSE_EDGES for joint in edge)


def render_preview(
    vision: VisionResult,
    *,
    skeleton_only: bool,
    needs_attention: bool = False,
    baseline_head_y: float | None = None,
) -> Image.Image:
    height, width = vision.frame_bgr.shape[:2]
    if skeleton_only:
        # Use the frame dimensions, never its pixels, in this mode.
        image = Image.new("RGB", (width, height), PREVIEW_BACKGROUND)
    else:
        image = Image.fromarray(vision.frame_bgr[:, :, ::-1])

    points = {
        index: (round(point.x * (width - 1)), round(point.y * (height - 1)))
        for index, point in (vision.landmarks or {}).items()
        if index in POSE_JOINTS
        and point.visibility >= 0.5
        and 0 <= point.x <= 1
        and 0 <= point.y <= 1
    }
    if not points:
        return image

    draw = ImageDraw.Draw(image)
    if not skeleton_only and baseline_head_y is not None and isfinite(baseline_head_y):
        y = round(baseline_head_y * (height - 1))
        draw.line((0, y, width - 1, y), fill="#3CBEF5", width=2)

    color = "#FF826E" if needs_attention else "#62D8AB"
    for start, end in POSE_EDGES:
        if start in points and end in points:
            draw.line((points[start], points[end]), fill=color, width=4)
    for x, y in points.values():
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline=PREVIEW_BACKGROUND)
    return image
