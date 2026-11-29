import numpy as np
from PIL import ImageColor

from posture_companion.posture import Landmark
from posture_companion.preview import PREVIEW_BACKGROUND, render_preview
from posture_companion.vision import VisionResult


class PrivateCameraFrame:
    shape = (80, 100, 3)

    def __getitem__(self, key):
        raise AssertionError("Skeleton preview tried to access camera pixels")


def test_skeleton_preview_draws_detected_joints_without_reading_pixels():
    landmarks = {11: Landmark(0.25, 0.5), 12: Landmark(0.75, 0.5)}
    image = render_preview(
        VisionResult(PrivateCameraFrame(), landmarks, 0),
        skeleton_only=True,
        baseline_head_y=0.2,
    )
    assert image.size == (100, 80)
    assert image.getpixel((50, 40)) == ImageColor.getrgb("#62D8AB")
    assert image.getpixel((0, 16)) == ImageColor.getrgb(PREVIEW_BACKGROUND)


def test_skeleton_preview_is_blank_without_landmarks():
    image = render_preview(VisionResult(PrivateCameraFrame(), None, 0), skeleton_only=True)
    assert image.getcolors() == [(8000, ImageColor.getrgb(PREVIEW_BACKGROUND))]


def test_camera_preview_retains_real_pixels_and_adds_overlay():
    landmarks = {11: Landmark(0.25, 0.5), 12: Landmark(0.75, 0.5)}
    frame = np.empty((80, 100, 3), dtype=np.uint8)
    frame[:] = (186, 186, 240)
    image = render_preview(VisionResult(frame, landmarks, 0), skeleton_only=False)
    assert image.getpixel((0, 0)) == ImageColor.getrgb("#F0BABA")
    assert image.getpixel((50, 40)) == ImageColor.getrgb("#62D8AB")
