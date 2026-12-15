import cv2
import numpy as np

MODEL_FPS = 25
MIN_SECONDS = 1.0  # clips shorter than ~1 s are unreliable


def retime_to_fps(frames, fps=MODEL_FPS):
    """frames: list of (timestamp, gray image). Returns images at exactly `fps`,
    so speech in the clip moves at its real speed whatever the camera delivered."""
    if len(frames) < 2:
        return [f for _, f in frames]
    t0 = frames[0][0]
    times = np.array([t - t0 for t, _ in frames])
    n_out = max(int(round(times[-1] * fps)), 1)
    out = []
    j = 0
    for k in range(n_out):
        t = k / fps
        while j + 1 < len(times) and abs(times[j + 1] - t) <= abs(times[j] - t):
            j += 1
        out.append(frames[j][1])
    return out


def write_clip(images, path, fps=MODEL_FPS):
    h, w = images[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h), False)
    try:
        if not vw.isOpened():
            raise OSError(f"Cannot create video at {path}. Check the folder and MP4 codec.")
        for im in images:
            vw.write(im)
    finally:
        vw.release()
