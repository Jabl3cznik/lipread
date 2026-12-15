"""Mouth crop and visual front-end while the person is still mouthing.

After the key press the reader used to write the clip to a file, decode it again, cut out
the mouth in every frame and run the visual front-end (3D convolution + ResNet) over all
frames, before the conformer and the sentence search: about 1 s of a 1.7-2.2 s reading.
None of that needs the whole clip:

* The clip's frames at 25 fps are picked from the camera's frames by time
  (lipread.recording.retime_to_fps); the pick of a frame never changes once later frames exist.
* The mouth crop of frame k uses the face points of frames k-6 .. k+6 (smoothed), with
  missing points filled in between found ones: it is final once a face was found in a frame
  at k+6 or later.
* The front-end's output for frame k uses the crops of frames k-2 .. k+2 (a 3D convolution
  5 frames deep, then a 2D network per frame).

So a background thread (LiveEncoder) crops frames and runs the front-end in chunks while
recording, with the same arithmetic as the reader's own (pipelines/detectors/mediapipe/
video_process.py, the same front-end with 2 frames of real context on each side of a
chunk); after the key press only the last ~8 frames, the conformer and the search are left.

Differences from reading the written clip: the crops come from the recorded gray frames
themselves, not from the clip after it was compressed to mp4 and decoded again (measured
for words wrong in tools/bench/turbo.py), and the chunked front-end rounds differently in
the last digits. Faces turned far enough to be turned back to the front, recordings where
no face is found, or a crop that fails all fall back to the reader's normal path.
"""
import threading

import numpy as np
import torch

CONTEXT = 2          # front-end: frames needed on each side (3D convolution 5 deep)
SMOOTH = 6           # mouth crop: face points smoothed over k-6 .. k+6
CHUNK = 8            # front-end run on at least this many new frames at a time
POLL = 0.05          # seconds between looks at new frames


def pick_frames(stamps, fps=25.0):
    """lipread.recording.retime_to_fps on timestamps only: index of the camera frame used for
    each output frame."""
    if len(stamps) < 2:
        return list(range(len(stamps)))
    t0 = stamps[0]
    times = [t - t0 for t in stamps]
    n_out = max(int(round(times[-1] * fps)), 1)
    out, j = [], 0
    for k in range(n_out):
        t = k / fps
        while j + 1 < len(times) and abs(times[j + 1] - t) <= abs(times[j] - t):
            j += 1
        out.append(j)
    return out


def interpolate(landmarks):
    """VideoProcess.interpolate_landmarks on a copy (None where no face was found)."""
    lms = list(landmarks)
    valid = [i for i, lm in enumerate(lms) if lm is not None]
    if not valid:
        return None
    for a, b in zip(valid, valid[1:]):
        if b - a > 1:
            d = lms[b] - lms[a]
            for i in range(1, b - a):
                lms[a + i] = lms[a] + i / float(b - a) * d
    lms[:valid[0]] = [lms[valid[0]]] * valid[0]
    lms[valid[-1]:] = [lms[valid[-1]]] * (len(lms) - valid[-1])
    return lms


def crop(vp, gray, lms, k, n):
    """VideoProcess.crop_patch for frame k of n (gray frame, interpolated face points)."""
    from pipelines.detectors.mediapipe.video_process import cut_patch
    wm = min(vp.window_margin // 2, k, n - 1 - k)
    smoothed = np.mean([lms[x] for x in range(k - wm, k + wm + 1)], axis=0)
    smoothed += lms[k].mean(axis=0) - smoothed.mean(axis=0)
    # gray in: the reader converts its RGB frames to gray first (the same pixels)
    frame, tl = vp.affine_transform(gray, smoothed, vp.reference, grayscale=False)
    return cut_patch(frame, tl[vp.start_idx:vp.stop_idx], vp.crop_height // 2, vp.crop_width // 2)


def crops_of(rec, grays, landmarks):
    """All mouth crops of a clip from its gray frames, as the reader makes them from the
    clip file (uint8, T x 96 x 96). Used for checks."""
    lms = interpolate(landmarks)
    vp = rec.pipe.dataloader.video_process
    return np.array([crop(vp, g, lms, k, len(grays)) for k, g in enumerate(grays)])


def to_input(rec, patches):
    """uint8 crops (t, 96, 96) -> the model's input (1, t, 88, 88), as dataloader.video_transform."""
    return rec.pipe.dataloader.video_transform(torch.as_tensor(np.asarray(patches)))


def front_end(rec, x):
    """Visual front-end of normalized frames (1, t, 88, 88) -> (t, 512)."""
    with torch.no_grad():
        return rec.model.encoder.frontend(x.unsqueeze(0).to(rec.device))[0]


def finish_encoder(rec, feats):
    """The rest of the encoder (embedding, conformer) on front-end features (t, 512): the
    same as rec.encode_video on the whole clip."""
    enc = rec.model.encoder
    with torch.no_grad():
        xs = feats.unsqueeze(0)
        xs = enc.embed(xs)
        xs, _ = enc.encoders(xs, None)
        if isinstance(xs, tuple):
            xs = xs[0]
        if enc.normalize_before:
            xs = enc.after_norm(xs)
    return xs[0]


class Recording:
    """The live state of one recording."""

    def __init__(self):
        self.lock = threading.Lock()
        self.stamps, self.grays, self.keys = [], [], []
        self.picked = []           # output frame -> camera frame (final ones only)
        self.patches = []          # uint8 crops of output frames 0 .. len-1
        self.x = None              # model input of those crops (1, t, 88, 88)
        self.feats = []            # front-end output chunks
        self.fe_done = 0           # output frames with front-end output
        self.failed = None
        self.recording = True


class LiveEncoder:
    """rec = start() when recording starts, add() each frame with its LiveFaces key,
    stop() when it ends, and finish(rec, ...) when the reader gets to it -> encoder output,
    or None (then read the clip as before). A new recording can start before the last one
    is finished (the reader may still be busy)."""

    def __init__(self, rec, faces):
        self.rec, self.faces = rec, faces
        self.vp = rec.pipe.dataloader.video_process
        self.wake = threading.Event()
        self.cur = None
        threading.Thread(target=self._run, daemon=True).start()

    # -- camera side -------------------------------------------------------------------
    def start(self):
        self.cur = Recording()
        return self.cur

    def add(self, stamp, gray, key):
        r = self.cur
        if r is not None and r.recording:
            with r.lock:
                r.stamps.append(stamp)
                r.grays.append(gray)
                r.keys.append(key)
            self.wake.set()

    def stop(self):
        """The recording ended: returns it (for finish), or None if there was none."""
        r, self.cur = self.cur, None
        if r is not None:
            r.recording = False
        return r

    # -- background work -----------------------------------------------------------------
    def _landmarks(self, keys):
        """Face points found so far for these keys (stops at the first not yet looked at)."""
        out = []
        with self.faces.lock:
            for k in keys:
                if k not in self.faces.found:
                    break
                out.append(self.faces.found[k])
        return out

    def _step(self, s, final=False, picked=None, landmarks=None):
        """Crop and run the front-end of recording s as far as is final now (or to the end)."""
        with s.lock:
            stamps, grays, keys = list(s.stamps), list(s.grays), list(s.keys)
        if final:
            n = len(picked)
            lms = interpolate(landmarks)
            if lms is None:
                raise RuntimeError("no face")
            upto = n
        else:
            picked = pick_frames(stamps)[:-2]  # the last picks may still move to newer frames
            raw = self._landmarks([keys[i] for i in picked])
            last = max((i for i, lm in enumerate(raw) if lm is not None), default=-1)
            upto = last - SMOOTH + 1  # frames 0 .. last-6 have all their (filled) points
            if upto <= len(s.patches):
                return False
            lms = interpolate(raw[:last + 1])
            n = None
        k0 = len(s.patches)
        if picked[:k0] != s.picked[:k0]:
            raise RuntimeError("frame pick changed")
        new = []
        for k in range(k0, upto):
            # n: the clip length; before the end, frame k <= last-6 never reaches the end
            new.append(crop(self.vp, grays[picked[k]], lms, k, n if n else k + SMOOTH + 1))
        if new:
            xn = to_input(self.rec, new)
            s.x = xn if s.x is None else torch.cat((s.x, xn), dim=1)
            s.patches.extend(new)
        s.picked = picked[:len(s.patches)]
        have = len(s.patches)
        end = have if final else have - CONTEXT
        if end - s.fe_done >= (1 if final else CHUNK):
            a = max(s.fe_done - CONTEXT, 0)
            b = have if final else end + CONTEXT
            f = front_end(self.rec, s.x[:, a:b])
            s.feats.append(f[s.fe_done - a:end - a])
            s.fe_done = end
        return True

    def _run(self):
        while True:
            self.wake.wait(POLL)
            self.wake.clear()
            s = self.cur
            if s is None or s.failed:
                continue
            try:
                # never at the same time as a reading (it shares the model); a reading of the
                # last utterance may hold it for a while - the crops then catch up afterwards
                with self.rec.lock:
                    self._step(s)
            except Exception as e:
                s.failed = str(e)

    # -- after the key press ---------------------------------------------------------------
    def finish(self, s, picked, landmarks, n_frames):
        """s: the recording (stop()); picked: camera frame of each clip frame (retime_to_fps);
        landmarks: their face points (LiveFaces.take); n_frames: camera frames the reader got
        (must be the ones recorded here). Returns the encoder output, or None to read the
        clip as before."""
        if s is None:
            return None
        s.recording = False
        try:
            if s.failed or landmarks is None or not picked or len(s.stamps) != n_frames:
                return None
            with self.rec.lock:
                self._step(s, final=True, picked=picked, landmarks=landmarks)
                if s.fe_done != len(picked):
                    return None
                return finish_encoder(self.rec, torch.cat(s.feats, dim=0))
        except Exception as e:
            s.failed = str(e)
            return None
