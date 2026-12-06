"""--listen: what the other person says, heard through the microphone and written down by a
local speech recognizer (faster-whisper), so the lip reader can use it as context.

Nothing is saved: the sound is kept in memory only until it has been written down. Your own
mouthing is silent, so what the microphone hears is the other person (or the room).

    l = Listener(lambda text: print("THEY:", text))
    l.start()           # background threads; l.stop() to end

Needs:  pip install -r requirements-listen.txt   (the Whisper model, ~150 MB, downloads once)
"""
import queue
import threading
import time

import numpy as np

RATE = 16000


def install_hint():
    return ("--listen needs extra packages: .venv\\Scripts\\python.exe -m pip install -r "
            "requirements-listen.txt")


class Listener:
    """Cuts the microphone sound into utterances (pauses of `pause` seconds), writes each down
    with Whisper and calls on_text(text). Quiet noise and Whisper's usual inventions on
    non-speech ("Thank you.") are dropped by its speech detector and confidence."""

    def __init__(self, on_text, model="base.en", device=None, pause=0.7, min_speech=0.4, max_len=15.0,
                 threads=2):
        self.on_text, self.model_name, self.device = on_text, model, device
        self.pause, self.min_speech, self.max_len, self.threads = pause, min_speech, max_len, threads
        self.blocks = queue.Queue()
        self.segments = queue.Queue()
        self.running = False
        self.model = None
        self.stream = None
        self.heard = 0

    # -- the recognizer ---------------------------------------------------------------
    def load(self):
        from faster_whisper import WhisperModel
        if self.model is None:
            self.model = WhisperModel(self.model_name, device="cpu", compute_type="int8", cpu_threads=self.threads)
        return self

    def transcribe(self, audio):
        """audio: float32 mono at 16 kHz -> text ('' when nothing was said)."""
        segs, _ = self.load().model.transcribe(audio, language="en", beam_size=1, vad_filter=True,
                                               condition_on_previous_text=False)
        keep = [s.text.strip() for s in segs if s.no_speech_prob < 0.6 and s.avg_logprob > -1.0]
        return " ".join(t for t in keep if t)

    def transcribe_file(self, path):
        from faster_whisper.audio import decode_audio
        return self.transcribe(decode_audio(path, sampling_rate=RATE))

    # -- live ---------------------------------------------------------------------------
    def start(self):
        import sounddevice as sd  # raises ImportError / OSError when missing (the app says how to install)
        self.load()
        self.running = True
        self.stream = sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=int(RATE * 0.1),
                                     device=self.device, callback=lambda d, n, t, s: self.blocks.put(d[:, 0].copy()))
        self.stream.start()
        threading.Thread(target=self._cut, daemon=True).start()
        threading.Thread(target=self._write, daemon=True).start()
        return self

    def stop(self):
        self.running = False
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()

    def _cut(self):
        """0.1 s blocks -> utterances: loud blocks start one, `pause` s of quiet ends it. The
        quiet level follows the room (the 20th percentile of recent block loudness)."""
        recent, cur, quiet, voiced = [], [], 0.0, 0.0
        while self.running:
            try:
                b = self.blocks.get(timeout=0.5)
            except queue.Empty:
                continue
            rms = float(np.sqrt(np.mean(b * b)) + 1e-9)
            recent = (recent + [rms])[-300:]
            floor = np.percentile(recent, 20) if len(recent) > 10 else 0.003
            loud = rms > max(3 * floor, 0.004)
            if loud or cur:
                cur.append(b)
                voiced += 0.1 if loud else 0.0
                quiet = 0.0 if loud else quiet + 0.1
                if quiet >= self.pause or len(cur) * 0.1 >= self.max_len:
                    if voiced >= self.min_speech:
                        self.segments.put(np.concatenate(cur))
                    cur, quiet, voiced = [], 0.0, 0.0

    def _write(self):
        while self.running:
            try:
                audio = self.segments.get(timeout=0.5)
            except queue.Empty:
                continue
            t = time.time()
            text = self.transcribe(audio)
            if text:
                self.heard += 1
                self.on_text(text)
                print(f"THEY SAID: {text}   ({time.time() - t:.1f}s)", flush=True)
