"""
add_alert_sound.py - put the app's alert beeps into a saved annotated video.

The alert app plays its beep live, but OpenCV cannot write sound into the saved video.
This script reads the alerts the app logged in the database (video time of every
detection with alert_fired = 1), applies the same sound cooldown as the app
(alerts.sound_cooldown_s), and adds a beep at exactly those times. Nothing is
invented: every beep comes from an alert the app really raised during the run.

Install once (inside the .venv):   pip install imageio-ffmpeg
Run from the project folder:
    python scripts/add_alert_sound.py                      # latest session that saved a video
    python scripts/add_alert_sound.py --session 5          # a specific session
    python scripts/add_alert_sound.py --db data/bdroad.sqlite --session 5 --video data/output/x_alerts.mp4

Output: <video name>_with_sound.mp4 next to the input video, plus a printed list of beep times.
"""
import argparse, shutil, sqlite3, subprocess, sys, tempfile, wave
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    sys.exit("ffmpeg not found. Run:  pip install imageio-ffmpeg   (inside the .venv) and try again.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=None, help="database (default: paths.database in the config)")
    ap.add_argument("--session", type=int, default=None, help="session id (default: latest session with a saved video)")
    ap.add_argument("--video", type=Path, default=None, help="annotated video (default: the one stored with the session)")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    alerts_cfg = cfg["alerts"]
    db = a.db or ROOT / cfg["paths"]["database"]
    if not db.is_absolute():
        db = ROOT / db
    con = sqlite3.connect(db)

    if a.session is None:
        row = con.execute("SELECT id FROM sessions WHERE annotated_video_path IS NOT NULL "
                          "ORDER BY id DESC LIMIT 1").fetchone()
        if not row:
            sys.exit(f"No session with a saved video in {db}. Run the app with --save-video first.")
        a.session = row[0]
    sess = con.execute("SELECT annotated_video_path, road_name, duration_s FROM sessions WHERE id = ?",
                       (a.session,)).fetchone()
    if not sess:
        sys.exit(f"Session {a.session} not found in {db}.")
    video = a.video or (Path(sess[0]) if sess[0] else None)
    if not video or not Path(video).exists():
        sys.exit(f"Annotated video not found: {video}. Give it with --video.")
    video = Path(video)

    times = [r[0] for r in con.execute(
        "SELECT video_time_s FROM detections WHERE session_id = ? AND alert_fired = 1 ORDER BY video_time_s",
        (a.session,))]
    cooldown = float(alerts_cfg.get("sound_cooldown_s", 1.5))
    beeps, last = [], -1e9
    for t in times:                                   # same rule as the app: no new beep within the cooldown
        if t - last >= cooldown:
            beeps.append(t); last = t

    print(f"Session {a.session} ({sess[1] or 'no road name'}): {len(times)} alerts logged, {len(beeps)} beeps after the "
          f"{cooldown:g} s cooldown")
    for t in beeps:
        print(f"  beep at {int(t // 60):02d}:{t % 60:05.2f}")

    # --- build the sound track: silence with a sine beep at every alert time ---
    rate, f, dur = 44100, float(alerts_cfg.get("beep_frequency_hz", 880)), float(alerts_cfg.get("beep_duration_s", 0.35))
    total = max(float(sess[2] or 0), (beeps[-1] + dur + 1) if beeps else 1.0)
    track = np.zeros(int(total * rate) + rate, dtype=np.float32)
    n = int(dur * rate)
    tone = 0.5 * np.sin(2 * np.pi * f * np.arange(n) / rate)
    fade = min(n // 10, int(0.01 * rate))             # 10 ms fade in/out, no clicks
    tone[:fade] *= np.linspace(0, 1, fade); tone[-fade:] *= np.linspace(1, 0, fade)
    for t in beeps:
        s = int(t * rate)
        track[s:s + n] += tone[: len(track[s:s + n])]

    out = video.with_name(video.stem + "_with_sound.mp4")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "beeps.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
            w.writeframes((np.clip(track, -1, 1) * 32767).astype(np.int16).tobytes())
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video), "-i", str(wav),
               "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-shortest", str(out)]
        subprocess.run(cmd, check=True)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
