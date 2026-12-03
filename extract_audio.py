#!/usr/bin/env python3
"""Step 1 - extract the [start_sec, end_sec] window of every row of
youtube_segments.csv as 16 kHz mono PCM-16 WAV named <video_id>_<int(start_sec)>.wav.

Run this on a home connection (YouTube challenges datacenter/Colab IPs):
    pip install yt-dlp soundfile
    python extract_audio.py youtube_segments.csv audio/ [--cookies cookies.txt] [--workers 2]

Design: the FULL audio stream is downloaded once per video (audio-only, ~1 MB/min)
and trimmed by ffmpeg with output seeking, which is sample-accurate. Downloading
only a section is cheaper but can snap to an earlier keyframe and silently shift
every timestamp - unacceptable when DER is measured with a 0 s collar.
"""
import argparse, csv, glob, os, shutil, subprocess, sys, time, json, threading
from concurrent.futures import ThreadPoolExecutor

SR = 16000


def find_ffmpeg():
    """ffmpeg on PATH, else the static binary shipped by `pip install imageio-ffmpeg`."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        sys.exit("ffmpeg not found: pip install imageio-ffmpeg (or install ffmpeg)")


FFMPEG = None


def keep_awake(on=True):
    """Windows: stop the PC sleeping while this process runs (no settings changed)."""
    if os.name != "nt":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_AWAYMODE_REQUIRED = 0x80000000, 0x00000001, 0x00000040
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def download(video_id, url, tmp, cookies, retries=3):
    got = glob.glob(os.path.join(tmp, video_id + ".*"))
    got = [g for g in got if not g.endswith(".part")]
    if got:
        return got[0], "cached"
    cmd = [sys.executable, "-m", "yt_dlp", "-f", "bestaudio/best", "--no-playlist", "--quiet", "--no-warnings",
           "--ffmpeg-location", FFMPEG, "--sleep-requests", "1",
           "-o", os.path.join(tmp, video_id + ".%(ext)s"), url]
    if cookies:
        cmd[1:1] = ["--cookies", cookies]
    err = ""
    for a in range(retries):
        r = subprocess.run(cmd, capture_output=True, text=True)
        got = [g for g in glob.glob(os.path.join(tmp, video_id + ".*")) if not g.endswith(".part")]
        if r.returncode == 0 and got:
            return got[0], "ok"
        err = (r.stderr or r.stdout).strip()[-300:]
        if "Video unavailable" in err or "Private video" in err:
            break
        time.sleep(5 * (a + 1))
    return None, err


def trim(src, out, start, end):
    r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", src, "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
                        "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", out], capture_output=True, text=True)
    return r.returncode == 0, r.stderr[-300:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("out_dir")
    ap.add_argument("--cookies"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tmp", default="ytdl_full"); ap.add_argument("--keep-full", action="store_true")
    ap.add_argument("--log", help="also append progress lines to this file")
    ap.add_argument("--keep-awake-hours", type=float, default=0,
                    help="after finishing, keep the PC awake this many hours (for the Colab run)")
    a = ap.parse_args()
    global FFMPEG
    FFMPEG = find_ffmpeg()
    keep_awake(True)
    lock = threading.Lock()

    def say(msg):
        print(msg, flush=True)
        if a.log:
            with lock, open(a.log, "a", encoding="utf-8") as f:
                f.write(time.strftime("%H:%M:%S ") + msg + "\n")
    say(f"ffmpeg: {FFMPEG}")
    os.makedirs(a.out_dir, exist_ok=True); os.makedirs(a.tmp, exist_ok=True)
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    by_vid = {}
    for r in rows:
        by_vid.setdefault(r["video_id"], []).append(r)

    def job(vid):
        clips = by_vid[vid]
        outs = [os.path.join(a.out_dir, f"{vid}_{int(float(r['start_sec']))}.wav") for r in clips]
        if all(os.path.exists(o) for o in outs):
            return vid, "cached"
        src, msg = download(vid, clips[0]["youtube_link"], a.tmp, a.cookies)
        if src is None:
            return vid, "DOWNLOAD FAILED: " + msg
        res = []
        for r, o in zip(clips, outs):
            s, e = float(r["start_sec"]), float(r["end_sec"])
            ok, err = trim(src, o, s, e)
            if not ok:
                res.append("TRIM FAILED " + err)
                continue
            try:
                import soundfile as sf
                d = sf.info(o).duration
                if abs(d - (e - s)) > 0.5:
                    res.append(f"WARNING duration {d:.2f}s vs {e - s:.2f}s (video shorter than end_sec?)")
            except ImportError:
                pass
        if not a.keep_full:
            os.remove(src)
        return vid, "; ".join(res) or "ok"

    log = {}
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (vid, msg) in enumerate(ex.map(job, list(by_vid))):
            log[vid] = msg
            say(f"[{i + 1}/{len(by_vid)}] {vid}: {msg}")
    json.dump(log, open(os.path.join(a.out_dir, "extraction_log.json"), "w"), indent=1)
    bad = {k: v for k, v in log.items() if v not in ("ok", "cached")}
    say(f"DONE {len(by_vid) - len(bad)}/{len(by_vid)} videos ok. Problems: {json.dumps(bad) if bad else 'none'}")
    if a.keep_awake_hours > 0:
        say(f"Keeping this PC awake for {a.keep_awake_hours:g} h for the Colab run. Close this window to stop.")
        end = time.time() + a.keep_awake_hours * 3600
        while time.time() < end:
            time.sleep(60)
            keep_awake(True)
    keep_awake(False)


if __name__ == "__main__":
    main()
