"""pipeline: model wrappers, caching and experiment runners.

Every expensive step writes one file per clip under OUT/<stage>/<system>/ and
skips clips whose output already exists, so a Colab disconnect never loses work
(re-run the cell and it resumes)."""
from __future__ import annotations
import os, io, json, time, math, glob, shutil, subprocess, threading, collections, traceback
from dataclasses import dataclass, asdict
import numpy as np
import soundfile as sf
import diarlib as dl

SR = 16000

# ----------------------------------------------------------------------------
# I/O + cache
# ----------------------------------------------------------------------------

def load_wav(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    assert sr == SR, f"{path}: expected 16 kHz, got {sr}"
    return x


def wav_path(audio_dir, clip):
    return os.path.join(audio_dir, f"{clip.clip_id}.wav")


class Cache:
    def __init__(self, root):
        self.root = root

    def path(self, stage, system, clip_id, ext):
        d = os.path.join(self.root, stage, system)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"{clip_id}.{ext}")

    # segments (RTTM)
    def has_segs(self, stage, system, cid):
        return os.path.exists(self.path(stage, system, cid, "rttm"))

    def save_segs(self, stage, system, cid, segs):
        p = self.path(stage, system, cid, "rttm")
        dl.write_rttm(p + ".tmp", cid, segs or [])
        os.replace(p + ".tmp", p)          # atomic: a disconnect never leaves a truncated RTTM behind

    def load_segs(self, stage, system, cid):
        p = self.path(stage, system, cid, "rttm")
        if not os.path.exists(p):
            return None
        return dl.read_rttm(p).get(cid, [])   # empty file -> no speech

    # transcripts (JSON list of [start, end, speaker, text])
    def has_tr(self, stage, system, cid):
        return os.path.exists(self.path(stage, system, cid, "json"))

    def save_tr(self, stage, system, cid, tr, meta=None):
        p = self.path(stage, system, cid, "json")
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"transcript": [list(x) for x in tr], "meta": meta or {}}, f, ensure_ascii=False)
        os.replace(p + ".tmp", p)          # atomic: a truncated JSON would crash load_tr forever (has_tr is True)

    def load_tr(self, stage, system, cid):
        p = self.path(stage, system, cid, "json")
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            return [tuple(x) for x in json.load(f)["transcript"]]

    def systems(self, stage):
        d = os.path.join(self.root, stage)
        return sorted(os.listdir(d)) if os.path.isdir(d) else []

# ----------------------------------------------------------------------------
# Label audit: is the reference time-aligned with the audio we extracted?
# ----------------------------------------------------------------------------

def vad_speech_mask(wav, res=0.01):
    """Silero VAD speech mask at 10 ms resolution."""
    import torch
    from silero_vad import load_silero_vad, get_speech_timestamps
    if not hasattr(vad_speech_mask, "_m"):
        vad_speech_mask._m = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(wav), vad_speech_mask._m, sampling_rate=SR, return_seconds=True,
                               time_resolution=3)
    T = int(math.ceil(len(wav) / SR / res))
    m = np.zeros(T, bool)
    for t in ts:
        m[int(t["start"] / res):int(t["end"] / res)] = True
    return m, [(t["start"], t["end"]) for t in ts]


def best_offset(ref_mask, vad_mask, max_lag=3.0, res=0.01):
    """Lag (s) that maximises agreement between reference speech and VAD speech.
    Positive lag => reference timestamps are LATE relative to the audio."""
    T = min(len(ref_mask), len(vad_mask))
    r, v = ref_mask[:T].astype(np.float32) * 2 - 1, vad_mask[:T].astype(np.float32) * 2 - 1
    L = int(max_lag / res)
    best = (0.0, -1e9)
    for lag in range(-L, L + 1):
        if lag >= 0:
            a = (r[lag:] * v[:T - lag]).mean()
        else:
            a = (r[:T + lag] * v[-lag:]).mean()
        if a > best[1]:
            best = (lag * res, a)
    agree0 = (ref_mask[:T] == vad_mask[:T]).mean()
    return best[0], agree0


def export_audacity_labels(segs_or_turns, path):
    """Write an Audacity label track (start<TAB>end<TAB>label) for hand-labelling."""
    with open(path, "w", encoding="utf-8") as f:
        for x in sorted(segs_or_turns):
            s, e, k = x[0], x[1], x[2]
            f.write(f"{s:.2f}\t{e:.2f}\t{k}\n")


def read_audacity_labels(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[0][:1].isdigit():
                out.append((float(p[0]), float(p[1]), p[2].strip()))
    return out

# ----------------------------------------------------------------------------
# Step 2: diarizers
# ----------------------------------------------------------------------------

def _ann_to_segs(ann):
    return [(t.start, t.end, str(k)) for t, _, k in ann.itertracks(yield_label=True)]


class PyannoteDiarizer:
    """pyannote/speaker-diarization-3.1 or -community-1 (pyannote.audio 4.x)."""
    def __init__(self, model_id, hf_token, device="cuda"):
        import torch
        from pyannote.audio import Pipeline
        self.p = Pipeline.from_pretrained(model_id, token=hf_token)
        if self.p is None:
            raise RuntimeError(f"Could not load {model_id}: accept its terms on huggingface.co and check HF_TOKEN")
        self.p.to(torch.device(device))
        self.torch = torch

    def __call__(self, wav):
        out = self.p({"waveform": self.torch.from_numpy(wav)[None], "sample_rate": SR})
        if hasattr(out, "speaker_diarization"):
            exc = getattr(out, "exclusive_speaker_diarization", None)
            return _ann_to_segs(out.speaker_diarization), (_ann_to_segs(exc) if exc is not None else None)
        return _ann_to_segs(out), None


class SortformerDiarizer:
    """NVIDIA Sortformer family via NeMo (default: Nemotron-3-Diarization, <= 8 speakers).
    Long recordings are processed in streaming mode with the 30.4 s-buffer
    configuration reported on the model card (no maximum duration)."""
    def __init__(self, model_id="nvidia/Nemotron-3-Diarization", device="cuda", streaming=True):
        from nemo.collections.asr.models import SortformerEncLabelModel
        m = SortformerEncLabelModel.from_pretrained(model_id)
        m.eval(); m = m.to(device)
        if streaming:
            sm = m.sortformer_modules
            spk_len = 188 if "4spk" in model_id else 264   # model-card 30.4 s rows: 4spk-v2 = 188, Nemotron-3 = 264
            for k, v in dict(chunk_len=340, chunk_right_context=40, fifo_len=40,
                             spkcache_update_period=300, spkcache_len=spk_len).items():
                if hasattr(sm, k):
                    setattr(sm, k, v)
            m.streaming_mode = True
            if hasattr(sm, "_check_streaming_parameters"):
                sm._check_streaming_parameters()
        self.m = m

    def __call__(self, wav_file):
        out = self.m.diarize(audio=[wav_file], batch_size=1, verbose=False)
        if isinstance(out, tuple):
            out = out[0]
        segs = []
        for item in out[0]:
            if isinstance(item, str):
                s, e, k = item.split()[:3]
            else:
                s, e, k = item[:3]
            segs.append((float(s), float(e), str(k)))
        return segs


def fuse_doverlap(named_segs, file_id, tmp_dir, weights=None, gaussian_std=0.1):
    """DOVER-Lap (Raj et al., 2021) fusion of several diarization outputs.
    Uses Hungarian label mapping (the package's default greedy mapper crashes on numpy 2).
    `named_segs` is ordered best-first: rank weighting gives earlier systems more votes."""
    os.makedirs(tmp_dir, exist_ok=True)
    named_segs = [(n, sg) for n, sg in named_segs if sg]
    if len(named_segs) < 2:                       # dover-lap needs >= 2 non-empty inputs
        return list(named_segs[0][1]) if named_segs else []
    paths = []
    for i, (name, segs) in enumerate(named_segs):
        p = os.path.join(tmp_dir, f"{file_id}.{i}.rttm")
        dl.write_rttm(p, file_id, segs); paths.append(p)
    outp = os.path.join(tmp_dir, f"{file_id}.fused.rttm")
    cmd = ["dover-lap", "--label-mapping", "hungarian", "--gaussian-filter-std", str(gaussian_std)]
    if weights is not None:
        cmd += ["--weight-type", "custom", "--custom-weight", str([float(w) for w in weights])]
    r = subprocess.run(cmd + [outp] + paths, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(outp):
        raise RuntimeError("dover-lap failed: " + r.stderr[-500:])
    return dl.read_rttm(outp).get(file_id, [])

# ----------------------------------------------------------------------------
# Language identification (MMS-LID), restricted to the 22 scheduled Indian
# languages + English, i.e. the coverage of the ASR systems we route to.
# ----------------------------------------------------------------------------
ISO3_TO_ISO1 = {"hin": "hi", "mar": "mr", "guj": "gu", "tel": "te", "tam": "ta", "kan": "kn",
                "ory": "or", "ori": "or", "ben": "bn", "pan": "pa", "mal": "ml", "asm": "as",
                "urd": "ur", "nep": "ne", "npi": "ne", "kok": "kok", "gom": "kok", "kas": "ks",
                "snd": "sd", "san": "sa", "sat": "sat", "mni": "mni", "brx": "brx", "mai": "mai",
                "doi": "doi", "eng": "en"}


class MMSLID:
    def __init__(self, model_id="facebook/mms-lid-256", device="cuda"):
        import torch
        from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
        self.torch = torch
        self.fe = AutoFeatureExtractor.from_pretrained(model_id)
        self.m = Wav2Vec2ForSequenceClassification.from_pretrained(model_id).to(device).eval()
        self.device = device
        id2 = self.m.config.id2label
        self.keep = [i for i, l in id2.items() if l in ISO3_TO_ISO1]
        self.lab = [ISO3_TO_ISO1[id2[i]] for i in self.keep]

    def __call__(self, wav, speech_segs, n_win=6, win=10.0):
        """Clip-level language: average log-probabilities over up to n_win
        windows of `win` s taken from the longest speech segments."""
        segs = sorted(speech_segs, key=lambda x: x[0] - x[1])[:n_win] or [(0, min(len(wav) / SR, win), "")]
        lp = None
        for s, e, *_ in segs:
            mid = (s + e) / 2
            a, b = max(0, mid - win / 2), min(len(wav) / SR, mid + win / 2)
            x = wav[int(a * SR):int(b * SR)]
            if len(x) < SR:
                continue
            inp = self.fe(x, sampling_rate=SR, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                l = self.torch.log_softmax(self.m(**inp).logits[0], -1)[self.keep].cpu().numpy()
            lp = l if lp is None else lp + l
        if lp is None:
            return "unk", {}
        agg = collections.defaultdict(lambda: -1e9)
        for l, v in zip(self.lab, lp):
            agg[l] = np.logaddexp(agg[l], v)
        best = max(agg, key=agg.get)
        return best, dict(sorted(agg.items(), key=lambda kv: -kv[1])[:3])

# ----------------------------------------------------------------------------
# Step 3: ASR systems. Each takes a list of 16 kHz float32 arrays (<= 30 s) plus a
# language hint (ISO-639-1 or None for auto) and returns one string per array.
# ----------------------------------------------------------------------------

class WhisperHF:
    """openai/whisper-large-v3 through the transformers pipeline, batched.
    Whisper has no Odia: for 'or' we fall back to language auto-detection."""
    name = "whisper-large-v3"

    def __init__(self, model_id="openai/whisper-large-v3", device="cuda:0", batch_size=16):
        import torch
        from transformers import pipeline
        self.p = pipeline("automatic-speech-recognition", model=model_id,
                          torch_dtype=torch.float16 if "cuda" in device else torch.float32, device=device)
        self.bs = batch_size
        try:
            from transformers.models.whisper.tokenization_whisper import LANGUAGES
            self.supported = set(LANGUAGES)
        except Exception:
            self.supported = {"hi", "mr", "gu", "te", "ta", "kn", "bn", "pa", "ml", "en", "ur", "ne", "as", "sa"}

    def __call__(self, arrays, lang=None):
        gk = {"task": "transcribe", "num_beams": 1}   # transformers>=5 ASR pipeline defaults to num_beams=5 -> OOM at batch 16 on a T4
        if lang and lang in self.supported:
            gk["language"] = lang
        # Indic scripts cost 16-45 Whisper tokens per second of speech; 32 + 80 tok/s is above genuine output
        # (cuts 0.2 % of reference segments beyond the hard 448 limit) and stops repetition loops on short
        # segments from holding a whole batch for 448 decoder steps. Callers pass duration-sorted arrays.
        gk["max_new_tokens"] = int(min(440, 32 + 80 * max(len(a) for a in arrays) / SR))
        outs = self.p([{"raw": a, "sampling_rate": SR} for a in arrays], batch_size=self.bs,
                      generate_kwargs=gk, return_timestamps=False)
        return [o["text"].strip() for o in outs]


class IndicConformer:
    """ai4bharat/indic-conformer-600m-multilingual (22 Indian languages), CTC decoding.
    Requires a language code -> routed by MMS-LID."""
    name = "indicconformer-600m"

    def __init__(self, model_id="ai4bharat/indic-conformer-600m-multilingual", decoding="ctc", device="cuda"):
        import torch
        from transformers import AutoModel
        self.torch = torch
        # The remote code (model_onnx.py) wraps ONNX Runtime sessions with providers [CUDA, CPU], picks its own
        # device and moves inputs itself; .to() is a no-op. ORT silently falls back to CPU if CUDA fails -> check.
        try:
            import onnxruntime as ort
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()          # ORT>=1.21: load CUDA/cuDNN from the nvidia-* wheels before sessions are built
        except Exception as ex:
            print("onnxruntime preload_dlls:", ex)
        self.m = AutoModel.from_pretrained(model_id, trust_remote_code=True)
        self.decoding = decoding
        self.in_dev = "cpu"
        try:
            provs = self.m.models["encoder"].get_providers()
        except Exception:
            provs = ["?"]
        print("IndicConformer encoder providers:", provs)
        if provs[0] != "CUDAExecutionProvider":
            print("!! IndicConformer ONNX is NOT on the GPU (very slow). Check that only onnxruntime-gpu is installed.")
        t0 = time.time()
        with torch.no_grad():
            self.m(torch.zeros(1, SR), "hi", decoding)   # fail here, not on every clip
        print(f"IndicConformer probe {time.time() - t0:.2f}s")

    def __call__(self, arrays, lang=None):
        lang = lang if lang and lang not in ("en", "unk") else "hi"
        out = []
        for a in arrays:
            with self.torch.no_grad():
                t = self.m(self.torch.from_numpy(a)[None].to(self.in_dev), lang, self.decoding)
            out.append(t if isinstance(t, str) else str(t))
        return out


SARVAM_LANG = {"hi": "hi-IN", "bn": "bn-IN", "kn": "kn-IN", "ml": "ml-IN", "mr": "mr-IN", "or": "od-IN",
               "pa": "pa-IN", "ta": "ta-IN", "te": "te-IN", "gu": "gu-IN", "en": "en-IN", "as": "as-IN",
               "ur": "ur-IN", "ne": "ne-IN", "kok": "kok-IN", "ks": "ks-IN", "sd": "sd-IN", "sa": "sa-IN",
               "sat": "sat-IN", "mni": "mni-IN", "brx": "brx-IN", "mai": "mai-IN", "doi": "doi-IN"}


class _RateLimiter:
    def __init__(self, rpm):
        self.dt = 60.0 / rpm; self.lock = threading.Lock(); self.next = 0.0

    def wait(self):
        with self.lock:
            now = time.time(); t = max(now, self.next); self.next = t + self.dt
        time.sleep(max(0.0, t - now))


class SaarasREST:
    """Sarvam Saaras v4 real-time REST endpoint (<= 30 s per request).
    Pay-as-you-go allows 60 requests/minute -> default 55 rpm, 8 threads."""
    name = "saaras-v4"

    def __init__(self, api_key, model="saaras:v4", mode="transcribe", rpm=55, threads=8, keyterms=None):
        from sarvamai import SarvamAI
        self.c = SarvamAI(api_subscription_key=api_key)
        self.model, self.mode, self.threads, self.keyterms = model, mode, threads, keyterms
        self.rl = _RateLimiter(rpm)
        self.last_lang = collections.Counter()

    def _one(self, a, code):
        buf = io.BytesIO(); sf.write(buf, a, SR, format="WAV", subtype="PCM_16"); data = buf.getvalue()
        for attempt in range(6):
            self.rl.wait()
            try:
                kw = dict(file=("seg.wav", data, "audio/wav"), model=self.model, mode=self.mode, language_code=code)
                if self.keyterms:
                    kw["keyterms"] = self.keyterms
                r = self.c.speech_to_text.transcribe(**kw)
                if getattr(r, "language_code", None):
                    self.last_lang[r.language_code] += 1
                return r.transcript or ""
            except Exception as ex:  # 429 / 5xx / network
                msg = str(ex)
                if "400" in msg and "duration" in msg.lower():
                    return ""
                time.sleep(min(60, 2 ** attempt))
        return ""

    def __call__(self, arrays, lang=None):
        from concurrent.futures import ThreadPoolExecutor
        code = SARVAM_LANG.get(lang, "unknown") if lang else "unknown"
        with ThreadPoolExecutor(self.threads) as ex:
            return list(ex.map(lambda a: self._one(a, code), arrays))


def saaras_batch_diarize(api_key, wav_files, out_dir, model="saaras:v4", mode="transcribe",
                         files_per_job=20, timeout=7200, language_code="unknown"):
    """End-to-end arm: Sarvam's own batch API with diarization (Saaras v4 decides
    who spoke when AND what was said). Writes <out_dir>/<basename>.json per file."""
    from sarvamai import SarvamAI
    c = SarvamAI(api_subscription_key=api_key)
    os.makedirs(out_dir, exist_ok=True)
    todo = [f for f in wav_files if not os.path.exists(os.path.join(out_dir, os.path.basename(f) + ".json"))]
    for i in range(0, len(todo), files_per_job):
        chunk = todo[i:i + files_per_job]
        job = c.speech_to_text_job.create_job(model=model, mode=mode, with_diarization=True,
                                              language_code=language_code)
        job.upload_files(file_paths=chunk, timeout=600)
        job.start()
        st = job.wait_until_complete(poll_interval=10, timeout=timeout)
        res = job.get_file_results()
        for f in res.get("failed", []):
            print("  FAILED", f["file_name"], f.get("error_message"))
        job.download_outputs(output_dir=out_dir)
        print(f"  job {job.job_id}: {len(res.get('successful', []))}/{len(chunk)} ok")


def parse_saaras_batch(json_path):
    with open(json_path, encoding="utf-8") as f:
        d = json.load(f)
    dt = d.get("diarized_transcript") or {}
    ents = dt.get("entries", []) if isinstance(dt, dict) else dt
    tr = [(float(e["start_time_seconds"]), float(e["end_time_seconds"]), "spk" + str(e["speaker_id"]),
           e.get("transcript", "")) for e in ents]
    return tr, d.get("language_code")

# ----------------------------------------------------------------------------
# Segmentation for ASR + speaker-attributed transcription
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class SegConfig:
    overlap: str = "inclusive"       # inclusive | exclusive_short | exclusive_long
    merge_gap: float = 0.0           # merge same-speaker segments closer than this (s)
    max_len: float = 29.0            # Whisper / Saaras REST limit is 30 s
    pad: float = 0.0                 # context padding on both sides (s)
    min_dur: float = 0.2             # do not send shorter segments to ASR

    def tag(self):
        return f"{self.overlap}_g{self.merge_gap:g}_p{self.pad:g}"


def asr_segments(diar_segs, duration, cfg: SegConfig, wav=None):
    segs = dl.merge_same_speaker(dl.clip_segments(diar_segs, 0, duration), max_gap=0.0)
    if cfg.overlap == "exclusive_short":
        segs = dl._exclusive(segs, duration, prefer="shortest")
    elif cfg.overlap == "exclusive_long":
        segs = dl._exclusive(segs, duration, prefer="longest")
    if cfg.merge_gap > 0:
        segs = merge_gaps_no_crossing(segs, duration, cfg.merge_gap, cfg.max_len)
    segs = dl.split_long(segs, cfg.max_len - 2 * cfg.pad, energy=wav)
    segs = dl.pad_segments(segs, cfg.pad, duration)
    return [x for x in sorted(segs) if x[1] - x[0] >= cfg.min_dur]


def merge_gaps_no_crossing(segs, duration, max_gap, max_len, res=0.01):
    """dl.merge_same_speaker, except that a gap is never bridged if another speaker
    talks inside it. Otherwise exclusive_* segmentation silently re-includes the
    interjection's audio in the long turn (11-22 % of segments on the reference)."""
    if not segs:
        return segs
    M, spk = dl.to_frames(segs, duration, res); tot = M.sum(0); idx = {k: i for i, k in enumerate(spk)}
    by = collections.defaultdict(list)
    for s, e, k in segs:
        by[k].append([s, e])
    out = []
    for k, L in by.items():
        L.sort(); oth = (tot - M[idx[k]]) > 0; cur = L[0][:]
        for s, e in L[1:]:
            a, b = int(round(cur[1] / res)), int(round(s / res))
            if s - cur[1] <= max_gap and e - cur[0] <= max_len and not oth[a:b].any():
                cur[1] = max(cur[1], e)
            else:
                out.append((cur[0], cur[1], k)); cur = [s, e]
        out.append((cur[0], cur[1], k))
    return sorted(out)


def transcribe_segments(asr, wav, segs, lang=None, batch=64):
    """Segments go to the ASR in order of duration, so every GPU batch holds similar
    lengths (Whisper decodes until the longest sequence in the batch ends: 0.54x the
    decoder steps of time order on this data). Results come back in the original order."""
    arrays = [wav[max(0, int(s * SR)):min(len(wav), int(e * SR))] for s, e, _ in segs]
    order = sorted((j for j, a in enumerate(arrays) if len(a) >= SR // 10), key=lambda j: len(arrays[j]))   # < 0.1 s -> ""
    texts = [""] * len(segs)
    for i in range(0, len(order), batch):
        part = order[i:i + batch]
        for j, t in zip(part, asr([arrays[j] for j in part], lang)):
            texts[j] = t
    return [(s, e, k, t) for (s, e, k), t in zip(segs, texts)]

# ----------------------------------------------------------------------------
# Evaluation runners
# ----------------------------------------------------------------------------

def eval_diar(clips, cache, stage, system, splits):
    import pandas as pd
    rows = []
    for c in clips:
        h = cache.load_segs(stage, system, c.clip_id)
        if h is None:
            continue
        r = dl.score_diarization(c.ref_segments(), h, c.duration, uri=c.clip_id)
        rows.append(dict(clip_id=c.clip_id, lang=dl.reference_language(c), split=splits[c.clip_id],
                         system=system, duration=c.duration, **r))
    return pd.DataFrame(rows)


def eval_asr(clips, cache, stage, system, splits, ref_mode="gloss"):
    import pandas as pd
    rows = []
    for c in clips:
        h = cache.load_tr(stage, system, c.clip_id)
        if h is None:
            continue
        r = dl.score_transcript(c.ref_transcript(), h, ref_mode=ref_mode)
        rows.append(dict(clip_id=c.clip_id, lang=dl.reference_language(c), split=splits[c.clip_id],
                         system=system, **r))
    return pd.DataFrame(rows)
