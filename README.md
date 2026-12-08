# Speaker Diarization + ASR Benchmark on Indic YouTube Audio

"Who said what" on 100 multilingual Indian YouTube segments (≈736 minutes, up to 8 speakers per clip, heavy code-switching and overlapping speech). The pipeline benchmarks three open-source diarizers and four ASR systems, then builds an improved pipeline whose every choice is tuned on a dev split and frozen before scoring on a held-out test split.

Take-home assignment for Sarvam AI · Nov 2026 · Shreyansh Tripathi

**Status.** The pipeline, the metric code and the ground-truth audit are complete and were run on the provided labels (outputs are in the notebook; the full write-up is in [`docs/writeup.md`](docs/writeup.md)). The GPU benchmark of the diarizers and ASR systems was **not completed**, so this repository contains no system DER / cpWER results.

## Pipeline

```
16 kHz mono audio (sample-accurate ffmpeg trims of YouTube windows)
  → diarization:   pyannote 3.1 · pyannote community-1 · NVIDIA Nemotron-3 Sortformer
  → language ID:   MMS-LID
  → ASR on turns:  Whisper large-v3 · AI4Bharat IndicConformer-600M · Sarvam Saaras v4
                   (+ Saaras v4 batch with built-in diarization as an end-to-end arm)
  → improved:      DOVER-Lap fusion + post-processing · overlap-aware ASR segmentation
                   · per-system language policy (auto vs. forced MMS-LID)
  → scoring:       DER · JER · speaker-count accuracy · cpWER · WDER
```

## Evaluation protocol

- Every metric is computed inside the UEM `[0, clip duration]` with **collar 0 and overlap scored**.
- Ground truth is used **only for scoring**. Language, speaker count and segment boundaries all come from models (no oracle speaker count).
- A **20-clip dev split**, stratified by language, makes every decision: best baseline, fusion weights, post-processing thresholds, ASR segmentation and language policy. Baseline-vs-improved results are reported on the **80-clip test split** with paired bootstrap CIs and per-clip Wilcoxon tests.
- An **Indic-aware text normaliser** accepts either the native form or the gloss for loanwords and numbers written as `native(gloss)` in the reference (e.g. `कॉफी(coffee)`, `ಒಂದು(1)`). A strict native-only score is reported too.

## Improvements tested

1. **DOVER-Lap fusion** of the baseline diarizers: rank-weighted by dev DER, Hungarian label mapping, region-wise voting so overlap is fused too. Grid: top-2 vs top-3 inputs × smoothing σ ∈ {0.1, 0.5}.
2. **Post-processing**: re-assign speakers who talk for only a small fraction of the clip (the main source of speaker-count errors), fill short same-speaker gaps, drop micro-segments.
3. **Overlap-aware ASR segmentation**, comparing `inclusive` (each speaker over its full turn), `exclusive_short` (the interjecting backchannel wins the overlap) and `exclusive_long`, × merge gap × ±0.2 s context padding.
4. **Language policy** per ASR system: its own auto-detection vs. forcing the MMS-LID language (Whisper drifts into English on code-switched speech and has no Odia).

## Ground-truth audit

Before benchmarking, the reference labels are checked:
- **Time alignment**: cross-correlate the reference speech mask with Silero-VAD over ±3 s lags.
- **Time alignment result**: the best lag is 0.3 s or more in 66 of 99 clips (median 0.8 s), so the reference timestamps are often shifted against the audio, which costs every system DER at collar 0.
- **Label defects**: 84 clips have turns past the clip end (up to 6.4 s) and 136 turns overlap themselves; scoring clips these to the UEM and merges same-speaker overlaps.
- **Label-noise floor**: a 5-clip hand-relabelled subset (Audacity) measures DER of reference vs. human.
- **Scorer self-tests** (all passed): perfect output scores ~0 (normaliser floor cpWER 0.10% native, 0.86% gloss), cpWER matches `meeteval` exactly, and WDER / DER are permutation-invariant.

Dataset audit: 100 clips from 99 videos, 736.5 min of audio, 690.3 min of speech, 10 languages, 2–8 speakers per clip, overlap 7.6% of speech, 20% of turns shorter than 0.5 s, and 10.2% of words written as code-mixed `native(gloss)` tokens.

## Files

```
sarvam_diarization_asr.ipynb   end-to-end Colab notebook (37 cells, resumable; audit cells run, with outputs)
docs/writeup.md                approach, data audit, evaluation protocol and Indic observations
diarlib.py                     ground-truth parsing, segment ops, Indic text normalisation, DER/JER/cpWER/WDER
pipeline.py                    model wrappers, per-clip caching, experiment runners
extract_audio.py               sample-accurate 16 kHz clip extraction with yt-dlp + ffmpeg
download_audio_windows.bat     one-click local audio download on Windows
requirements.txt               packages for local use (the notebook pins its own Colab stack)
```

## Run it

1. **Audio.** YouTube blocks most cloud IPs, so extract on your own machine:
   `pip install yt-dlp soundfile && python extract_audio.py youtube_segments.csv audio/`
   (98 of 99 videos downloaded; one had been taken down.)
2. **Secrets.** In Colab add `HF_TOKEN` (accept the terms of the pyannote and IndicConformer models on Hugging Face) and `SARVAM_API_KEY`.
3. **Run** the notebook top to bottom on a GPU runtime. Every model output is cached per clip, so a disconnect only costs the clip in progress.

Approximate T4 time for the full benchmark: diarizers ~65 min, Whisper large-v3 75–120 min per pass, IndicConformer 10–20 min per pass; Saaras v4 REST is rate-limited to 55 requests/min.

**Not included:** the labelled segment file (`youtube_segments.csv`) was provided by Sarvam and is not redistributed here, and the audio is not re-hosted. The GPU benchmark was not completed, so there are no system results.

## References

- Bredin (2023). *pyannote.audio 2.1 speaker diarization pipeline.* Interspeech.
- Raj et al. (2021). *DOVER-Lap: A method for combining overlap-aware diarization outputs.* IEEE SLT.
- Radford et al. (2023). *Robust speech recognition via large-scale weak supervision* (Whisper). ICML.
- von Neumann et al. (2023). *MeetEval: A toolkit for computation of word error rates for meeting transcription systems.*
