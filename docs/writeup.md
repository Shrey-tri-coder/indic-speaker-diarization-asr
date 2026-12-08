# Speaker diarization + ASR on 100 Indic YouTube clips: approach, data audit and evaluation design

Shreyansh Tripathi · Sarvam AI Frontier Speech internship take-home · November 2026  
**Status:** the pipeline, the metric code and the ground-truth audit below are complete and were run on the provided labels. The GPU benchmark (baseline vs. improved DER / JER / speaker-count accuracy / cpWER / WDER) was not completed, so no system results are reported here.

## 1. Data and label audit

100 clips from 99 videos (one video contributes two adjacent windows): 736.5 min of audio, 690.3 min of reference speech, 50 s to 30.4 min per clip (median 5.4 min). The reference scripts show **10 Indian languages**, 7–14 clips each.

| Lang | Clips | Minutes | Mean speakers | Max speakers | Mean overlap % |
| :---- | :---- | :---- | :---- | :---- | :---- |
| mr | 14 | 112 | 3.21 | 6 | 8.36 |
| te | 12 | 102 | 4.08 | 8 | 8.78 |
| hi | 11 | 100 | 3.45 | 5 | 5.41 |
| gu | 12 | 93 | 3.50 | 6 | 5.64 |
| ta | 10 | 67 | 3.40 | 5 | 3.71 |
| kn | 9 | 64 | 4.56 | 8 | 5.26 |
| bn | 8 | 58 | 3.62 | 5 | 5.38 |
| pa | 8 | 56 | 3.38 | 7 | 6.32 |
| or | 9 | 47 | 2.56 | 4 | 4.96 |
| ml | 7 | 36 | 3.14 | 6 | 4.96 |

* **Speakers:** 2–8 per clip (26 clips with 2, 29 with 3, 28 with 4, 17 with 5–8); any 4-speaker model is capped on 17 clips.  
* **Overlap:** 52.5 min, 7.6% of speech; per clip median 4.3%, max 36.9%. 1,955 of 9,942 turns (20%) are under 0.5 s, mostly backchannels nested inside another speaker's turn.  
* **Code-mixing:** English loanwords and numbers are written *native(gloss)*, e.g. कॉफी(coffee), ಒಂದು(1): 13,641 tokens, 10.2% of 133,484 words (959 numerals), plus event tags (<unintelligible> 265, <noise> 167, <laughter> 148).

**Label problems found:** (1) reference turns run past the clip end in 84 clips (median 1.8 s, max 6.41 s); scoring clips the reference to the UEM [0, end−start]; 138 words in turns starting after the end are dropped and 2,377 words in straddling turns are kept (≤ 1.8% of words, same cost for every system). (2) 136 same-speaker self-overlaps, merged before diarization scoring. (3) Turn length tops out at 30 s and long monologues are split into back-to-back same-speaker turns, which suggests a chunked pipeline plus correction. (4) **Time alignment:** cross-correlating the reference speech mask with Silero-VAD over ±3 s finds a best lag of 0.3 s or more in 66 of 99 clips (median 0.8 s, up to the 3 s search limit), so the reference timestamps are often shifted against the audio. With collar 0, that shift costs every system DER before any modelling error. A 5-clip hand-labelling workflow in the notebook is set up to measure the label-noise floor; it was not completed.

## 2. Evaluation protocol

* All metrics inside the UEM, **collar 0, overlap scored** (pyannote.metrics, skip_overlap=False). Ground truth is never a pipeline input: language, speaker count and boundaries all come from models.  
* **Dev/test split:** 20 clips (2 per language) for every design choice; all baseline-vs-improved numbers on the other 80, with per-clip paired bootstrap CIs, Wilcoxon tests and counts of clips improved/worsened.  
* **Metrics:** DER (with miss / FA / confusion, and overlap vs single-speaker regions), JER, speaker-count accuracy and MAE; cpWER, WDER (Hungarian speaker mapping), cpCER, speaker-agnostic WER (cpWER − WER isolates attribution cost).  
* **Gloss-aware normaliser:** a hypothesis word matches X(Y) if it equals X (native) or Y (Latin/digits). A perfect Latin-loanword transcript scores 10.3% cpWER under strict native scoring vs 0.86% gloss-aware, so the normaliser matters as much as the model. Strict scores are reported too.  
* **Metric validation:** cpWER matches meeteval exactly; DER and WDER are permutation-invariant; a controlled 22.00% speaker flip measures 22.00% WDER; an exclusive version of the reference scores DER equal to its overlap fraction. Normaliser floor: 0.10% (perfect native transcript), 0.86% (perfect gloss transcript).

## 3. Systems

| System | Role | Why |
| :---- | :---- | :---- |
| pyannote speaker-diarization-3.1 | diarizer | Standard open baseline |
| pyannote community-1 | diarizer | Newer clustering; exclusive output for ASR alignment |
| NVIDIA Nemotron-3-Diarization (Sortformer) | diarizer | End-to-end, native overlap, 8-speaker cap fits our max |
| Whisper large-v3 | ASR | Global multilingual baseline; no Odia |
| AI4Bharat IndicConformer-600M | ASR | Open, all 22 scheduled languages |
| Sarvam Saaras v4 (REST) | ASR | Indic-first, auto language detection |
| Saaras v4 batch + diarization | end-to-end | Sarvam's single-call speaker-attributed ASR |

Baseline protocol, identical for every ASR: turns from the best baseline diarizer (by dev DER), overlap included; only contiguous same-speaker turns merged, >29 s split at the quietest point, <0.2 s skipped. An ASR run on the reference turns is kept as analysis only, to separate recognition error from diarization error.

## 4. Improvements (all tuned on dev)

1. **DOVER-Lap fusion** of the diarizers (rank-weighted, Hungarian label mapping, overlap kept); grid over top-2/top-3 inputs and smoothing.  
2. **Post-processing** for speaker-count errors: fold speakers below a talk-time fraction into the preceding speaker, fill short same-speaker gaps, drop micro-segments (36 combinations).  
3. **Overlap-aware ASR segmentation:** inclusive vs exclusive_short (the interjecting segment keeps the overlap, so backchannels survive) vs exclusive_long (pyannote's exclusive mode), × same-speaker merging × ±0.2 s padding.  
4. **Language routing:** MMS-LID clip language forced into Whisper/Saaras vs their own auto-detection, chosen per system.

Ablation ladders on test attribute the gain step by step. Not built (time): separation on overlap regions, serialized-output-training ASR, visual cues.

## 5. Limitations

* 20-clip dev set; per-language test conclusions rest on 6–12 clips.  
* Reference is machine-chunked, overruns the window and self-overlaps; DER differences below the hand-label floor are not meaningful.  
* The gloss-aware rule credits Latin/digits only for single-word glosses (0.86% floor).  
* Saaras arms are paid and rate-limited; the deprecated OpenAI diarize model was not run.

## 6. Multilingual / Indic observations

* Code-mixing makes normalisation a first-order choice (10.3% vs 0.86% cpWER for the same perfect transcript).  
* Hindi and Marathi share Devanagari (25 clips), so script cannot separate them; language ID has to.  
* Coverage gaps are hard failures: Whisper has no Odia (9 clips, 47 min).  
* Overlap differs by language (te 8.8%, mr 8.4% vs ta 3.7%), so overlap handling matters unequally.  
* Dravidian agglutination (ta, te, kn, ml) inflates WER relative to CER, so cpCER is reported alongside cpWER.  
* Unicode: NFC, ZWJ/ZWNJ removal and native-digit mapping on both sides; Malayalam chillu variants remain a known residual.

## 7. References

1. Bredin & Laurent, End-to-end speaker segmentation for overlap-aware resegmentation, Interspeech 2021; Plaquet & Bredin, Powerset multi-class cross entropy loss for neural speaker diarization, Interspeech 2023.  
2. Park et al., Sortformer, 2024; Medennikov et al., Streaming Sortformer, Interspeech 2025.  
3. Stolcke & Yoshioka, DOVER, ASRU 2019; Raj et al., DOVER-Lap, SLT 2021.  
4. Watanabe et al., CHiME-6 Challenge, 2020 (cpWER); Shafey, Soltau & Shafran, Interspeech 2019 (WDER); Ryant et al., Third DIHARD Challenge, Interspeech 2021 (JER); von Neumann et al., MeetEval, CHiME 2023.  
5. Radford et al., Whisper, ICML 2023; Bain et al., WhisperX, Interspeech 2023.  
6. Javed et al., IndicVoices, Findings of ACL 2024; Bhogale et al., Vistaar, Interspeech 2023.  
7. Pratap et al., Scaling Speech Technology to 1,000+ Languages (MMS), 2023.  
8. Kanda et al., Serialized Output Training, Interspeech 2020; Raj et al., Integration of speech separation, diarization and recognition for multi-speaker meetings, SLT 2021.  
9. [Sarvam: Introducing Saaras V4](https://www.sarvam.ai/blogs/introducing-saaras-v4) · [pyannote community-1](https://www.pyannote.ai/blog/community-1) · [Nemotron-3-Diarization model card](https://huggingface.co/nvidia/Nemotron-3-Diarization)
